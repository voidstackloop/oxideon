"""The DeepSpeed-style engine (`oxideon.deepspeed`): batch-size rules, accumulation / clipping equivalence with a hand-written
loop, fp16 loss scaling, schedulers, checkpoints and the `deepspeed` import shim."""
import copy
import math
import sys

import numpy as np
import pytest

import oxideon as ox
import oxideon.deepspeed as ds


def _model(seed=0):
    rng = np.random.default_rng(seed)
    m = ox.nn.Sequential(ox.nn.Linear(6, 8), ox.nn.Tanh(), ox.nn.Linear(8, 3))
    for p in m.parameters():
        p.assign(ox.tensor(rng.standard_normal(tuple(p.shape)) * 0.4, dtype=ox.float32))
    return m


def _data(n=32, seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 6)).astype(np.float32), rng.standard_normal((n, 3)).astype(np.float32)


def _params(m):
    return np.concatenate([p.detach().to_numpy().ravel() for p in m.parameters()])


def _mse(m, x, y):
    return ((m(ox.tensor(x)) - ox.tensor(y)) ** 2).mean()


def test_batch_size_triple_is_derived_and_validated():
    c = ds.DeepSpeedConfig({"train_batch_size": 32, "train_micro_batch_size_per_gpu": 4}, world_size=2)
    assert c.gradient_accumulation_steps == 4
    c = ds.DeepSpeedConfig({"train_micro_batch_size_per_gpu": 4, "gradient_accumulation_steps": 3}, world_size=2)
    assert c.train_batch_size == 24
    c = ds.DeepSpeedConfig({"train_batch_size": 16}, world_size=4)
    assert (c.train_micro_batch_size_per_gpu, c.gradient_accumulation_steps) == (4, 1)
    with pytest.raises(ValueError):
        ds.DeepSpeedConfig({"train_batch_size": 10, "train_micro_batch_size_per_gpu": 4, "gradient_accumulation_steps": 2}, world_size=1)
    with pytest.raises(ValueError):
        ds.DeepSpeedConfig({}, world_size=1)
    with pytest.raises(ValueError):
        ds.DeepSpeedConfig({"train_batch_size": 8, "fp16": {"enabled": True}, "bf16": {"enabled": True}}, world_size=1)


@pytest.mark.parametrize("accum,clip", [(1, 0.0), (4, 0.0), (4, 0.05)])
def test_engine_matches_a_manual_loop(accum, clip):
    x, y = _data()
    micro = 4
    cfg = {"train_micro_batch_size_per_gpu": micro, "gradient_accumulation_steps": accum, "gradient_clipping": clip,
           "optimizer": {"type": "SGD", "params": {"lr": 0.1}}, "zero_optimization": {"stage": 2}}
    base = _model()
    ref = copy.deepcopy(base)
    engine, opt, _, _ = ds.initialize(model=base, config=cfg)
    ropt = ox.optim.SGD(ref.parameters(), lr=0.1)
    n_micro = len(x) // micro
    for i in range(n_micro):
        xb, yb = x[i * micro:(i + 1) * micro], y[i * micro:(i + 1) * micro]
        engine.backward(_mse(engine, xb, yb))
        engine.step()
        (_mse(ref, xb, yb) / accum).backward()
        if (i + 1) % accum == 0:
            if clip:
                ox.utils.clip_grad_norm_(ref.parameters(), clip)
            ropt.step()
            ropt.zero_grad()
    np.testing.assert_allclose(_params(base), _params(ref), rtol=1e-5, atol=1e-6)
    assert engine.global_steps == n_micro // accum and engine.micro_steps == n_micro
    assert engine.zero_optimization_stage() == 2 and engine.train_batch_size() == micro * accum


def test_dataloader_and_training_reduces_loss():
    x, y = _data(64)

    class DS:
        def __len__(self):
            return len(x)

        def __getitem__(self, i):
            return x[i], y[i]

    engine, _, loader, _ = ds.initialize(model=_model(), training_data=DS(),
                                          config={"train_micro_batch_size_per_gpu": 8,
                                                  "optimizer": {"type": "Adam", "params": {"lr": 0.02}}})
    epoch_loss = []
    for epoch in range(15):
        total = 0.0
        for xb, yb in loader:
            loss = _mse(engine, np.asarray(xb.to_numpy() if hasattr(xb, "to_numpy") else xb), np.asarray(yb.to_numpy() if hasattr(yb, "to_numpy") else yb))
            total += float(loss.item())
            engine.backward(loss)
            engine.step()
        epoch_loss.append(total)
    assert epoch_loss[-1] < 0.8 * epoch_loss[0]


def test_fp16_loss_scaling_skips_overflow_and_recovers():
    x, y = _data(8)
    cfg = {"train_micro_batch_size_per_gpu": 8, "optimizer": {"type": "SGD", "params": {"lr": 0.1}},
           "fp16": {"enabled": True, "initial_scale_power": 128}}  # 2**128 overflows float32 gradients
    m = _model()
    before = _params(m)
    engine, _, _, _ = ds.initialize(model=m, config=cfg)
    scale0 = engine.get_loss_scale()
    engine.backward(_mse(engine, x, y))
    engine.step()
    assert engine.skipped_steps == 1 and engine.get_loss_scale() < scale0
    np.testing.assert_array_equal(_params(m), before)  # the step was skipped
    for _ in range(200):  # the scale backs off until the gradients are finite, then training proceeds
        engine.backward(_mse(engine, x, y))
        engine.step()
        if engine.skipped_steps < engine.global_steps:
            break
    assert not np.array_equal(_params(m), before)
    static = ds.initialize(model=_model(), config={**cfg, "fp16": {"enabled": True, "loss_scale": 128}})[0]
    static.backward(_mse(static, x, y))
    static.step()
    assert static.get_loss_scale() == 128 and static.skipped_steps == 0


def test_bf16_autocast_runs():
    x, y = _data(8)
    engine = ds.initialize(model=_model(), config={"train_batch_size": 8, "bf16": {"enabled": True},
                                                   "optimizer": {"type": "AdamW", "params": {"lr": 0.01}}})[0]
    engine.backward(_mse(engine, x, y))
    engine.step()
    assert engine.bfloat16_enabled() and engine.global_steps == 1


def test_warmup_schedulers_follow_the_formulas():
    def lrs(sched_cfg, n):
        eng = ds.initialize(model=_model(), config={"train_batch_size": 4, "optimizer": {"type": "SGD", "params": {"lr": 1.0}},
                                                    "scheduler": sched_cfg})[0]
        out = [eng.get_lr()[0]]
        for _ in range(n):
            eng.lr_scheduler.step()
            out.append(eng.get_lr()[0])
        return out

    log = lrs({"type": "WarmupLR", "params": {"warmup_min_lr": 0.0, "warmup_max_lr": 0.1, "warmup_num_steps": 10}}, 12)
    assert log[0] == 0.0 and abs(log[9] - 0.1 * math.log(10) / math.log(10)) < 1e-12 and log[12] == 0.1
    lin = lrs({"type": "WarmupLR", "params": {"warmup_max_lr": 0.1, "warmup_num_steps": 10, "warmup_type": "linear"}}, 5)
    np.testing.assert_allclose(lin, [0.1 * i / 10 for i in range(6)])
    dec = lrs({"type": "WarmupDecayLR", "params": {"total_num_steps": 20, "warmup_max_lr": 0.1, "warmup_num_steps": 10, "warmup_type": "linear"}}, 20)
    assert abs(dec[10] - 0.1) < 1e-12 and abs(dec[15] - 0.05) < 1e-12 and dec[20] == 0.0
    cos = lrs({"type": "WarmupCosineLR", "params": {"total_num_steps": 20, "warmup_num_steps": 4, "warmup_min_ratio": 0.0, "cos_min_ratio": 0.0, "warmup_type": "linear"}}, 20)
    assert abs(cos[4] - 1.0) < 1e-12 and abs(cos[12] - 0.5) < 1e-9 and abs(cos[20]) < 1e-12
    step = lrs({"type": "StepLR", "params": {"step_size": 2, "gamma": 0.5}}, 4)
    np.testing.assert_allclose(step, [1.0, 1.0, 0.5, 0.5, 0.25])


def test_checkpoint_round_trip_resumes_exactly(tmp_path):
    x, y = _data(16)
    cfg = {"train_micro_batch_size_per_gpu": 8, "optimizer": {"type": "AdamW", "params": {"lr": 0.05}},
           "scheduler": {"type": "WarmupLR", "params": {"warmup_max_lr": 0.05, "warmup_num_steps": 4}}}

    def run(engine, steps):
        for _ in range(steps):
            engine.backward(_mse(engine, x[:8], y[:8]))
            engine.step()

    a = ds.initialize(model=_model(), config=cfg)[0]
    run(a, 3)
    assert a.save_checkpoint(str(tmp_path), client_state={"epoch": 7})
    run(a, 2)
    b = ds.initialize(model=_model(seed=5), config=cfg)[0]
    path, client = b.load_checkpoint(str(tmp_path))
    assert path is not None and client == {"epoch": 7} and b.global_steps == 3
    run(b, 2)
    np.testing.assert_allclose(_params(b.module), _params(a.module), rtol=1e-6, atol=1e-7)
    assert b.get_lr() == a.get_lr()
    assert ds.initialize(model=_model(), config=cfg)[0].load_checkpoint(str(tmp_path / "nowhere")) == (None, None)


def test_import_shim_and_namespaces():
    m = ds.install_as_deepspeed(force=True)
    try:
        import deepspeed
        assert deepspeed is m and deepspeed.initialize is ds.initialize
        import deepspeed.comm as dcomm  # noqa: F401
        from deepspeed.ops.adam import FusedAdam
        opt = FusedAdam(_model().parameters(), lr=1e-3, weight_decay=0.1)
        assert hasattr(opt, "step")
        with deepspeed.zero.Init(), deepspeed.zero.GatheredParameters([]):
            pass
    finally:
        for k in [k for k in sys.modules if k == "deepspeed" or k.startswith("deepspeed.")]:
            del sys.modules[k]
    import argparse
    ns = ds.add_config_arguments(argparse.ArgumentParser()).parse_args(["--deepspeed", "--deepspeed_config", "x.json"])
    assert ns.deepspeed and ns.deepspeed_config == "x.json"


def test_launcher_starts_ranks_and_reports_failures(tmp_path):
    import os
    import subprocess

    script = tmp_path / "train.py"
    script.write_text(
        "import argparse, os, numpy as np\n"
        "import oxideon as ox, oxideon.distributed as dist\n"
        "p = argparse.ArgumentParser(); p.add_argument('--local_rank', type=int); p.add_argument('--out'); a = p.parse_args()\n"
        "dist.init_process_group()\n"
        "t = ox.tensor(np.full(2, float(dist.get_rank() + 1)))\n"
        "dist.all_reduce(t)\n"
        "np.save(os.path.join(a.out, f'r{a.local_rank}.npy'), t.to_numpy())\n", encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "oxideon.deepspeed", "--num_gpus", "3", str(script), "--out", str(tmp_path)],
                         capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr[-2000:]
    for r in range(3):
        np.testing.assert_allclose(np.load(tmp_path / f"r{r}.npy"), [6.0, 6.0])
    bad = tmp_path / "bad.py"
    bad.write_text("import sys, os\nsys.exit(3 if os.environ['RANK'] == '1' else 0)\n", encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "oxideon.deepspeed", "--num_procs", "2", "--no_local_rank", str(bad)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 3


def test_engine_facts_step_applied_and_16bit_export(tmp_path):
    x, y = _data(8)
    cfg = {"train_micro_batch_size_per_gpu": 8, "gradient_accumulation_steps": 2, "optimizer": {"type": "SGD", "params": {"lr": 0.1}}}
    engine = ds.initialize(model=_model(), config=cfg)[0]
    assert (engine.global_rank, engine.local_rank, engine.world_size) == (0, 0, 1)
    engine.backward(_mse(engine, x, y))
    engine.step()
    assert not engine.was_step_applied()  # not a boundary yet
    engine.backward(_mse(engine, x, y))
    engine.step()
    assert engine.was_step_applied()
    fp16 = ds.initialize(model=_model(), config={**cfg, "gradient_accumulation_steps": 1, "fp16": {"enabled": True, "initial_scale_power": 128}})[0]
    fp16.backward(_mse(fp16, x, y))
    fp16.step()
    assert not fp16.was_step_applied() and fp16.skipped_steps == 1
    assert engine.save_16bit_model(str(tmp_path), "w.bin")
    sd = ox.load(str(tmp_path / "w.bin"))
    assert all(str(v.dtype) == "f16" for v in sd.values())
    np.testing.assert_allclose(sd["0.weight"].to_numpy(), engine.module[0].weight.detach().to_numpy(), rtol=2e-3, atol=2e-3)
