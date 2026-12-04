"""Real multi-process collectives over the TCP transport (`MASTER_ADDR` / `MASTER_PORT` / `RANK` / `WORLD_SIZE`, as a
launcher sets them): every collective's result, and a DistributedDataParallel run whose ranks see different data shards
matching single-process training on the whole batch."""
import json
import os
import socket
import subprocess
import sys
import textwrap

import numpy as np

WORKER = textwrap.dedent('''
    import json, sys
    import numpy as np
    import oxideon as ox
    import oxideon.distributed as dist

    dist.init_process_group(backend="gloo")
    r, w = dist.get_rank(), dist.get_world_size()
    out = {}
    t = ox.tensor(np.arange(4, dtype=np.float64) + 10 * r, dtype=ox.float64)
    dist.all_reduce(t, op="sum"); out["sum"] = t.to_numpy().tolist()
    t = ox.tensor(np.full(3, float(r + 1)), dtype=ox.float64)
    dist.all_reduce(t, op="avg"); out["avg"] = t.to_numpy().tolist()
    t = ox.tensor(np.full(2, float(r)), dtype=ox.float64)
    dist.all_reduce(t, op="max"); out["max"] = t.to_numpy().tolist()
    b = ox.tensor(np.full(2, float(r)), dtype=ox.float64)
    dist.broadcast(b, src=w - 1); out["bcast"] = b.to_numpy().tolist()
    bufs = [ox.zeros(2, dtype=ox.float64) for _ in range(w)]
    dist.all_gather(bufs, ox.tensor(np.full(2, float(r)), dtype=ox.float64)); out["gather"] = [x.to_numpy().tolist() for x in bufs]
    o = ox.zeros(2, dtype=ox.float64)
    dist.reduce_scatter_tensor(o, ox.tensor(np.arange(2 * w, dtype=np.float64) * (r + 1), dtype=ox.float64)); out["rs"] = o.to_numpy().tolist()
    dist.barrier()

    # DDP: each rank trains on its own shard; the averaged gradient equals the whole-batch gradient
    rng = np.random.default_rng(0)
    X = rng.standard_normal((12, 5)); Y = rng.standard_normal((12, 2))
    model = ox.nn.Linear(5, 2)
    if r != 0:  # different initial weights: DDP must replace them with rank 0's
        for p in model.parameters():
            p.assign(ox.tensor(np.random.default_rng(r).standard_normal(tuple(p.shape)).astype(np.float32)))
    ddp = dist.DistributedDataParallel(model)
    out["init"] = [p.detach().to_numpy().tolist() for p in model.parameters()]
    opt = ox.optim.SGD(model.parameters(), lr=0.1)
    shard = slice(r * 12 // w, (r + 1) * 12 // w)
    for _ in range(5):
        opt.zero_grad()
        loss = ((ddp(ox.tensor(X[shard].astype(np.float32))) - ox.tensor(Y[shard].astype(np.float32))) ** 2).mean()
        loss.backward()
        opt.step()
    out["params"] = [p.detach().to_numpy().tolist() for p in model.parameters()]
    dist.destroy_process_group()
    print("RESULT" + json.dumps(out))
''')


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_tcp_collectives_and_ddp_across_processes(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    w = 3
    port = _free_port()
    procs = []
    for r in range(w):
        env = dict(os.environ, RANK=str(r), WORLD_SIZE=str(w), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        procs.append(subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    results = []
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err[-2000:]
        line = [l for l in out.splitlines() if l.startswith("RESULT")][-1]
        results.append(json.loads(line[len("RESULT"):]))
    for r, res in enumerate(results):
        np.testing.assert_allclose(res["sum"], np.arange(4) * w + 10 * sum(range(w)))
        np.testing.assert_allclose(res["avg"], np.full(3, (w + 1) / 2))
        np.testing.assert_allclose(res["max"], np.full(2, w - 1))
        np.testing.assert_allclose(res["bcast"], np.full(2, w - 1))
        np.testing.assert_allclose(res["gather"], [[k, k] for k in range(w)])
        full = sum(np.arange(2 * w) * (k + 1) for k in range(w))
        np.testing.assert_allclose(res["rs"], full[2 * r:2 * r + 2])
    for res in results[1:]:  # every replica ends with the same weights
        for a, b in zip(res["params"], results[0]["params"]):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)

    # the same 5 steps in one process on the whole batch (equal shards: the mean of the shard means is the batch mean)
    import oxideon as ox
    for res in results:  # DDP replaced every replica's weights with rank 0's
        for a, b in zip(res["init"], results[0]["init"]):
            np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((12, 5)).astype(np.float32)
    Y = rng.standard_normal((12, 2)).astype(np.float32)
    ref = ox.nn.Linear(5, 2)
    for p, v in zip(ref.parameters(), results[0]["init"]):
        p.assign(ox.tensor(np.asarray(v, dtype=np.float32)))
    opt = ox.optim.SGD(ref.parameters(), lr=0.1)
    for _ in range(5):
        opt.zero_grad()
        ((ref(ox.tensor(X)) - ox.tensor(Y)) ** 2).mean().backward()
        opt.step()
    for p, v in zip(ref.parameters(), results[0]["params"]):
        np.testing.assert_allclose(p.detach().to_numpy(), v, rtol=1e-5, atol=1e-6)


def _launched_worker(rank, world_size, out_dir):
    import numpy as np
    import oxideon as ox
    import oxideon.distributed as dist

    dist.init_process_group()
    t = ox.tensor(np.full(2, float(rank + 1)), dtype=ox.float64)
    dist.all_reduce(t)
    np.save(f"{out_dir}/r{rank}.npy", t.to_numpy())
    dist.destroy_process_group()


def test_launch_workers_starts_a_real_process_group(tmp_path):
    from oxideon.distributed import launch_workers

    codes = launch_workers(_launched_worker, world_size=2, master_port=_free_port(), max_restarts=0, args=(str(tmp_path),))
    assert codes == [0, 0]
    for r in range(2):
        np.testing.assert_allclose(np.load(tmp_path / f"r{r}.npy"), [3.0, 3.0])


def _deepspeed_worker(rank, world_size, out_dir):
    import warnings
    import numpy as np
    import oxideon as ox
    import oxideon.deepspeed as deepspeed

    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((16, 4)).astype(np.float32)
    Y = rng.standard_normal((16, 1)).astype(np.float32)
    model = ox.nn.Linear(4, 1)
    engine, _, _, _ = deepspeed.initialize(model=model, config={
        "train_micro_batch_size_per_gpu": 4, "gradient_accumulation_steps": 2,
        "optimizer": {"type": "SGD", "params": {"lr": 0.05}}})
    assert engine.train_batch_size() == 4 * 2 * world_size
    for step in range(4):  # 2 optimizer steps; rank r takes micro-batches r, r + world_size, ...
        k = (step * world_size + rank) % 4
        xb, yb = X[4 * k:4 * k + 4], Y[4 * k:4 * k + 4]
        engine.backward(((engine(ox.tensor(xb)) - ox.tensor(yb)) ** 2).mean())
        engine.step()
    np.save(f"{out_dir}/ds{rank}.npy", np.concatenate([p.detach().to_numpy().ravel() for p in model.parameters()]))


def test_deepspeed_engine_trains_data_parallel_across_processes(tmp_path):
    from oxideon.distributed import launch_workers

    assert launch_workers(_deepspeed_worker, world_size=2, master_port=_free_port(), max_restarts=0, args=(str(tmp_path),)) == [0, 0]
    a, b = np.load(tmp_path / "ds0.npy"), np.load(tmp_path / "ds1.npy")
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)  # the replicas stayed in sync


def _zero_worker(rank, world_size, out_dir, stage):
    import warnings
    import numpy as np
    import oxideon as ox
    import oxideon.deepspeed as deepspeed

    warnings.simplefilter("ignore")
    rng = np.random.default_rng(1)
    X = rng.standard_normal((16, 6)).astype(np.float32)
    Y = rng.standard_normal((16, 2)).astype(np.float32)
    model = ox.nn.Sequential(ox.nn.Linear(6, 8), ox.nn.Tanh(), ox.nn.Linear(8, 2))
    engine, opt, _, _ = deepspeed.initialize(model=model, config={
        "train_micro_batch_size_per_gpu": 4, "gradient_clipping": 0.5, "zero_optimization": {"stage": stage},
        "optimizer": {"type": "AdamW", "params": {"lr": 0.05, "weight_decay": 0.01}}})

    def run(steps):
        for step in range(steps):
            k = (step * world_size + rank) % 4
            engine.backward(((engine(ox.tensor(X[4 * k:4 * k + 4])) - ox.tensor(Y[4 * k:4 * k + 4])) ** 2).mean())
            engine.step()

    run(3)
    engine.save_checkpoint(f"{out_dir}/ckpt{stage}")
    run(2)
    final = np.concatenate([p.detach().to_numpy().ravel() for p in model.parameters()])
    engine.load_checkpoint(f"{out_dir}/ckpt{stage}")
    run(2)
    resumed = np.concatenate([p.detach().to_numpy().ravel() for p in model.parameters()])
    n_state = len(getattr(opt, "assigned_params", list(model.parameters())))
    np.save(f"{out_dir}/z{stage}_{rank}.npy", np.concatenate([final, resumed, [float(n_state), float(type(opt).__name__ == "ZeroRedundancyOptimizer")]]))


def test_zero_stage_1_partitions_optimizer_state_and_matches_replicated_training(tmp_path):
    from oxideon.distributed import launch_workers

    for stage in (0, 1):
        assert launch_workers(_zero_worker, world_size=2, master_port=_free_port(), max_restarts=0,
                              args=(str(tmp_path), stage)) == [0, 0]
    r0, r1 = np.load(tmp_path / "z1_0.npy"), np.load(tmp_path / "z1_1.npy")
    base = np.load(tmp_path / "z0_0.npy")
    n = (len(base) - 2) // 2
    np.testing.assert_allclose(r0[:n], r1[:n], rtol=1e-6, atol=1e-7)  # replicas identical
    np.testing.assert_allclose(r0[:n], base[:n], rtol=1e-5, atol=1e-6)  # same result as replicated optimizer states
    np.testing.assert_allclose(r0[n:2 * n], r0[:n], rtol=1e-6, atol=1e-7)  # checkpoint resume is exact
    assert r0[-1] == 1.0 and base[-1] == 0.0  # ZeRO used only for stage >= 1
    assert r0[-2] + r1[-2] == 4 and r0[-2] == 2  # 4 parameters, each rank steps (and keeps state for) 2


def _zero_fp16_worker(rank, world_size, out_dir):
    import warnings
    import numpy as np
    import oxideon as ox
    import oxideon.deepspeed as deepspeed

    warnings.simplefilter("ignore")
    rng = np.random.default_rng(2)
    X = rng.standard_normal((8, 5)).astype(np.float32)
    Y = rng.standard_normal((8, 1)).astype(np.float32)
    model = ox.nn.Sequential(ox.nn.Linear(5, 4), ox.nn.Tanh(), ox.nn.Linear(4, 1))
    engine, opt, _, _ = deepspeed.initialize(model=model, config={
        "train_micro_batch_size_per_gpu": 4, "gradient_clipping": 1.0, "zero_optimization": {"stage": 2},
        "fp16": {"enabled": True, "initial_scale_power": 128},  # 2**128 overflows: the first steps must be skipped everywhere
        "optimizer": {"type": "SGD", "params": {"lr": 0.05}}})
    for _ in range(140):
        xb, yb = X[4 * rank:4 * rank + 4], Y[4 * rank:4 * rank + 4]
        engine.backward(((engine(ox.tensor(xb)) - ox.tensor(yb)) ** 2).mean())
        engine.step()
    params = np.concatenate([p.detach().to_numpy().ravel() for p in model.parameters()])
    np.save(f"{out_dir}/f{rank}.npy", np.concatenate([params, [engine.skipped_steps, engine.global_steps,
                                                              float(type(opt).__name__ == "ZeroRedundancyOptimizer")]]))


def test_zero_with_fp16_skips_overflow_steps_on_every_rank(tmp_path):
    from oxideon.distributed import launch_workers

    assert launch_workers(_zero_fp16_worker, world_size=2, master_port=_free_port(), max_restarts=0, args=(str(tmp_path),)) == [0, 0]
    a, b = np.load(tmp_path / "f0.npy"), np.load(tmp_path / "f1.npy")
    assert a[-1] == 1.0  # the partitioned optimizer was used
    assert a[-3] == b[-3] and 0 < a[-3] < a[-2]  # the same overflow steps were skipped on both ranks, then training ran
    np.testing.assert_allclose(a[:-3], b[:-3], rtol=1e-6, atol=1e-7)  # and the replicas stayed identical


def _bucket_worker(rank, world_size, out_dir):
    import numpy as np
    import oxideon as ox
    import oxideon.distributed as dist

    dist.init_process_group()
    rng = np.random.default_rng(rank)
    x = ox.tensor(rng.standard_normal((4, 3)).astype(np.float32))
    grads = {}
    for mode in ("hooks", "bucket", "no_sync"):
        model = ox.nn.Sequential(ox.nn.Linear(3, 5), ox.nn.Tanh(), ox.nn.Linear(5, 2))
        for i, p in enumerate(model.parameters()):  # the same start everywhere
            p.assign(ox.tensor(np.random.default_rng(100 + i).standard_normal(tuple(p.shape)).astype(np.float32)))
        ddp = dist.DistributedDataParallel(model, sync_hooks=(mode != "bucket"))
        if mode == "no_sync":
            with ddp.no_sync():
                (ddp(x) ** 2).sum().backward()
        else:
            (ddp(x) ** 2).sum().backward()
            if mode == "bucket":
                ddp.allreduce_gradients()
        grads[mode] = np.concatenate([p.grad.to_numpy().ravel() for p in model.parameters()])
    np.save(f"{out_dir}/b{rank}.npy", np.stack([grads["hooks"], grads["bucket"], grads["no_sync"]]))
    dist.destroy_process_group()


def test_ddp_bucket_sync_equals_per_parameter_hooks(tmp_path):
    from oxideon.distributed import launch_workers

    assert launch_workers(_bucket_worker, world_size=2, master_port=_free_port(), max_restarts=0, args=(str(tmp_path),)) == [0, 0]
    a, b = np.load(tmp_path / "b0.npy"), np.load(tmp_path / "b1.npy")
    np.testing.assert_allclose(a[1], a[0], rtol=1e-6, atol=1e-7)  # one-collective average == per-parameter average
    np.testing.assert_allclose(a[0], b[0], rtol=1e-6, atol=1e-7)  # identical on both ranks
    np.testing.assert_allclose((a[2] + b[2]) / 2, a[0], rtol=1e-5, atol=1e-6)  # no_sync kept the local gradients
    assert not np.allclose(a[2], b[2])


def test_messages_refuse_code_and_ranks_need_the_job_token():
    import io
    import pickle
    import threading

    import pytest
    from oxideon import _tcp_comm as tc

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    with pytest.raises(pickle.UnpicklingError):
        tc._SafeUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()
    arr = np.arange(6.0).reshape(2, 3)
    back = tc._SafeUnpickler(io.BytesIO(pickle.dumps([arr, {"k": (1, 2.5)}], protocol=pickle.HIGHEST_PROTOCOL))).load()
    np.testing.assert_array_equal(back[0], arr)
    assert back[1] == {"k": (1, 2.5)}

    # rank 0 ignores a connection without the job's token and still forms the group with the real rank 1
    port = _free_port()
    os.environ["OXIDEON_DIST_TOKEN"] = "secret-token"
    try:
        result = {}

        def root():
            result["g"] = tc.TcpGroup(0, 2, "127.0.0.1", port, timeout=20)

        th = threading.Thread(target=root)
        th.start()
        import time
        time.sleep(0.3)
        intruder = socket.create_connection(("127.0.0.1", port))
        tc._send(intruder, (1, "wrong"))
        peer = tc.TcpGroup(1, 2, "127.0.0.1", port, timeout=20)
        th.join(20)
        out = {}
        t2 = threading.Thread(target=lambda: out.setdefault("r0", result["g"].exchange(1, lambda items: [sum(items)] * 2)))
        t2.start()
        assert peer.exchange(2, lambda items: [sum(items)] * 2) == 3
        t2.join(20)
        assert out["r0"] == 3
        intruder.close()
        peer.close()
        result["g"].close()
    finally:
        del os.environ["OXIDEON_DIST_TOKEN"]


def _objects_worker(rank, world_size, out_dir):
    import json
    import numpy as np
    import oxideon as ox
    import oxideon.distributed as dist

    dist.init_process_group()
    res = {"local": dist.get_local_rank()}
    objs = [None, None] if rank else [{"lr": 0.1}, [1, 2]]
    dist.broadcast_object_list(objs, src=0); res["bcast"] = objs
    gathered = [None] * world_size
    dist.all_gather_object(gathered, {"r": rank}); res["gather"] = gathered
    outs = [ox.zeros(2, dtype=ox.float64) for _ in range(world_size)]
    dist.all_to_all(outs, [ox.tensor(np.full(2, 10.0 * rank + k), dtype=ox.float64) for k in range(world_size)])
    res["a2a"] = [o.to_numpy().tolist() for o in outs]
    single = ox.zeros(2 * world_size, dtype=ox.float64)
    dist.all_to_all_single(single, ox.tensor(np.arange(2 * world_size, dtype=np.float64) + 100 * rank, dtype=ox.float64))
    res["a2a_single"] = single.to_numpy().tolist()
    dist.new_group(list(range(world_size)))
    dist.monitored_barrier()
    with open(f"{out_dir}/o{rank}.json", "w") as f:
        json.dump(res, f)
    dist.destroy_process_group()


def test_object_and_all_to_all_collectives(tmp_path):
    import json
    from oxideon.distributed import launch_workers

    assert launch_workers(_objects_worker, world_size=2, master_port=_free_port(), max_restarts=0, args=(str(tmp_path),)) == [0, 0]
    for r in range(2):
        res = json.loads((tmp_path / f"o{r}.json").read_text())
        assert res["local"] == r
        assert res["bcast"] == [{"lr": 0.1}, [1, 2]]
        assert res["gather"] == [{"r": 0}, {"r": 1}]
        assert res["a2a"] == [[10.0 * k + r] * 2 for k in range(2)]  # piece r from every rank k
        assert res["a2a_single"] == [v for k in range(2) for v in (100.0 * k + 2 * r, 100.0 * k + 2 * r + 1)]


class _RangeData:
    def __len__(self):
        return 12

    def __getitem__(self, i):
        return np.array([float(i)], dtype=np.float32)


def _loader_worker(rank, world_size, out_dir):
    import warnings
    import numpy as np
    import oxideon as ox
    import oxideon.deepspeed as deepspeed

    warnings.simplefilter("ignore")
    _, _, loader, _ = deepspeed.initialize(model=ox.nn.Linear(1, 1), training_data=_RangeData(), config={
        "train_micro_batch_size_per_gpu": 2, "optimizer": {"type": "SGD", "params": {"lr": 0.1}}})
    seen = sorted(float(v) for b in loader for v in np.asarray(b.to_numpy() if hasattr(b, "to_numpy") else b).ravel())
    np.save(f"{out_dir}/seen{rank}.npy", np.array(seen))


def test_deepspeed_loader_shards_the_data_across_ranks(tmp_path):
    from oxideon.distributed import launch_workers

    assert launch_workers(_loader_worker, world_size=2, master_port=_free_port(), max_restarts=0, args=(str(tmp_path),)) == [0, 0]
    a, b = np.load(tmp_path / "seen0.npy"), np.load(tmp_path / "seen1.npy")
    assert len(a) == len(b) == 6 and not set(a) & set(b)
    assert sorted(set(a) | set(b)) == list(map(float, range(12)))


def _p2p_worker(rank, world_size, out_dir):
    import numpy as np
    import oxideon as ox
    import oxideon.distributed as dist

    dist.init_process_group()
    # a ring: every rank sends to the next and receives from the previous, three rounds, then a reverse pass
    nxt, prv = (rank + 1) % world_size, (rank - 1) % world_size
    got = []
    buf = ox.zeros(3, dtype=ox.float64)
    for k in range(3):
        if rank % 2 == 0:
            dist.send(ox.tensor(np.full(3, 100.0 * rank + k), dtype=ox.float64), nxt)
            dist.recv(buf, prv)
        else:
            dist.recv(buf, prv)
            dist.isend(ox.tensor(np.full(3, 100.0 * rank + k), dtype=ox.float64), nxt).wait()
        got.append(buf.to_numpy()[0])
    dist.barrier()  # collectives still work after point-to-point traffic
    t = ox.tensor(np.ones(2), dtype=ox.float64)
    dist.all_reduce(t)
    np.save(f"{out_dir}/p{rank}.npy", np.array(got + [t.to_numpy()[0]]))
    dist.destroy_process_group()


def test_point_to_point_send_recv_ring(tmp_path):
    from oxideon.distributed import launch_workers

    w = 4
    assert launch_workers(_p2p_worker, world_size=w, master_port=_free_port(), max_restarts=0, args=(str(tmp_path),)) == [0] * w
    for r in range(w):
        got = np.load(tmp_path / f"p{r}.npy")
        prv = (r - 1) % w
        np.testing.assert_allclose(got[:3], [100.0 * prv + k for k in range(3)])
        assert got[3] == w
