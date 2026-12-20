"""A model copied or pickled together with its optimizer keeps training exactly like the original."""

import copy
import pickle

import numpy as np
import pytest

import oxideon as ox
import oxideon.nn as nn
import oxideon.optim as optim

COPIES = {"deepcopy": copy.deepcopy, "pickle": lambda o: pickle.loads(pickle.dumps(o))}
OPTIMIZERS = ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad", "Adadelta", "Adamax", "NAdam", "RAdam", "ASGD", "Rprop",
              "Lion", "Lamb", "Adafactor", "LBFGS"]


def _step(model, opt, x):
    def closure():
        opt.zero_grad()
        loss = (model(x) ** 2).sum()
        loss.backward()
        return loss

    if type(opt).__name__ == "LBFGS":
        opt.step(closure)
    else:
        closure()
        opt.step()
    return model.weight.detach().numpy().copy()


@pytest.mark.parametrize("how", COPIES)
@pytest.mark.parametrize("name", OPTIMIZERS)
def test_copied_optimizer_continues_on_the_copied_model(name, how):
    x = ox.tensor(np.random.default_rng(0).standard_normal((5, 4)).astype(np.float32))
    model = nn.Linear(4, 3)
    kwargs = {"lr": 0.01, "momentum": 0.9} if name == "SGD" else {"lr": 0.01}
    opt = getattr(optim, name)(model.parameters(), **kwargs)
    for _ in range(3):
        _step(model, opt, x)
    twin, twin_opt = COPIES[how]((model, opt))
    before = model.weight.detach().numpy().copy()
    got = _step(twin, twin_opt, x)
    assert np.array_equal(model.weight.detach().numpy(), before)  # stepping the copy leaves the original alone
    np.testing.assert_allclose(got, _step(model, opt, x), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("how", COPIES)
def test_tied_weights_stay_tied(how):
    enc, dec = nn.Linear(3, 3, bias=False), nn.Linear(3, 3, bias=False)
    dec.weight = enc.weight
    a, b = COPIES[how]((enc, dec))
    assert a.weight._identity() == b.weight._identity() != enc.weight._identity()


def test_pickled_parameter_loads_weights_only(tmp_path):
    w = ox.tensor(np.arange(4, dtype=np.float32), requires_grad=True)
    ox.save({"a": w, "b": w}, tmp_path / "w.pt")
    got = ox.load(tmp_path / "w.pt")
    assert got["a"] is got["b"] and got["a"].requires_grad
    assert np.array_equal(got["a"].detach().numpy(), np.arange(4, dtype=np.float32))
    assert np.array_equal(copy.copy(w).detach().numpy(), np.arange(4, dtype=np.float32))
    w.assign(w.detach() * 2.0)  # a later pickle sees the new values
    assert np.array_equal(pickle.loads(pickle.dumps(w)).detach().numpy(), np.arange(4, dtype=np.float32) * 2)


def test_copied_scheduler_drives_the_copied_optimizer():
    opt = optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1)
    sched = optim.lr_scheduler.StepLR(opt, 1, 0.5)
    opt.step()
    sched.step()
    twin_opt, twin = copy.deepcopy((opt, sched))
    twin_opt.step()
    twin.step()
    assert twin.optimizer is twin_opt
    assert twin_opt.param_groups[0]["lr"] == pytest.approx(0.025)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.05)


@pytest.mark.parametrize("how", COPIES)
@pytest.mark.parametrize("name", ["ShampooOptimizer", "AdEMAMix", "ProdigyOptimizer", "SophiaOptimizer",
                                  "ScheduleFreeSGD", "LookaheadOptimizer"])
def test_copied_extension_optimizer_keeps_its_state(name, how):
    from oxideon import optim_ext

    x = ox.tensor(np.random.default_rng(0).standard_normal((5, 4)).astype(np.float32))
    model = nn.Linear(4, 3)
    if name == "LookaheadOptimizer":
        opt = optim_ext.LookaheadOptimizer(optim.Adam(model.parameters(), lr=0.01), k=2)
    elif name == "SophiaOptimizer":
        opt = optim_ext.SophiaOptimizer(model.parameters(), lr=0.01, hessian_update_interval=1)
    else:
        opt = getattr(optim_ext, name)(model.parameters())
    for _ in range(3):
        _step(model, opt, x)
    twin, twin_opt = COPIES[how]((model, opt))
    np.testing.assert_allclose(_step(twin, twin_opt, x), _step(model, opt, x), rtol=1e-6, atol=1e-7)
