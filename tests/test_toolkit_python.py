"""Checks for loader workers, reparametrized parameters, control flow, print options and parameter stacking.
Run: python tests/test_toolkit_python.py"""
import threading

import numpy as np

import oxideon as ox
import oxideon.nn as nn
from oxideon import control, reparam
from oxideon.data import DataLoader, Dataset, IterableDataset, current_worker
from oxideon.func import call_stacked, stack_params


class Squares(Dataset):
    def __len__(self):
        return 23

    def __getitem__(self, i):
        w = current_worker()
        return ox.from_numpy(np.array([i * i, -1 if w is None else w.id], dtype=np.int64))


class Stream(IterableDataset):
    def __iter__(self):
        w = current_worker()
        ids = range(20) if w is None else range(w.id, 20, w.num_workers)
        for i in ids:
            yield ox.from_numpy(np.array([i], dtype=np.int64))

    def __len__(self):
        return 20


def test_loader_workers():
    seen = []
    plain = [b[:, 0].to_numpy().tolist() for b in DataLoader(Squares(), batch_size=5)]
    got = list(DataLoader(Squares(), batch_size=5, num_workers=3, worker_init_fn=seen.append, prefetch_factor=2))
    assert [b[:, 0].to_numpy().tolist() for b in got] == plain  # same order
    assert {int(v) for b in got for v in b[:, 1].to_numpy()} <= {0, 1, 2} and sorted(seen) == [0, 1, 2]
    assert current_worker() is None
    vals = sorted(int(v) for b in DataLoader(Stream(), batch_size=4, num_workers=2) for v in b.to_numpy().ravel())
    assert vals == list(range(20))  # sharded by worker id, nothing repeated
    try:
        DataLoader(Squares(), num_workers=-1)
        raise AssertionError("negative workers accepted")
    except ValueError:
        pass


def test_reparametrize():
    lin = nn.Linear(4, 4)
    w0 = lin.weight.detach().to_numpy().copy()
    lin = reparam.reparametrize(lin, "weight", reparam.Orthogonal())
    w = lin.weight.detach().to_numpy()
    assert np.allclose(w @ w.T, np.eye(4), atol=1e-4)
    assert reparam.is_reparametrized(lin, "weight") and not reparam.is_reparametrized(lin, "bias")
    names = [n for n, _ in lin.named_parameters()]
    assert "weight_raw" in names and "weight" not in names
    x = ox.from_numpy(np.random.default_rng(0).standard_normal((3, 4)).astype(np.float32))
    lin(x).sum().backward()
    g = lin.weight_raw.grad
    assert g is not None and np.abs(g.to_numpy()).sum() > 0
    lin = reparam.remove_reparametrization(lin, "weight")
    assert not reparam.is_reparametrized(lin) and np.allclose(lin.weight.detach().to_numpy(), w)
    del w0

    sym = nn.Linear(3, 3)
    sym = reparam.reparametrize(sym, "weight", reparam.Symmetric())
    s = sym.weight.detach().to_numpy()
    assert np.allclose(s, s.T)
    pos = nn.Linear(3, 2)
    b_before = np.abs(pos.bias.detach().to_numpy()) + 0.1
    with ox.no_grad():
        pos.bias = ox.from_numpy(b_before.astype(np.float32))
    pos = reparam.reparametrize(pos, "bias", reparam.Positive())
    assert np.allclose(pos.bias.detach().to_numpy(), b_before, atol=1e-5)  # value kept
    un = nn.Linear(5, 2)
    un = reparam.reparametrize(un, "weight", reparam.UnitNorm(dim=1))
    assert np.allclose(np.linalg.norm(un.weight.detach().to_numpy(), axis=1), 1.0, atol=1e-5)
    with reparam.frozen_values():
        a = reparam.recompute(un, "weight")
        b = reparam.recompute(un, "weight")
    assert a is b and reparam.recompute(un, "weight") is not a


def test_control_flow():
    x = ox.from_numpy(np.array([1.0], dtype=np.float32))
    out = control.loop_while(lambda s: s < 100, lambda s: s * 3, x)
    assert float(out.item()) == 243.0
    assert control.repeat(4, lambda i, s: s + i, 0) == 6
    assert control.branch(ox.from_numpy(np.array([0.0])) > 0, lambda: "pos", lambda: "neg") == "neg"
    assert control.switch(5, [lambda: 0, lambda: 1]) == 1
    xs = ox.from_numpy(np.arange(5, dtype=np.float32)).requires_grad_(True)
    carry, ys = control.fold(lambda c, v: (c + v, c * 2), ox.from_numpy(np.zeros((), dtype=np.float32)), xs)
    assert float(carry.item()) == 10.0 and ys.to_numpy().tolist() == [0.0, 0.0, 2.0, 6.0, 12.0]
    carry.backward()
    assert xs.grad.to_numpy().tolist() == [1.0] * 5


def test_display():
    x = ox.from_numpy(np.array([[1.23456, 2.5], [3.0, 4.0]], dtype=np.float32))
    native = repr(x)
    with ox.display_style(precision=2):
        assert "1.23" in repr(x) and "1.2346" not in repr(x)
    assert repr(x) == native
    big = ox.from_numpy(np.arange(5000, dtype=np.float32))
    ox.set_display(threshold=10, edge_items=2)
    assert "..." in str(big)
    ox.reset_display()
    assert repr(x) == native and ox.get_display()["precision"] == 4


def test_stack_params():
    models = [nn.Linear(3, 2) for _ in range(4)]
    st = stack_params(models)
    assert tuple(st["weight"].shape) == (4, 2, 3)
    x = ox.from_numpy(np.random.default_rng(1).standard_normal((5, 3)).astype(np.float32))
    out = call_stacked(models[0], st, x)
    want = np.stack([m(x).detach().to_numpy() for m in models])
    assert out.shape == (4, 5, 2) and np.allclose(out.detach().to_numpy(), want, atol=1e-6)
    try:
        stack_params([nn.Linear(3, 2), nn.Linear(4, 2)])
        raise AssertionError("mismatched shapes accepted")
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    assert threading.active_count() < 10
