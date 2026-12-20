"""`copy.deepcopy` / `pickle` of native layers keep their settings, mode and attributes, and draw no random numbers."""

import copy
import pickle

import numpy as np
import pytest

import oxideon as ox
import oxideon.nn as nn

COPIES = [copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))]


@pytest.mark.parametrize("clone", COPIES, ids=["deepcopy", "pickle"])
def test_settings_mode_and_attributes_survive(clone):
    drop = nn.Dropout(0.2)
    drop.eval()
    twin = clone(drop)
    assert twin.p == 0.2 and not twin.training
    assert np.array_equal(twin(ox.tensor(np.ones(200, np.float32))).numpy(), np.ones(200, np.float32))

    emb = nn.Embedding(5, 3, padding_idx=0, max_norm=1.0)
    twin = clone(emb)
    assert twin.padding_idx == 0 and twin.max_norm == 1.0
    out = twin(ox.tensor(np.array([0, 2])))
    out.sum().backward()
    assert np.all(twin.weight.grad.numpy()[0] == 0)
    assert np.linalg.norm(out.detach().numpy()[1]) <= 1.0 + 1e-5

    lin = nn.Linear(4, 3)
    lin.weight.requires_grad_(False)
    lin.tag = "mine"
    twin = clone(lin)
    assert twin.tag == "mine" and not twin.weight.requires_grad and twin.bias.requires_grad
    assert not lin.weight.requires_grad
    assert np.array_equal(twin.weight.detach().numpy(), lin.weight.detach().numpy())
    twin.weight.assign(twin.weight.detach() * 2.0)
    assert not np.array_equal(twin.weight.detach().numpy(), lin.weight.detach().numpy())


def test_copying_draws_no_random_numbers():
    layers = [nn.Linear(4, 3), nn.Embedding(5, 3)]
    ox.manual_seed(0)
    want = ox.randn(4).numpy()
    ox.manual_seed(0)
    copy.deepcopy(layers)
    assert np.array_equal(ox.randn(4).numpy(), want)


@pytest.mark.parametrize("wrap", ["legacy", "parametrization"])
def test_deepcopy_of_a_weight_normed_linear_stays_independent(wrap):
    lin = nn.Linear(4, 3)
    (nn.utils.weight_norm if wrap == "legacy" else nn.utils.reparam.weight_norm)(lin)
    x = ox.tensor(np.random.default_rng(0).standard_normal((2, 4)).astype(np.float32))
    want = lin(x).detach().numpy()
    twin = copy.deepcopy(lin)
    assert [n for n, _ in twin.named_parameters()] == [n for n, _ in lin.named_parameters()]
    np.testing.assert_allclose(twin(x).detach().numpy(), want, rtol=1e-6)
    for p in twin.parameters():
        p.assign(p.detach() * 1.5)
    assert not np.allclose(twin(x).detach().numpy(), want)
    np.testing.assert_allclose(lin(x).detach().numpy(), want, rtol=1e-6)


def test_integer_arange_is_exact_past_float32():
    got = ox.arange(16_777_210, 16_777_222, dtype="i64").numpy()
    assert np.array_equal(got, np.arange(16_777_210, 16_777_222))
    assert np.array_equal(ox.linspace(-3.3, 7.7, 101).numpy(), np.linspace(-3.3, 7.7, 101, dtype=np.float32))


def test_multinomial_across_weight_blocks():
    # weights span several 256-wide blocks, with long zero stretches
    w = np.zeros(2000, np.float32)
    live = np.r_[3:7, 255:258, 900, 1999]
    w[live] = 1.0
    ox.manual_seed(0)
    got = ox.multinomial(ox.from_numpy(w), len(live)).to_numpy()
    assert sorted(got.tolist()) == live.tolist()
    drawn = ox.multinomial(ox.from_numpy(w), 20000, replacement=True).to_numpy()
    counts = np.bincount(drawn, minlength=2000)
    assert counts[w == 0].sum() == 0
    assert np.all(np.abs(counts[live] - 20000 / len(live)) < 200)


def test_index_array_on_one_axis_matches_numpy():
    a = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    x = ox.from_numpy(a)
    for key in [(np.array([4, 0, -1, 0]),), (slice(None), np.array([[1, 5], [-6, 0]])), (Ellipsis, np.array([6, 2])),
                (slice(None), np.zeros(0, np.int64)), (slice(1, 4), np.array(3))]:
        np.testing.assert_array_equal(x[key].to_numpy(), a[key])
    with pytest.raises(IndexError):
        x[:, np.array([6])]
