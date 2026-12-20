"""Z13: distributions (native `oxideon.oxideon` engine) vs torch ground truth.

NOTE: top-level `RustNormal` is the numpy-backed `oxideon.distributions` shim
module (18 distribution types, no autograd); these tests pin the NATIVE Rust
engine classes (`oxideon.oxideon.Normal/...`) — the only differentiable
distribution path in Python — covering closed-form values, torch
broadcasting/batching shapes, Gumbel-Softmax straight-through gradients, and
fail-closed validation.
"""
import numpy as np
import pytest
import torch

import oxideon as ox
import oxideon.distributions as D
from oxideon.oxideon import Categorical as RustCategorical
from oxideon.oxideon import Laplace as RustLaplace
from oxideon.oxideon import Normal as RustNormal

T = ox.from_numpy


def test_normal_matches_torch_values_and_broadcast():
    loc = np.array([0.0, 1.0, -2.0])
    d = RustNormal(T(loc), T(np.array(2.0)))
    th = torch.distributions.Normal(torch.from_numpy(loc), torch.tensor(2.0))
    v = np.array([0.5, -1.0, 3.0])
    np.testing.assert_allclose(d.log_prob(T(v)).to_numpy(),
                               th.log_prob(torch.from_numpy(v)).numpy(), rtol=1e-6)
    np.testing.assert_allclose(d.entropy().to_numpy(), th.entropy().numpy(), rtol=1e-6)
    assert d.entropy().to_numpy().shape == (3,)
    assert d.rsample().to_numpy().shape == (3,)
    p = RustNormal(T(np.array([1.0])), T(np.array([2.0])))
    q = RustNormal(T(np.array([0.0])), T(np.array([1.0])))
    thp = torch.distributions.Normal(torch.tensor([1.0]), torch.tensor([2.0]))
    thq = torch.distributions.Normal(torch.tensor([0.0]), torch.tensor([1.0]))
    np.testing.assert_allclose(p.kl_divergence(q).to_numpy(),
                               torch.distributions.kl_divergence(thp, thq).numpy(),
                               rtol=1e-6)


def test_laplace_matches_torch_values():
    d = RustLaplace(T(np.array([0.0, 1.0])), T(np.array([1.0, 0.5])))
    th = torch.distributions.Laplace(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.5]))
    v = np.array([0.0, 2.0])
    np.testing.assert_allclose(d.log_prob(T(v)).to_numpy(),
                               th.log_prob(torch.from_numpy(v)).numpy(), rtol=1e-6)
    np.testing.assert_allclose(d.entropy().to_numpy(), th.entropy().numpy(), rtol=1e-6)
    assert d.rsample().to_numpy().shape == (2,)


def test_categorical_matches_torch():
    logits = np.array([[1.0, 2.5, -0.5], [0.2, -1.0, 1.8]])
    c = RustCategorical(T(logits))
    th = torch.distributions.Categorical(logits=torch.from_numpy(logits))
    np.testing.assert_allclose(c.probs().to_numpy(), th.probs.numpy(), rtol=1e-6)
    np.testing.assert_allclose(c.entropy().to_numpy(), th.entropy().numpy(), rtol=1e-6)
    idx = np.array([2, 0], dtype=np.int64)
    np.testing.assert_allclose(c.log_prob(T(idx)).to_numpy(),
                               th.log_prob(torch.from_numpy(idx)).numpy(), rtol=1e-6)
    s = c.sample().to_numpy()
    assert s.shape == (2,)
    assert set(s.tolist()) <= {0, 1, 2}
    # 1D logits sample a scalar like torch.
    c1 = RustCategorical(T(np.array([1.0, 2.0])))
    assert c1.sample().to_numpy().shape == ()
    th1 = torch.distributions.Categorical(logits=torch.tensor([1.0, 2.0]))
    assert tuple(th1.sample().shape) == ()


def test_gumbel_softmax_sums_and_straight_through():
    logits = T(np.array([[1.0, 2.5, -0.5], [0.2, -1.0, 1.8]])).requires_grad_(True)
    c = RustCategorical(logits)
    soft = c.gumbel_softmax(0.5, False).to_numpy()
    np.testing.assert_allclose(soft.sum(axis=-1), [1.0, 1.0], rtol=1e-6)
    hard = c.gumbel_softmax(0.5, True)
    hv = hard.to_numpy()
    np.testing.assert_allclose(hv.sum(axis=-1), [1.0, 1.0], rtol=1e-6)
    assert set(np.unique(hv).tolist()) <= {0.0, 1.0}
    # Weighted (not plain) sum: grad of sum(softmax) is identically zero, while
    # distinct weights provably keep at least two grad entries nonzero.
    w = T(np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]]))
    (hard * w).sum().backward()
    assert logits.grad is not None
    assert float(np.abs(logits.grad.to_numpy()).sum()) > 0.0


def test_distributions_reject_bad_params():
    loc = T(np.zeros(3))
    with pytest.raises(Exception, match="positive"):
        RustNormal(loc, T(np.zeros(3)))
    with pytest.raises(Exception, match="positive"):
        RustLaplace(loc, T(np.array([1.0, -1.0, 1.0])))
    with pytest.raises(Exception, match="broadcast|shape|mismatch|incompatible"):
        RustNormal(loc, T(np.ones(2)))
    c = RustCategorical(T(np.zeros((2, 4))))
    for bad in [0.0, -1.0, float("nan"), float("inf")]:
        with pytest.raises(Exception, match="temperature"):
            c.gumbel_softmax(bad, False)


def test_categorical_masked_and_confident_logits_stay_finite():
    # logits=[2, 1] used to report `.logits` off by the maximum; -inf (action masking) gave nan everywhere
    np.testing.assert_allclose(D.Categorical(logits=ox.tensor([2.0, 1.0])).logits.numpy(), [-0.31326, -1.31326], rtol=1e-4)
    for big in (float("-inf"), -200.0):
        for cls, value in ((D.Categorical, ox.tensor(0)), (D.OneHotCategorical, ox.tensor([1.0, 0.0, 0.0]))):
            l = ox.tensor([1.0, big, 0.0]).requires_grad_(True)
            d = cls(logits=l)
            lp = d.log_prob(value)
            lp.backward()
            np.testing.assert_allclose(lp.item(), -0.31326, rtol=1e-4)
            np.testing.assert_allclose(l.grad.numpy(), [0.26894, 0.0, -0.26894], atol=1e-5)
            l.grad = None
            ent = cls(logits=l).entropy()
            ent.backward()
            np.testing.assert_allclose(ent.item(), 0.58220, rtol=1e-4)
            np.testing.assert_allclose(l.grad.numpy(), [-0.19661, 0.0, 0.19661], atol=1e-5)
    assert D.Bernoulli(logits=ox.tensor([100.0])).log_prob(ox.tensor([1.0])).item() > -1e-6
    assert abs(D.Bernoulli(probs=ox.tensor([1.0])).log_prob(ox.tensor([1.0])).item()) < 1e-6


_KL_CASES = {
    "bernoulli_logits": (lambda t: D.Bernoulli(logits=t), lambda: D.Bernoulli(probs=ox.tensor([0.3, 0.6, 0.5]))),
    "bernoulli_probs": (lambda t: D.Bernoulli(probs=t.sigmoid()), lambda: D.Bernoulli(probs=ox.tensor([0.3, 0.6, 0.5]))),
    "categorical": (lambda t: D.Categorical(logits=t), lambda: D.Categorical(logits=ox.tensor([0.1, -0.4, 0.3]))),
    "onehot": (lambda t: D.OneHotCategorical(logits=t), lambda: D.OneHotCategorical(logits=ox.tensor([0.1, -0.4, 0.3]))),
    "laplace": (lambda t: D.Laplace(t, t.exp()), lambda: D.Laplace(0.1, 1.5)),
    "exponential": (lambda t: D.Exponential(t.exp()), lambda: D.Exponential(2.0)),
    "uniform": (lambda t: D.Uniform(t, t + 1.0), lambda: D.Uniform(-3.0, 4.0)),
}


@pytest.mark.parametrize("name", list(_KL_CASES))
def test_kl_divergence_carries_gradients(name):
    """These KLs were computed in numpy: no gradient ever reached the parameters."""
    make_p, make_q = _KL_CASES[name]
    x = np.array([0.4, -0.7, 0.2], dtype=np.float32)
    t = ox.from_numpy(x.copy()).requires_grad_(True)
    kl = D.kl_divergence(make_p(t), make_q())
    kl.sum().backward()
    assert t.grad is not None
    q = make_q()
    eps = 1e-2
    for i in range(3):
        step = np.zeros(3, dtype=np.float32)
        step[i] = eps
        hi = float(D.kl_divergence(make_p(ox.from_numpy(x + step)), q).numpy().sum())
        lo = float(D.kl_divergence(make_p(ox.from_numpy(x - step)), q).numpy().sum())
        np.testing.assert_allclose(t.grad.numpy()[i], (hi - lo) / (2 * eps), atol=2e-3)
    # a KL divergence is never negative
    assert np.all(kl.detach().numpy() >= -1e-6)


def test_bernoulli_entropy_carries_gradient():
    l = ox.tensor([0.4, -0.7]).requires_grad_(True)
    D.Bernoulli(logits=l).entropy().sum().backward()
    x = np.array([0.4, -0.7])
    p = 1 / (1 + np.exp(-x))
    np.testing.assert_allclose(l.grad.numpy(), -x * p * (1 - p), rtol=1e-4)

