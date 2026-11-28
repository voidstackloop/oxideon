import math

import numpy as np
import pytest

import oxideon as ox
from oxideon import crypto, privacy


def test_mlkem_round_trip_and_rejects_bad_keys():
    for level in (512, 768, 1024):
        pk, sk = crypto.mlkem_keygen(level)
        ct, key = crypto.mlkem_encapsulate(pk, level)
        assert len(key) == 32 and crypto.mlkem_decapsulate(sk, ct, level) == key
    pk, sk = crypto.mlkem_keygen()
    ct, key = crypto.mlkem_encapsulate(pk)
    assert crypto.mlkem_decapsulate(sk, bytes([ct[0] ^ 1]) + ct[1:]) != key  # implicit rejection
    with pytest.raises(ValueError):
        crypto.mlkem_encapsulate(pk[:-1])
    with pytest.raises(ValueError):
        crypto.mlkem_keygen(256)


def test_feldman_split_verify_combine():
    secret = bytes(range(64))
    shares, comm = crypto.feldman_split(secret, threshold=3, n=5)
    assert all(crypto.feldman_verify(s, comm) for s in shares)
    assert crypto.feldman_combine([shares[4], shares[1], shares[2]], comm) == secret
    bad = bytearray(shares[0])
    bad[10] ^= 1
    assert not crypto.feldman_verify(bytes(bad), comm)
    with pytest.raises(ValueError):
        crypto.feldman_combine([bytes(bad), shares[1], shares[2]], comm)
    with pytest.raises(ValueError):
        crypto.feldman_combine(shares[:2], comm)


def test_zk_inference_proof_for_a_float_model():
    rng = np.random.default_rng(0)
    w1, b1 = rng.normal(0, 0.5, (4, 3)), rng.normal(0, 0.1, 4)
    w2, b2 = rng.normal(0, 0.5, (2, 4)), rng.normal(0, 0.1, 2)
    model = crypto.QuantizedMLP.from_float([w1, w2], [b1, b2], shift=8, input_scale=256.0)
    x_float = np.array([0.5, -1.0, 0.25])
    x = np.rint(x_float * 256).astype(int).tolist()
    want = w2 @ np.maximum(w1 @ x_float + b1, 0) + b2
    assert np.allclose(np.array(model.forward(x)) / 256.0, want, atol=0.05)

    pk, vk = crypto.zk_setup(model.dims, model.shift)
    commitment, salt = model.commit()
    y, proof = pk.prove(model, salt, x)
    assert y == model.forward(x)
    assert vk.verify(commitment, x, y, proof)
    assert not vk.verify(commitment, x, [y[0] + 1, y[1]], proof)
    assert not vk.verify(model.commitment(bytes(32)), x, y, proof)
    vk2 = crypto.ZkVerifyingKey.from_bytes(vk.to_bytes())
    assert vk2.verify(commitment, x, y, proof)


def test_fhe_encrypted_linear_relu():
    client, server = crypto.fhe_keygen()
    ct = client.encrypt([3, -5])
    out = server.relu(server.linear(ct, [2, 1, -1, 4], [1, -2], 2))
    assert client.decrypt(out) == [2, 0]


def _rdp_by_integration(q, sigma, alpha):
    """RDP of the Poisson-subsampled Gaussian straight from its definition, by numerical integration."""
    from scipy import integrate

    def log_f(z):
        log_mix = np.logaddexp(np.log1p(-q), np.log(q) + (2 * z - 1) / (2 * sigma**2))
        return -z * z / (2 * sigma**2) - 0.5 * np.log(2 * np.pi * sigma**2) + alpha * log_mix

    zs = np.linspace(-40 * sigma, alpha + 40 * sigma, 20001)
    shift = log_f(zs).max()
    val, _ = integrate.quad(lambda z: math.exp(log_f(z) - shift), zs[0], zs[-1], points=[0.0, alpha / 2, alpha], limit=500)
    return (math.log(val) + shift) / (alpha - 1)


def test_rdp_accountant_matches_the_definition():
    pytest.importorskip("scipy")
    q, sigma, steps, delta = 256 / 60000, 1.1, 14000, 1e-5
    orders = [1 + x / 10 for x in range(1, 100)] + list(range(12, 64))
    rdp = np.array([steps * _rdp_by_integration(q, sigma, a) for a in orders])
    a = np.array(orders)
    eps_ref = float(np.min(rdp + np.log((a - 1) / a) - (np.log(delta) + np.log(a)) / (a - 1)))
    eps, _ = ox.RenyiDifferentialPrivacyAccountant(sigma).epsilon(q, steps, delta)
    assert abs(eps - eps_ref) < 1e-6 * max(eps_ref, 1.0), (eps, eps_ref)
    assert privacy.privacy_spent(steps, 256, 60000, sigma, delta) == pytest.approx(eps)


def test_dp_sgd_clips_per_example_and_noise_is_fresh():
    model = ox.nn.Sequential(ox.nn.Linear(3, 1))
    opt = ox.optim.SGD(model.parameters(), lr=0.0)
    dp = privacy.DP_SGD(opt, noise_multiplier=0.0, max_grad_norm=0.5, sample_rate=0.1)
    x = ox.from_numpy(np.array([[100.0, 0, 0], [0, 0.001, 0]], np.float32))
    for i in range(2):
        dp.zero_grad()
        model(x[i:i + 1]).sum().backward()
        dp.accumulate()
    total = math.sqrt(sum(float(np.sum(s ** 2)) for s in dp._sum if s is not None))
    assert total <= 2 * 0.5 + 1e-6  # each example contributes at most max_grad_norm
    dp.step()
    with pytest.raises(RuntimeError):
        dp.step()
    noisy = privacy.DP_SGD(opt, noise_multiplier=1.0, max_grad_norm=1.0)
    a = noisy._rng.normal(size=4)
    b = noisy._rng.normal(size=4)
    assert not np.allclose(a, b)
