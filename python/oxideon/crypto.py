"""Production cryptography for oxideon, backed by vetted Rust crates (no primitive is implemented here).

- **ML-KEM** (FIPS 203) key encapsulation, ``libcrux-ml-kem`` (formally verified)::

      pk, sk = crypto.mlkem_keygen()                 # level 768 by default (512 / 768 / 1024)
      ct, key = crypto.mlkem_encapsulate(pk)         # sender: 32-byte key for an AEAD
      key2 = crypto.mlkem_decapsulate(sk, ct)        # receiver

- **Feldman verifiable secret sharing** over BLS12-381, ``vsss-rs``::

      shares, commitments = crypto.feldman_split(secret, threshold=3, n=5)
      crypto.feldman_verify(shares[0], commitments)  # each holder checks the dealer
      secret = crypto.feldman_combine(shares[:3], commitments)

- **Zero-knowledge proofs of model inference** (Groth16 on BLS12-381, ``bellman`` + ``groth16``)::

      model = crypto.QuantizedMLP.from_float([W1, W2], [b1, b2], shift=8)
      pk, vk = crypto.zk_setup(model.dims, model.shift)   # run by the VERIFIER (trusted setup)
      commitment, salt = model.commit()                   # publish commitment, keep salt
      y, proof = pk.prove(model, salt, x)                 # model owner
      vk.verify(commitment, x, y, proof)                  # anyone -> True

- **Fully homomorphic encryption** (TFHE, Zama ``tfhe-rs``)::

      client, server = crypto.fhe_keygen()
      ct = client.encrypt([3, -5])
      ct = server.relu(server.linear(ct, [2, 1, -1, 4], [1, -2], out_dim=2))
      client.decrypt(ct)                                  # [2, 0]

All randomness comes from the OS CSPRNG. Python ``bytes`` holding secrets cannot be wiped from memory; keep key
material in as few objects as possible. tfhe-rs needs a Zama patent license for commercial use.
For differentially private training, see ``oxideon.privacy`` (RDP accountant + DP-SGD).
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import oxideon as _ox

_HAS_SECURE = hasattr(_ox, "_mlkem_keygen")
_HAS_FHE = hasattr(_ox, "_fhe_keygen")


def _need(flag: bool, feature: str) -> None:
    if not flag:
        raise RuntimeError(f"this oxideon build was compiled without the '{feature}' cargo feature")


# --- ML-KEM -----------------------------------------------------------------------------------------------------


def mlkem_keygen(level: int = 768) -> Tuple[bytes, bytes]:
    """A fresh ML-KEM key pair ``(public_key, secret_key)``."""
    _need(_HAS_SECURE, "secure-crypto")
    return _ox._mlkem_keygen(level)


def mlkem_encapsulate(public_key: bytes, level: int = 768) -> Tuple[bytes, bytes]:
    """``(ciphertext, shared_key)``: send the ciphertext, use the 32-byte key with an AEAD."""
    _need(_HAS_SECURE, "secure-crypto")
    return _ox._mlkem_encapsulate(bytes(public_key), level)


def mlkem_decapsulate(secret_key: bytes, ciphertext: bytes, level: int = 768) -> bytes:
    """The 32-byte shared key. A tampered ciphertext yields an unrelated key (implicit rejection), not an error."""
    _need(_HAS_SECURE, "secure-crypto")
    return _ox._mlkem_decapsulate(bytes(secret_key), bytes(ciphertext), level)


# --- Feldman VSS ------------------------------------------------------------------------------------------------


def feldman_split(secret: bytes, threshold: int, n: int) -> Tuple[List[bytes], bytes]:
    """Splits ``secret`` into ``n`` shares (any ``threshold`` reconstruct it) plus public Feldman commitments.

    Feldman commitments reveal ``g^secret``: share high-entropy secrets (keys), not guessable ones."""
    _need(_HAS_SECURE, "secure-crypto")
    return _ox._feldman_split(bytes(secret), int(threshold), int(n))


def feldman_verify(share: bytes, commitments: bytes) -> bool:
    """True when ``share`` is consistent with the dealer's public ``commitments``."""
    _need(_HAS_SECURE, "secure-crypto")
    return _ox._feldman_verify(bytes(share), bytes(commitments))


def feldman_combine(shares: Sequence[bytes], commitments: Optional[bytes] = None) -> bytes:
    """Reconstructs the secret from at least ``threshold`` shares; with ``commitments``, every share is verified first."""
    _need(_HAS_SECURE, "secure-crypto")
    return _ox._feldman_combine([bytes(s) for s in shares], None if commitments is None else bytes(commitments))


# --- ZK inference proofs ----------------------------------------------------------------------------------------


class QuantizedMLP:
    """Integer MLP whose inference can be proven in zero knowledge.

    ``weights[l]`` has shape ``[out, in]`` (int16), ``biases[l]`` shape ``[out]`` (int32). Layer semantics (exactly
    what the proof covers): ``q = floor((W a + b) / 2**shift)``, ReLU on hidden layers, ``y = q`` on the last."""

    def __init__(self, weights: Sequence, biases: Sequence, shift: int):
        _need(_HAS_SECURE, "secure-crypto")
        ws = [np.asarray(w) for w in weights]
        bs = [np.asarray(b) for b in biases]
        if not ws or any(w.ndim != 2 for w in ws) or len(ws) != len(bs):
            raise ValueError("weights must be a non-empty list of 2-D [out, in] arrays with one bias vector each")
        for w, b in zip(ws, bs):
            if w.dtype.kind not in "iu" or b.dtype.kind not in "iu":
                raise ValueError("weights and biases must be integer arrays (use QuantizedMLP.from_float)")
            if w.min(initial=0) < -2**15 or w.max(initial=0) >= 2**15 or b.min(initial=0) < -2**31 or b.max(initial=0) >= 2**31:
                raise ValueError("weights must fit int16 and biases int32")
        dims = [int(ws[0].shape[1])] + [int(w.shape[0]) for w in ws]
        self._m = _ox._QuantizedMlp(dims, int(shift), [w.astype(np.int64).ravel().tolist() for w in ws],
                                    [b.astype(np.int64).ravel().tolist() for b in bs])

    @classmethod
    def from_float(cls, weights: Sequence, biases: Sequence, shift: int = 8, input_scale: float = 256.0) -> "QuantizedMLP":
        """Quantizes a float MLP: weights scaled by ``2**shift`` and rounded to int16, so that with integer inputs
        ``x_int = round(x * input_scale)`` every activation stays on the ``input_scale`` grid. Check accuracy with
        :meth:`forward` before relying on it."""
        k = float(2**shift)
        qw = [np.clip(np.rint(np.asarray(w, np.float64) * k), -2**15, 2**15 - 1).astype(np.int64) for w in weights]
        qb = [np.clip(np.rint(np.asarray(b, np.float64) * k * input_scale), -2**31, 2**31 - 1).astype(np.int64)
              for b in biases]
        return cls(qw, qb, shift)

    @property
    def dims(self) -> List[int]:
        return self._m.dims

    @property
    def shift(self) -> int:
        return self._m.shift

    def forward(self, x: Sequence[int]) -> List[int]:
        """Integer inference (raises if an activation overflows int32: increase ``shift``)."""
        return self._m.forward([int(v) for v in x])

    def commit(self) -> Tuple[bytes, bytes]:
        """``(commitment, salt)`` with a fresh random salt: publish the commitment, keep the salt secret."""
        return self._m.commit()

    def commitment(self, salt: bytes) -> bytes:
        """``SHA-256(salt || model)`` for a given 32-byte salt."""
        return self._m.commitment(bytes(salt))


class ZkProvingKey:
    """Groth16 proving key for one model shape (give it to the model owner)."""

    def __init__(self, inner):
        self._k = inner

    def prove(self, model: QuantizedMLP, salt: bytes, x: Sequence[int]) -> Tuple[List[int], bytes]:
        """``(y, proof)``: a proof that ``y = model(x)`` for the model behind ``model.commitment(salt)``."""
        return self._k.prove(model._m, bytes(salt), [int(v) for v in x])

    def verifying_key(self) -> "ZkVerifyingKey":
        return ZkVerifyingKey(self._k.verifying_key())

    def to_bytes(self) -> bytes:
        return self._k.to_bytes()

    @classmethod
    def from_bytes(cls, b: bytes) -> "ZkProvingKey":
        return cls(_ox._ZkProvingKey.from_bytes(bytes(b)))


class ZkVerifyingKey:
    """Groth16 verifying key for one model shape."""

    def __init__(self, inner):
        self._k = inner

    def verify(self, commitment: bytes, x: Sequence[int], y: Sequence[int], proof: bytes) -> bool:
        """True iff ``proof`` shows ``y = M(x)`` for the model ``M`` committed to by ``commitment``."""
        return self._k.verify(bytes(commitment), [int(v) for v in x], [int(v) for v in y], bytes(proof))

    def to_bytes(self) -> bytes:
        return self._k.to_bytes()

    @classmethod
    def from_bytes(cls, b: bytes) -> "ZkVerifyingKey":
        return cls(_ox._ZkVerifyingKey.from_bytes(bytes(b)))


def zk_setup(dims: Sequence[int], shift: int) -> Tuple[ZkProvingKey, ZkVerifyingKey]:
    """Groth16 trusted setup for a model shape. The VERIFIER must run this (whoever knows the setup randomness can
    forge proofs) and hand the proving key to the prover."""
    _need(_HAS_SECURE, "secure-crypto")
    pk, vk = _ox._zk_setup([int(d) for d in dims], int(shift))
    return ZkProvingKey(pk), ZkVerifyingKey(vk)


# --- FHE --------------------------------------------------------------------------------------------------------


def fhe_keygen():
    """``(client_key, server_key)`` for TFHE: the client key encrypts/decrypts, the server key only computes."""
    _need(_HAS_FHE, "fhe")
    return _ox._fhe_keygen()


__all__ = [
    "mlkem_keygen", "mlkem_encapsulate", "mlkem_decapsulate",
    "feldman_split", "feldman_verify", "feldman_combine",
    "QuantizedMLP", "ZkProvingKey", "ZkVerifyingKey", "zk_setup",
    "fhe_keygen",
]
