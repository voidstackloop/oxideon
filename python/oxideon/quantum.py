"""Quantum Computing, Quantum Information, and Quantum Mechanics for Oxideon.

Provides Rust-accelerated $N$-qubit statevector simulation, density matrices &
noisy Kraus channels, Pauli Hamiltonians, variational algorithms (VQE, QAOA,
parameter-shift gradients), Suzuki-Trotter evolution, 1D Split-Operator
Schrödinger solver, and Lindblad open-system dynamics.
"""

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import math
import numpy as np

from . import oxideon as _native

_APPLY_1Q = getattr(_native, "_quantum_apply_gate_1q", None)
_APPLY_C1Q = getattr(_native, "_quantum_apply_controlled_1q", None)
_APPLY_2Q = getattr(_native, "_quantum_apply_gate_2q", None)
_PAULI_EXP = getattr(_native, "_quantum_pauli_expectation", None)
_STATE_PROBS = getattr(_native, "_quantum_probabilities", None)
_APPLY_PAULI_ROT = getattr(_native, "_quantum_apply_pauli_rotation", None)


# ---------------------------------------------------------------------------
# Standard Quantum Gates (complex128, row-major)
# ---------------------------------------------------------------------------

I_GATE = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X_GATE = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y_GATE = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z_GATE = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
S_GATE = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
T_GATE = np.array([[1.0, 0.0], [0.0, np.exp(1.0j * math.pi / 4.0)]], dtype=np.complex128)
SX_GATE = 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)

CNOT_GATE = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.complex128,
)
CZ_GATE = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
SWAP_GATE = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.complex128,
)
ISWAP_GATE = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0j, 0.0],
        [0.0, 1.0j, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.complex128,
)


def rx(theta: float) -> np.ndarray:
    """Single-qubit X-rotation gate exp(-i * theta / 2 * X)."""
    c = math.cos(0.5 * theta)
    s = -1.0j * math.sin(0.5 * theta)
    return np.array([[c, s], [s, c]], dtype=np.complex128)


def ry(theta: float) -> np.ndarray:
    """Single-qubit Y-rotation gate exp(-i * theta / 2 * Y)."""
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz(theta: float) -> np.ndarray:
    """Single-qubit Z-rotation gate exp(-i * theta / 2 * Z)."""
    e_neg = np.exp(-0.5j * theta)
    e_pos = np.exp(0.5j * theta)
    return np.array([[e_neg, 0.0], [0.0, e_pos]], dtype=np.complex128)


def phase_gate(phi: float) -> np.ndarray:
    """Single-qubit phase gate diag(1, exp(i * phi))."""
    return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * phi)]], dtype=np.complex128)


def u3(theta: float, phi: float, lam: float) -> np.ndarray:
    """Universal single-qubit U3(theta, phi, lambda) gate."""
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array(
        [
            [c, -np.exp(1.0j * lam) * s],
            [np.exp(1.0j * phi) * s, np.exp(1.0j * (phi + lam)) * c],
        ],
        dtype=np.complex128,
    )


def rxx(theta: float) -> np.ndarray:
    """Two-qubit XX Ising coupling gate exp(-i * theta / 2 * (X kron X))."""
    c = math.cos(0.5 * theta)
    s = -1.0j * math.sin(0.5 * theta)
    return np.array(
        [
            [c, 0.0, 0.0, s],
            [0.0, c, s, 0.0],
            [0.0, s, c, 0.0],
            [s, 0.0, 0.0, c],
        ],
        dtype=np.complex128,
    )


def ryy(theta: float) -> np.ndarray:
    """Two-qubit YY Ising coupling gate exp(-i * theta / 2 * (Y kron Y))."""
    c = math.cos(0.5 * theta)
    s = 1.0j * math.sin(0.5 * theta)
    return np.array(
        [
            [c, 0.0, 0.0, s],
            [0.0, c, -s, 0.0],
            [0.0, -s, c, 0.0],
            [s, 0.0, 0.0, c],
        ],
        dtype=np.complex128,
    )


def rzz(theta: float) -> np.ndarray:
    """Two-qubit ZZ Ising coupling gate exp(-i * theta / 2 * (Z kron Z))."""
    e_neg = np.exp(-0.5j * theta)
    e_pos = np.exp(0.5j * theta)
    return np.diag([e_neg, e_pos, e_pos, e_neg]).astype(np.complex128)


# ---------------------------------------------------------------------------
# Statevector
# ---------------------------------------------------------------------------

def _as_complex_vec(data: Any) -> np.ndarray:
    arr = np.asarray(data, dtype=np.complex128).reshape(-1)
    dim = arr.size
    if dim == 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Statevector length must be a power of 2, got {dim}")
    return np.ascontiguousarray(arr)


def _bitstring_little_endian(idx: int, n_qubits: int) -> str:
    return "".join("1" if (idx >> q) & 1 else "0" for q in range(n_qubits))


class Statevector:
    """Pure $N$-qubit quantum statevector in little-endian qubit order (`qubit q` -> bit `1 << q`)."""

    def __init__(self, data: Any, normalize: bool = False):
        vec = _as_complex_vec(data)
        self.num_qubits = int(round(math.log2(vec.size)))
        if normalize:
            norm = np.linalg.norm(vec)
            if norm == 0.0:
                raise ValueError("Cannot normalize zero statevector")
            vec = vec / norm
        self._data = vec

    @classmethod
    def zero(cls, num_qubits: int) -> "Statevector":
        """Computational basis state |0...0>."""
        if num_qubits < 1 or num_qubits > 24:
            raise ValueError(f"num_qubits must be in 1..=24, got {num_qubits}")
        vec = np.zeros(1 << num_qubits, dtype=np.complex128)
        vec[0] = 1.0
        return cls(vec)

    @classmethod
    def from_label(cls, label: str) -> "Statevector":
        """Constructs a product state from `'0'`, `'1'`, `'+'`, `'-'` (index `q` -> qubit `q`)."""
        if not label:
            raise ValueError("label must be non-empty")
        single = {
            "0": np.array([1.0, 0.0], dtype=np.complex128),
            "1": np.array([0.0, 1.0], dtype=np.complex128),
            "+": np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0),
            "-": np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0),
        }
        state = np.array([1.0], dtype=np.complex128)
        for ch in reversed(label):
            if ch not in single:
                raise ValueError(f"Unsupported label character '{ch}'; expected 0, 1, +, -")
            state = np.kron(state, single[ch])
        return cls(state)

    @classmethod
    def bell(cls, kind: str = "phi+") -> "Statevector":
        """Constructs one of the four 2-qubit Bell states (`phi+`, `phi-`, `psi+`, `psi-`)."""
        inv = 1.0 / math.sqrt(2.0)
        table = {
            "phi+": [inv, 0.0, 0.0, inv],
            "phi-": [inv, 0.0, 0.0, -inv],
            "psi+": [0.0, inv, inv, 0.0],
            "psi-": [0.0, inv, -inv, 0.0],
        }
        if kind not in table:
            raise ValueError(f"Unknown Bell state '{kind}'")
        return cls(table[kind])

    @classmethod
    def ghz(cls, num_qubits: int) -> "Statevector":
        """Constructs the $N$-qubit GHZ state (|0...0> + |1...1>) / sqrt(2)."""
        if num_qubits < 1 or num_qubits > 24:
            raise ValueError(f"num_qubits must be in 1..=24, got {num_qubits}")
        vec = np.zeros(1 << num_qubits, dtype=np.complex128)
        inv = 1.0 / math.sqrt(2.0)
        vec[0] = inv
        vec[-1] = inv
        return cls(vec)

    def to_numpy(self) -> np.ndarray:
        """Returns a copy of the complex128 statevector."""
        return self._data.copy()

    def normalize(self) -> "Statevector":
        """Returns a normalized copy of this statevector."""
        return Statevector(self._data, normalize=True)

    def evolve(self, gate: Any, qubits: Union[int, Sequence[int]]) -> "Statevector":
        """Applies a 1-qubit or 2-qubit unitary gate to `qubits` using the Rust kernel."""
        g = np.asarray(gate, dtype=np.complex128)
        q_list = [int(qubits)] if isinstance(qubits, (int, np.integer)) else [int(q) for q in qubits]
        re = self._data.real
        im = self._data.imag

        if len(q_list) == 1:
            if g.shape != (2, 2):
                raise ValueError(f"Expected (2, 2) gate for 1 qubit, got {g.shape}")
            if _APPLY_1Q is not None:
                out_re, out_im = _APPLY_1Q(
                    re.tolist(),
                    im.tolist(),
                    q_list[0],
                    self.num_qubits,
                    g.real.reshape(-1).tolist(),
                    g.imag.reshape(-1).tolist(),
                )
                return Statevector(np.array(out_re) + 1.0j * np.array(out_im))
        elif len(q_list) == 2:
            if g.shape != (4, 4):
                raise ValueError(f"Expected (4, 4) gate for 2 qubits, got {g.shape}")
            if _APPLY_2Q is not None:
                out_re, out_im = _APPLY_2Q(
                    re.tolist(),
                    im.tolist(),
                    q_list[0],
                    q_list[1],
                    self.num_qubits,
                    g.real.reshape(-1).tolist(),
                    g.imag.reshape(-1).tolist(),
                )
                return Statevector(np.array(out_re) + 1.0j * np.array(out_im))
        else:
            raise ValueError("evolve supports 1- or 2-qubit gates")

        # Pure-NumPy fallback
        return self._evolve_numpy(g, q_list)

    def apply_controlled(self, gate: Any, control: int, target: int) -> "Statevector":
        """Applies a controlled single-qubit 2x2 unitary gate."""
        g = np.asarray(gate, dtype=np.complex128)
        if g.shape != (2, 2):
            raise ValueError(f"Expected (2, 2) gate, got {g.shape}")
        if _APPLY_C1Q is not None:
            out_re, out_im = _APPLY_C1Q(
                self._data.real.tolist(),
                self._data.imag.tolist(),
                int(control),
                int(target),
                self.num_qubits,
                g.real.reshape(-1).tolist(),
                g.imag.reshape(-1).tolist(),
            )
            return Statevector(np.array(out_re) + 1.0j * np.array(out_im))
        full = np.eye(4, dtype=np.complex128)
        full[2:, 2:] = g
        return self._evolve_numpy(full, [int(control), int(target)])

    def _evolve_numpy(self, gate: np.ndarray, qubits: List[int]) -> "Statevector":
        n = self.num_qubits
        psi = self._data.reshape([2] * n)
        axes = [n - 1 - q for q in qubits]
        other = [i for i in range(n) if i not in axes]
        perm = axes + other
        inv_perm = np.argsort(perm)
        psi_t = np.transpose(psi, perm).reshape(1 << len(qubits), -1)
        out = (gate @ psi_t).reshape([2] * n)
        return Statevector(np.transpose(out, inv_perm).reshape(-1))

    def probabilities(self) -> np.ndarray:
        """Born measurement probabilities |psi_i|^2."""
        if _STATE_PROBS is not None:
            return np.asarray(
                _STATE_PROBS(self._data.real.tolist(), self._data.imag.tolist()),
                dtype=np.float64,
            )
        return np.real(self._data.conj() * self._data)

    def measure(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        """Samples computational-basis bitstrings according to Born probabilities."""
        if shots < 1:
            raise ValueError(f"shots must be >= 1, got {shots}")
        probs = self.probabilities()
        probs = probs / np.sum(probs)
        rng = np.random.default_rng(seed)
        indices, counts = np.unique(
            rng.choice(len(probs), size=shots, p=probs),
            return_counts=True,
        )
        return {
            _bitstring_little_endian(int(idx), self.num_qubits): int(cnt)
            for idx, cnt in zip(indices, counts)
        }

    def expectation(self, observable: Union[str, "PauliOperator", np.ndarray]) -> float:
        """Computes the real expectation value <psi | O | psi>."""
        if isinstance(observable, str):
            if len(observable) != self.num_qubits:
                raise ValueError(
                    f"Pauli string length {len(observable)} != num_qubits {self.num_qubits}"
                )
            if _PAULI_EXP is not None:
                return float(_PAULI_EXP(self._data.real.tolist(), self._data.imag.tolist(), observable))
            op = PauliOperator([(observable, 1.0)])
            return float(np.real(np.vdot(self._data, op.to_matrix() @ self._data)))
        if isinstance(observable, PauliOperator):
            return observable.expectation(self)
        mat = np.asarray(observable, dtype=np.complex128)
        return float(np.real(np.vdot(self._data, mat @ self._data)))

    def partial_trace(self, keep_qubits: Sequence[int]) -> "DensityMatrix":
        """Traces out all qubits not in `keep_qubits`, returning a reduced DensityMatrix."""
        return DensityMatrix.from_statevector(self).partial_trace(keep_qubits)

    def entanglement_entropy(self, subsystem_qubits: Sequence[int], base: float = 2.0) -> float:
        """Von Neumann entanglement entropy S(rho_A) of `subsystem_qubits`."""
        return self.partial_trace(subsystem_qubits).von_neumann_entropy(base=base)

    def fidelity(self, other: Union["Statevector", "DensityMatrix"]) -> float:
        """Quantum state fidelity |<psi | phi>|^2 (or <psi | rho | psi>)."""
        if isinstance(other, Statevector):
            if other.num_qubits != self.num_qubits:
                raise ValueError("Statevectors must have the same number of qubits")
            ov = np.vdot(self._data, other._data)
            return float(np.real(ov * np.conj(ov)))
        return other.fidelity(self)

    def bloch_vector(self, qubit: int = 0) -> np.ndarray:
        """Returns the single-qubit Bloch vector (rx, ry, rz) after tracing out other qubits."""
        rho = self.partial_trace([qubit]).to_numpy()
        rx_v = float(np.real(np.trace(rho @ X_GATE)))
        ry_v = float(np.real(np.trace(rho @ Y_GATE)))
        rz_v = float(np.real(np.trace(rho @ Z_GATE)))
        return np.array([rx_v, ry_v, rz_v], dtype=np.float64)


# ---------------------------------------------------------------------------
# DensityMatrix & Open Quantum Channels
# ---------------------------------------------------------------------------

class DensityMatrix:
    """$N$-qubit quantum density operator rho (2^N x 2^N Hermitian PSD matrix)."""

    def __init__(self, data: Any):
        mat = np.asarray(data, dtype=np.complex128)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"DensityMatrix must be square 2D, got {mat.shape}")
        dim = mat.shape[0]
        if dim == 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"DensityMatrix dimension must be a power of 2, got {dim}")
        self.num_qubits = int(round(math.log2(dim)))
        self._data = np.ascontiguousarray(mat)

    @classmethod
    def from_statevector(cls, sv: Statevector) -> "DensityMatrix":
        v = sv.to_numpy()
        return cls(np.outer(v, np.conj(v)))

    @classmethod
    def maximally_mixed(cls, num_qubits: int) -> "DensityMatrix":
        dim = 1 << num_qubits
        return cls(np.eye(dim, dtype=np.complex128) / float(dim))

    def to_numpy(self) -> np.ndarray:
        return self._data.copy()

    def evolve(self, unitary: Any) -> "DensityMatrix":
        u = np.asarray(unitary, dtype=np.complex128)
        return DensityMatrix(u @ self._data @ u.conj().T)

    def apply_kraus(self, kraus_ops: Sequence[Any]) -> "DensityMatrix":
        """Applies a quantum channel sum_k K_k rho K_k^dagger."""
        out = np.zeros_like(self._data)
        for k_op in kraus_ops:
            k = np.asarray(k_op, dtype=np.complex128)
            out += k @ self._data @ k.conj().T
        return DensityMatrix(out)

    @staticmethod
    def _embed_1q(op: np.ndarray, qubit: int, num_qubits: int) -> np.ndarray:
        mats = [op if q == qubit else I_GATE for q in reversed(range(num_qubits))]
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    def depolarizing(self, p: float, qubit: int) -> "DensityMatrix":
        """Applies single-qubit depolarizing noise with error probability `p`."""
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        k0 = math.sqrt(1.0 - 0.75 * p) * self._embed_1q(I_GATE, qubit, self.num_qubits)
        c = math.sqrt(0.25 * p)
        ks = [k0] + [c * self._embed_1q(g, qubit, self.num_qubits) for g in (X_GATE, Y_GATE, Z_GATE)]
        return self.apply_kraus(ks)

    def amplitude_damping(self, gamma: float, qubit: int) -> "DensityMatrix":
        """Applies single-qubit amplitude damping (T1 relaxation) channel."""
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        e0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=np.complex128)
        e1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
        return self.apply_kraus([
            self._embed_1q(e0, qubit, self.num_qubits),
            self._embed_1q(e1, qubit, self.num_qubits),
        ])

    def phase_damping(self, gamma: float, qubit: int) -> "DensityMatrix":
        """Applies single-qubit phase damping (T2 dephasing) channel."""
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        e0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=np.complex128)
        e1 = np.array([[0.0, 0.0], [0.0, math.sqrt(gamma)]], dtype=np.complex128)
        return self.apply_kraus([
            self._embed_1q(e0, qubit, self.num_qubits),
            self._embed_1q(e1, qubit, self.num_qubits),
        ])

    def purity(self) -> float:
        """Trace of rho^2 (1.0 for pure states, 1/2^N for maximally mixed)."""
        return float(np.real(np.trace(self._data @ self._data)))

    def von_neumann_entropy(self, base: float = 2.0) -> float:
        """Von Neumann entropy -Tr(rho log_base rho)."""
        eigvals = np.linalg.eigvalsh(0.5 * (self._data + self._data.conj().T))
        eigvals = np.real(eigvals)
        eigvals = eigvals[eigvals > 1e-15]
        if eigvals.size == 0:
            return 0.0
        return float(-np.sum(eigvals * (np.log(eigvals) / math.log(base))))

    def partial_trace(self, keep_qubits: Sequence[int]) -> "DensityMatrix":
        """Returns the reduced density matrix over `keep_qubits`."""
        keep = [int(q) for q in keep_qubits]
        n = self.num_qubits
        if not keep or any(q < 0 or q >= n for q in keep) or len(set(keep)) != len(keep):
            raise ValueError(f"Invalid keep_qubits={keep_qubits} for {n} qubits")
        trace_out = [q for q in range(n) if q not in keep]
        if not trace_out:
            return DensityMatrix(self._data)
        rho = self._data.reshape([2] * (2 * n))
        # Axis mapping: qubit q -> ket axis (n - 1 - q), bra axis n + (n - 1 - q)
        ket_keep = [n - 1 - q for q in keep]
        bra_keep = [n + (n - 1 - q) for q in keep]
        ket_tr = [n - 1 - q for q in trace_out]
        bra_tr = [n + (n - 1 - q) for q in trace_out]
        perm = ket_keep + bra_keep + ket_tr + bra_tr
        k = len(keep)
        t = len(trace_out)
        rho_p = np.transpose(rho, perm).reshape(1 << k, 1 << k, 1 << t, 1 << t)
        reduced = np.trace(rho_p, axis1=2, axis2=3)
        return DensityMatrix(reduced)

    def fidelity(self, other: Union["Statevector", "DensityMatrix"]) -> float:
        """Uhlmann-Jozsa fidelity (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2."""
        if isinstance(other, Statevector):
            v = other.to_numpy()
            return float(np.real(np.vdot(v, self._data @ v)))
        rho_h = 0.5 * (self._data + self._data.conj().T)
        sig_h = 0.5 * (other._data + other._data.conj().T)
        vals, vecs = np.linalg.eigh(rho_h)
        vals = np.maximum(vals, 0.0)
        sqrt_rho = (vecs * np.sqrt(vals)) @ vecs.conj().T
        inner = sqrt_rho @ sig_h @ sqrt_rho
        inner_vals = np.maximum(np.linalg.eigvalsh(0.5 * (inner + inner.conj().T)), 0.0)
        return float(np.sum(np.sqrt(inner_vals)) ** 2)

    def trace_distance(self, other: "DensityMatrix") -> float:
        """Trace distance 0.5 * ||rho - sigma||_1."""
        diff = self._data - other._data
        diff_h = 0.5 * (diff + diff.conj().T)
        vals = np.linalg.eigvalsh(diff_h)
        return float(0.5 * np.sum(np.abs(vals)))

    def expectation(self, op: Union["PauliOperator", np.ndarray]) -> float:
        mat = op.to_matrix() if isinstance(op, PauliOperator) else np.asarray(op, dtype=np.complex128)
        return float(np.real(np.trace(self._data @ mat)))


# ---------------------------------------------------------------------------
# PauliOperator & Quantum Hamiltonians
# ---------------------------------------------------------------------------

_PAULI_MAP = {"I": I_GATE, "X": X_GATE, "Y": Y_GATE, "Z": Z_GATE}


class PauliOperator:
    """Weighted sum of tensor-product Pauli strings (index `q` -> qubit `q`)."""

    def __init__(self, terms: Sequence[Tuple[str, float]]):
        if not terms:
            raise ValueError("PauliOperator requires at least one term")
        n = len(terms[0][0])
        if n == 0:
            raise ValueError("Pauli string cannot be empty")
        cleaned: List[Tuple[str, float]] = []
        for p_str, coeff in terms:
            if len(p_str) != n:
                raise ValueError(f"Inconsistent Pauli string lengths: {len(p_str)} vs {n}")
            up = p_str.upper()
            if any(c not in _PAULI_MAP for c in up):
                raise ValueError(f"Invalid Pauli string '{p_str}'")
            cleaned.append((up, float(coeff)))
        self.num_qubits = n
        self.terms = cleaned

    def __add__(self, other: "PauliOperator") -> "PauliOperator":
        if other.num_qubits != self.num_qubits:
            raise ValueError("PauliOperators must act on the same number of qubits")
        return PauliOperator(self.terms + other.terms)

    def __sub__(self, other: "PauliOperator") -> "PauliOperator":
        return self + (-1.0 * other)

    def __rmul__(self, scalar: float) -> "PauliOperator":
        s = float(scalar)
        return PauliOperator([(p, c * s) for p, c in self.terms])

    def __mul__(self, scalar: float) -> "PauliOperator":
        return self.__rmul__(scalar)

    def to_matrix(self) -> np.ndarray:
        """Constructs the dense 2^N x 2^N Hermitian matrix."""
        dim = 1 << self.num_qubits
        mat = np.zeros((dim, dim), dtype=np.complex128)
        for p_str, coeff in self.terms:
            term = np.array([[1.0]], dtype=np.complex128)
            for ch in reversed(p_str):
                term = np.kron(term, _PAULI_MAP[ch])
            mat += coeff * term
        return mat

    def expectation(self, state: Union[Statevector, DensityMatrix]) -> float:
        """Evaluates <psi | H | psi> using the fast Rust Pauli kernel for Statevector."""
        if isinstance(state, DensityMatrix):
            return state.expectation(self)
        if state.num_qubits != self.num_qubits:
            raise ValueError(f"State has {state.num_qubits} qubits, operator has {self.num_qubits}")
        if _PAULI_EXP is not None:
            re_l = state._data.real.tolist()
            im_l = state._data.imag.tolist()
            return float(sum(c * _PAULI_EXP(re_l, im_l, p) for p, c in self.terms))
        return float(np.real(np.vdot(state._data, self.to_matrix() @ state._data)))

    def ground_state(self) -> Tuple[float, Statevector]:
        """Exact diagonalization returning (ground_energy, ground_statevector)."""
        vals, vecs = np.linalg.eigh(self.to_matrix())
        return float(vals[0]), Statevector(vecs[:, 0])


def transverse_field_ising(
    num_qubits: int, j: float = 1.0, h: float = 0.5, periodic: bool = False
) -> PauliOperator:
    """1D Transverse-Field Ising Hamiltonian H = -J sum Z_i Z_{i+1} - h sum X_i."""
    if num_qubits < 2:
        raise ValueError("transverse_field_ising requires num_qubits >= 2")
    terms: List[Tuple[str, float]] = []
    edges = [(i, i + 1) for i in range(num_qubits - 1)]
    if periodic and num_qubits > 2:
        edges.append((num_qubits - 1, 0))
    for i, k in edges:
        chars = ["I"] * num_qubits
        chars[i] = "Z"
        chars[k] = "Z"
        terms.append(("".join(chars), -float(j)))
    for i in range(num_qubits):
        chars = ["I"] * num_qubits
        chars[i] = "X"
        terms.append(("".join(chars), -float(h)))
    return PauliOperator(terms)


def heisenberg_xxx(
    num_qubits: int,
    jx: float = 1.0,
    jy: float = 1.0,
    jz: float = 1.0,
    periodic: bool = False,
) -> PauliOperator:
    """1D Heisenberg spin-chain Hamiltonian sum (Jx X_i X_{i+1} + Jy Y_i Y_{i+1} + Jz Z_i Z_{i+1})."""
    if num_qubits < 2:
        raise ValueError("heisenberg_xxx requires num_qubits >= 2")
    terms: List[Tuple[str, float]] = []
    edges = [(i, i + 1) for i in range(num_qubits - 1)]
    if periodic and num_qubits > 2:
        edges.append((num_qubits - 1, 0))
    for i, k in edges:
        for pauli, coeff in (("X", jx), ("Y", jy), ("Z", jz)):
            if coeff != 0.0:
                chars = ["I"] * num_qubits
                chars[i] = pauli
                chars[k] = pauli
                terms.append(("".join(chars), float(coeff)))
    return PauliOperator(terms)


# ---------------------------------------------------------------------------
# QuantumCircuit (Fluent Builder + QFT)
# ---------------------------------------------------------------------------

class QuantumCircuit:
    """Fluent gate-level quantum circuit executed by Rust-accelerated Statevector kernels."""

    def __init__(self, num_qubits: int):
        if num_qubits < 1 or num_qubits > 24:
            raise ValueError(f"num_qubits must be in 1..=24, got {num_qubits}")
        self.num_qubits = int(num_qubits)
        self._ops: List[Tuple[str, Tuple[int, ...], Optional[np.ndarray]]] = []

    def _add_1q(self, name: str, q: int, mat: np.ndarray) -> "QuantumCircuit":
        q = int(q)
        if not 0 <= q < self.num_qubits:
            raise ValueError(f"qubit {q} out of range [0, {self.num_qubits})")
        self._ops.append((name, (q,), mat))
        return self

    def _add_c1q(self, name: str, ctrl: int, tgt: int, mat: np.ndarray) -> "QuantumCircuit":
        ctrl, tgt = int(ctrl), int(tgt)
        if not (0 <= ctrl < self.num_qubits and 0 <= tgt < self.num_qubits) or ctrl == tgt:
            raise ValueError(f"Invalid control/target ({ctrl}, {tgt})")
        self._ops.append((f"c_{name}", (ctrl, tgt), mat))
        return self

    def _add_2q(self, name: str, q0: int, q1: int, mat: np.ndarray) -> "QuantumCircuit":
        q0, q1 = int(q0), int(q1)
        if not (0 <= q0 < self.num_qubits and 0 <= q1 < self.num_qubits) or q0 == q1:
            raise ValueError(f"Invalid 2q target ({q0}, {q1})")
        self._ops.append((name, (q0, q1), mat))
        return self

    def h(self, q: int) -> "QuantumCircuit":
        return self._add_1q("h", q, H_GATE)

    def x(self, q: int) -> "QuantumCircuit":
        return self._add_1q("x", q, X_GATE)

    def y(self, q: int) -> "QuantumCircuit":
        return self._add_1q("y", q, Y_GATE)

    def z(self, q: int) -> "QuantumCircuit":
        return self._add_1q("z", q, Z_GATE)

    def s(self, q: int) -> "QuantumCircuit":
        return self._add_1q("s", q, S_GATE)

    def t(self, q: int) -> "QuantumCircuit":
        return self._add_1q("t", q, T_GATE)

    def sx(self, q: int) -> "QuantumCircuit":
        return self._add_1q("sx", q, SX_GATE)

    def rx(self, theta: float, q: int) -> "QuantumCircuit":
        return self._add_1q("rx", q, rx(theta))

    def ry(self, theta: float, q: int) -> "QuantumCircuit":
        return self._add_1q("ry", q, ry(theta))

    def rz(self, theta: float, q: int) -> "QuantumCircuit":
        return self._add_1q("rz", q, rz(theta))

    def p(self, phi: float, q: int) -> "QuantumCircuit":
        return self._add_1q("p", q, phase_gate(phi))

    def u3(self, theta: float, phi: float, lam: float, q: int) -> "QuantumCircuit":
        return self._add_1q("u3", q, u3(theta, phi, lam))

    def cx(self, ctrl: int, tgt: int) -> "QuantumCircuit":
        return self._add_c1q("x", ctrl, tgt, X_GATE)

    def cy(self, ctrl: int, tgt: int) -> "QuantumCircuit":
        return self._add_c1q("y", ctrl, tgt, Y_GATE)

    def cz(self, ctrl: int, tgt: int) -> "QuantumCircuit":
        return self._add_c1q("z", ctrl, tgt, Z_GATE)

    def cp(self, phi: float, ctrl: int, tgt: int) -> "QuantumCircuit":
        return self._add_c1q("p", ctrl, tgt, phase_gate(phi))

    def swap(self, q0: int, q1: int) -> "QuantumCircuit":
        return self._add_2q("swap", q0, q1, SWAP_GATE)

    def iswap(self, q0: int, q1: int) -> "QuantumCircuit":
        return self._add_2q("iswap", q0, q1, ISWAP_GATE)

    def rxx(self, theta: float, q0: int, q1: int) -> "QuantumCircuit":
        return self._add_2q("rxx", q0, q1, rxx(theta))

    def ryy(self, theta: float, q0: int, q1: int) -> "QuantumCircuit":
        return self._add_2q("ryy", q0, q1, ryy(theta))

    def rzz(self, theta: float, q0: int, q1: int) -> "QuantumCircuit":
        return self._add_2q("rzz", q0, q1, rzz(theta))

    def ccx(self, c0: int, c1: int, tgt: int) -> "QuantumCircuit":
        """Toffoli (CCNOT) decomposed into H, T, T^dagger, and CNOT."""
        t_dag = T_GATE.conj().T
        self.h(tgt).cx(c1, tgt)._add_1q("tdg", tgt, t_dag).cx(c0, tgt)
        self.t(tgt).cx(c1, tgt)._add_1q("tdg", tgt, t_dag).cx(c0, tgt)
        self.t(c1).t(tgt).h(tgt).cx(c0, c1).t(c0)._add_1q("tdg", c1, t_dag).cx(c0, c1)
        return self

    def qft(self, qubits: Optional[Sequence[int]] = None, do_swaps: bool = True) -> "QuantumCircuit":
        """Appends the Quantum Fourier Transform over `qubits`."""
        qs = list(range(self.num_qubits)) if qubits is None else [int(q) for q in qubits]
        m = len(qs)
        for i in range(m):
            target = qs[m - 1 - i]
            self.h(target)
            for j in range(i + 1, m):
                ctrl = qs[m - 1 - j]
                angle = math.pi / (1 << (j - i))
                self.cp(angle, ctrl, target)
        if do_swaps:
            for i in range(m // 2):
                self.swap(qs[i], qs[m - 1 - i])
        return self

    def iqft(self, qubits: Optional[Sequence[int]] = None, do_swaps: bool = True) -> "QuantumCircuit":
        """Appends the inverse Quantum Fourier Transform over `qubits`."""
        qs = list(range(self.num_qubits)) if qubits is None else [int(q) for q in qubits]
        m = len(qs)
        if do_swaps:
            for i in range(m // 2):
                self.swap(qs[i], qs[m - 1 - i])
        for i in reversed(range(m)):
            target = qs[m - 1 - i]
            for j in reversed(range(i + 1, m)):
                ctrl = qs[m - 1 - j]
                angle = -math.pi / (1 << (j - i))
                self.cp(angle, ctrl, target)
            self.h(target)
        return self

    def barrier(self) -> "QuantumCircuit":
        self._ops.append(("barrier", (), None))
        return self

    def num_gates(self) -> int:
        return sum(1 for name, _, _ in self._ops if name != "barrier")

    def depth(self) -> int:
        layers = [0] * self.num_qubits
        for name, qs, _ in self._ops:
            if name == "barrier":
                mx = max(layers, default=0)
                layers = [mx] * self.num_qubits
            else:
                d = max(layers[q] for q in qs) + 1
                for q in qs:
                    layers[q] = d
        return max(layers, default=0)

    def run(self, initial_state: Optional[Statevector] = None) -> Statevector:
        """Executes the circuit on `initial_state` (defaults to |0...0>)."""
        sv = Statevector.zero(self.num_qubits) if initial_state is None else initial_state
        if sv.num_qubits != self.num_qubits:
            raise ValueError(f"Statevector has {sv.num_qubits} qubits, circuit has {self.num_qubits}")
        for name, qs, mat in self._ops:
            if name == "barrier" or mat is None:
                continue
            if name.startswith("c_"):
                sv = sv.apply_controlled(mat, qs[0], qs[1])
            else:
                sv = sv.evolve(mat, qs)
        return sv

    def to_unitary(self) -> np.ndarray:
        """Builds the full 2^N x 2^N unitary matrix by evolving computational basis states."""
        dim = 1 << self.num_qubits
        cols = []
        for i in range(dim):
            basis = np.zeros(dim, dtype=np.complex128)
            basis[i] = 1.0
            cols.append(self.run(Statevector(basis)).to_numpy())
        return np.column_stack(cols)

    def sample(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        return self.run().measure(shots=shots, seed=seed)


# ---------------------------------------------------------------------------
# Variational & Time-Evolution Algorithms
# ---------------------------------------------------------------------------

def parameter_shift_grad(
    ansatz_fn: Callable[[np.ndarray], Statevector],
    params: Sequence[float],
    observable: Union[str, PauliOperator, np.ndarray],
    shift: float = math.pi / 2.0,
) -> np.ndarray:
    """Exact analytical gradient of <psi(theta) | O | psi(theta)> via the parameter-shift rule."""
    theta = np.asarray(params, dtype=np.float64).copy()
    grad = np.zeros_like(theta)
    scale = 1.0 / (2.0 * math.sin(shift))
    for i in range(theta.size):
        tp = theta.copy()
        tm = theta.copy()
        tp[i] += shift
        tm[i] -= shift
        ep = ansatz_fn(tp).expectation(observable)
        em = ansatz_fn(tm).expectation(observable)
        grad[i] = scale * (ep - em)
    return grad


def vqe_minimize(
    hamiltonian: PauliOperator,
    ansatz_fn: Callable[[np.ndarray], Statevector],
    init_params: Sequence[float],
    max_iter: int = 100,
    lr: float = 0.1,
) -> Tuple[float, np.ndarray, List[float]]:
    """Variational Quantum Eigensolver using exact parameter-shift gradients + Adam."""
    params = np.asarray(init_params, dtype=np.float64).copy()
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    history: List[float] = []

    for step in range(1, max_iter + 1):
        energy = hamiltonian.expectation(ansatz_fn(params))
        history.append(energy)
        g = parameter_shift_grad(ansatz_fn, params, hamiltonian)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v / (1.0 - beta2 ** step)
        params -= lr * m_hat / (np.sqrt(v_hat) + eps)

    final_energy = hamiltonian.expectation(ansatz_fn(params))
    history.append(final_energy)
    return float(final_energy), params, history


def qaoa_maxcut(
    edges: Sequence[Tuple[int, int]],
    p: int = 1,
    max_iter: int = 80,
    lr: float = 0.1,
    num_qubits: Optional[int] = None,
) -> Tuple[float, np.ndarray, Statevector]:
    """QAOA MaxCut solver minimizing C = -sum_{(u,v)} 0.5 * (1 - Z_u Z_v)."""
    if not edges:
        raise ValueError("edges must be non-empty")
    n = num_qubits if num_qubits is not None else max(max(u, v) for u, v in edges) + 1
    terms: List[Tuple[str, float]] = [("I" * n, -0.5 * len(edges))]
    for u, v in edges:
        chars = ["I"] * n
        chars[u] = "Z"
        chars[v] = "Z"
        terms.append(("".join(chars), 0.5))
    cost_op = PauliOperator(terms)

    def ansatz(theta: np.ndarray) -> Statevector:
        qc = QuantumCircuit(n)
        for q in range(n):
            qc.h(q)
        for layer in range(p):
            gamma = float(theta[2 * layer])
            beta = float(theta[2 * layer + 1])
            for u, v in edges:
                qc.rzz(gamma, u, v)
            for q in range(n):
                qc.rx(2.0 * beta, q)
        return qc.run()

    init = np.tile([0.4, 0.4], p)
    params = np.asarray(init, dtype=np.float64).copy()
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    beta1, beta2, eps_adam, fd = 0.9, 0.999, 1e-8, 1e-5

    for step in range(1, max_iter + 1):
        g = np.zeros_like(params)
        for i in range(params.size):
            tp, tm = params.copy(), params.copy()
            tp[i] += fd
            tm[i] -= fd
            g[i] = (cost_op.expectation(ansatz(tp)) - cost_op.expectation(ansatz(tm))) / (2.0 * fd)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v / (1.0 - beta2 ** step)
        params -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)

    final_state = ansatz(params)
    min_energy = cost_op.expectation(final_state)
    return float(-min_energy), params, final_state


def trotter_evolve(
    state: Statevector,
    hamiltonian: PauliOperator,
    t: float,
    steps: int = 10,
    order: int = 2,
) -> Statevector:
    """First-order Lie-Trotter or second-order Suzuki-Trotter time evolution exp(-i H t) |psi>."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    dt = float(t) / steps
    if _APPLY_PAULI_ROT is not None:
        re = state._data.real.tolist()
        im = state._data.imag.tolist()
        terms = hamiltonian.terms
        rev_terms = list(reversed(terms))
        for _ in range(steps):
            if order == 1:
                for p, c in terms:
                    re, im = _APPLY_PAULI_ROT(re, im, p, c * dt)
            else:
                for p, c in terms:
                    re, im = _APPLY_PAULI_ROT(re, im, p, 0.5 * c * dt)
                for p, c in rev_terms:
                    re, im = _APPLY_PAULI_ROT(re, im, p, 0.5 * c * dt)
        return Statevector(np.array(re, dtype=np.float64) + 1.0j * np.array(im, dtype=np.float64))

    mats = [PauliOperator([(p, 1.0)]).to_matrix() for p, _ in hamiltonian.terms]
    coeffs = [c for _, c in hamiltonian.terms]

    def _pauli_exp(mat: np.ndarray, angle: float) -> np.ndarray:
        # exp(-i * angle * P) = cos(angle)*I - i*sin(angle)*P since P^2 = I
        return math.cos(angle) * np.eye(mat.shape[0], dtype=np.complex128) - 1.0j * math.sin(angle) * mat

    vec = state.to_numpy()
    for _ in range(steps):
        if order == 1:
            for mat, c in zip(mats, coeffs):
                vec = _pauli_exp(mat, c * dt) @ vec
        else:
            for mat, c in zip(mats, coeffs):
                vec = _pauli_exp(mat, 0.5 * c * dt) @ vec
            for mat, c in reversed(list(zip(mats, coeffs))):
                vec = _pauli_exp(mat, 0.5 * c * dt) @ vec
    return Statevector(vec)


# ---------------------------------------------------------------------------
# Continuous-Variable Quantum Mechanics & Open Systems
# ---------------------------------------------------------------------------

def schrodinger_evolve_1d(
    psi0: Any,
    x_grid: Any,
    potential_fn: Callable[[np.ndarray], np.ndarray],
    dt: float,
    steps: int,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> np.ndarray:
    """Split-Operator FFT solver for the 1D Time-Dependent Schrödinger Equation.

    Norm-preserving Strang splitting: exp(-i V dt / 2hbar) FFT^-1 exp(-i T dt / hbar) FFT exp(-i V dt / 2hbar).
    Returns array of shape `(steps + 1, N)` complex128.
    """
    x = np.asarray(x_grid, dtype=np.float64).reshape(-1)
    psi = np.asarray(psi0, dtype=np.complex128).reshape(-1).copy()
    if x.size != psi.size or x.size < 2:
        raise ValueError("x_grid and psi0 must have matching length >= 2")
    dx = float(x[1] - x[0])
    k = 2.0 * math.pi * np.fft.fftfreq(x.size, d=dx)
    v = np.asarray(potential_fn(x), dtype=np.float64).reshape(-1)

    half_v = np.exp(-0.5j * v * dt / hbar)
    kin = np.exp(-0.5j * hbar * (k * k) * dt / mass)

    traj = np.empty((steps + 1, x.size), dtype=np.complex128)
    traj[0] = psi
    for s in range(1, steps + 1):
        psi = half_v * psi
        psi = np.fft.ifft(kin * np.fft.fft(psi))
        psi = half_v * psi
        traj[s] = psi
    return traj


def lindblad_evolve(
    rho0: DensityMatrix,
    hamiltonian: Union[PauliOperator, np.ndarray],
    jump_ops: Sequence[Any],
    dt: float,
    steps: int,
    hbar: float = 1.0,
) -> List[DensityMatrix]:
    """RK4 integration of the GKSL Lindblad master equation for open quantum systems."""
    h = hamiltonian.to_matrix() if isinstance(hamiltonian, PauliOperator) else np.asarray(hamiltonian, dtype=np.complex128)
    ls = [np.asarray(l_op, dtype=np.complex128) for l_op in jump_ops]
    l_dags = [l_op.conj().T for l_op in ls]
    l_dag_ls = [ld @ l_op for ld, l_op in zip(l_dags, ls)]

    def rhs(rho: np.ndarray) -> np.ndarray:
        drho = (-1.0j / hbar) * (h @ rho - rho @ h)
        for l_op, l_dag, l_dl in zip(ls, l_dags, l_dag_ls):
            drho += l_op @ rho @ l_dag - 0.5 * (l_dl @ rho + rho @ l_dl)
        return drho

    rho = rho0.to_numpy()
    out = [DensityMatrix(rho)]
    for _ in range(steps):
        k1 = rhs(rho)
        k2 = rhs(rho + 0.5 * dt * k1)
        k3 = rhs(rho + 0.5 * dt * k2)
        k4 = rhs(rho + dt * k3)
        rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        rho = 0.5 * (rho + rho.conj().T)
        tr = np.trace(rho)
        if abs(tr) > 0:
            rho = rho / tr
        out.append(DensityMatrix(rho))
    return out


# ---------------------------------------------------------------------------
# Top-level Quantum Information Helpers
# ---------------------------------------------------------------------------

def entanglement_entropy(state: Statevector, subsystem_qubits: Sequence[int], base: float = 2.0) -> float:
    return state.entanglement_entropy(subsystem_qubits, base=base)


def quantum_fidelity(a: Union[Statevector, DensityMatrix], b: Union[Statevector, DensityMatrix]) -> float:
    return a.fidelity(b)


def trace_distance(a: DensityMatrix, b: DensityMatrix) -> float:
    return a.trace_distance(b)


def partial_trace(state: Union[Statevector, DensityMatrix], keep_qubits: Sequence[int]) -> DensityMatrix:
    return state.partial_trace(keep_qubits)


def bloch_vector(state: Statevector, qubit: int = 0) -> np.ndarray:
    return state.bloch_vector(qubit=qubit)


# ---------------------------------------------------------------------------
# Quantum Chemistry (Jordan-Wigner), Grover, QPE, QNG, QEC, 2D/Eigenstates
# ---------------------------------------------------------------------------

_PAULI_MUL = {
    ("I", "I"): ("I", 1.0 + 0j), ("I", "X"): ("X", 1.0 + 0j),
    ("I", "Y"): ("Y", 1.0 + 0j), ("I", "Z"): ("Z", 1.0 + 0j),
    ("X", "I"): ("X", 1.0 + 0j), ("Y", "I"): ("Y", 1.0 + 0j), ("Z", "I"): ("Z", 1.0 + 0j),
    ("X", "X"): ("I", 1.0 + 0j), ("Y", "Y"): ("I", 1.0 + 0j), ("Z", "Z"): ("I", 1.0 + 0j),
    ("X", "Y"): ("Z", 1.0j), ("Y", "X"): ("Z", -1.0j),
    ("Y", "Z"): ("X", 1.0j), ("Z", "Y"): ("X", -1.0j),
    ("Z", "X"): ("Y", 1.0j), ("X", "Z"): ("Y", -1.0j),
}


def _mul_pauli_dict(a: Dict[str, complex], b: Dict[str, complex]) -> Dict[str, complex]:
    out: Dict[str, complex] = {}
    for pa, ca in a.items():
        for pb, cb in b.items():
            phase = ca * cb
            chars = []
            for xa, xb in zip(pa, pb):
                p_out, f = _PAULI_MUL[(xa, xb)]
                chars.append(p_out)
                phase *= f
            key = "".join(chars)
            out[key] = out.get(key, 0.0j) + phase
    return {k: v for k, v in out.items() if abs(v) > 1e-12}


def jordan_wigner(
    fermion_terms: Sequence[Tuple[float, Sequence[Tuple[int, bool]]]],
    num_qubits: int,
) -> PauliOperator:
    """Maps Hermitian fermionic operators (coeff, [(mode, is_creation), ...]) to a PauliOperator."""
    if num_qubits < 1:
        raise ValueError("num_qubits must be >= 1")
    total: Dict[str, complex] = {}
    for coeff, ops in fermion_terms:
        if coeff == 0.0:
            continue
        cur: Dict[str, complex] = {"I" * num_qubits: complex(coeff)}
        for mode, is_dag in ops:
            if not 0 <= mode < num_qubits:
                raise ValueError(f"mode {mode} out of range [0, {num_qubits})")
            prefix = "Z" * mode
            suffix = "I" * (num_qubits - mode - 1)
            x_str = f"{prefix}X{suffix}"
            y_str = f"{prefix}Y{suffix}"
            ladder = {x_str: 0.5 + 0j, y_str: (-0.5j if is_dag else 0.5j)}
            cur = _mul_pauli_dict(cur, ladder)
        for k, v in cur.items():
            total[k] = total.get(k, 0.0j) + v

    real_terms = [(k, float(np.real(v))) for k, v in sorted(total.items()) if abs(np.real(v)) > 1e-12]
    if not real_terms:
        real_terms = [("I" * num_qubits, 0.0)]
    return PauliOperator(real_terms)


def hubbard_1d(
    num_sites: int,
    t: float = 1.0,
    u: float = 2.0,
    periodic: bool = False,
) -> PauliOperator:
    """1D Fermi-Hubbard Hamiltonian on 2*num_sites spin-orbital qubits via Jordan-Wigner."""
    if num_sites < 2:
        raise ValueError("hubbard_1d requires num_sites >= 2")
    n_qubits = 2 * num_sites
    fermion_terms: List[Tuple[float, List[Tuple[int, bool]]]] = []
    edges = [(i, i + 1) for i in range(num_sites - 1)]
    if periodic and num_sites > 2:
        edges.append((num_sites - 1, 0))
    for i, j in edges:
        for spin in (0, 1):
            p, q = 2 * i + spin, 2 * j + spin
            fermion_terms.append((-float(t), [(p, True), (q, False)]))
            fermion_terms.append((-float(t), [(q, True), (p, False)]))
    if u != 0.0:
        for i in range(num_sites):
            up, dn = 2 * i, 2 * i + 1
            fermion_terms.append((float(u), [(up, True), (up, False), (dn, True), (dn, False)]))
    return jordan_wigner(fermion_terms, n_qubits)


def h2_hamiltonian(bond_length: float = 0.735) -> PauliOperator:
    """2-qubit parity-reduced STO-3G H2 molecular Hamiltonian around equilibrium (0.735 A)."""
    # Smooth quadratic fit around STO-3G equilibrium R0 = 0.735 A (in Hartree)
    r = float(bond_length)
    if r <= 0.1:
        raise ValueError("bond_length must be > 0.1 Angstrom")
    dr = r - 0.735
    g0 = -1.0523732 + 0.35 * dr * dr
    g1 = 0.3979374 - 0.25 * dr
    g2 = -0.3979374 + 0.25 * dr
    g3 = -0.0112801 + 0.05 * dr
    g4 = 0.1809312 + 0.06 * dr
    return PauliOperator([
        ("II", g0),
        ("ZI", g1),
        ("IZ", g2),
        ("ZZ", g3),
        ("XX", g4),
    ])


def grover_search(
    marked_states: Sequence[Union[str, int]],
    num_qubits: int,
    iterations: Optional[int] = None,
    shots: int = 1024,
    seed: Optional[int] = None,
) -> Tuple[Statevector, Dict[str, int]]:
    """Grover's unstructured search algorithm amplifying `marked_states`."""
    if num_qubits < 1 or num_qubits > 16:
        raise ValueError(f"num_qubits must be in 1..=16, got {num_qubits}")
    dim = 1 << num_qubits
    marked_idx = set()
    for m in marked_states:
        if isinstance(m, str):
            if len(m) != num_qubits or any(c not in "01" for c in m):
                raise ValueError(f"Invalid bitstring '{m}' for {num_qubits} qubits")
            # little-endian: char q -> bit q
            idx = sum((1 << q) for q, c in enumerate(m) if c == "1")
            marked_idx.add(idx)
        else:
            idx = int(m)
            if not 0 <= idx < dim:
                raise ValueError(f"Marked state {idx} out of range [0, {dim})")
            marked_idx.add(idx)
    if not marked_idx or len(marked_idx) >= dim:
        raise ValueError("marked_states must be a non-empty proper subset of basis states")

    if iterations is None:
        iterations = max(1, int(round((math.pi / 4.0) * math.sqrt(dim / len(marked_idx)))))

    oracle = np.ones(dim, dtype=np.complex128)
    for idx in marked_idx:
        oracle[idx] = -1.0

    vec = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
    for _ in range(iterations):
        vec = vec * oracle
        mean = np.mean(vec)
        vec = 2.0 * mean - vec

    sv = Statevector(vec)
    return sv, sv.measure(shots=shots, seed=seed)


def quantum_phase_estimation(
    unitary: Any,
    eigenstate: Statevector,
    num_eval_qubits: int,
) -> Tuple[float, np.ndarray]:
    """Quantum Phase Estimation (QPE) estimating phi in [0, 1) for U|psi> = exp(2*pi*i*phi)|psi>."""
    if num_eval_qubits < 1 or num_eval_qubits > 14:
        raise ValueError("num_eval_qubits must be in 1..=14")
    u = np.asarray(unitary, dtype=np.complex128)
    n_sys = eigenstate.num_qubits
    if u.shape != (1 << n_sys, 1 << n_sys):
        raise ValueError(f"unitary shape {u.shape} incompatible with {n_sys}-qubit eigenstate")

    # Exact QPE statevector over (eval_register, sys_register)
    m_dim = 1 << num_eval_qubits
    psi = eigenstate.to_numpy()
    eval_amps = np.zeros(m_dim, dtype=np.complex128)
    u_pow = np.eye(u.shape[0], dtype=np.complex128)
    inv_sqrt_m = 1.0 / math.sqrt(m_dim)
    for k in range(m_dim):
        # Overlap <psi | U^k | psi> times 1/sqrt(M)
        eval_amps[k] = inv_sqrt_m * np.vdot(psi, u_pow @ psi)
        u_pow = u_pow @ u

    # Inverse QFT on eval register: probs[j] = | (1/sqrt(M)) sum_k exp(-2*pi*i*j*k/M) eval_amps[k] |^2
    probs = np.abs(np.fft.fft(eval_amps) / math.sqrt(m_dim)) ** 2
    probs = probs / np.sum(probs)
    best_idx = int(np.argmax(probs))
    return float(best_idx / m_dim), probs


def fubini_study_metric(
    ansatz_fn: Callable[[np.ndarray], Statevector],
    params: Sequence[float],
    eps: float = 1e-4,
) -> np.ndarray:
    """Computes the Fubini-Study metric tensor g_ij = Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>)."""
    theta = np.asarray(params, dtype=np.float64).reshape(-1)
    n = theta.size
    psi0 = ansatz_fn(theta).to_numpy()
    derivs = []
    for i in range(n):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += eps
        tm[i] -= eps
        d_i = (ansatz_fn(tp).to_numpy() - ansatz_fn(tm).to_numpy()) / (2.0 * eps)
        derivs.append(d_i)

    g = np.zeros((n, n), dtype=np.float64)
    overlaps = [np.vdot(d, psi0) for d in derivs]
    for i in range(n):
        for j in range(i, n):
            val = np.real(np.vdot(derivs[i], derivs[j]) - overlaps[i] * np.conj(overlaps[j]))
            g[i, j] = g[j, i] = float(val)
    return g


def quantum_natural_gradient(
    ansatz_fn: Callable[[np.ndarray], Statevector],
    params: Sequence[float],
    observable: Union[str, PauliOperator, np.ndarray],
    reg: float = 1e-4,
) -> np.ndarray:
    """Computes the Quantum Natural Gradient (g + reg * I)^{-1} grad_E."""
    grad = parameter_shift_grad(ansatz_fn, params, observable)
    g = fubini_study_metric(ansatz_fn, params)
    g_reg = g + reg * np.eye(g.shape[0], dtype=np.float64)
    return np.linalg.solve(g_reg, grad)


def schrodinger_evolve_2d(
    psi0: Any,
    x_grid: Any,
    y_grid: Any,
    potential_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    dt: float,
    steps: int,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> np.ndarray:
    """2D Split-Operator FFT solver for the Time-Dependent Schrödinger Equation."""
    x = np.asarray(x_grid, dtype=np.float64).reshape(-1)
    y = np.asarray(y_grid, dtype=np.float64).reshape(-1)
    psi = np.asarray(psi0, dtype=np.complex128).copy()
    if psi.shape != (x.size, y.size):
        raise ValueError(f"psi0 shape {psi.shape} != ({x.size}, {y.size})")
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    kx = 2.0 * math.pi * np.fft.fftfreq(x.size, d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(y.size, d=dy)
    kxg, kyg = np.meshgrid(kx, ky, indexing="ij")
    xg, yg = np.meshgrid(x, y, indexing="ij")
    v = np.asarray(potential_fn(xg, yg), dtype=np.float64)

    half_v = np.exp(-0.5j * v * dt / hbar)
    kin = np.exp(-0.5j * hbar * (kxg * kxg + kyg * kyg) * dt / mass)

    traj = np.empty((steps + 1, x.size, y.size), dtype=np.complex128)
    traj[0] = psi
    for s in range(1, steps + 1):
        psi = half_v * psi
        psi = np.fft.ifft2(kin * np.fft.fft2(psi))
        psi = half_v * psi
        traj[s] = psi
    return traj


def schrodinger_eigenstates_1d(
    x_grid: Any,
    potential_fn: Callable[[np.ndarray], np.ndarray],
    num_states: int = 4,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes the lowest `num_states` bound-state energies and wavefunctions via finite differences."""
    x = np.asarray(x_grid, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 5 or num_states < 1 or num_states >= n:
        raise ValueError("Invalid grid size or num_states")
    dx = float(x[1] - x[0])
    v = np.asarray(potential_fn(x), dtype=np.float64).reshape(-1)
    t_coeff = (hbar * hbar) / (2.0 * mass * dx * dx)

    diag = 2.0 * t_coeff + v
    off = -t_coeff * np.ones(n - 1, dtype=np.float64)
    h_mat = np.diag(diag) + np.diag(off, k=1) + np.diag(off, k=-1)
    vals, vecs = np.linalg.eigh(h_mat)
    energies = vals[:num_states]
    waves = vecs[:, :num_states].T / math.sqrt(dx)
    return energies, waves


def bit_flip_encode(state_1q: Statevector) -> Statevector:
    """Encodes a 1-qubit state into the 3-qubit [[3,1,1]] bit-flip code."""
    if state_1q.num_qubits != 1:
        raise ValueError("bit_flip_encode expects a 1-qubit Statevector")
    a, b = state_1q.to_numpy()
    vec = np.zeros(8, dtype=np.complex128)
    vec[0] = a  # |000>
    vec[7] = b  # |111>
    return Statevector(vec)


def bit_flip_correct(state_3q: Statevector) -> Statevector:
    """Decodes and corrects any single-qubit X error in the 3-qubit bit-flip code."""
    if state_3q.num_qubits != 3:
        raise ValueError("bit_flip_correct expects a 3-qubit Statevector")
    # Syndrome subspaces (little-endian: q0=bit0, q1=bit1, q2=bit2)
    # No error: {000 (0), 111 (7)}; q0 flip: {001 (1), 110 (6)}; q1 flip: {010 (2), 101 (5)}; q2 flip: {100 (4), 011 (3)}
    v = state_3q.to_numpy()
    pairs = [(0, 7), (1, 6), (2, 5), (4, 3)]
    weights = [abs(v[i0]) ** 2 + abs(v[i1]) ** 2 for i0, i1 in pairs]
    best = int(np.argmax(weights))
    i0, i1 = pairs[best]
    return Statevector([v[i0], v[i1]], normalize=True)


def zne_extrapolate(
    scale_factors: Sequence[float],
    expectation_values: Sequence[float],
    order: int = 2,
) -> float:
    """Zero-Noise Extrapolation (ZNE) via polynomial/Richardson fit to noise scale 0."""
    xs = np.asarray(scale_factors, dtype=np.float64)
    ys = np.asarray(expectation_values, dtype=np.float64)
    if xs.size != ys.size or xs.size <= order:
        raise ValueError("Need len(scale_factors) == len(expectation_values) > order")
    coeffs = np.polyfit(xs, ys, deg=order)
    return float(np.polyval(coeffs, 0.0))


__all__ = [
    "I_GATE",
    "X_GATE",
    "Y_GATE",
    "Z_GATE",
    "H_GATE",
    "S_GATE",
    "T_GATE",
    "SX_GATE",
    "CNOT_GATE",
    "CZ_GATE",
    "SWAP_GATE",
    "ISWAP_GATE",
    "rx",
    "ry",
    "rz",
    "phase_gate",
    "u3",
    "rxx",
    "ryy",
    "rzz",
    "Statevector",
    "DensityMatrix",
    "PauliOperator",
    "QuantumCircuit",
    "transverse_field_ising",
    "heisenberg_xxx",
    "parameter_shift_grad",
    "vqe_minimize",
    "qaoa_maxcut",
    "trotter_evolve",
    "schrodinger_evolve_1d",
    "schrodinger_evolve_2d",
    "schrodinger_eigenstates_1d",
    "lindblad_evolve",
    "entanglement_entropy",
    "quantum_fidelity",
    "trace_distance",
    "partial_trace",
    "bloch_vector",
    "jordan_wigner",
    "hubbard_1d",
    "h2_hamiltonian",
    "grover_search",
    "quantum_phase_estimation",
    "fubini_study_metric",
    "quantum_natural_gradient",
    "bit_flip_encode",
    "bit_flip_correct",
    "zne_extrapolate",
]
