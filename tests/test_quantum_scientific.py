"""Tests for oxideon.quantum and enhanced scientific solvers."""

import math
import numpy as np
import pytest

import oxideon as ox
import oxideon.quantum as qm
from oxideon.physics import velocity_verlet, double_pendulum_simulate
from oxideon.ode_pde_solvers import Poisson2DEquation


def test_statevector_bell_and_entanglement():
    sv = qm.QuantumCircuit(2).h(0).cx(0, 1).run()
    ref = qm.Statevector.bell("phi+")
    assert sv.fidelity(ref) == pytest.approx(1.0, abs=1e-12)
    assert sv.entanglement_entropy([0]) == pytest.approx(1.0, abs=1e-10)
    assert sv.expectation("ZZ") == pytest.approx(1.0, abs=1e-12)
    assert sv.expectation("XX") == pytest.approx(1.0, abs=1e-12)
    assert sv.expectation("YY") == pytest.approx(-1.0, abs=1e-12)
    assert sv.expectation("ZI") == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(sv.bloch_vector(0), [0.0, 0.0, 0.0], atol=1e-12)

    counts = sv.measure(shots=1000, seed=42)
    assert set(counts.keys()).issubset({"00", "11"})
    assert sum(counts.values()) == 1000


def test_circuit_qft_iqft_and_toffoli():
    init = qm.Statevector.from_label("101")
    qc = qm.QuantumCircuit(3).qft().iqft()
    out = qc.run(init)
    assert out.fidelity(init) == pytest.approx(1.0, abs=1e-10)

    u = qc.to_unitary()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(8), atol=1e-10)

    tof = qm.QuantumCircuit(3).x(0).x(1).ccx(0, 1, 2)
    res = tof.run()
    assert res.fidelity(qm.Statevector.from_label("111")) == pytest.approx(1.0, abs=1e-10)
    assert tof.depth() > 0 and tof.num_gates() > 0


def test_density_matrix_channels_and_metrics():
    pure = qm.DensityMatrix.from_statevector(qm.Statevector.from_label("1"))
    assert pure.purity() == pytest.approx(1.0, abs=1e-12)
    assert pure.von_neumann_entropy() == pytest.approx(0.0, abs=1e-12)

    damped = pure.amplitude_damping(1.0, qubit=0)
    ground = qm.DensityMatrix.from_statevector(qm.Statevector.zero(1))
    assert damped.fidelity(ground) == pytest.approx(1.0, abs=1e-12)
    assert damped.trace_distance(ground) == pytest.approx(0.0, abs=1e-12)

    dep = pure.depolarizing(1.0, qubit=0)
    mixed = qm.DensityMatrix.maximally_mixed(1)
    assert dep.trace_distance(mixed) == pytest.approx(0.0, abs=1e-12)
    assert dep.purity() == pytest.approx(0.5, abs=1e-12)


def test_vqe_and_parameter_shift_gradient():
    ham = qm.transverse_field_ising(2, j=1.0, h=0.7)
    exact_e, _ = ham.ground_state()

    def ansatz(theta):
        qc = qm.QuantumCircuit(2)
        qc.ry(theta[0], 0).ry(theta[1], 1).cx(0, 1).ry(theta[2], 0).ry(theta[3], 1)
        return qc.run()

    p0 = np.array([0.3, -0.4, 0.5, 0.2])
    g_ps = qm.parameter_shift_grad(ansatz, p0, ham)
    eps = 1e-6
    g_fd = np.zeros_like(p0)
    for i in range(len(p0)):
        tp, tm = p0.copy(), p0.copy()
        tp[i] += eps
        tm[i] -= eps
        g_fd[i] = (ham.expectation(ansatz(tp)) - ham.expectation(ansatz(tm))) / (2.0 * eps)
    np.testing.assert_allclose(g_ps, g_fd, atol=1e-7)

    vqe_e, _, _ = qm.vqe_minimize(ham, ansatz, p0, max_iter=80, lr=0.12)
    assert vqe_e == pytest.approx(exact_e, abs=1e-3)


def test_qaoa_maxcut_and_trotter_evolution():
    cut_val, _, state = qm.qaoa_maxcut([(0, 1), (1, 2), (2, 0)], p=1, max_iter=60, lr=0.15)
    assert cut_val > 1.8  # MaxCut of triangle is 2.0
    assert abs(np.linalg.norm(state.to_numpy()) - 1.0) < 1e-10

    ham = qm.heisenberg_xxx(2, jx=1.0, jy=1.0, jz=1.0)
    psi0 = qm.Statevector.from_label("10")
    t = 0.5
    psi_trot = qm.trotter_evolve(psi0, ham, t=t, steps=40, order=2)
    vals, vecs = np.linalg.eigh(ham.to_matrix())
    u_exact = (vecs * np.exp(-1.0j * vals * t)) @ vecs.conj().T
    psi_exact = qm.Statevector(u_exact @ psi0.to_numpy())
    assert psi_trot.fidelity(psi_exact) > 0.9999


def test_schrodinger_1d_and_lindblad_dynamics():
    x = np.linspace(-6.0, 6.0, 256, endpoint=False)
    psi0 = np.exp(-0.5 * (x - 1.0) ** 2) * np.exp(1.0j * x)
    psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0) ** 2) * (x[1] - x[0]))
    traj = qm.schrodinger_evolve_1d(psi0, x, lambda xg: 0.5 * xg ** 2, dt=0.02, steps=50)
    dx = x[1] - x[0]
    norms = np.sum(np.abs(traj) ** 2, axis=1) * dx
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)

    # Lindblad amplitude decay: |1> -> |0> under L = sqrt(gamma) * |0><1|
    rho0 = qm.DensityMatrix.from_statevector(qm.Statevector.from_label("1"))
    l_decay = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    rhos = qm.lindblad_evolve(rho0, np.zeros((2, 2)), [l_decay], dt=0.05, steps=120)
    # After t = 6.0, excited state population e^{-6} ~ 0.00248
    assert np.real(rhos[-1].to_numpy()[1, 1]) == pytest.approx(math.exp(-6.0), abs=1e-3)


def test_classical_scientific_enhancements():
    # Velocity-Verlet harmonic oscillator: E = 0.5*(v^2 + q^2) conserved
    _, q_h, v_h = velocity_verlet(lambda q: -q, [1.0], [0.0], dt=0.02, num_steps=500)
    q_np = q_h.to_numpy().reshape(-1)
    v_np = v_h.to_numpy().reshape(-1)
    energy = 0.5 * (q_np ** 2 + v_np ** 2)
    np.testing.assert_allclose(energy, 0.5, atol=1e-4)

    # Double pendulum simulation shape & finite values
    times, traj = double_pendulum_simulate(0.5, 0.0, -0.3, 0.0, dt=0.01, num_steps=100)
    assert times.shape == (101,) and traj.shape == (101, 4)
    assert np.all(np.isfinite(traj))

    # 2D Poisson: nabla^2 u = -2*pi^2 * sin(pi*x)*sin(pi*y) with u=0 on [0,1]^2
    n = 33
    h = 1.0 / (n - 1)
    xs = np.linspace(0.0, 1.0, n)
    xg, yg = np.meshgrid(xs, xs, indexing="ij")
    u_exact = np.sin(math.pi * xg) * np.sin(math.pi * yg)
    rhs = -2.0 * (math.pi ** 2) * u_exact
    u_num = Poisson2DEquation.solve(rhs, dx=h, dy=h, tol=1e-8, max_iter=3000).to_numpy()
    np.testing.assert_allclose(u_num, u_exact, atol=2e-3)


def test_quantum_chemistry_jordan_wigner_and_h2():
    # H2 at equilibrium bond length 0.735 A
    h2 = qm.h2_hamiltonian(0.735)
    e0, _ = h2.ground_state()
    assert e0 < -1.1

    # Number operator n_0 = a_0^dag a_0 = 0.5 * (I - Z_0) via Jordan-Wigner
    n0 = qm.jordan_wigner([(1.0, [(0, True), (0, False)])], num_qubits=2)
    assert n0.expectation(qm.Statevector.from_label("10")) == pytest.approx(1.0, abs=1e-12)
    assert n0.expectation(qm.Statevector.from_label("01")) == pytest.approx(0.0, abs=1e-12)

    hub = qm.hubbard_1d(2, t=1.0, u=2.0)
    assert hub.num_qubits == 4
    e_hub, _ = hub.ground_state()
    assert np.isfinite(e_hub)


def test_grover_qpe_and_qng():
    sv, counts = qm.grover_search(["101"], num_qubits=3, shots=500, seed=7)
    assert max(counts, key=counts.get) == "101"
    assert sv.probabilities()[5] > 0.9

    # S gate has eigenvalue i = exp(2*pi*i * 0.25) on |1>
    phase, probs = qm.quantum_phase_estimation(qm.S_GATE, qm.Statevector.from_label("1"), num_eval_qubits=4)
    assert phase == pytest.approx(0.25, abs=1e-12)
    assert probs[4] == pytest.approx(1.0, abs=1e-10)

    ham = qm.transverse_field_ising(2, j=1.0, h=0.5)
    ansatz = lambda th: qm.QuantumCircuit(2).ry(th[0], 0).ry(th[1], 1).cx(0, 1).run()
    g_fs = qm.fubini_study_metric(ansatz, [0.4, 0.7])
    assert g_fs.shape == (2, 2)
    np.testing.assert_allclose(g_fs, g_fs.T, atol=1e-10)
    qng = qm.quantum_natural_gradient(ansatz, [0.4, 0.7], ham)
    assert qng.shape == (2,) and np.all(np.isfinite(qng))


def test_schrodinger_2d_eigenstates_and_qec_zne():
    # 1D harmonic oscillator: V(x) = 0.5 * x^2 -> E_n = 0.5, 1.5, 2.5
    x = np.linspace(-6.0, 6.0, 201)
    energies, waves = qm.schrodinger_eigenstates_1d(x, lambda xg: 0.5 * xg ** 2, num_states=3)
    np.testing.assert_allclose(energies, [0.5, 1.5, 2.5], atol=1e-2)
    assert waves.shape == (3, 201)

    # 2D Split-Operator FFT norm conservation
    xg = np.linspace(-4.0, 4.0, 32, endpoint=False)
    yg = np.linspace(-4.0, 4.0, 32, endpoint=False)
    xx, yy = np.meshgrid(xg, yg, indexing="ij")
    psi0 = np.exp(-0.5 * (xx ** 2 + yy ** 2)).astype(np.complex128)
    dx = xg[1] - xg[0]
    psi0 /= np.sqrt(np.sum(np.abs(psi0) ** 2) * dx * dx)
    traj2d = qm.schrodinger_evolve_2d(psi0, xg, yg, lambda X, Y: 0.5 * (X ** 2 + Y ** 2), dt=0.02, steps=10)
    norms = np.sum(np.abs(traj2d) ** 2, axis=(1, 2)) * (dx * dx)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)

    # 3-qubit bit-flip code recovery
    orig = qm.Statevector([0.6, 0.8j], normalize=True)
    for err_q in range(3):
        corrupted = qm.bit_flip_encode(orig).evolve(qm.X_GATE, err_q)
        recovered = qm.bit_flip_correct(corrupted)
        assert recovered.fidelity(orig) == pytest.approx(1.0, abs=1e-10)

    # Zero-noise extrapolation
    assert qm.zne_extrapolate([1.0, 2.0, 3.0], [1.1, 1.4, 1.9], order=2) == pytest.approx(1.0, abs=1e-10)


def test_multivariate_opt_interp2d_kdtree_and_stiff_ode():
    from oxideon.numerical import minimize, least_squares, Interp2D
    from oxideon.geometry import KDTree
    from oxideon.ode_pde_solvers import ImplicitEuler

    rosen = lambda p: (1.0 - p[0]) ** 2 + 100.0 * (p[1] - p[0] ** 2) ** 2
    for method in ("bfgs", "cg", "nelder-mead"):
        res = minimize(rosen, [0.0, 0.0], method=method, tol=1e-6, maxiter=400)
        np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-2)

    res_b = minimize(lambda p: (p[0] - 3.0) ** 2 + (p[1] + 2.0) ** 2, [0.0, 0.0], method="l-bfgs-b", bounds=[(-1.0, 2.0), (-1.0, 1.0)])
    np.testing.assert_allclose(res_b.x, [2.0, -1.0], atol=1e-4)

    ls_res = least_squares(lambda p: np.array([p[0] - 2.0, p[1] + 1.0, p[0] * p[1] + 2.0]), [0.5, 0.5])
    np.testing.assert_allclose(ls_res.x, [2.0, -1.0], atol=1e-5)

    xg = np.linspace(0.0, 2.0, 5)
    yg = np.linspace(0.0, 3.0, 7)
    xx, yy = np.meshgrid(xg, yg, indexing="ij")
    itp = Interp2D(xg, yg, 2.0 * xx + 3.0 * yy)
    np.testing.assert_allclose(itp([0.5, 1.5], [1.2, 2.4]), [2.0 * 0.5 + 3.0 * 1.2, 2.0 * 1.5 + 3.0 * 2.4], atol=1e-12)

    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    tree = KDTree(pts, leaf_size=2)
    d, idx = tree.query([0.1, 0.1], k=2)
    assert list(idx) == [0, 1]
    assert tree.query_ball_point([0.0, 0.0], 1.1) == [0, 1]

    # Stiff ODE: y' = -1000 * y, y(0) = 1.0 with large dt = 0.1
    _, y_stiff = ImplicitEuler.solve(lambda t, y: -1000.0 * y, [1.0], (0.0, 1.0), num_steps=10)
    assert float(y_stiff.to_numpy()[-1, 0]) == pytest.approx(0.0, abs=1e-6)
