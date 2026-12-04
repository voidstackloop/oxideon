//! Python bindings for high-performance Rust quantum statevector & Pauli kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::quantum::kernels;

fn to_err(e: oxideon_core::error::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyfunction]
fn _quantum_apply_gate_1q(
    re: Vec<f64>,
    im: Vec<f64>,
    target: usize,
    n_qubits: usize,
    g_re: [f64; 4],
    g_im: [f64; 4],
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    kernels::apply_gate_1q(&re, &im, target, n_qubits, g_re, g_im).map_err(to_err)
}

#[pyfunction]
fn _quantum_apply_controlled_1q(
    re: Vec<f64>,
    im: Vec<f64>,
    control: usize,
    target: usize,
    n_qubits: usize,
    g_re: [f64; 4],
    g_im: [f64; 4],
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    kernels::apply_controlled_gate_1q(&re, &im, control, target, n_qubits, g_re, g_im).map_err(to_err)
}

#[pyfunction]
fn _quantum_apply_gate_2q(
    re: Vec<f64>,
    im: Vec<f64>,
    q0: usize,
    q1: usize,
    n_qubits: usize,
    g_re: Vec<f64>,
    g_im: Vec<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    kernels::apply_gate_2q(&re, &im, q0, q1, n_qubits, &g_re, &g_im).map_err(to_err)
}

#[pyfunction]
fn _quantum_pauli_expectation(re: Vec<f64>, im: Vec<f64>, paulis: &str) -> PyResult<f64> {
    kernels::pauli_expectation(&re, &im, paulis).map_err(to_err)
}

#[pyfunction]
fn _quantum_probabilities(re: Vec<f64>, im: Vec<f64>) -> PyResult<Vec<f64>> {
    kernels::state_probabilities(&re, &im).map_err(to_err)
}

#[pyfunction]
fn _quantum_apply_pauli_rotation(
    re: Vec<f64>,
    im: Vec<f64>,
    paulis: &str,
    angle: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    kernels::apply_pauli_rotation(&re, &im, paulis, angle).map_err(to_err)
}

pub fn register_quantum_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_quantum_apply_gate_1q, m)?)?;
    m.add_function(wrap_pyfunction!(_quantum_apply_controlled_1q, m)?)?;
    m.add_function(wrap_pyfunction!(_quantum_apply_gate_2q, m)?)?;
    m.add_function(wrap_pyfunction!(_quantum_pauli_expectation, m)?)?;
    m.add_function(wrap_pyfunction!(_quantum_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(_quantum_apply_pauli_rotation, m)?)?;
    Ok(())
}
