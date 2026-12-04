//! Fast statevector quantum gate & Pauli expectation kernels.
//!
//! Qubit indexing convention: little-endian bit order (`qubit q` corresponds to bit `1 << q`),
//! matching [`crate::quantum::circuit::QuantumCircuit`].

use crate::error::{Error, Result};

fn check_state(re: &[f64], im: &[f64], n_qubits: usize) -> Result<usize> {
    if n_qubits == 0 || n_qubits > 24 {
        return Err(Error::Msg(format!(
            "n_qubits must be in 1..=24, got {n_qubits}"
        )));
    }
    let dim = 1usize << n_qubits;
    if re.len() != dim || im.len() != dim {
        return Err(Error::Msg(format!(
            "statevector lengths ({}, {}) do not match 2^{n_qubits} = {dim}",
            re.len(),
            im.len()
        )));
    }
    Ok(dim)
}

/// Applies a single-qubit 2x2 unitary gate (row-major `g_re`, `g_im`) to `target` in an `n_qubits` statevector.
pub fn apply_gate_1q(
    re: &[f64],
    im: &[f64],
    target: usize,
    n_qubits: usize,
    g_re: [f64; 4],
    g_im: [f64; 4],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let dim = check_state(re, im, n_qubits)?;
    if target >= n_qubits {
        return Err(Error::Msg(format!(
            "target qubit {target} out of range for {n_qubits} qubits"
        )));
    }
    let mut out_re = re.to_vec();
    let mut out_im = im.to_vec();
    let bit = 1usize << target;

    for i in 0..dim {
        if (i & bit) == 0 {
            let j = i | bit;
            let (r0, i0) = (re[i], im[i]);
            let (r1, i1) = (re[j], im[j]);

            out_re[i] = (g_re[0] * r0 - g_im[0] * i0) + (g_re[1] * r1 - g_im[1] * i1);
            out_im[i] = (g_re[0] * i0 + g_im[0] * r0) + (g_re[1] * i1 + g_im[1] * r1);
            out_re[j] = (g_re[2] * r0 - g_im[2] * i0) + (g_re[3] * r1 - g_im[3] * i1);
            out_im[j] = (g_re[2] * i0 + g_im[2] * r0) + (g_re[3] * i1 + g_im[3] * r1);
        }
    }
    Ok((out_re, out_im))
}

/// Applies a controlled single-qubit 2x2 unitary gate (applied to `target` when `control` is `|1>`).
pub fn apply_controlled_gate_1q(
    re: &[f64],
    im: &[f64],
    control: usize,
    target: usize,
    n_qubits: usize,
    g_re: [f64; 4],
    g_im: [f64; 4],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let dim = check_state(re, im, n_qubits)?;
    if control >= n_qubits || target >= n_qubits {
        return Err(Error::Msg(format!(
            "qubit index ({control}, {target}) out of range for {n_qubits} qubits"
        )));
    }
    if control == target {
        return Err(Error::Msg(
            "control and target qubits must be distinct".to_string(),
        ));
    }
    let mut out_re = re.to_vec();
    let mut out_im = im.to_vec();
    let ctrl_bit = 1usize << control;
    let tgt_bit = 1usize << target;

    for i in 0..dim {
        if (i & ctrl_bit) != 0 && (i & tgt_bit) == 0 {
            let j = i | tgt_bit;
            let (r0, i0) = (re[i], im[i]);
            let (r1, i1) = (re[j], im[j]);

            out_re[i] = (g_re[0] * r0 - g_im[0] * i0) + (g_re[1] * r1 - g_im[1] * i1);
            out_im[i] = (g_re[0] * i0 + g_im[0] * r0) + (g_re[1] * i1 + g_im[1] * r1);
            out_re[j] = (g_re[2] * r0 - g_im[2] * i0) + (g_re[3] * r1 - g_im[3] * i1);
            out_im[j] = (g_re[2] * i0 + g_im[2] * r0) + (g_re[3] * i1 + g_im[3] * r1);
        }
    }
    Ok((out_re, out_im))
}

/// Applies a two-qubit 4x4 unitary gate (row-major `g_re`, `g_im` in basis `|q0 q1>`) to `(q0, q1)`.
pub fn apply_gate_2q(
    re: &[f64],
    im: &[f64],
    q0: usize,
    q1: usize,
    n_qubits: usize,
    g_re: &[f64],
    g_im: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let dim = check_state(re, im, n_qubits)?;
    if q0 >= n_qubits || q1 >= n_qubits {
        return Err(Error::Msg(format!(
            "qubit index ({q0}, {q1}) out of range for {n_qubits} qubits"
        )));
    }
    if q0 == q1 {
        return Err(Error::Msg("q0 and q1 must be distinct".to_string()));
    }
    if g_re.len() != 16 || g_im.len() != 16 {
        return Err(Error::Msg(format!(
            "2-qubit gate must have 16 entries, got ({}, {})",
            g_re.len(),
            g_im.len()
        )));
    }

    let mut out_re = re.to_vec();
    let mut out_im = im.to_vec();
    let b0 = 1usize << q0;
    let b1 = 1usize << q1;

    for base in 0..dim {
        if (base & b0) == 0 && (base & b1) == 0 {
            let idx = [base, base | b1, base | b0, base | b0 | b1];
            let v_re = [re[idx[0]], re[idx[1]], re[idx[2]], re[idx[3]]];
            let v_im = [im[idx[0]], im[idx[1]], im[idx[2]], im[idx[3]]];

            for r in 0..4 {
                let mut acc_r = 0.0;
                let mut acc_i = 0.0;
                let row = r * 4;
                for c in 0..4 {
                    let gr = g_re[row + c];
                    let gi = g_im[row + c];
                    acc_r += gr * v_re[c] - gi * v_im[c];
                    acc_i += gr * v_im[c] + gi * v_re[c];
                }
                out_re[idx[r]] = acc_r;
                out_im[idx[r]] = acc_i;
            }
        }
    }
    Ok((out_re, out_im))
}

fn parse_pauli_masks(paulis: &str) -> Result<(usize, usize, usize, usize)> {
    let bytes = paulis.as_bytes();
    let mut flip_mask = 0usize;
    let mut z_mask = 0usize;
    let mut y_mask = 0usize;
    let mut y_count = 0usize;

    for (q, &ch) in bytes.iter().enumerate() {
        let bit = 1usize << q;
        match ch {
            b'I' | b'i' => {}
            b'X' | b'x' => flip_mask |= bit,
            b'Z' | b'z' => z_mask |= bit,
            b'Y' | b'y' => {
                flip_mask |= bit;
                y_mask |= bit;
                y_count += 1;
            }
            other => {
                return Err(Error::Msg(format!(
                    "invalid Pauli character '{}' at qubit {q}",
                    other as char
                )));
            }
        }
    }
    Ok((flip_mask, z_mask, y_mask, y_count))
}

#[inline]
fn pauli_action_on(re_j: f64, im_j: f64, j: usize, z_mask: usize, y_mask: usize, y_mod: usize) -> (f64, f64) {
    let sign_bits = ((j & z_mask).count_ones() + (j & y_mask).count_ones()) & 1;
    let sign = if sign_bits == 0 { 1.0 } else { -1.0 };
    match y_mod {
        0 => (sign * re_j, sign * im_j),
        1 => (-sign * im_j, sign * re_j),
        2 => (-sign * re_j, -sign * im_j),
        _ => (sign * im_j, -sign * re_j),
    }
}

/// Computes `<psi | P | psi>` for a Pauli string `paulis` (length `n_qubits`, chars `I,X,Y,Z`, index `q` = qubit `q`).
pub fn pauli_expectation(re: &[f64], im: &[f64], paulis: &str) -> Result<f64> {
    let n_qubits = paulis.len();
    let dim = check_state(re, im, n_qubits)?;
    let (flip_mask, z_mask, y_mask, y_count) = parse_pauli_masks(paulis)?;

    let mut sum = 0.0;
    let y_mod = y_count % 4;
    for i in 0..dim {
        let j = i ^ flip_mask;
        let (pj_r, pj_i) = pauli_action_on(re[j], im[j], j, z_mask, y_mask, y_mod);
        sum += re[i] * pj_r + im[i] * pj_i;
    }
    Ok(sum)
}

/// Matrix-free Pauli exponential `exp(-i * angle * P) |psi>` in O(2^N).
pub fn apply_pauli_rotation(
    re: &[f64],
    im: &[f64],
    paulis: &str,
    angle: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n_qubits = paulis.len();
    let dim = check_state(re, im, n_qubits)?;
    let (flip_mask, z_mask, y_mask, y_count) = parse_pauli_masks(paulis)?;

    let c = angle.cos();
    let s = angle.sin();
    let y_mod = y_count % 4;
    let mut out_re = vec![0.0; dim];
    let mut out_im = vec![0.0; dim];

    for i in 0..dim {
        let j = i ^ flip_mask;
        let (pj_r, pj_i) = pauli_action_on(re[j], im[j], j, z_mask, y_mask, y_mod);
        out_re[i] = c * re[i] + s * pj_i;
        out_im[i] = c * im[i] - s * pj_r;
    }
    Ok((out_re, out_im))
}

/// Computes Born measurement probabilities `|psi_i|^2` for each basis state.
pub fn state_probabilities(re: &[f64], im: &[f64]) -> Result<Vec<f64>> {
    if re.len() != im.len() {
        return Err(Error::Msg(format!(
            "statevector lengths ({}, {}) do not match",
            re.len(),
            im.len()
        )));
    }
    Ok(re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| r * r + i * i)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

    #[test]
    fn test_bell_state_and_pauli_expectations() {
        let re = vec![1.0, 0.0, 0.0, 0.0];
        let im = vec![0.0, 0.0, 0.0, 0.0];
        let h_re = [FRAC_1_SQRT_2, FRAC_1_SQRT_2, FRAC_1_SQRT_2, -FRAC_1_SQRT_2];
        let h_im = [0.0; 4];
        let (re, im) = apply_gate_1q(&re, &im, 0, 2, h_re, h_im).unwrap();
        let x_re = [0.0, 1.0, 1.0, 0.0];
        let (re, im) = apply_controlled_gate_1q(&re, &im, 0, 1, 2, x_re, [0.0; 4]).unwrap();

        assert!((pauli_expectation(&re, &im, "ZZ").unwrap() - 1.0).abs() < 1e-12);
        assert!((pauli_expectation(&re, &im, "XX").unwrap() - 1.0).abs() < 1e-12);
        assert!((pauli_expectation(&re, &im, "YY").unwrap() + 1.0).abs() < 1e-12);
        assert!(pauli_expectation(&re, &im, "ZI").unwrap().abs() < 1e-12);
    }

    #[test]
    fn test_2q_swap_gate() {
        let re = vec![0.0, 1.0, 0.0, 0.0]; // |01> (q0=1, q1=0)
        let im = vec![0.0; 4];
        let swap_re = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let swap_im = [0.0; 16];
        let (out_re, _) = apply_gate_2q(&re, &im, 0, 1, 2, &swap_re, &swap_im).unwrap();
        assert!((out_re[2] - 1.0).abs() < 1e-12); // |10> (q0=0, q1=1)
    }
}
