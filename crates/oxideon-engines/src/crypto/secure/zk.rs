//! Groth16 zk-SNARK proofs of quantized MLP inference against a committed, private model (`bellman` + `groth16`
//! on BLS12-381, the zkcrypto stack used by Zcash).
//!
//! A model owner publishes `commitment = SHA-256(salt || model)` once. For any public input `x` they can then
//! prove "`y = model(x)` for the model behind `commitment`" without revealing the weights:
//!
//! ```ignore
//! let shape = MlpShape::new(vec![4, 8, 2], 8)?;                  // layer widths, requantization shift
//! let (pk, vk) = setup(&shape)?;                                  // trusted setup, see below
//! let (commitment, salt) = model.commit();                       // publish commitment, keep salt secret
//! let (y, proof) = prove(&pk, &model, &salt, &x)?;               // owner
//! assert!(vk.verify(&commitment, &x, &y, &proof)?);              // anyone
//! ```
//!
//! Integer semantics (exactly what the circuit enforces), per layer `l` with `W: i16`, `b: i32`, activations `i32`:
//! `z = W a + b`, `q = floor(z / 2^shift)` (must fit `i32`), then `a' = max(q, 0)` on hidden layers and `y = q` on
//! the last one. The salt makes the commitment hiding; weights, biases and salt are the private witness.
//!
//! **Trusted setup.** Groth16 parameters are generated per model shape. Whoever knows the setup randomness can
//! forge proofs, so the VERIFIER (or an MPC ceremony) must run [`setup`] and hand the proving key to the prover;
//! a prover-generated key proves nothing. [`setup`] draws the randomness from the OS CSPRNG and discards it.

use super::os_rng;
use crate::error::{Error, Result};
use bellman::gadgets::boolean::{AllocatedBit, Boolean};
use bellman::gadgets::{multipack, sha256::sha256};
use bellman::{Circuit, ConstraintSystem, LinearCombination, SynthesisError, Variable};
use bls12_381::{Bls12, Scalar};
use ff::Field;
use sha2::{Digest, Sha256};

/// Bits of a weight (two's complement).
pub const WEIGHT_BITS: usize = 16;
/// Bits of a bias and of every activation (two's complement).
pub const ACT_BITS: usize = 32;
/// Largest layer width.
pub const MAX_WIDTH: usize = 4096;
/// Largest requantization shift.
pub const MAX_SHIFT: u32 = 32;

/// The public shape of a model: layer widths `[in, hidden..., out]` and the requantization shift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlpShape {
    /// Layer widths, input first.
    pub dims: Vec<usize>,
    /// Right shift (floor division by `2^shift`) applied after every layer.
    pub shift: u32,
}

impl MlpShape {
    /// Validates `dims` (at least two widths in `1..=4096`) and `shift <= 32`.
    pub fn new(dims: Vec<usize>, shift: u32) -> Result<Self> {
        if dims.len() < 2 || dims.iter().any(|&d| d == 0 || d > MAX_WIDTH) || shift > MAX_SHIFT {
            return Err(Error::Msg(format!(
                "need >= 2 layer widths in 1..={MAX_WIDTH} and shift <= {MAX_SHIFT}, got {dims:?}, shift {shift}"
            )));
        }
        Ok(Self { dims, shift })
    }
}

/// A quantized MLP: `weights[l]` is row-major `[dims[l+1]][dims[l]]`, `biases[l]` has `dims[l+1]` entries.
#[derive(Clone, PartialEq, Eq)]
pub struct QuantizedMlp {
    /// The public shape.
    pub shape: MlpShape,
    /// Per-layer weights, row-major `[out][in]`.
    pub weights: Vec<Vec<i16>>,
    /// Per-layer biases.
    pub biases: Vec<Vec<i32>>,
}

impl std::fmt::Debug for QuantizedMlp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QuantizedMlp {{ shape: {:?}, .. }}", self.shape)
    }
}

struct Trace {
    /// per layer, per output unit: (q, r)
    layers: Vec<Vec<(i64, u64)>>,
    output: Vec<i32>,
}

impl QuantizedMlp {
    /// Builds a model, checking the weight and bias counts against `shape`.
    pub fn new(shape: MlpShape, weights: Vec<Vec<i16>>, biases: Vec<Vec<i32>>) -> Result<Self> {
        let n = shape.dims.len() - 1;
        let ok = weights.len() == n
            && biases.len() == n
            && (0..n).all(|l| weights[l].len() == shape.dims[l] * shape.dims[l + 1] && biases[l].len() == shape.dims[l + 1]);
        if !ok {
            return Err(Error::Msg("weight / bias sizes do not match the model shape".into()));
        }
        Ok(Self { shape, weights, biases })
    }

    fn trace(&self, x: &[i32]) -> Result<Trace> {
        let d = &self.shape.dims;
        if x.len() != d[0] {
            return Err(Error::Msg(format!("input must have {} values, got {}", d[0], x.len())));
        }
        let f = self.shape.shift;
        let mut a: Vec<i64> = x.iter().map(|&v| v as i64).collect();
        let mut layers = Vec::new();
        for l in 0..d.len() - 1 {
            let last = l == d.len() - 2;
            let mut qr = Vec::with_capacity(d[l + 1]);
            let mut next = Vec::with_capacity(d[l + 1]);
            for j in 0..d[l + 1] {
                let row = &self.weights[l][j * d[l]..(j + 1) * d[l]];
                let z: i64 = row.iter().zip(&a).map(|(&w, &v)| w as i64 * v).sum::<i64>() + self.biases[l][j] as i64;
                let (q, r) = (z.div_euclid(1i64 << f), z.rem_euclid(1i64 << f) as u64);
                if q < i32::MIN as i64 || q > i32::MAX as i64 {
                    return Err(Error::Msg(format!("layer {l} unit {j}: activation {q} overflows i32; increase the shift")));
                }
                qr.push((q, r));
                next.push(if last { q } else { q.max(0) });
            }
            layers.push(qr);
            a = next;
        }
        Ok(Trace { layers, output: a.iter().map(|&v| v as i32).collect() })
    }

    /// The model's output for `x` (integer semantics above).
    pub fn forward(&self, x: &[i32]) -> Result<Vec<i32>> {
        Ok(self.trace(x)?.output)
    }

    fn model_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (w, b) in self.weights.iter().zip(&self.biases) {
            w.iter().for_each(|v| out.extend_from_slice(&v.to_be_bytes()));
            b.iter().for_each(|v| out.extend_from_slice(&v.to_be_bytes()));
        }
        out
    }

    /// `SHA-256(salt || weights and biases of every layer, big-endian)`.
    pub fn commitment(&self, salt: &[u8; 32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(salt);
        h.update(self.model_bytes());
        h.finalize().into()
    }

    /// A fresh random salt and the matching commitment `(commitment, salt)`. Publish the commitment, keep the salt.
    pub fn commit(&self) -> ([u8; 32], [u8; 32]) {
        let salt = super::random_bytes::<32>();
        (self.commitment(&salt), salt)
    }
}

fn fe(v: i64) -> Scalar {
    if v >= 0 { Scalar::from(v as u64) } else { -Scalar::from(v.unsigned_abs()) }
}

/// `n` little-endian bits of `value`, each constrained boolean.
fn alloc_bits<CS: ConstraintSystem<Scalar>>(cs: &mut CS, name: &str, value: Option<u64>, n: usize) -> std::result::Result<Vec<AllocatedBit>, SynthesisError> {
    (0..n)
        .map(|k| AllocatedBit::alloc(cs.namespace(|| format!("{name} bit {k}")), value.map(|v| (v >> k) & 1 == 1)))
        .collect()
}

/// The two's-complement value of little-endian `bits` as a linear combination.
fn signed_lc(bits: &[AllocatedBit]) -> LinearCombination<Scalar> {
    let n = bits.len();
    let mut lc = LinearCombination::zero();
    let mut c = Scalar::ONE;
    for (k, b) in bits.iter().enumerate() {
        lc = if k == n - 1 { lc - (c, b.get_variable()) } else { lc + (c, b.get_variable()) };
        c = c.double();
    }
    lc
}

/// Pushes `bits` (little-endian) into the hash input most-significant bit first, i.e. as big-endian bytes.
fn push_be(hash_in: &mut Vec<Boolean>, bits: &[AllocatedBit]) {
    hash_in.extend(bits.iter().rev().cloned().map(Boolean::from));
}

struct MlpCircuit<'a> {
    shape: &'a MlpShape,
    model: Option<&'a QuantizedMlp>,
    trace: Option<&'a Trace>,
    salt: Option<[u8; 32]>,
    x: Option<&'a [i32]>,
}

impl Circuit<Scalar> for MlpCircuit<'_> {
    fn synthesize<CS: ConstraintSystem<Scalar>>(self, cs: &mut CS) -> std::result::Result<(), SynthesisError> {
        let d = &self.shape.dims;
        let f = self.shape.shift;
        let one = CS::one();
        // public input x
        let mut acts: Vec<(LinearCombination<Scalar>, Option<i64>)> = Vec::with_capacity(d[0]);
        for i in 0..d[0] {
            let v = self.x.map(|x| x[i] as i64);
            let var = cs.alloc_input(|| format!("x{i}"), || v.map(fe).ok_or(SynthesisError::AssignmentMissing))?;
            acts.push((LinearCombination::zero() + var, v));
        }
        // private salt, then the model, feed the commitment hash
        let mut hash_in = Vec::new();
        for (i, k) in (0..32).flat_map(|i| (0..8).rev().map(move |k| (i, k))) {
            let v = self.salt.map(|s| (s[i] >> k) & 1 == 1);
            hash_in.push(Boolean::from(AllocatedBit::alloc(cs.namespace(|| format!("salt {i}.{k}")), v)?));
        }
        for l in 0..d.len() - 1 {
            let (n_in, n_out, last) = (d[l], d[l + 1], l == d.len() - 2);
            let mut w_lcs = Vec::with_capacity(n_in * n_out);
            for idx in 0..n_in * n_out {
                let v = self.model.map(|m| m.weights[l][idx] as u16 as u64);
                let bits = alloc_bits(&mut cs.namespace(|| format!("w{l}.{idx}")), "w", v, WEIGHT_BITS)?;
                push_be(&mut hash_in, &bits);
                w_lcs.push((signed_lc(&bits), self.model.map(|m| m.weights[l][idx] as i64)));
            }
            let mut b_lcs = Vec::with_capacity(n_out);
            for j in 0..n_out {
                let v = self.model.map(|m| m.biases[l][j] as u32 as u64);
                let bits = alloc_bits(&mut cs.namespace(|| format!("b{l}.{j}")), "b", v, ACT_BITS)?;
                push_be(&mut hash_in, &bits);
                b_lcs.push(signed_lc(&bits));
            }
            let mut next = Vec::with_capacity(n_out);
            for j in 0..n_out {
                let mut z = b_lcs[j].clone();
                for i in 0..n_in {
                    let (w_lc, w_v) = &w_lcs[j * n_in + i];
                    let (a_lc, a_v) = &acts[i];
                    let pv = w_v.zip(*a_v).map(|(w, a)| fe(w * a));
                    let p = cs.alloc(|| format!("p{l}.{j}.{i}"), || pv.ok_or(SynthesisError::AssignmentMissing))?;
                    cs.enforce(|| format!("mul{l}.{j}.{i}"), |lc| lc + w_lc, |lc| lc + a_lc, |lc| lc + p);
                    z = z + p;
                }
                // z = q 2^f + r with r in [0, 2^f) and q + 2^31 in [0, 2^32): a unique floor division
                let qr = self.trace.map(|t| t.layers[l][j]);
                let r_bits = alloc_bits(&mut cs.namespace(|| format!("r{l}.{j}")), "r", qr.map(|(_, r)| r), f as usize)?;
                let u_bits = alloc_bits(
                    &mut cs.namespace(|| format!("q{l}.{j}")),
                    "q",
                    qr.map(|(q, _)| (q + (1i64 << (ACT_BITS - 1))) as u64),
                    ACT_BITS,
                )?;
                let mut q_lc = LinearCombination::zero() - (Scalar::from(1u64 << (ACT_BITS - 1)), one);
                let mut c = Scalar::ONE;
                for b in &u_bits {
                    q_lc = q_lc + (c, b.get_variable());
                    c = c.double();
                }
                let mut r_lc = LinearCombination::zero();
                let mut c = Scalar::ONE;
                for b in &r_bits {
                    r_lc = r_lc + (c, b.get_variable());
                    c = c.double();
                }
                let two_f = Scalar::from(1u64 << f);
                cs.enforce(
                    || format!("requant{l}.{j}"),
                    |lc| lc + &z - &r_lc,
                    |lc| lc + one,
                    |lc| lc + &scale(&q_lc, two_f),
                );
                let q_v = qr.map(|(q, _)| q);
                if last {
                    let y = cs.alloc_input(|| format!("y{j}"), || q_v.map(fe).ok_or(SynthesisError::AssignmentMissing))?;
                    cs.enforce(|| format!("out{j}"), |lc| lc + &q_lc, |lc| lc + one, |lc| lc + y);
                } else {
                    // relu: sign bit of q is the top bit of q + 2^31 (set iff q >= 0)
                    let a_v = q_v.map(|q| q.max(0));
                    let a: Variable = cs.alloc(|| format!("a{l}.{j}"), || a_v.map(fe).ok_or(SynthesisError::AssignmentMissing))?;
                    let sign = u_bits[ACT_BITS - 1].get_variable();
                    cs.enforce(|| format!("relu{l}.{j}"), |lc| lc + sign, |lc| lc + &q_lc, |lc| lc + a);
                    next.push((LinearCombination::zero() + a, a_v));
                }
            }
            acts = next;
        }
        let h = sha256(cs.namespace(|| "commitment"), &hash_in)?;
        multipack::pack_into_inputs(cs.namespace(|| "pack commitment"), &h)
    }
}

fn scale(lc: &LinearCombination<Scalar>, k: Scalar) -> LinearCombination<Scalar> {
    lc.as_ref().iter().fold(LinearCombination::zero(), |acc, (v, c)| acc + (*c * k, *v))
}

fn public_inputs(x: &[i32], y: &[i32], commitment: &[u8; 32]) -> Vec<Scalar> {
    let mut v: Vec<Scalar> = x.iter().chain(y).map(|&t| fe(t as i64)).collect();
    v.extend(multipack::compute_multipacking::<Scalar>(&multipack::bytes_to_bits(commitment)));
    v
}

fn io_err(e: std::io::Error) -> Error {
    Error::Msg(format!("malformed key or proof: {e}"))
}

/// Groth16 proving key for one [`MlpShape`].
pub struct ProvingKey {
    shape: MlpShape,
    params: groth16::Parameters<Bls12>,
}

/// Groth16 verifying key for one [`MlpShape`].
pub struct VerifyingKey {
    vk: groth16::VerifyingKey<Bls12>,
    pvk: groth16::PreparedVerifyingKey<Bls12>,
}

/// Trusted setup for `shape` (run by the verifier, see the module docs): `(proving key, verifying key)`.
pub fn setup(shape: &MlpShape) -> Result<(ProvingKey, VerifyingKey)> {
    let c = MlpCircuit { shape, model: None, trace: None, salt: None, x: None };
    let params = groth16::generate_random_parameters::<Bls12, _, _>(c, &mut os_rng())
        .map_err(|e| Error::Msg(format!("Groth16 setup failed: {e}")))?;
    let vk = VerifyingKey { pvk: groth16::prepare_verifying_key(&params.vk), vk: params.vk.clone() };
    Ok((ProvingKey { shape: shape.clone(), params }, vk))
}

/// Proves `y = model(x)` for the model behind `model.commitment(salt)`: `(y, proof bytes)`.
pub fn prove(pk: &ProvingKey, model: &QuantizedMlp, salt: &[u8; 32], x: &[i32]) -> Result<(Vec<i32>, Vec<u8>)> {
    if model.shape != pk.shape {
        return Err(Error::Msg("model shape does not match the proving key".into()));
    }
    let trace = model.trace(x)?;
    let c = MlpCircuit { shape: &pk.shape, model: Some(model), trace: Some(&trace), salt: Some(*salt), x: Some(x) };
    let proof = groth16::create_random_proof(c, &pk.params, &mut os_rng())
        .map_err(|e| Error::Msg(format!("Groth16 proving failed: {e}")))?;
    let mut bytes = Vec::with_capacity(192);
    proof.write(&mut bytes).map_err(io_err)?;
    Ok((trace.output, bytes))
}

impl VerifyingKey {
    /// `true` iff `proof` shows `y = M(x)` for the model `M` committed to by `commitment`.
    pub fn verify(&self, commitment: &[u8; 32], x: &[i32], y: &[i32], proof: &[u8]) -> Result<bool> {
        let proof = groth16::Proof::<Bls12>::read(proof).map_err(io_err)?;
        let inputs = public_inputs(x, y, commitment);
        if inputs.len() + 1 != self.vk.ic.len() {
            return Err(Error::Msg("input / output sizes do not match the verifying key".into()));
        }
        Ok(groth16::verify_proof(&self.pvk, &proof, &inputs).is_ok())
    }

    /// Serialised key (uncompressed points).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut b = Vec::new();
        self.vk.write(&mut b).map_err(io_err)?;
        Ok(b)
    }

    /// Parses [`Self::to_bytes`] output (points are checked to be on the curve and in the subgroup).
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let vk = groth16::VerifyingKey::<Bls12>::read(b).map_err(io_err)?;
        Ok(Self { pvk: groth16::prepare_verifying_key(&vk), vk })
    }
}

impl ProvingKey {
    /// The verifying key that belongs to this proving key.
    pub fn verifying_key(&self) -> VerifyingKey {
        VerifyingKey { pvk: groth16::prepare_verifying_key(&self.params.vk), vk: self.params.vk.clone() }
    }

    /// Serialised as `shift u32 | n u32 | n widths u32 | Groth16 parameters` (little-endian header).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut b = Vec::new();
        b.extend_from_slice(&self.shape.shift.to_le_bytes());
        b.extend_from_slice(&(self.shape.dims.len() as u32).to_le_bytes());
        self.shape.dims.iter().for_each(|&d| b.extend_from_slice(&(d as u32).to_le_bytes()));
        self.params.write(&mut b).map_err(io_err)?;
        Ok(b)
    }

    /// Parses [`Self::to_bytes`] output with full point validation.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let bad = || Error::Msg("malformed proving key".into());
        let u = |i: usize| -> Result<u32> { Ok(u32::from_le_bytes(b.get(i..i + 4).ok_or_else(bad)?.try_into().unwrap())) };
        let (shift, n) = (u(0)?, u(4)? as usize);
        if n > 64 {
            return Err(bad());
        }
        let dims = (0..n).map(|k| u(8 + 4 * k).map(|d| d as usize)).collect::<Result<Vec<_>>>()?;
        let shape = MlpShape::new(dims, shift)?;
        let params = groth16::Parameters::<Bls12>::read(&b[8 + 4 * n..], true).map_err(io_err)?;
        Ok(Self { shape, params })
    }

    /// The model shape this key proves.
    pub fn shape(&self) -> &MlpShape {
        &self.shape
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> QuantizedMlp {
        let shape = MlpShape::new(vec![3, 4, 2], 4).unwrap();
        let w1: Vec<i16> = vec![5, -3, 12, -7, 9, 1, 30, -32768, 4, -1, 0, 32767];
        let w2: Vec<i16> = vec![3, -2, 1, 6, -4, 8, 2, -5];
        QuantizedMlp::new(shape, vec![w1, w2], vec![vec![10, -20, 3, i32::MIN / 4], vec![-7, 100]]).unwrap()
    }

    #[test]
    fn prove_and_verify_and_reject_forgeries() {
        let m = model();
        let (pk, vk) = setup(&m.shape).unwrap();
        let (commitment, salt) = m.commit();
        let x = [17, -40, 3];
        let (y, proof) = prove(&pk, &m, &salt, &x).unwrap();
        assert_eq!(y, m.forward(&x).unwrap());
        assert!(vk.verify(&commitment, &x, &y, &proof).unwrap());
        // a wrong output, input, or commitment is rejected
        let mut y2 = y.clone();
        y2[0] += 1;
        assert!(!vk.verify(&commitment, &x, &y2, &proof).unwrap());
        assert!(!vk.verify(&commitment, &[18, -40, 3], &y, &proof).unwrap());
        let mut other = m.clone();
        other.weights[0][0] += 1;
        assert!(!vk.verify(&other.commitment(&salt), &x, &y, &proof).unwrap());
        // a different model cannot prove against the original commitment
        let (y3, p3) = prove(&pk, &other, &salt, &x).unwrap();
        assert!(!vk.verify(&commitment, &x, &y3, &p3).unwrap());
        // keys survive serialisation
        let vk2 = VerifyingKey::from_bytes(&vk.to_bytes().unwrap()).unwrap();
        assert!(vk2.verify(&commitment, &x, &y, &proof).unwrap());
        let pk2 = ProvingKey::from_bytes(&pk.to_bytes().unwrap()).unwrap();
        let (_, p4) = prove(&pk2, &m, &salt, &x).unwrap();
        assert!(vk.verify(&commitment, &x, &y, &p4).unwrap());
        assert!(vk.verify(&commitment, &x[..2], &y, &proof).is_err());
    }

    fn satisfied(m: &QuantizedMlp, t: &Trace, salt: [u8; 32], x: &[i32]) -> (bool, usize) {
        let mut cs = bellman::gadgets::test::TestConstraintSystem::<Scalar>::new();
        MlpCircuit { shape: &m.shape, model: Some(m), trace: Some(t), salt: Some(salt), x: Some(x) }.synthesize(&mut cs).unwrap();
        (cs.is_satisfied(), cs.num_constraints())
    }

    #[test]
    fn cheating_witnesses_do_not_satisfy_the_circuit() {
        let m = model();
        let x = [17, -40, 3];
        let salt = [9u8; 32];
        let honest = m.trace(&x).unwrap();
        let (ok, n) = satisfied(&m, &honest, salt, &x);
        assert!(ok && n > 1000, "honest witness must satisfy ({n} constraints)");
        // claim a different output: q + 1 with r - 2^shift (out of range, wraps to a huge u64)
        let mut t = m.trace(&x).unwrap();
        let (q, r) = t.layers[1][0];
        t.layers[1][0] = (q + 1, r.wrapping_sub(1 << m.shape.shift));
        assert!(!satisfied(&m, &t, salt, &x).0);
        // skip the relu on a negative hidden unit
        let mut t = m.trace(&x).unwrap();
        let j = (0..4).find(|&j| t.layers[0][j].0 < 0).expect("test model has a negative hidden unit");
        t.layers[0][j].0 = -t.layers[0][j].0;
        assert!(!satisfied(&m, &t, salt, &x).0);
    }

    #[test]
    fn integer_semantics_and_overflow() {
        let m = model();
        // hand-computed: z = W1 x + b1, q = floor(z / 16), relu, then layer 2
        let x = [1, 2, 3];
        let h: Vec<i64> = (0..4)
            .map(|j| {
                let z: i64 = (0..3).map(|i| m.weights[0][j * 3 + i] as i64 * x[i] as i64).sum::<i64>() + m.biases[0][j] as i64;
                z.div_euclid(16).max(0)
            })
            .collect();
        let y: Vec<i32> = (0..2)
            .map(|j| ((0..4).map(|i| m.weights[1][j * 4 + i] as i64 * h[i]).sum::<i64>() + m.biases[1][j] as i64).div_euclid(16) as i32)
            .collect();
        assert_eq!(m.forward(&x).unwrap(), y);
        assert!(m.forward(&[i32::MAX, i32::MAX, 0]).is_err()); // activation overflow is an error, not a wrap
        assert!(MlpShape::new(vec![3], 4).is_err() && MlpShape::new(vec![3, 2], 33).is_err());
    }
}
