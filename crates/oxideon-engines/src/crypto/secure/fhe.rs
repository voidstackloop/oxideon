//! Fully homomorphic encryption on Zama's `tfhe-rs`: encrypted 64-bit signed integers and encrypted linear-model
//! inference with plaintext weights.
//!
//! ```ignore
//! let (client, server) = fhe::keygen();                         // client keeps `client`, ships `server` (public)
//! let ct = client.encrypt(&[3, -5])?;                           // client -> server
//! let ct = server.linear(&ct, &[2, 1, -1, 4], &[1, -2], 2)?;    // server: y = W x + b, never sees x or y
//! let ct = server.relu(&ct)?;
//! assert_eq!(client.decrypt(&ct)?, vec![2, 0]);                 // server -> client
//! ```
//!
//! Arithmetic is exact modulo 2^64 (it wraps like `i64::wrapping_*`). Parameters are tfhe-rs defaults
//! (128-bit security, failure probability <= 2^-128). Ciphertexts received from another party are deserialized
//! with tfhe's size limit and parameter-conformance checks.
//!
//! Licensing: tfhe-rs is BSD-3-Clause-Clear; Zama holds patents on TFHE and requires a patent license for
//! commercial use. Check before shipping this feature in a commercial product.

use crate::error::{Error, Result};
use tfhe::prelude::*;
use tfhe::safe_serialization::{safe_deserialize, safe_deserialize_conformant, safe_serialize};
use tfhe::{generate_keys, set_server_key, ClientKey, ConfigBuilder, FheInt64, FheInt64ConformanceParams, ServerKey};

const KEY_LIMIT: u64 = 1 << 31;
const CT_LIMIT: u64 = 1 << 22;
const MAX_VALUES: usize = 1 << 16;

/// The secret key: encrypts and decrypts. Never leaves the data owner.
pub struct FheClientKey(ClientKey);

/// The evaluation key: computes on ciphertexts, cannot decrypt. Safe to hand to the server.
#[derive(Clone)]
pub struct FheServerKey(ServerKey);

/// A fresh key pair `(client key, server key)` (tfhe seeds its CSPRNG from the OS).
pub fn keygen() -> (FheClientKey, FheServerKey) {
    let (ck, sk) = generate_keys(ConfigBuilder::default().build());
    (FheClientKey(ck), FheServerKey(sk))
}

fn ser_err<E: std::fmt::Display>(e: E) -> Error {
    Error::Msg(format!("FHE serialization failed: {e}"))
}

fn pack(cts: &[FheInt64]) -> Result<Vec<u8>> {
    let mut out = (cts.len() as u32).to_le_bytes().to_vec();
    for ct in cts {
        let mut b = Vec::new();
        safe_serialize(ct, &mut b, CT_LIMIT).map_err(ser_err)?;
        out.extend_from_slice(&(b.len() as u64).to_le_bytes());
        out.extend_from_slice(&b);
    }
    Ok(out)
}

/// Splits [`pack`] output into the serialized ciphertexts.
fn frames(b: &[u8]) -> Result<Vec<&[u8]>> {
    let bad = || Error::Msg("malformed ciphertext list".into());
    let n = u32::from_le_bytes(b.get(..4).ok_or_else(bad)?.try_into().unwrap()) as usize;
    if n == 0 || n > MAX_VALUES {
        return Err(bad());
    }
    let (mut at, mut out) = (4, Vec::with_capacity(n));
    for _ in 0..n {
        let len = u64::from_le_bytes(b.get(at..at + 8).ok_or_else(bad)?.try_into().unwrap()) as usize;
        out.push(b.get(at + 8..at + 8 + len).ok_or_else(bad)?);
        at += 8 + len;
    }
    if at != b.len() {
        return Err(bad());
    }
    Ok(out)
}

impl FheClientKey {
    /// Encrypts `values` (1..=65536 of them) as a ciphertext list.
    pub fn encrypt(&self, values: &[i64]) -> Result<Vec<u8>> {
        if values.is_empty() || values.len() > MAX_VALUES {
            return Err(Error::Msg(format!("encrypt 1..={MAX_VALUES} values")));
        }
        let cts: Vec<FheInt64> = values.iter().map(|&v| FheInt64::encrypt(v, &self.0)).collect();
        pack(&cts)
    }

    /// Decrypts a ciphertext list.
    pub fn decrypt(&self, ciphertexts: &[u8]) -> Result<Vec<i64>> {
        frames(ciphertexts)?
            .into_iter()
            .map(|f| safe_deserialize::<FheInt64>(f, CT_LIMIT).map_err(ser_err).map(|ct| ct.decrypt(&self.0)))
            .collect()
    }

    /// Serialized secret key (protect it like any private key).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut b = Vec::new();
        safe_serialize(&self.0, &mut b, KEY_LIMIT).map_err(ser_err)?;
        Ok(b)
    }

    /// Parses [`Self::to_bytes`] output.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        safe_deserialize(b, KEY_LIMIT).map(Self).map_err(ser_err)
    }
}

impl FheServerKey {
    fn read(&self, ciphertexts: &[u8]) -> Result<Vec<FheInt64>> {
        let params = FheInt64ConformanceParams::from(&self.0);
        frames(ciphertexts)?
            .into_iter()
            .map(|f| safe_deserialize_conformant::<FheInt64>(f, CT_LIMIT, &params).map_err(ser_err))
            .collect()
    }

    /// Encrypted `y = W x + b` for an encrypted `x` of length `in = weights.len() / out_dim` and plaintext,
    /// row-major `weights` `[out_dim][in]` and `bias` `[out_dim]`.
    pub fn linear(&self, x: &[u8], weights: &[i64], bias: &[i64], out_dim: usize) -> Result<Vec<u8>> {
        let x = self.read(x)?;
        if out_dim == 0 || bias.len() != out_dim || weights.len() != out_dim * x.len() {
            return Err(Error::Msg(format!(
                "linear: need {out_dim} biases and {out_dim} x {} weights, got {} and {}",
                x.len(),
                bias.len(),
                weights.len()
            )));
        }
        set_server_key(self.0.clone());
        let y: Vec<FheInt64> = (0..out_dim)
            .map(|j| {
                let row = &weights[j * x.len()..(j + 1) * x.len()];
                row.iter().zip(&x).filter(|(w, _)| **w != 0).fold(FheInt64::encrypt_trivial(bias[j]), |acc, (&w, xi)| acc + xi * w)
            })
            .collect();
        pack(&y)
    }

    /// Encrypted elementwise `max(x, 0)`.
    pub fn relu(&self, x: &[u8]) -> Result<Vec<u8>> {
        let x = self.read(x)?;
        set_server_key(self.0.clone());
        pack(&x.iter().map(|c| c.max(0i64)).collect::<Vec<_>>())
    }

    /// Encrypted elementwise `x + y`.
    pub fn add(&self, x: &[u8], y: &[u8]) -> Result<Vec<u8>> {
        let (x, y) = (self.read(x)?, self.read(y)?);
        if x.len() != y.len() {
            return Err(Error::Msg("add: ciphertext lists differ in length".into()));
        }
        set_server_key(self.0.clone());
        pack(&x.iter().zip(&y).map(|(a, b)| a + b).collect::<Vec<_>>())
    }

    /// Serialized evaluation key.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut b = Vec::new();
        safe_serialize(&self.0, &mut b, KEY_LIMIT).map_err(ser_err)?;
        Ok(b)
    }

    /// Parses [`Self::to_bytes`] output.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        safe_deserialize(b, KEY_LIMIT).map(Self).map_err(ser_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_linear_relu_add_round_trip() {
        let (client, server) = keygen();
        let ct = client.encrypt(&[3, -5]).unwrap();
        assert_eq!(client.decrypt(&ct).unwrap(), vec![3, -5]);
        let y = server.linear(&ct, &[2, 1, -1, 4], &[1, -2], 2).unwrap();
        assert_eq!(client.decrypt(&y).unwrap(), vec![2, -25]);
        let r = server.relu(&y).unwrap();
        assert_eq!(client.decrypt(&r).unwrap(), vec![2, 0]);
        assert_eq!(client.decrypt(&server.add(&r, &y).unwrap()).unwrap(), vec![4, -25]);
        // encryption is randomized, and malformed input is rejected rather than panicking
        assert_ne!(client.encrypt(&[3]).unwrap(), client.encrypt(&[3]).unwrap());
        assert!(server.linear(&ct, &[1, 2, 3], &[0], 1).is_err());
        assert!(server.relu(&ct[..ct.len() - 1]).is_err());
        assert!(client.decrypt(&[0, 0, 0, 0]).is_err());
    }
}
