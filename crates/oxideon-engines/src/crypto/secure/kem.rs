//! ML-KEM (FIPS 203) key encapsulation on `libcrux-ml-kem`.
//!
//! ```ignore
//! let (pk, sk) = kem::keygen(MlKemLevel::MlKem768);
//! let (ct, shared_sender) = kem::encapsulate(MlKemLevel::MlKem768, &pk)?;   // sender
//! let shared_receiver = kem::decapsulate(MlKemLevel::MlKem768, &sk, &ct)?;   // receiver
//! assert_eq!(*shared_sender, *shared_receiver);
//! ```
//! The 32-byte shared secret is a key for a symmetric AEAD (or a KDF input), not a message.
//! Decapsulation of a tampered ciphertext does not fail: by design (implicit rejection) it returns an unrelated
//! pseudorandom secret, so the AEAD layer is what detects tampering.

use super::random_bytes;
use crate::error::{Error, Result};
use libcrux_ml_kem::{
    mlkem512, mlkem768, mlkem1024, MlKemCiphertext, MlKemPrivateKey, MlKemPublicKey, KEY_GENERATION_SEED_SIZE,
    SHARED_SECRET_SIZE,
};
use zeroize::Zeroizing;

/// ML-KEM parameter set. `MlKem768` (NIST category 3) is the recommended default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlKemLevel {
    /// NIST security category 1.
    MlKem512,
    /// NIST security category 3 (recommended).
    MlKem768,
    /// NIST security category 5.
    MlKem1024,
}

impl MlKemLevel {
    /// Parses `512`, `768` or `1024`.
    pub fn from_bits(bits: usize) -> Result<Self> {
        match bits {
            512 => Ok(Self::MlKem512),
            768 => Ok(Self::MlKem768),
            1024 => Ok(Self::MlKem1024),
            _ => Err(Error::Msg(format!("ML-KEM level must be 512, 768 or 1024, got {bits}"))),
        }
    }

    /// `(public key, secret key, ciphertext)` sizes in bytes.
    pub fn sizes(self) -> (usize, usize, usize) {
        match self {
            Self::MlKem512 => (800, 1632, 768),
            Self::MlKem768 => (1184, 2400, 1088),
            Self::MlKem1024 => (1568, 3168, 1568),
        }
    }
}

fn arr<const N: usize>(what: &str, b: &[u8]) -> Result<[u8; N]> {
    b.try_into().map_err(|_| Error::Msg(format!("{what} must be {N} bytes, got {}", b.len())))
}

macro_rules! per_level {
    ($level:expr, $m:ident => $body:expr) => {
        match $level {
            MlKemLevel::MlKem512 => { use mlkem512 as $m; $body }
            MlKemLevel::MlKem768 => { use mlkem768 as $m; $body }
            MlKemLevel::MlKem1024 => { use mlkem1024 as $m; $body }
        }
    };
}

/// Fresh key pair `(public key, secret key)` from the OS CSPRNG.
pub fn keygen(level: MlKemLevel) -> (Vec<u8>, Zeroizing<Vec<u8>>) {
    let seed = Zeroizing::new(random_bytes::<KEY_GENERATION_SEED_SIZE>());
    per_level!(level, m => {
        let kp = m::generate_key_pair(*seed);
        (kp.pk().to_vec(), Zeroizing::new(kp.sk().to_vec()))
    })
}

/// Encapsulates a fresh shared secret to `public_key`: `(ciphertext, shared secret)`. The public key is
/// validated (FIPS 203 modulus check) first.
pub fn encapsulate(level: MlKemLevel, public_key: &[u8]) -> Result<(Vec<u8>, Zeroizing<[u8; SHARED_SECRET_SIZE]>)> {
    let r = Zeroizing::new(random_bytes::<SHARED_SECRET_SIZE>());
    per_level!(level, m => {
        let pk = MlKemPublicKey::from(arr("public key", public_key)?);
        if !m::validate_public_key(&pk) {
            return Err(Error::Msg("invalid ML-KEM public key".into()));
        }
        let (ct, ss) = m::encapsulate(&pk, *r);
        Ok((ct.as_slice().to_vec(), Zeroizing::new(ss)))
    })
}

/// Recovers the shared secret from `ciphertext` with `secret_key`.
pub fn decapsulate(level: MlKemLevel, secret_key: &[u8], ciphertext: &[u8]) -> Result<Zeroizing<[u8; SHARED_SECRET_SIZE]>> {
    per_level!(level, m => {
        let sk = MlKemPrivateKey::from(arr("secret key", secret_key)?);
        let ct = MlKemCiphertext::from(arr("ciphertext", ciphertext)?);
        if !m::validate_private_key(&sk, &ct) {
            return Err(Error::Msg("invalid ML-KEM secret key".into()));
        }
        Ok(Zeroizing::new(m::decapsulate(&sk, &ct)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_levels_and_sizes() {
        for level in [MlKemLevel::MlKem512, MlKemLevel::MlKem768, MlKemLevel::MlKem1024] {
            let (pk, sk) = keygen(level);
            let (ct, a) = encapsulate(level, &pk).unwrap();
            assert_eq!((pk.len(), sk.len(), ct.len()), level.sizes());
            assert_eq!(*a, *decapsulate(level, &sk, &ct).unwrap());
            // fresh randomness every call
            let (ct2, b) = encapsulate(level, &pk).unwrap();
            assert_ne!(ct, ct2);
            assert_ne!(*a, *b);
        }
    }

    #[test]
    fn tampering_and_bad_inputs() {
        let l = MlKemLevel::MlKem768;
        let (pk, sk) = keygen(l);
        let (mut ct, a) = encapsulate(l, &pk).unwrap();
        ct[5] ^= 1;
        assert_ne!(*a, *decapsulate(l, &sk, &ct).unwrap()); // implicit rejection: unrelated secret
        assert!(encapsulate(l, &pk[..10]).is_err());
        assert!(encapsulate(l, &[0xff; 1184]).is_err()); // coefficients >= q fail the modulus check
        assert!(decapsulate(l, &sk[..10], &ct).is_err());
        let (other_pk, _) = keygen(l);
        assert_ne!(pk, other_pk);
    }
}
