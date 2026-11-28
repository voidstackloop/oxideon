//! Production cryptography: thin, misuse-resistant wrappers over vetted crates. Nothing here implements a primitive.
//!
//! | module | scheme | backend |
//! |---|---|---|
//! | [`kem`] | ML-KEM-512/768/1024 (FIPS 203) key encapsulation | `libcrux-ml-kem` (Cryspen, formally verified) |
//! | [`sharing`] | Feldman verifiable secret sharing over the BLS12-381 scalar field | `vsss-rs` + `bls12_381` (zkcrypto) |
//! | [`zk`] | Groth16 zk-SNARK proofs of quantized MLP inference against a committed model | `bellman` + `groth16` + `bls12_381` (zkcrypto, as in Zcash) |
//! | [`fhe`] | TFHE encrypted integer arithmetic and linear-model inference | `tfhe` (Zama tfhe-rs) |
//!
//! All randomness comes from the operating system CSPRNG (`getrandom`); secret material is zeroized on drop.
//! The wrappers have not been independently audited (the backends have their own audit and verification
//! status); review them before relying on them for high-value secrets.

#[cfg(feature = "secure-crypto")]
pub mod kem;
#[cfg(feature = "secure-crypto")]
pub mod sharing;
#[cfg(feature = "secure-crypto")]
pub mod zk;

#[cfg(feature = "fhe")]
pub mod fhe;

/// `N` bytes from the operating system CSPRNG. Panics only if the OS has no working entropy source.
#[cfg(feature = "secure-crypto")]
pub(crate) fn random_bytes<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    getrandom::fill(&mut b).expect("operating system CSPRNG unavailable");
    b
}

/// The OS CSPRNG as a `rand_core` 0.10 `CryptoRng`.
#[cfg(feature = "secure-crypto")]
pub(crate) fn os_rng() -> rand_core::UnwrapErr<getrandom::SysRng> {
    rand_core::UnwrapErr(getrandom::SysRng)
}
