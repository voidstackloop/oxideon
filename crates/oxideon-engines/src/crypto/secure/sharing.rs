//! Feldman verifiable secret sharing (`vsss-rs`) over the BLS12-381 scalar field, with commitments in G1.
//!
//! [`split`] shares any byte string (e.g. a 32-byte AES key) as `n` shares with threshold `t`: any `t` shares
//! reconstruct it, fewer reveal nothing about it beyond its length. The returned [`FeldmanCommitments`] are public
//! and let every holder check their share ([`FeldmanCommitments::verify`]) so a cheating dealer is caught.
//! Note that Feldman commitments reveal `g^secret`, so the secret must have enough entropy (a key, not a PIN).
//!
//! Byte strings are cut into 31-byte chunks (each below the field modulus) and every chunk is shared with the same
//! participant ids 1..=n.

use super::os_rng;
use crate::error::{Error, Result};
use bls12_381::{G1Projective, Scalar};
use ff::{Field, PrimeField};
use group::GroupEncoding;
use vsss_rs::{
    feldman, DefaultShare, IdentifierPrimeField, ParticipantIdGenerator, ReadableShareSet, ShareVerifierGroup,
};
use zeroize::{Zeroize, Zeroizing};

type Fe = IdentifierPrimeField<Scalar>;
type VShare = DefaultShare<Fe, Fe>;
type Verifier = ShareVerifierGroup<G1Projective>;

const CHUNK: usize = 31;
/// Largest secret [`split`] accepts, in bytes.
pub const MAX_SECRET_LEN: usize = 1 << 16;

/// One participant's share: id `1..=n`, threshold, secret length, and one field element per 31-byte chunk.
#[derive(Clone, PartialEq, Eq)]
pub struct FeldmanShare {
    /// Participant id (`1..=n`).
    pub id: u16,
    /// Shares needed to reconstruct.
    pub threshold: u16,
    /// Length of the shared secret in bytes.
    pub secret_len: u32,
    values: Vec<[u8; 32]>,
}

impl Drop for FeldmanShare {
    fn drop(&mut self) {
        self.values.zeroize();
    }
}

impl std::fmt::Debug for FeldmanShare {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FeldmanShare {{ id: {}, threshold: {}, secret_len: {}, .. }}", self.id, self.threshold, self.secret_len)
    }
}

/// Public Feldman commitments: `threshold` G1 points (48-byte compressed) per chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeldmanCommitments {
    /// Shares needed to reconstruct.
    pub threshold: u16,
    /// Length of the shared secret in bytes.
    pub secret_len: u32,
    points: Vec<Vec<G1Projective>>,
}

fn scalar(bytes: &[u8; 32]) -> Result<Scalar> {
    Option::from(Scalar::from_repr(*bytes)).ok_or_else(|| Error::Msg("share value is not a canonical field element".into()))
}

fn n_chunks(len: usize) -> usize {
    len.div_ceil(CHUNK).max(1)
}

/// Splits `secret` into `n` shares, any `threshold` of which reconstruct it (`2 <= threshold <= n <= 65535`).
pub fn split(secret: &[u8], threshold: usize, n: usize) -> Result<(Vec<FeldmanShare>, FeldmanCommitments)> {
    if !(2..=n).contains(&threshold) || n > u16::MAX as usize {
        return Err(Error::Msg(format!("need 2 <= threshold <= n <= 65535, got threshold {threshold}, n {n}")));
    }
    if secret.is_empty() || secret.len() > MAX_SECRET_LEN {
        return Err(Error::Msg(format!("secret must be 1..={MAX_SECRET_LEN} bytes")));
    }
    let ids = [ParticipantIdGenerator::Sequential {
        start: IdentifierPrimeField(Scalar::ONE),
        increment: IdentifierPrimeField(Scalar::ONE),
        count: n,
    }];
    let mut values = vec![Vec::with_capacity(n_chunks(secret.len())); n];
    let mut points = Vec::new();
    for chunk in secret.chunks(CHUNK) {
        let mut repr = Zeroizing::new([0u8; 32]);
        repr[..chunk.len()].copy_from_slice(chunk);
        let s = IdentifierPrimeField(scalar(&repr)?); // 31 bytes < modulus, so always canonical
        let (shares, verifiers) = feldman::split_secret_with_participant_generators::<VShare, Verifier>(
            threshold, n, &s, None, os_rng(), &ids,
        )
        .map_err(|e| Error::Msg(format!("Feldman split failed: {e:?}")))?;
        for (i, sh) in shares.iter().enumerate() {
            debug_assert_eq!(sh.identifier.0, Scalar::from(i as u64 + 1));
            values[i].push(sh.value.0.to_repr());
        }
        // verifiers[0] is the generator, the rest are the coefficient commitments
        points.push(verifiers.iter().map(|v| v.0).collect());
    }
    let (t, len) = (threshold as u16, secret.len() as u32);
    let shares = values
        .into_iter()
        .enumerate()
        .map(|(i, values)| FeldmanShare { id: i as u16 + 1, threshold: t, secret_len: len, values })
        .collect();
    Ok((shares, FeldmanCommitments { threshold: t, secret_len: len, points }))
}

impl FeldmanShare {
    fn vshare(&self, chunk: usize) -> Result<VShare> {
        Ok(DefaultShare {
            identifier: IdentifierPrimeField(Scalar::from(self.id as u64)),
            value: IdentifierPrimeField(scalar(&self.values[chunk])?),
        })
    }

    /// Serialises as `id u16 | threshold u16 | secret_len u32 | 32 bytes per chunk` (little-endian).
    pub fn to_bytes(&self) -> Zeroizing<Vec<u8>> {
        let mut out = Zeroizing::new(Vec::with_capacity(8 + 32 * self.values.len()));
        out.extend_from_slice(&self.id.to_le_bytes());
        out.extend_from_slice(&self.threshold.to_le_bytes());
        out.extend_from_slice(&self.secret_len.to_le_bytes());
        for v in &self.values {
            out.extend_from_slice(v);
        }
        out
    }

    /// Parses [`Self::to_bytes`] output, rejecting malformed shares.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let bad = || Error::Msg("malformed Feldman share".into());
        if b.len() < 8 {
            return Err(bad());
        }
        let id = u16::from_le_bytes([b[0], b[1]]);
        let threshold = u16::from_le_bytes([b[2], b[3]]);
        let secret_len = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let k = n_chunks(secret_len as usize);
        if id == 0 || threshold < 2 || secret_len == 0 || secret_len as usize > MAX_SECRET_LEN || b.len() != 8 + 32 * k {
            return Err(bad());
        }
        let values: Vec<[u8; 32]> = b[8..].chunks(32).map(|c| c.try_into().unwrap()).collect();
        for v in &values {
            scalar(v)?;
        }
        Ok(Self { id, threshold, secret_len, values })
    }
}

impl FeldmanCommitments {
    /// `Ok(())` when `share` is consistent with these commitments (the dealer did not cheat this participant).
    pub fn verify(&self, share: &FeldmanShare) -> Result<()> {
        if share.threshold != self.threshold || share.secret_len != self.secret_len || share.values.len() != self.points.len() {
            return Err(Error::Msg("share does not belong to this sharing".into()));
        }
        for (c, pts) in self.points.iter().enumerate() {
            if pts.first() != Some(&G1Projective::generator()) {
                return Err(Error::Msg("commitments use a non-standard generator".into()));
            }
            let v: Vec<Verifier> = pts.iter().map(|&p| vsss_rs::ValueGroup(p)).collect();
            vsss_rs::FeldmanVerifierSet::<VShare, Verifier>::verify_share(&v, &share.vshare(c)?)
                .map_err(|_| Error::Msg(format!("share {} failed Feldman verification", share.id)))?;
        }
        Ok(())
    }

    /// Serialises as `threshold u16 | secret_len u32 | (threshold + 1) compressed G1 points per chunk`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.threshold.to_le_bytes());
        out.extend_from_slice(&self.secret_len.to_le_bytes());
        for p in self.points.iter().flatten() {
            out.extend_from_slice(p.to_bytes().as_ref());
        }
        out
    }

    /// Parses [`Self::to_bytes`] output; every point must be a valid compressed G1 point in the prime-order subgroup.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let bad = || Error::Msg("malformed Feldman commitments".into());
        if b.len() < 6 {
            return Err(bad());
        }
        let threshold = u16::from_le_bytes([b[0], b[1]]);
        let secret_len = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let per = threshold as usize + 1;
        let k = n_chunks(secret_len as usize);
        if threshold < 2 || secret_len == 0 || secret_len as usize > MAX_SECRET_LEN || b.len() != 6 + 48 * per * k {
            return Err(bad());
        }
        let pts: Vec<G1Projective> = b[6..]
            .chunks(48)
            .map(|c| {
                let mut r = <G1Projective as GroupEncoding>::Repr::default();
                r.as_mut().copy_from_slice(c);
                Option::from(G1Projective::from_bytes(&r)).ok_or_else(bad)
            })
            .collect::<Result<_>>()?;
        Ok(Self { threshold, secret_len, points: pts.chunks(per).map(<[_]>::to_vec).collect() })
    }
}

/// Reconstructs the secret from at least `threshold` distinct shares of one sharing. Pass `commitments` to verify
/// every share first (recommended: a corrupted share otherwise yields a wrong secret silently).
pub fn combine(shares: &[FeldmanShare], commitments: Option<&FeldmanCommitments>) -> Result<Zeroizing<Vec<u8>>> {
    let first = shares.first().ok_or_else(|| Error::Msg("no shares".into()))?;
    if shares.iter().any(|s| s.threshold != first.threshold || s.secret_len != first.secret_len || s.values.len() != first.values.len()) {
        return Err(Error::Msg("shares come from different sharings".into()));
    }
    if shares.len() < first.threshold as usize {
        return Err(Error::Msg(format!("need {} shares, got {}", first.threshold, shares.len())));
    }
    if let Some(c) = commitments {
        for s in shares {
            c.verify(s)?;
        }
    }
    let mut out = Zeroizing::new(Vec::with_capacity(first.secret_len as usize));
    for c in 0..first.values.len() {
        let set: Vec<VShare> = shares.iter().map(|s| s.vshare(c)).collect::<Result<_>>()?;
        let s = set.combine().map_err(|e| Error::Msg(format!("share combination failed: {e:?}")))?;
        let repr = Zeroizing::new(s.0.to_repr());
        let take = CHUNK.min(first.secret_len as usize - c * CHUNK);
        if repr[take..].iter().any(|&b| b != 0) {
            return Err(Error::Msg("shares are inconsistent (reconstructed chunk out of range)".into()));
        }
        out.extend_from_slice(&repr[..take]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_verify_combine_round_trip() {
        let secret: Vec<u8> = (0..100u8).collect(); // 4 chunks
        let (shares, comm) = split(&secret, 3, 5).unwrap();
        assert_eq!(shares.len(), 5);
        for s in &shares {
            comm.verify(s).unwrap();
        }
        let pick = [shares[4].clone(), shares[0].clone(), shares[2].clone()];
        assert_eq!(*combine(&pick, Some(&comm)).unwrap(), secret);
        assert!(combine(&shares[..2], Some(&comm)).is_err()); // below threshold
        // serialisation round trips
        let s2 = FeldmanShare::from_bytes(&shares[1].to_bytes()).unwrap();
        assert!(s2 == shares[1]);
        let c2 = FeldmanCommitments::from_bytes(&comm.to_bytes()).unwrap();
        assert_eq!(c2, comm);
        c2.verify(&s2).unwrap();
    }

    #[test]
    fn tampered_share_is_caught_and_sharings_are_randomised() {
        let secret = [7u8; 32];
        let (shares, comm) = split(&secret, 2, 3).unwrap();
        let mut bytes = shares[0].to_bytes();
        bytes[8] ^= 1;
        let bad = FeldmanShare::from_bytes(&bytes).unwrap();
        assert!(comm.verify(&bad).is_err());
        assert!(combine(&[bad, shares[1].clone()], Some(&comm)).is_err());
        let (again, _) = split(&secret, 2, 3).unwrap();
        assert!(again[0] != shares[0]); // fresh random polynomial each time
        assert!(split(&secret, 1, 3).is_err() && split(&secret, 4, 3).is_err() && split(&[], 2, 3).is_err());
        assert!(FeldmanCommitments::from_bytes(&[0u8; 7]).is_err());
    }
}
