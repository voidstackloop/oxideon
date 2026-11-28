//! Masser-Oesterlé $abc$-Conjecture, Radical $\operatorname{rad}(abc)$ & Szpiro's Discriminant-Conductor Ratio.
//!
//! ### 1. Masser-Oesterlé $abc$-Quality $q(a, b, c)$
//! For coprime positive integers $a + b = c$ ($\gcd(a, b) = 1$), let $\operatorname{rad}(n) = \prod_{p \mid n} p$ be the
//! squarefree radical. The $abc$-quality is defined as:
//! $$q(a, b, c) = \frac{\ln c}{\ln \operatorname{rad}(a b c)}$$
//! The $abc$-Conjecture asserts that for every $\epsilon > 0$, only finitely many coprime triples satisfy $q(a, b, c) > 1 + \epsilon$.

use crate::error::{Error, Result};

/// Masser-Oesterlé $abc$-Conjecture Quality & Squarefree Radical Engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct AbcSzpiroArakelovEngine;

impl AbcSzpiroArakelovEngine {
    /// Creates a new $abc$-Szpiro-Arakelov engine.
    pub fn new() -> Self {
        Self
    }

    /// Computes the squarefree radical $\operatorname{rad}(n) = \prod_{p \mid n} p$ for $n \ge 1$ (`rad(0) = 1` by
    /// convention). Uses Miller-Rabin + Pollard rho, so it is fast for every `u64`.
    pub fn squarefree_radical(n: u64) -> u64 {
        if n <= 1 {
            return 1;
        }
        let mut f = crate::numtheory::factorize(n).expect("n >= 2");
        f.dedup();
        f.iter().product() // rad(n) <= n, so this cannot overflow
    }

    /// Evaluates the $abc$-quality $q(a, b, c) = rac{\ln c}{\ln \operatorname{rad}(a b c)}$ for $a + b = c$.
    /// `rad(abc)` is accumulated in log space over the distinct primes of `a`, `b` and `c`, so the product `abc`
    /// (up to 192 bits) is never formed. `a + b` must fit in `u64`.
    pub fn abc_quality(a: u64, b: u64) -> Result<f64> {
        if a == 0 || b == 0 {
            return Err(Error::Msg("a and b must be >= 1".to_string()));
        }
        let gcd = |mut x: u64, mut y: u64| { while y != 0 { (x, y) = (y, x % y); } x };
        if gcd(a, b) != 1 {
            return Err(Error::Msg(format!("abc triples need coprime a and b, got gcd({a}, {b}) > 1")));
        }
        let c = a.checked_add(b).ok_or_else(|| Error::Msg("a + b overflows u64".to_string()))?;
        let mut primes = Vec::new();
        for n in [a, b, c] {
            primes.extend(crate::numtheory::factorize(n)?);
        }
        primes.sort_unstable();
        primes.dedup();
        let ln_rad: f64 = primes.iter().map(|&p| (p as f64).ln()).sum();
        if ln_rad == 0.0 {
            return Err(Error::Msg("rad(abc) = 1: the quality is undefined".to_string()));
        }
        Ok((c as f64).ln() / ln_rad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abc_quality_known_triples_and_huge_inputs() {
        // 1 + 8 = 9: rad(72) = 6, q = ln 9 / ln 6
        assert!((AbcSzpiroArakelovEngine::abc_quality(1, 8).unwrap() - 9f64.ln() / 6f64.ln()).abs() < 1e-12);
        // Reyssat's triple 2 + 3^10 * 109 = 23^5, the highest known quality 1.6299...
        let q = AbcSzpiroArakelovEngine::abc_quality(2, 6_436_341).unwrap();
        assert!((q - 1.629_911_684_2).abs() < 1e-9, "{q}");
        // inputs whose product overflows u64, and the largest prime below 2^64
        assert!(AbcSzpiroArakelovEngine::abc_quality(u64::MAX / 2, u64::MAX / 2 - 1).unwrap().is_finite());
        assert!(AbcSzpiroArakelovEngine::abc_quality(4, 6).is_err()); // not coprime
        assert!(AbcSzpiroArakelovEngine::abc_quality(u64::MAX, 1).is_err());
        assert_eq!(AbcSzpiroArakelovEngine::squarefree_radical(18_446_744_073_709_551_557), 18_446_744_073_709_551_557);
        assert_eq!(AbcSzpiroArakelovEngine::squarefree_radical(72), 6);
    }
}
