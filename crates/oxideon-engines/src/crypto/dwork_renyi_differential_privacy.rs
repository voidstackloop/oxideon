//! Rényi differential privacy (RDP) accounting for the Gaussian and the Poisson-subsampled Gaussian mechanism
//! (Mironov 2017; Mironov, Talwar & Zhang 2019), the accountant behind DP-SGD.
//!
//! - Full-batch Gaussian with noise multiplier $\sigma$: $\epsilon_{\mathrm{RDP}}(\alpha) = \alpha / (2\sigma^2)$ per step.
//! - Poisson subsampling with rate $q$: $\epsilon_{\mathrm{RDP}}(\alpha) = \log A_\alpha / (\alpha - 1)$ with
//!   $A_\alpha = \mathbb{E}_{z \sim \mathcal{N}(0,\sigma^2)}[((1-q) + q\, e^{(2z-1)/(2\sigma^2)})^\alpha]$, computed exactly for
//!   integer orders (binomial expansion) and by the convergent series of Mironov et al. (2019, sec. 3.3) for fractional ones.
//! - RDP composes additively over steps and converts to $(\epsilon, \delta)$-DP with the tight conversion of
//!   Balle et al. (2020, Thm. 21): $\epsilon = \epsilon_{\mathrm{RDP}}(\alpha) + \log((\alpha-1)/\alpha) - (\log\delta + \log\alpha)/(\alpha-1)$,
//!   minimised over the orders.
//!
//! The accounting matches Opacus / TF-Privacy's `rdp` accountant (same orders and conversion). It assumes Poisson
//! sampling; fixed-size shuffled batches are the usual approximation, as in those libraries.

use crate::error::{Error, Result};

/// The default RDP orders (Opacus `DEFAULT_ALPHAS`): 1.1, 1.2, ..., 10.9, then 12, 13, ..., 63.
pub fn default_orders() -> Vec<f64> {
    (1..100).map(|x| 1.0 + x as f64 / 10.0).chain((12..64).map(|x| x as f64)).collect()
}

fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    if lo == f64::NEG_INFINITY { hi } else { hi + (lo - hi).exp().ln_1p() }
}

/// `log(exp(a) - exp(b))` for `a >= b`.
fn log_sub(a: f64, b: f64) -> f64 {
    if b == f64::NEG_INFINITY {
        a
    } else if a == b {
        f64::NEG_INFINITY
    } else {
        a + (-(b - a).exp()).ln_1p()
    }
}

/// `log(erfc(x))`, accurate in both tails.
fn log_erfc(x: f64) -> f64 {
    if x > 0.0 {
        crate::special_ext::erfcx(x).ln() - x * x
    } else {
        crate::special_ext::erfc(x).ln()
    }
}

fn log_binom_int(n: u64, k: u64) -> f64 {
    (0..k).map(|i| ((n - i) as f64 / (i + 1) as f64).ln()).sum()
}

fn log_a_int(q: f64, sigma: f64, alpha: u64) -> f64 {
    let s2 = sigma * sigma;
    (0..=alpha).fold(f64::NEG_INFINITY, |acc, i| {
        let i_f = i as f64;
        let t = log_binom_int(alpha, i) + i_f * q.ln() + (alpha - i) as f64 * (-q).ln_1p() + (i_f * i_f - i_f) / (2.0 * s2);
        log_add(acc, t)
    })
}

fn log_a_frac(q: f64, sigma: f64, alpha: f64) -> f64 {
    let (s2, sqrt2) = (sigma * sigma, std::f64::consts::SQRT_2);
    let z0 = s2 * (1.0 / q - 1.0).ln() + 0.5;
    let (mut a0, mut a1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut coef = 1.0_f64; // binom(alpha, i), a generalised binomial coefficient (sign alternates once i > alpha)
    for i in 0..100_000 {
        let i_f = i as f64;
        let j = alpha - i_f;
        let log_coef = coef.abs().ln();
        let t0 = log_coef + i_f * q.ln() + j * (-q).ln_1p();
        let t1 = log_coef + j * q.ln() + i_f * (-q).ln_1p();
        let e0 = 0.5_f64.ln() + log_erfc((i_f - z0) / (sqrt2 * sigma));
        let e1 = 0.5_f64.ln() + log_erfc((z0 - j) / (sqrt2 * sigma));
        let s0 = t0 + (i_f * i_f - i_f) / (2.0 * s2) + e0;
        let s1 = t1 + (j * j - j) / (2.0 * s2) + e1;
        if coef > 0.0 {
            a0 = log_add(a0, s0);
            a1 = log_add(a1, s1);
        } else {
            a0 = log_sub(a0, s0);
            a1 = log_sub(a1, s1);
        }
        if s0.max(s1) < -30.0 {
            break;
        }
        coef *= (alpha - i_f) / (i_f + 1.0);
    }
    log_add(a0, a1)
}

/// RDP of ONE step of the Poisson-subsampled Gaussian mechanism at order `alpha > 1`.
pub fn subsampled_gaussian_rdp(sample_rate: f64, noise_multiplier: f64, alpha: f64) -> f64 {
    if sample_rate == 0.0 {
        0.0
    } else if noise_multiplier == 0.0 || alpha.is_infinite() {
        f64::INFINITY
    } else if sample_rate == 1.0 {
        alpha / (2.0 * noise_multiplier * noise_multiplier)
    } else if alpha.fract() == 0.0 {
        log_a_int(sample_rate, noise_multiplier, alpha as u64) / (alpha - 1.0)
    } else {
        log_a_frac(sample_rate, noise_multiplier, alpha) / (alpha - 1.0)
    }
}

/// Best `(epsilon, order)` for the total RDP curve `rdp` at `orders` (Balle et al. 2020 conversion).
pub fn rdp_to_epsilon(orders: &[f64], rdp: &[f64], delta: f64) -> Result<(f64, f64)> {
    if orders.len() != rdp.len() || orders.is_empty() {
        return Err(Error::Msg("orders and rdp must be non-empty and the same length".into()));
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(Error::Msg("delta must be in (0, 1)".into()));
    }
    let mut best = (f64::INFINITY, f64::NAN);
    for (&a, &r) in orders.iter().zip(rdp) {
        #[allow(clippy::neg_cmp_op_on_partial_ord)] // also rejects NaN
        if !(a > 1.0) {
            return Err(Error::Msg(format!("RDP orders must be > 1, got {a}")));
        }
        let eps = r + ((a - 1.0) / a).ln() - (delta.ln() + a.ln()) / (a - 1.0);
        if eps < best.0 {
            best = (eps, a);
        }
    }
    Ok((best.0.max(0.0), best.1))
}

/// RDP accountant for the (subsampled) Gaussian mechanism with a fixed noise multiplier $\sigma$.
#[derive(Debug, Clone, Copy)]
pub struct RenyiDifferentialPrivacyAccountant {
    /// Noise multiplier $\sigma > 0$ (noise std / clipping norm).
    pub noise_multiplier_sigma: f64,
}

impl RenyiDifferentialPrivacyAccountant {
    /// Creates an accountant for noise multiplier `noise_multiplier_sigma > 0`.
    pub fn new(noise_multiplier_sigma: f64) -> Result<Self> {
        if !(noise_multiplier_sigma > 0.0 && noise_multiplier_sigma.is_finite()) {
            return Err(Error::Msg("noise_multiplier_sigma must be finite and > 0".to_string()));
        }
        Ok(Self { noise_multiplier_sigma })
    }

    /// `(epsilon, order)` after `steps_t` full-batch Gaussian steps, from the closed-form continuous-order
    /// optimum of the classic conversion $\epsilon = T\alpha/(2\sigma^2) + \log(1/\delta)/(\alpha-1)$ (Mironov 2017, Prop. 3).
    pub fn optimal_dp_epsilon(&self, steps_t: usize, failure_delta: f64) -> Result<(f64, f64)> {
        if steps_t == 0 || !(failure_delta > 0.0 && failure_delta < 1.0) {
            return Err(Error::Msg("steps_t >= 1 and failure_delta in (0, 1) required".to_string()));
        }
        let t = steps_t as f64;
        let s2 = self.noise_multiplier_sigma * self.noise_multiplier_sigma;
        let log_inv_delta = (1.0 / failure_delta).ln();
        let alpha_star = 1.0 + (2.0 * s2 * log_inv_delta / t).sqrt();
        let eps = t / (2.0 * s2) + (2.0 * t * log_inv_delta / s2).sqrt();
        Ok((eps, alpha_star))
    }

    /// `(epsilon, order)` after `steps` DP-SGD steps with Poisson sampling rate `sample_rate` (batch / dataset size),
    /// over the default orders. This is the number to report for a DP-SGD run.
    pub fn epsilon(&self, sample_rate: f64, steps: usize, delta: f64) -> Result<(f64, f64)> {
        self.epsilon_with_orders(sample_rate, steps, delta, &default_orders())
    }

    /// [`Self::epsilon`] over caller-chosen RDP `orders` (all > 1).
    pub fn epsilon_with_orders(&self, sample_rate: f64, steps: usize, delta: f64, orders: &[f64]) -> Result<(f64, f64)> {
        if !(0.0..=1.0).contains(&sample_rate) {
            return Err(Error::Msg("sample_rate must be in [0, 1]".into()));
        }
        let rdp: Vec<f64> = orders
            .iter()
            .map(|&a| steps as f64 * subsampled_gaussian_rdp(sample_rate, self.noise_multiplier_sigma, a))
            .collect();
        rdp_to_epsilon(orders, &rdp, delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_batch_matches_closed_form() {
        assert!((subsampled_gaussian_rdp(1.0, 2.0, 5.0) - 5.0 / 8.0).abs() < 1e-15);
        assert_eq!(subsampled_gaussian_rdp(0.0, 1.0, 5.0), 0.0);
    }

    #[test]
    fn integer_and_fractional_orders_agree_at_the_seam() {
        // the fractional series evaluated just off an integer must approach the exact binomial value
        let (q, s) = (0.01, 1.1);
        let exact = subsampled_gaussian_rdp(q, s, 8.0);
        let near = subsampled_gaussian_rdp(q, s, 8.0 + 1e-9);
        assert!((exact - near).abs() < 1e-6 * exact.max(1e-12), "{exact} vs {near}");
    }

    #[test]
    fn epsilon_is_monotone_in_steps_and_noise() {
        let acc = RenyiDifferentialPrivacyAccountant::new(1.1).unwrap();
        let (e1, _) = acc.epsilon(256.0 / 60000.0, 1000, 1e-5).unwrap();
        let (e2, _) = acc.epsilon(256.0 / 60000.0, 10000, 1e-5).unwrap();
        let (e3, _) = RenyiDifferentialPrivacyAccountant::new(2.0).unwrap().epsilon(256.0 / 60000.0, 10000, 1e-5).unwrap();
        assert!(e1 < e2 && e3 < e2 && e1 > 0.0, "{e1} {e2} {e3}");
        assert!(acc.epsilon(0.5, 10, 0.0).is_err());
    }
}
