//! Pure-Rust multi-dtype CPU backend with strided kernels, blocked GEMM, and `rayon`.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::backend::{BinaryOp, BitOp, CmpOp, LogicOp, PredOp, ReduceOp, UnaryOp};
use crate::dtype::{DType, Element, bf16, f16, f8e4m3, f8e5m2};
use crate::error::{Error, Result};
use crate::gemm::{batched_gemm_f32, batched_gemm_f64};
use crate::layout::{DimMap, Layout, ViewSpec, broadcast_shapes};

/// Elements per parallel task of the elementwise `f32` kernels: big enough that the loop inside a task vectorizes and the
/// scheduling cost disappears, small enough that a 1M-element tensor still spreads over every core.
const EW_CHUNK: usize = 8 * 1024;

fn ew_out(n: usize) -> Vec<f32> {
    crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n])
}

/// Element count from which a memory-bound elementwise op (add, mul, relu, abs, clamp, ...) runs across threads, and its
/// chunk size. Waking the pool costs ~20 us here, about what one thread needs for 256K elements of such an op (relu on
/// 32K elements took 21 us in parallel against 7.7 us for the reference); per-element libm work keeps `EW_CHUNK`.
const CHEAP_PAR_MIN: usize = 1 << 18;
const CHEAP_CHUNK: usize = 1 << 15;
/// With the pool's workers warm (a parallel op ran within the last millisecond, see [`crate::hot`]) a loop on them costs a
/// few microseconds instead of a wake-up, so memory-bound ops pay off across threads from two chunks.
const WARM_PAR_MIN: usize = 2 * CHEAP_CHUNK;

/// A comparison's `n` results: `f(i, out)` fills `out` with those of elements `i..i + out.len()`, in pieces on the warm
/// threads when large, into a pooled buffer (a parallel `collect` per call made `x > 0` of 1M floats 2.4x the reference).
fn cmp_fill(n: usize, f: impl Fn(usize, &mut [bool]) + Sync + Send) -> Vec<bool> {
    let mut out = crate::pool::take::<bool>(n).unwrap_or_else(|| vec![false; n]);
    #[cfg(feature = "rayon")]
    if cheap_par(n) {
        crate::hot::for_chunks_mut(&mut out, CHEAP_CHUNK, |c, o| f(c * CHEAP_CHUNK, o));
        return out;
    }
    if n > 0 {
        f(0, &mut out);
    }
    out
}

/// Whether a memory-bound op of `n` elements runs across threads: from [`CHEAP_PAR_MIN`] elements, or from [`WARM_PAR_MIN`]
/// while the pool's workers are warm.
fn cheap_par(n: usize) -> bool {
    n >= CHEAP_PAR_MIN || (n >= WARM_PAR_MIN && crate::hot::warm())
}
/// Parallel thresholds of the AVX2 transcendental kernels. Waking the pool costs ~20 us here, so `exp` (~0.6 ns per
/// element on one core) stays on one thread up to ~96K elements (16K took 28.6 us in parallel against 8 us alone);
/// tanh / sigmoid / gelu / silu (~1.3 ns per element) cross over near 16K, the previous threshold. With the table-driven
/// exponential pair tanh (~0.93 ns) and sigmoid (~0.72 ns) are cheaper and cross over near 40K (16K: 26 us in parallel against
/// 15 us alone).
const SIMD_EXP_PAR_MIN: usize = 96 * 1024;
const SIMD_TRANSCENDENTAL_PAR_MIN: usize = 16384;
const SIMD_TANH_SIGMOID_PAR_MIN: usize = 40 * 1024;

/// `(erf(k / 32), erf'(k / 32))` for `k <= 128`.
static ERF_NODES: std::sync::LazyLock<[[f64; 2]; 129]> =
    std::sync::LazyLock::new(|| std::array::from_fn(|k| {
        let x = k as f64 / 32.0;
        [libm::erf(x), std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp()]
    }));

/// `erf` of an `f32`: the Taylor series to `h^5` about the nearest node `k / 32` (the derivatives of `exp(-x^2)` are Hermite
/// polynomials), in `f64` to about 1e-12 and rounded once. Above 4 the `f32` result is 1. A `libm::erf` call per element
/// was 12x the reference.
#[inline(always)]
fn erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let a = (x.abs() as f64).min(4.0);
    let k = (a * 32.0 + 0.5) as usize;
    let [e, d] = ERF_NODES[k.min(128)];
    let (c, h) = (k as f64 / 32.0, a - k as f64 / 32.0);
    let c2 = c * c;
    let p4 = (4.0 * c2 * c2 - 12.0 * c2 + 3.0) * (1.0 / 30.0);
    let p = 1.0 + h * (-c + h * ((2.0 * c2 - 1.0) * (1.0 / 3.0) + h * (c * (3.0 - 2.0 * c2) * (1.0 / 6.0) + h * p4)));
    ((e + d * h * p) as f32).copysign(x)
}

/// [`erf_f32`] over a slice, four lanes at a time with table gathers: the same operations in the same order, so the same bits
/// (`false` without AVX2).
fn erf_slice(src: &[f32], dst: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 was just detected
        unsafe { erf_avx2(src, dst) };
        return true;
    }
    let _ = (src, dst);
    false
}

/// `erf(min(|x|, 4))` of four `f64` lanes: the arithmetic of [`erf_f32`] before its rounding.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn erf_abs_pd(xd: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let table = ERF_NODES.as_ptr().cast::<f64>(); // [e0, d0, e1, d1, ...]
    let (one, three) = (_mm256_set1_pd(1.0), _mm256_set1_pd(3.0));
    let (two, four, twelve) = (_mm256_set1_pd(2.0), _mm256_set1_pd(4.0), _mm256_set1_pd(12.0));
    let (third, sixth, thirtieth) = (_mm256_set1_pd(1.0 / 3.0), _mm256_set1_pd(1.0 / 6.0), _mm256_set1_pd(1.0 / 30.0));
    let sign = _mm256_set1_pd(-0.0);
    // min_pd takes the second operand for NaN, so a NaN lane indexes the last node (the callers restore it)
    let a = _mm256_min_pd(_mm256_andnot_pd(sign, xd), four);
    let k = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_mul_pd(a, _mm256_set1_pd(32.0)), _mm256_set1_pd(0.5)));
    let k = _mm_min_epi32(k, _mm_set1_epi32(128));
    let at = _mm_slli_epi32::<1>(k);
    // SAFETY: every gather index is 2k or 2k + 1 with k in 0..=128, inside the 129 pairs
    let (e, d) = unsafe { (_mm256_i32gather_pd::<8>(table, at), _mm256_i32gather_pd::<8>(table.add(1), at)) };
    let c = _mm256_mul_pd(_mm256_cvtepi32_pd(k), _mm256_set1_pd(1.0 / 32.0));
    let h = _mm256_sub_pd(a, c);
    let c2 = _mm256_mul_pd(c, c);
    let p4 = _mm256_mul_pd(_mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(four, c2), c2), _mm256_mul_pd(twelve, c2)), three), thirtieth);
    let t3 = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(c, _mm256_sub_pd(three, _mm256_mul_pd(two, c2))), sixth), _mm256_mul_pd(h, p4));
    let t2 = _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(two, c2), one), third), _mm256_mul_pd(h, t3));
    let t1 = _mm256_add_pd(_mm256_xor_pd(c, sign), _mm256_mul_pd(h, t2));
    let p = _mm256_add_pd(one, _mm256_mul_pd(h, t1));
    _mm256_add_pd(e, _mm256_mul_pd(_mm256_mul_pd(d, h), p))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn erf_avx2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` bounds the load and the store; AVX2 is enabled for this function
        unsafe {
            let x = _mm_loadu_ps(src.as_ptr().add(i));
            let r = _mm256_cvtpd_ps(erf_abs_pd(_mm256_cvtps_pd(x)));
            // copysign(r, x), and NaN inputs come back as they are
            let signf = _mm_set1_ps(-0.0);
            let r = _mm_or_ps(_mm_andnot_ps(signf, r), _mm_and_ps(signf, x));
            let r = _mm_blendv_ps(r, x, _mm_cmpunord_ps(x, x));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), r);
        }
        i += 4;
    }
    for (o, &x) in dst[i..n].iter_mut().zip(&src[i..n]) {
        *o = erf_f32(x);
    }
}

/// `erfc x` for `x <= 2.5` as `1 -+ erf |x|` from the table above (relative error below 1e-8 there); larger `x`, where the
/// subtraction would cancel, and NaN go to libm. `false` without AVX2.
fn erfc_slice(src: &[f32], dst: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(src: &[f32], dst: &mut [f32]) {
            use std::arch::x86_64::*;
            let n = src.len().min(dst.len());
            let mut i = 0;
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n` bounds the load and the store; AVX2 is enabled for this function
                unsafe {
                    let xd = _mm256_cvtps_pd(_mm_loadu_ps(src.as_ptr().add(i)));
                    let e = erf_abs_pd(xd);
                    let one = _mm256_set1_pd(1.0);
                    // blendv takes the sign bit of xd: negative x (and -0.0) use 1 + erf |x|
                    let r = _mm256_blendv_pd(_mm256_sub_pd(one, e), _mm256_add_pd(one, e), xd);
                    _mm_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtpd_ps(r));
                    let slow = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NLE_UQ>(xd, _mm256_set1_pd(2.5)));
                    if slow != 0 {
                        for j in i..i + 4 {
                            if slow & (1 << (j - i)) != 0 {
                                dst[j] = libm::erfc(f64::from(src[j])) as f32;
                            }
                        }
                    }
                }
                i += 4;
            }
            for (o, &x) in dst[i..n].iter_mut().zip(&src[i..n]) {
                *o = libm::erfc(f64::from(x)) as f32;
            }
        }
        // SAFETY: AVX2 was just detected
        unsafe { wide(src, dst) };
        return true;
    }
    let _ = (src, dst);
    false
}

/// `ln(1 + e^x)`, and `x` itself above 20 (and for NaN). Computed in `f64` to about 1e-11 relative (a rounded `f32` `e^x` would
/// put a full ulp into the logarithm), with no branches or libm calls so a loop over it vectorizes: one `exp` and one `ln_1p`
/// call per element was 2.3x the reference.
#[inline(always)]
#[allow(clippy::manual_clamp)] // `max` / `min` also turn a NaN into a number for the bit arithmetic below
fn softplus_f32(x: f32) -> f32 {
    const ROUND: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52: adding it rounds to an integer held in the low bits
    const TWO52: f64 = 4_503_599_627_370_496.0;
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    let v = (x as f64).max(-110.0).min(20.0);
    // e^v = 2^k e^r with |r| <= ln2 / 2
    let t = v * std::f64::consts::LOG2_E + ROUND;
    let k = t - ROUND;
    let r = (v - k * LN2_HI) - k * LN2_LO;
    let mut p = 1.0 / 362_880.0;
    for c in [1.0 / 40_320.0, 1.0 / 5_040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = p * r + c;
    }
    let y = p * f64::from_bits(t.to_bits().wrapping_add(1023) << 52);
    // ln(1 + y) = ln(u) + (what rounding 1 + y lost) / u, and ln(u) = e ln2 + 2 atanh((m - 1) / (m + 1))
    let u = 1.0 + y;
    let lost = (y - (u - 1.0)) / u;
    let bits = u.to_bits();
    let e = bits.wrapping_sub(0x3fe6_a09e_667f_3bcd) >> 52; // u >= 1, so never negative; m is in [sqrt(1/2), sqrt 2)
    let m = f64::from_bits(bits.wrapping_sub(e << 52));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut q = 1.0 / 13.0;
    for c in [1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0] {
        q = q * z + c;
    }
    let ln = (f64::from_bits(e | TWO52.to_bits()) - TWO52) * std::f64::consts::LN_2 + (2.0 * s * q + lost);
    if x <= 20.0 {
        ln as f32
    } else {
        x
    }
}

pub(crate) fn softplus_slice(src: &[f32], dst: &mut [f32]) {
    #[inline(always)]
    fn run(src: &[f32], dst: &mut [f32]) {
        for (d, &x) in dst.iter_mut().zip(src) {
            *d = softplus_f32(x);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(src: &[f32], dst: &mut [f32]) {
            run(src, dst)
        }
        if super::simd_x86::has_avx2_fma() {
            // SAFETY: AVX2 was just detected
            return unsafe { wide(src, dst) };
        }
    }
    run(src, dst)
}

#[test]
fn softplus_f32_is_rounded_from_the_libm_value() {
    // every 997th f32 (4.3M values, all exponents) plus the edges, against ln_1p(exp(x)) in f64
    let mut xs: Vec<f32> = (0..=u32::MAX).step_by(997).map(f32::from_bits).collect();
    xs.extend([0.0, -0.0, 20.0, 20.000002, -87.3, -103.9, -110.0, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN]);
    let mut got = vec![0.0; xs.len()];
    softplus_slice(&xs, &mut got);
    for (&x, &y) in xs.iter().zip(&got) {
        assert_eq!(y.to_bits(), softplus_f32(x).to_bits(), "vector and scalar differ at {x:?}");
        if x.is_nan() || x > 20.0 {
            assert!(y == x || (x.is_nan() && y.is_nan()), "{x:?} -> {y:?}");
            continue;
        }
        let want = (x as f64).exp().ln_1p();
        let w = want as f32;
        let ulp = (f32::from_bits(w.to_bits() + 1) - w) as f64;
        assert!((y as f64 - want).abs() <= 0.5001 * ulp, "{x:?}: {y:?} vs {want:e}");
    }
}

/// `ln u` for a positive finite `u`: `e ln2 + 2 atanh((m - 1) / (m + 1))` with the mantissa `m` in `[sqrt(1/2), sqrt 2)`, without
/// branches. Relative error below 2e-12.
#[inline(always)]
fn ln_core(u: f64) -> f64 {
    const TWO52: u64 = 0x4330_0000_0000_0000;
    let bits = u.to_bits();
    let e = (bits.wrapping_sub(0x3fe6_a09e_667f_3bcd) as i64) >> 52; // signed exponent: u may be below 1
    let m = f64::from_bits(bits.wrapping_sub((e << 52) as u64));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut q = 1.0 / 13.0;
    for c in [1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0] {
        q = q * z + c;
    }
    let ef = f64::from_bits(((e + 1024) as u64) | TWO52) - 4_503_599_627_370_496.0 - 1024.0;
    ef * std::f64::consts::LN_2 + 2.0 * s * q
}

/// `ln(1 + v)` for `v > -1`: the logarithm of the rounded `1 + v` plus what the rounding lost.
#[inline(always)]
fn log1p_core(v: f64) -> f64 {
    let u = 1.0 + v;
    ln_core(u) + (v - (u - 1.0)) / u
}

/// `atanh x = ln(1 + 2|x| / (1 - |x|)) / 2` with the sign of `x`; `|x| = 1` gives inf, beyond it NaN.
#[inline(always)]
fn atanh_f32(x: f32) -> f32 {
    let a = (x as f64).abs();
    let r = (0.5 * log1p_core(2.0 * a / (1.0 - a))) as f32;
    let r = if a == 1.0 { f32::INFINITY } else { r };
    let r = if a <= 1.0 { r } else { f32::NAN };
    r.copysign(x)
}

/// `ln(p / (1 - p))` of `p` clamped to `[lo, hi]` (pass infinities for no clamp). Near one half it is `ln(1 + (2p - 1) / (1 - p))`,
/// which keeps the small result accurate. Outside `[0, 1]` and NaN give NaN.
#[inline(always)]
#[allow(clippy::manual_clamp)]
fn logit_f32(p: f32, lo: f64, hi: f64) -> f32 {
    let x = (p as f64).max(lo).min(hi);
    let d = 1.0 - x;
    let mid = (x > 0.25) & (x < 0.75);
    let v = (2.0 * x - 1.0) / d;
    let u = if mid { 1.0 + v } else { x / d };
    let lost = if mid { (v - (u - 1.0)) / u } else { 0.0 };
    let r = (ln_core(u) + lost) as f32;
    let r = if x == 0.0 { f32::NEG_INFINITY } else { r };
    let r = if x == 1.0 { f32::INFINITY } else { r };
    if (0.0..=1.0).contains(&x) & !p.is_nan() {
        r
    } else {
        f32::NAN
    }
}

/// [`logit_f32`] of a slice (`false` without AVX2).
pub(crate) fn logit_slice(src: &[f32], dst: &mut [f32], eps: Option<f64>) -> bool {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(src: &[f32], dst: &mut [f32], lo: f64, hi: f64) {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = logit_f32(x, lo, hi);
            }
        }
        let (lo, hi) = eps.map_or((f64::NEG_INFINITY, f64::INFINITY), |e| (e, 1.0 - e));
        // SAFETY: AVX2 and FMA were just detected
        unsafe { wide(src, dst, lo, hi) };
        return true;
    }
    let _ = (src, dst, eps);
    false
}

/// `x^y` in `f64` as `exp(y ln x)`, and whether the caller has to redo it with libm: `x` not a positive finite number, `y` not
/// finite, a result outside the normal f32 range, or one so close to the midpoint of two f32 values that the last f64 bits decide
/// the rounding.
#[inline(always)]
#[allow(clippy::manual_clamp)]
fn pow_core(x: f32, y: f32) -> (f32, bool) {
    const ROUND: f64 = 6_755_399_441_055_744.0;
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    let v = (y as f64 * ln_core(x as f64)).max(-708.0).min(709.0);
    let t = v * std::f64::consts::LOG2_E + ROUND;
    let k = t - ROUND;
    let r = (v - k * LN2_HI) - k * LN2_LO;
    let mut q = 1.0 / 479_001_600.0;
    for c in [1.0 / 39_916_800.0, 1.0 / 3_628_800.0, 1.0 / 362_880.0, 1.0 / 40_320.0, 1.0 / 5_040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] {
        q = q * r + c;
    }
    let z = f64::from_bits(t.to_bits().wrapping_add(1023) << 52) * (1.0 + r * q);
    // the 29 bits below f32 precision, within 2^20 of the halfway pattern
    let near_tie = (z.to_bits() & 0x1FFF_FFFF).wrapping_sub(0x1000_0000 - (1 << 20)) < (2 << 20);
    let slow = !((x > 0.0) & (x < f32::INFINITY) & (y.abs() < f32::INFINITY) & (z >= f32::MIN_POSITIVE as f64)) | near_tie;
    (z as f32, slow)
}

#[inline(always)]
fn pow_blocks(x: &[f32], y: impl Fn(usize) -> f32, dst: &mut [f32]) {
    for (b, (d, x)) in dst.chunks_mut(64).zip(x.chunks(64)).enumerate() {
        let mut slow = [false; 64];
        let mut any = false;
        for (i, ((d, &x), flag)) in d.iter_mut().zip(x).zip(&mut slow).enumerate() {
            let (r, s) = pow_core(x, y(b * 64 + i));
            *d = r;
            *flag = s;
            any |= s;
        }
        if any {
            for (i, ((d, &x), &s)) in d.iter_mut().zip(x).zip(&slow).enumerate() {
                if s {
                    *d = (x as f64).powf(y(b * 64 + i) as f64) as f32;
                }
            }
        }
    }
}

/// `x[i]^y[i]` (or `x[i]^y[0]` for a one-element `y`), correctly rounded. `false` without AVX2.
fn pow_slice(x: &[f32], y: &[f32], dst: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(x: &[f32], y: &[f32], dst: &mut [f32]) {
            if let [e] = *y {
                pow_blocks(x, |_| e, dst);
            } else {
                let y = &y[..x.len()];
                pow_blocks(x, |i| y[i], dst);
            }
        }
        // SAFETY: AVX2 and FMA were just detected
        unsafe { wide(x, y, dst) };
        return true;
    }
    let _ = (x, y, dst);
    false
}

/// [`pow_slice`] into a new buffer, on the warm workers for large inputs.
fn pow_vec(x: &[f32], y: &[f32]) -> Vec<f32> {
    let mut out = crate::pool::take::<f32>(x.len()).unwrap_or_else(|| vec![0.0; x.len()]);
    #[cfg(feature = "rayon")]
    if x.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
        crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
            let n = o.len();
            let y = if y.len() == 1 { y } else { &y[i * 8192..][..n] };
            pow_slice(&x[i * 8192..][..n], y, o);
        });
        return out;
    }
    pow_slice(x, y, &mut out);
    out
}

/// `ln(1 + x)` for f32 `x`, evaluated in `f64` without branches or library calls (so a loop over it vectorizes) and rounded once.
/// `1 + x` is split into its rounded value `u` and what the rounding lost; `ln u = e ln2 + 2 atanh((m - 1) / (m + 1))` with the
/// mantissa `m` in `[sqrt(1/2), sqrt 2)`. -1 gives -inf, below -1 and NaN give NaN, +inf stays +inf.
#[inline(always)]
#[allow(clippy::manual_clamp)]
fn log1p_f32(x: f32) -> f32 {
    let ln = log1p_core((x as f64).max(-0.999_999_99)) as f32;
    if x.is_nan() || x < -1.0 {
        f32::NAN
    } else if x == -1.0 {
        f32::NEG_INFINITY
    } else if x == f32::INFINITY {
        x
    } else {
        ln
    }
}

/// `e^x - 1` for f32 `x`, in `f64` without branches: `x = k ln2 + r`, `e^r - 1` as `r` times a Taylor series (no cancellation for
/// small `r`), and `2^k (e^r - 1) + (2^k - 1)`. Overflow gives +inf, large negative `x` gives -1, NaN stays NaN.
#[inline(always)]
#[allow(clippy::manual_clamp)]
fn expm1_f32(x: f32) -> f32 {
    const ROUND: f64 = 6_755_399_441_055_744.0;
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    let v = (x as f64).max(-40.0).min(89.0);
    let t = v * std::f64::consts::LOG2_E + ROUND;
    let k = t - ROUND;
    let r = (v - k * LN2_HI) - k * LN2_LO;
    let mut q = 1.0 / 479_001_600.0;
    for c in [1.0 / 39_916_800.0, 1.0 / 3_628_800.0, 1.0 / 362_880.0, 1.0 / 40_320.0, 1.0 / 5_040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] {
        q = q * r + c;
    }
    let scale = f64::from_bits(t.to_bits().wrapping_add(1023) << 52);
    let y = (scale * (r * q) + (scale - 1.0)) as f32;
    if x.is_nan() {
        x
    } else {
        y
    }
}

/// `tan` for f32 `x` with `|x| <= 1e5`, in `f64`: Cody-Waite reduction by pi/2 in three parts (`n` below 2^16 keeps the products
/// exact), Taylor series for the sine and cosine of the remainder (`|r| <= pi/4`), and one division, `sin / cos` for even `n`
/// and `-cos / sin` for odd.
#[inline(always)]
#[allow(clippy::manual_clamp)]
fn tan_small_f32(x: f32) -> f32 {
    const ROUND: f64 = 6_755_399_441_055_744.0;
    const PIO2_1: f64 = 1.570_796_326_734_125_6;
    const PIO2_2: f64 = 6.077_100_506_303_966e-11;
    const PIO2_3: f64 = 2.022_266_248_711_166_5e-21;
    const PIO2_3T: f64 = 8.478_427_660_368_9e-32;
    let xd = x as f64;
    let t = xd * std::f64::consts::FRAC_2_PI + ROUND;
    let n = t - ROUND;
    let r = (((xd - n * PIO2_1) - n * PIO2_2) - n * PIO2_3) - n * PIO2_3T;
    let z = r * r;
    let mut sp = 1.0 / 355_687_428_096_000.0; // 1/17!
    for c in [-1.0 / 1_307_674_368_000.0, 1.0 / 6_227_020_800.0, -1.0 / 39_916_800.0, 1.0 / 362_880.0, -1.0 / 5_040.0, 1.0 / 120.0, -1.0 / 6.0, 1.0] {
        sp = sp * z + c;
    }
    let sin = r * sp;
    let mut cp = -1.0 / 6_402_373_705_728_000.0; // -1/18!
    for c in [1.0 / 20_922_789_888_000.0, -1.0 / 87_178_291_200.0, 1.0 / 479_001_600.0, -1.0 / 3_628_800.0, 1.0 / 40_320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5, 1.0] {
        cp = cp * z + c;
    }
    let odd = (t.to_bits() & 1) != 0;
    let (num, den) = if odd { (-cp, sin) } else { (sin, cp) };
    (num / den) as f32
}

macro_rules! wide_map {
    ($name:ident, $f:ident) => {
        /// `f32` slice map vectorized under AVX2 (`false` without it, which `f32_named_unary` has already ruled out).
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
        fn $name(src: &[f32], dst: &mut [f32]) -> bool {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn wide(src: &[f32], dst: &mut [f32]) {
                    for (d, &x) in dst.iter_mut().zip(src) {
                        *d = $f(x);
                    }
                }
                if super::simd_x86::has_avx2_fma() {
                    // SAFETY: AVX2 and FMA were just detected
                    unsafe { wide(src, dst) };
                    return true;
                }
            }
            false
        }
    };
}
wide_map!(log1p_slice, log1p_f32);
wide_map!(atanh_slice, atanh_f32);
wide_map!(expm1_slice, expm1_f32);
wide_map!(tan_small_slice, tan_small_f32);

/// `tan` of an f32 slice: the vector kernel when every element is within 1e5 (NaN and infinities fail the test too), else libm per
/// element.
fn tan_slice(src: &[f32], dst: &mut [f32]) -> bool {
    if src.iter().all(|x| x.abs() <= 1e5) {
        return tan_small_slice(src, dst);
    }
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = if x.abs() <= 1e5 { tan_small_f32(x) } else { f64::from(x).tan() as f32 };
    }
    true
}

#[test]
fn atanh_logit_erfc_pow_f32_are_rounded_from_the_libm_value() {
    let mut xs: Vec<f32> = (0..=u32::MAX).step_by(1499).map(f32::from_bits).collect();
    xs.extend([0.0, -0.0, 0.5, 0.50000006, 0.49999997, 1.0, -1.0, 0.99999994, 1.0000001, 2.5, 2.5000002, -10.0, 10.0, 1e-45, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
    let mut s = 0x2545_f491u32;
    for _ in 0..200_000 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        xs.push((s >> 8) as f32 / (1 << 24) as f32); // [0, 1)
    }
    let check = |name: &str, got: &[f32], want: &dyn Fn(usize) -> f64| {
        let mut off = 0usize;
        for (i, &y) in got.iter().enumerate() {
            let (exact, w) = (want(i), want(i) as f32);
            if w.is_nan() {
                assert!(y.is_nan(), "{name}({:?}) = {y:?}, want NaN", xs[i]);
            } else if w.is_infinite() || y.is_infinite() {
                assert_eq!(y, w, "{name}({:?})", xs[i]);
            } else if y != w {
                let ulp = (f32::from_bits(w.abs().to_bits() + 1) - w.abs()) as f64;
                assert!((y as f64 - exact).abs() <= 0.5001 * ulp, "{name}({:?}) = {y:?}, want {w:?}", xs[i]);
                off += 1;
            }
        }
        assert!(off * 10_000 <= got.len(), "{name}: {off} of {} results are not the correctly rounded value", got.len());
    };
    let mut got = vec![0.0; xs.len()];
    if !atanh_slice(&xs, &mut got) {
        return;
    }
    check("atanh", &got, &|i| (xs[i] as f64).atanh());
    assert!(erfc_slice(&xs, &mut got));
    check("erfc", &got, &|i| libm::erfc(xs[i] as f64));
    for eps in [None, Some(1e-6), Some(0.7)] {
        assert!(logit_slice(&xs, &mut got, eps));
        check("logit", &got, &|i| {
            let p = xs[i] as f64;
            let p = match eps {
                Some(e) if !p.is_nan() => p.max(e).min(1.0 - e),
                _ => p,
            };
            // written so that the reference is accurate near one half too
            if p > 0.25 && p < 0.75 { ((2.0 * p - 1.0) / (1.0 - p)).ln_1p() } else { (p / (1.0 - p)).ln() }
        });
    }
    // pow is redone by libm wherever rounding could differ, so it must match to the bit
    let ys: Vec<f32> = xs.iter().enumerate().map(|(i, _)| match i % 5 {
        0 => 2.0,
        1 => 0.5,
        2 => xs[(i * 7919) % xs.len()],
        3 => (i % 23) as f32 - 11.0,
        _ => (i % 1000) as f32 / 97.0 - 5.0,
    }).collect();
    let bases: Vec<f32> = xs.iter().enumerate().map(|(i, &x)| if i % 3 == 0 { 1.0 + x.abs().fract() / 1024.0 } else { x }).collect();
    assert!(pow_slice(&bases, &ys, &mut got));
    for i in 0..bases.len() {
        let w = (bases[i] as f64).powf(ys[i] as f64) as f32;
        assert!(got[i].to_bits() == w.to_bits() || (got[i].is_nan() && w.is_nan()), "pow({:?}, {:?}) = {:?}, want {w:?}", bases[i], ys[i], got[i]);
    }
}

#[test]
fn erf_vector_kernel_matches_the_scalar_one() {
    let mut xs: Vec<f32> = (0..=u32::MAX).step_by(1499).map(f32::from_bits).collect();
    xs.extend([0.0, -0.0, 3.99, 4.0, 4.01, -4.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, 1e-45, -1e-45, 1.0]);
    let mut got = vec![0.0; xs.len()];
    if !erf_slice(&xs, &mut got) {
        return;
    }
    for (&x, &y) in xs.iter().zip(&got) {
        let want = erf_f32(x);
        assert!(y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()), "erf({x:?}) = {y:?}, scalar {want:?}");
    }
}

#[test]
fn log1p_expm1_tan_f32_are_rounded_from_the_libm_value() {
    // every 1499th f32 (2.9M values, all exponents) plus the edges, against the f64 library value
    let mut xs: Vec<f32> = (0..=u32::MAX).step_by(1499).map(f32::from_bits).collect();
    xs.extend([0.0, -0.0, 1.0, -1.0, -0.99999994, 1e-30, -1e-30, 88.7, 88.73, 89.0, -17.5, -100.0, 1e5, -1e5, 1e5 + 1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, f32::MIN]);
    let check = |name: &str, f: fn(&[f32], &mut [f32]) -> bool, want: fn(f64) -> f64| {
        let mut got = vec![0.0; xs.len()];
        if !f(&xs, &mut got) {
            return;
        }
        let mut off = 0usize;
        for (&x, &y) in xs.iter().zip(&got) {
            let w = want(x as f64) as f32;
            if w.is_nan() {
                assert!(y.is_nan(), "{name}({x:?}) = {y:?}, want NaN");
            } else if w.is_infinite() || y.is_infinite() {
                assert_eq!(y, w, "{name}({x:?})");
            } else if y != w {
                // a result within a hair of a rounding tie may land on the other side
                let ulp = (f32::from_bits(w.abs().to_bits() + 1) - w.abs()) as f64;
                assert!((y as f64 - want(x as f64)).abs() <= 0.5001 * ulp, "{name}({x:?}) = {y:?}, want {w:?}");
                off += 1;
            }
        }
        assert!(off * 10_000 <= xs.len(), "{name}: {off} of {} results are not the correctly rounded value", xs.len());
    };
    check("log1p", log1p_slice, f64::ln_1p);
    check("expm1", expm1_slice, f64::exp_m1);
    check("tan", tan_slice, f64::tan);
}

/// `out[i] = f(a[i])` with `f` monomorphized per call site, so each operation gets its own vectorized loop.
#[inline]
fn f32_map(a: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    f32_map_par(a, f, EW_CHUNK + 1, EW_CHUNK)
}

/// [`f32_map`] with its own parallel threshold and chunk size (see [`CHEAP_PAR_MIN`]).
#[inline]
fn f32_map_par(a: &[f32], f: impl Fn(f32) -> f32 + Sync, par_min: usize, chunk: usize) -> Vec<f32> {
    let mut out = ew_out(a.len());
    let kernel = |(o, a): (&mut [f32], &[f32])| o.iter_mut().zip(a).for_each(|(o, &x)| *o = f(x));
    #[cfg(feature = "rayon")]
    if a.len() >= par_min || (par_min == CHEAP_PAR_MIN && cheap_par(a.len())) {
        crate::hot::for_chunks_mut(&mut out[..], chunk, |i, o| {
            let n = o.len();
            kernel((o, &a[i * chunk..][..n]))
        });
        return out;
    }
    #[cfg(not(feature = "rayon"))]
    let _ = (par_min, chunk);
    kernel((&mut out, a));
    out
}

/// `out[i] = f(a[i], b[i])`, see [`f32_map`].
#[inline]
fn f32_zip(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut out = ew_out(n);
    let kernel = |((o, a), b): ((&mut [f32], &[f32]), &[f32])| o.iter_mut().zip(a).zip(b).for_each(|((o, &x), &y)| *o = f(x, y));
    #[cfg(feature = "rayon")]
    if n > EW_CHUNK {
        crate::hot::for_chunks_mut(&mut out[..], EW_CHUNK, |i, o| {
            let n = o.len();
            kernel(((o, &a[i * EW_CHUNK..][..n]), &b[i * EW_CHUNK..][..n]))
        });
        return out;
    }
    kernel(((&mut out, a), b));
    out
}

/// Product of an `f32` slice with eight independent accumulators (a single running product is bound by multiply latency).
fn prod_f32(s: &[f32]) -> f32 {
    let mut acc = [1.0f32; 8];
    let mut chunks = s.chunks_exact(8);
    for c in &mut chunks {
        for k in 0..8 {
            acc[k] *= c[k];
        }
    }
    chunks.remainder().iter().fold(acc.iter().product::<f32>(), |p, &v| p * v)
}

/// Elementwise `f32` functions with an AVX2 kernel but no [`UnaryOp`] (the callers' f64 map is several times slower): `name`
/// is the op's name, `src` a contiguous slice. `None` when there is no kernel for `name` or the CPU lacks AVX2.
pub(crate) fn f32_named_unary(name: &str, src: &[f32]) -> Option<Vec<f32>> {
    if !super::simd_x86::has_avx2_fma() {
        return None;
    }
    let kernel: fn(&[f32], &mut [f32]) -> bool = match name {
        "log2" => |s, d| super::simd_x86::ln_f32_slice(s, d, 1),
        "log10" => |s, d| super::simd_x86::ln_f32_slice(s, d, 2),
        "log1p" => log1p_slice,
        "atanh" => atanh_slice,
        "erfc" => erfc_slice,
        "expm1" => expm1_slice,
        "tan" => tan_slice,
        "atan" => |s, d| super::simd_x86::atan_family_f32_slice(s, d, 0),
        "asin" => |s, d| super::simd_x86::atan_family_f32_slice(s, d, 1),
        "acos" => |s, d| super::simd_x86::atan_family_f32_slice(s, d, 2),
        "trunc" => |s, d| super::simd_x86::round_f32_slice(s, d, 3),
        "frac" => |s, d| {
            let ok = super::simd_x86::round_f32_slice(s, d, 3);
            d.iter_mut().zip(s).for_each(|(o, &x)| *o = x - *o);
            ok
        },
        _ => return None,
    };
    Some(f32_kernel_map(src, |s, d| {
        kernel(s, d);
    }))
}

/// A slice kernel over a new buffer, on the warm workers for large inputs.
pub(crate) fn f32_kernel_map(src: &[f32], kernel: impl Fn(&[f32], &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = crate::pool::take::<f32>(src.len()).unwrap_or_else(|| vec![0.0; src.len()]);
    #[cfg(feature = "rayon")]
    if src.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
        crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
            kernel(&src[i * 8192..][..o.len()], o);
        });
        return out;
    }
    kernel(src, &mut out);
    out
}

/// `lhs op rhs` for same-shape contiguous `f32` operands, or one contiguous operand against a broadcast scalar, as 0 / 1 bytes
/// from the AVX2 compare kernel (parallel for large inputs); `None` when the layouts or the CPU do not fit.
fn f32_cmp_fast(a: &[f32], la: &Layout, b: &[f32], lb: &Layout, op: CmpOp) -> Option<CpuStorage> {
    if !super::simd_x86::has_avx2_fma() {
        return None;
    }
    let n: usize = la.shape().iter().product();
    if n == 0 {
        return None;
    }
    let code = |op: CmpOp| match op {
        CmpOp::Eq => 0u8,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    };
    let (x, y, s, code) = match (la.contiguous_range_in(a.len()), lb.contiguous_range_in(b.len())) {
        (Some(ra), Some(rb)) => (&a[ra], Some(&b[rb]), 0.0f32, code(op)),
        (Some(ra), None) if lb.strides().iter().all(|&st| st == 0) => (&a[ra], None, *b.get(lb.offset())?, code(op)),
        (None, Some(rb)) if la.strides().iter().all(|&st| st == 0) => {
            // `scalar op y` is `y swapped-op scalar`
            let swapped = match op {
                CmpOp::Lt => CmpOp::Gt,
                CmpOp::Le => CmpOp::Ge,
                CmpOp::Gt => CmpOp::Lt,
                CmpOp::Ge => CmpOp::Le,
                o => o,
            };
            (&b[rb], None, *a.get(la.offset())?, code(swapped))
        }
        _ => return None,
    };
    if x.len() != n || y.is_some_and(|y| y.len() != n) {
        return None;
    }
    let mut out = crate::pool::take::<bool>(n).unwrap_or_else(|| vec![false; n]);
    // SAFETY: `bool` is one byte and the kernel writes only 0 or 1
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n) };
    #[cfg(feature = "rayon")]
    if cheap_par(n) {
        crate::hot::for_chunks_mut(bytes, CHEAP_CHUNK, |c, o| {
            let (lo, hi) = (c * CHEAP_CHUNK, c * CHEAP_CHUNK + o.len());
            super::simd_x86::cmp_f32_slice(&x[lo..hi], y.map(|y| &y[lo..hi]), s, o, code);
        });
        return Some(CpuStorage::Bool(out));
    }
    super::simd_x86::cmp_f32_slice(x, y, s, bytes, code);
    Some(CpuStorage::Bool(out))
}

/// Contiguous `f32` unary operation. The `match` is outside the loops: every arm instantiates [`f32_map`] with a constant
/// operation, which the per-element evaluator folds to a single expression.
fn f32_unary_contiguous(a: &[f32], op: UnaryOp) -> Vec<f32> {
    macro_rules! arm {
        ($e:expr) => {
            f32_map(a, |x| eval_unary_f32(x, $e))
        };
    }
    // memory-bound one-instruction ops: parallel only for large tensors (see `CHEAP_PAR_MIN`)
    macro_rules! cheap {
        ($e:expr) => {
            f32_map_par(a, |x| eval_unary_f32(x, $e), CHEAP_PAR_MIN, CHEAP_CHUNK)
        };
    }
    // bound by the divide / square-root unit (~0.17 ns per element), not by memory: threads from the `exp` threshold (on one
    // thread `sqrt` and `1 / x` of 256x512 were 2x and 3x the reference)
    macro_rules! divider {
        ($e:expr) => {
            f32_map_par(a, |x| eval_unary_f32(x, $e), SIMD_EXP_PAR_MIN, 8192)
        };
    }
    match op {
        UnaryOp::Neg => cheap!(UnaryOp::Neg),
        UnaryOp::Abs => cheap!(UnaryOp::Abs),
        UnaryOp::Sign => cheap!(UnaryOp::Sign),
        UnaryOp::Exp => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_EXP_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        let s = &a[i * 8192..][..o.len()];
                        super::simd_x86::exp_f32_slice(s, o);
                    });
                    return out;
                }
                super::simd_x86::exp_f32_slice(a, &mut out);
                return out;
            }
            arm!(UnaryOp::Exp)
        }
        UnaryOp::Ln => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        super::simd_x86::ln_f32_slice(&a[i * 8192..][..o.len()], o, 0);
                    });
                    return out;
                }
                super::simd_x86::ln_f32_slice(a, &mut out, 0);
                return out;
            }
            arm!(UnaryOp::Ln)
        }
        UnaryOp::Sqrt => divider!(UnaryOp::Sqrt),
        UnaryOp::Rsqrt => arm!(UnaryOp::Rsqrt),
        UnaryOp::Sin | UnaryOp::Cos => {
            let cos = matches!(op, UnaryOp::Cos);
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        super::simd_x86::sincos_f32_slice(&a[i * 8192..][..o.len()], o, cos);
                    });
                    return out;
                }
                super::simd_x86::sincos_f32_slice(a, &mut out, cos);
                return out;
            }
            arm!(op)
        }
        UnaryOp::Tanh => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TANH_SIGMOID_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        let s = &a[i * 8192..][..o.len()];
                        super::simd_x86::tanh_f32_slice(s, o);
                    });
                    return out;
                }
                super::simd_x86::tanh_f32_slice(a, &mut out);
                return out;
            }
            arm!(UnaryOp::Tanh)
        }
        UnaryOp::Sigmoid => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TANH_SIGMOID_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        let s = &a[i * 8192..][..o.len()];
                        super::simd_x86::sigmoid_f32_slice(s, o);
                    });
                    return out;
                }
                super::simd_x86::sigmoid_f32_slice(a, &mut out);
                return out;
            }
            arm!(UnaryOp::Sigmoid)
        }
        UnaryOp::Relu => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if cheap_par(a.len()) {
                    crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, o| {
                        let s = &a[i * CHEAP_CHUNK..][..o.len()];
                        super::simd_x86::relu_f32_slice(s, o);
                    });
                    return out;
                }
                super::simd_x86::relu_f32_slice(a, &mut out);
                return out;
            }
            arm!(UnaryOp::Relu)
        }
        UnaryOp::LeakyRelu(s) => cheap!(UnaryOp::LeakyRelu(s)),
        UnaryOp::Gelu => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                // the mode is read once for the whole tensor, so a concurrent `set_precision_mode` cannot mix two error levels in one result
                let fast = crate::gemm::precision_mode() == crate::gemm::PrecisionMode::Fastest;
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        let s = &a[i * 8192..][..o.len()];
                        super::simd_x86::gelu_f32_slice(s, o, fast);
                    });
                    return out;
                }
                super::simd_x86::gelu_f32_slice(a, &mut out, fast);
                return out;
            }
            arm!(UnaryOp::Gelu)
        }
        UnaryOp::Silu => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        let s = &a[i * 8192..][..o.len()];
                        super::simd_x86::silu_f32_slice(s, o);
                    });
                    return out;
                }
                super::simd_x86::silu_f32_slice(a, &mut out);
                return out;
            }
            arm!(UnaryOp::Silu)
        }
        UnaryOp::Elu(s) => arm!(UnaryOp::Elu(s)),
        UnaryOp::Softplus => {
            let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
            #[cfg(feature = "rayon")]
            if a.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| softplus_slice(&a[i * 8192..][..o.len()], o));
                return out;
            }
            softplus_slice(a, &mut out);
            out
        }
        UnaryOp::Square => cheap!(UnaryOp::Square),
        UnaryOp::Recip => divider!(UnaryOp::Recip),
        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round => {
            let mode = match op { UnaryOp::Floor => 0u8, UnaryOp::Ceil => 1, _ => 2 };
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if cheap_par(a.len()) {
                    crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, o| {
                        let s = &a[i * CHEAP_CHUNK..][..o.len()];
                        super::simd_x86::round_f32_slice(s, o, mode);
                    });
                    return out;
                }
                super::simd_x86::round_f32_slice(a, &mut out, mode);
                return out;
            }
            cheap!(op)
        }
        UnaryOp::Erf => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                        erf_slice(&a[i * 8192..][..o.len()], o);
                    });
                    return out;
                }
                erf_slice(a, &mut out);
                return out;
            }
            arm!(UnaryOp::Erf)
        }
        // the common integer powers as multiplications (they vectorize; `powf` is a libm call per element)
        UnaryOp::Powf(2.0) => cheap!(UnaryOp::Square),
        UnaryOp::Powf(-1.0) => cheap!(UnaryOp::Recip),
        // any other exponent: `exp(y ln x)` vectorized (2, 3 and the reciprocals keep their multiplications)
        UnaryOp::Powf(p) if ![1.0, 2.0, 3.0, -1.0, -2.0].contains(&p) && super::simd_x86::has_avx2_fma() => pow_vec(a, &[p as f32]),
        UnaryOp::Powf(p) => arm!(UnaryOp::Powf(p)),
        UnaryOp::AddScalar(v) => cheap!(UnaryOp::AddScalar(v)),
        UnaryOp::MulScalar(v) => cheap!(UnaryOp::MulScalar(v)),
        UnaryOp::Clamp(lo, hi) => {
            if super::simd_x86::has_avx2_fma() {
                let (l, h) = (lo as f32, hi as f32);
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if cheap_par(a.len()) {
                    crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, o| {
                        let s = &a[i * CHEAP_CHUNK..][..o.len()];
                        super::simd_x86::clamp_f32_slice(s, o, l, h);
                    });
                    return out;
                }
                super::simd_x86::clamp_f32_slice(a, &mut out, l, h);
                return out;
            }
            cheap!(UnaryOp::Clamp(lo, hi))
        }
        UnaryOp::LogicalNot => cheap!(UnaryOp::LogicalNot),
    }
}

/// Columns per task of a reduction over leading axes: 256 at most (a block's accumulators stay in L1), narrower when the matrix is
/// so slim that 256-wide blocks would leave most cores idle (1024 columns would otherwise make only four tasks).
/// Sum (or mean) of contiguous `[pre, red, post]` data over `red`, accumulated in `f64`, written as `[pre, post]`. Each `pre`
/// slab is independent and runs on its own thread.
fn reduce_middle<T: Copy + Default + Send + Sync>(
    v: &[T],
    pre: usize,
    red: usize,
    post: usize,
    mean: bool,
    add: fn(&mut [f64], &[T]),
    cast: fn(f64) -> T,
) -> Vec<T> {
    let mut out = vec![T::default(); pre * post];
    if pre == 0 || post == 0 {
        return out;
    }
    let denom = if mean { red as f64 } else { 1.0 };
    let body = |p: usize, dst: &mut [T]| {
        let mut acc = vec![0.0f64; post];
        let base = p * red * post;
        for r in 0..red {
            add(&mut acc, &v[base + r * post..base + (r + 1) * post]);
        }
        for (d, a) in dst.iter_mut().zip(acc) {
            *d = cast(a / denom);
        }
    };
    if pre * red * post >= 1 << 15 {
        crate::hot::for_chunks_mut(&mut out, post, body);
    } else {
        for (p, d) in out.chunks_mut(post).enumerate() {
            body(p, d);
        }
    }
    out
}

fn leading_block(outer: usize) -> usize {
    #[cfg(feature = "rayon")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "rayon"))]
    let threads = 1usize;
    ((outer / (2 * threads).max(1)) / 16 * 16).clamp(64, 256).min(outer).max(1)
}

/// The maximum of a non-empty slice, or `None` when an element is infinite or NaN. Eight compare-select lanes (one running
/// max is a serial chain, and without fast-math the compiler will not reorder it into vectors).
pub(crate) fn finite_max_f32(v: &[f32]) -> Option<f32> {
    let mut mx = [f32::NEG_INFINITY; 8];
    let mut bad = 0u32;
    let c8 = v.chunks_exact(8);
    let rem = c8.remainder();
    for c in c8 {
        for k in 0..8 {
            mx[k] = if c[k] > mx[k] { c[k] } else { mx[k] };
            bad |= u32::from(c[k].to_bits() & 0x7f80_0000 == 0x7f80_0000);
        }
    }
    let mut m = mx.iter().fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m });
    for &x in rem {
        m = if x > m { x } else { m };
        bad |= u32::from(x.to_bits() & 0x7f80_0000 == 0x7f80_0000);
    }
    (bad == 0).then_some(m)
}

/// [`add_f32_into_f64`] over a whole matrix, in parallel when it is large.
pub(crate) fn add_f32_into_f64_par(acc: &mut [f64], row: &[f32]) {
    if acc.len() >= 1 << 16 {
        let n = acc.len().min(row.len());
        crate::hot::for_chunks_mut(&mut acc[..n], 1 << 14, |i, a| add_f32_into_f64(a, &row[i << 14..][..a.len()]));
        return;
    }
    add_f32_into_f64(acc, row);
}

/// One output row of [`complex_gemm`]: `sr[j] + i si[j] = sum_p a_p * b_pj`, the terms of each column added in ascending `p` (the
/// order of the dot-product loop, so the result is the same to the bit); vectorized across the columns.
#[inline(always)]
fn complex_row_impl(a_row: &[(f64, f64)], bre: &[f64], bim: &[f64], sr: &mut [f64], si: &mut [f64]) {
    let n = sr.len();
    for (p, &(ar, ai)) in a_row.iter().enumerate() {
        let (br, bi) = (&bre[p * n..(p + 1) * n], &bim[p * n..(p + 1) * n]);
        for (((s_r, s_i), &x), &y) in sr.iter_mut().zip(si.iter_mut()).zip(br).zip(bi) {
            *s_r += ar * x - ai * y;
            *s_i += ar * y + ai * x;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn complex_row_avx2(a_row: &[(f64, f64)], bre: &[f64], bim: &[f64], sr: &mut [f64], si: &mut [f64]) {
    complex_row_impl(a_row, bre, bim, sr, si);
}

fn complex_row(a_row: &[(f64, f64)], bre: &[f64], bim: &[f64], sr: &mut [f64], si: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just detected
        unsafe { complex_row_avx2(a_row, bre, bim, sr, si) };
        return;
    }
    complex_row_impl(a_row, bre, bim, sr, si);
}

/// Batched complex matrix product in f64 (`cast` rounds each result once): the right operand is packed once per batch into split
/// real / imaginary rows and the output rows run on the warm workers (the strided dot-product loop on one thread was 27x the
/// reference's time).
#[allow(clippy::too_many_arguments)]
fn complex_gemm<T: Copy + Default + Into<f64> + Send + Sync + 'static>(
    a: &[[T; 2]],
    rs_a: isize,
    cs_a: isize,
    b: &[[T; 2]],
    rs_b: isize,
    cs_b: isize,
    offsets: &[(usize, usize)],
    m: usize,
    k: usize,
    n: usize,
    cast: impl Fn(f64) -> T + Copy + Send + Sync,
) -> Vec<[T; 2]> {
    let total = offsets.len() * m * n;
    let mut out: Vec<[T; 2]> = crate::pool::take::<[T; 2]>(total).unwrap_or_default();
    if out.len() != total {
        out = vec![[T::default(); 2]; total];
    }
    if total == 0 {
        return out;
    }
    let (mut bre, mut bim) = (vec![0.0f64; k * n], vec![0.0f64; k * n]);
    for (bi, &(off_a, off_b)) in offsets.iter().enumerate() {
        for p in 0..k {
            for j in 0..n {
                let v = b[(off_b as isize + p as isize * rs_b + j as isize * cs_b) as usize];
                (bre[p * n + j], bim[p * n + j]) = (v[0].into(), v[1].into());
            }
        }
        let (bre, bim) = (&bre, &bim);
        crate::hot::for_chunks_mut(&mut out[bi * m * n..(bi + 1) * m * n], n, |i, row| {
            let a_row: Vec<(f64, f64)> = (0..k)
                .map(|p| {
                    let v = a[(off_a as isize + i as isize * rs_a + p as isize * cs_a) as usize];
                    (v[0].into(), v[1].into())
                })
                .collect();
            let (mut sr, mut si) = (vec![0.0f64; n], vec![0.0f64; n]);
            complex_row(&a_row, bre, bim, &mut sr, &mut si);
            for ((o, &x), &y) in row.iter_mut().zip(&sr).zip(&si) {
                *o = [cast(x), cast(y)];
            }
        });
    }
    out
}

/// Slices at least this long are converted between `f32` and the half-width floats in parallel chunks.
const HALF_CONVERT_PAR: usize = 1 << 15;

fn has_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static F16C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F16C.get_or_init(|| std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `f32` -> `f16` with round-to-nearest-even: F16C eight lanes at a time where the CPU has it (the scalar software
/// conversion took ~4 ns per element), large slices in parallel. NaN stays NaN (F16C sets the quiet bit).
pub(crate) fn f32_to_f16_slice(src: &[f32], dst: &mut [f16]) {
    fn run(s: &[f32], d: &mut [f16]) {
        #[cfg(target_arch = "x86_64")]
        if has_f16c() {
            // SAFETY: AVX and F16C were detected.
            unsafe { f32_to_f16_f16c(s, d) };
            return;
        }
        for (o, &x) in d.iter_mut().zip(s) {
            *o = f16::from_f32(x);
        }
    }
    if cheap_par(src.len()) {
        let n = src.len();
        crate::hot::for_chunks_mut(&mut dst[..n], CHEAP_CHUNK, |i, d| run(&src[i * CHEAP_CHUNK..][..d.len()], d));
    } else {
        run(src, dst);
    }
}

/// `f16` -> `f32` (exact), F16C eight lanes at a time where available, large slices in parallel.
pub(crate) fn f16_to_f32_slice(src: &[f16], dst: &mut [f32]) {
    fn run(s: &[f16], d: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if has_f16c() {
            // SAFETY: AVX and F16C were detected.
            unsafe { f16_to_f32_f16c(s, d) };
            return;
        }
        for (o, &x) in d.iter_mut().zip(s) {
            *o = x.to_f32();
        }
    }
    if cheap_par(src.len()) {
        let n = src.len();
        crate::hot::for_chunks_mut(&mut dst[..n], CHEAP_CHUNK, |i, d| run(&src[i * CHEAP_CHUNK..][..d.len()], d));
    } else {
        run(src, dst);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f32_to_f16_f16c(s: &[f32], d: &mut [f16]) {
    use std::arch::x86_64::*;
    let n = s.len().min(d.len());
    let (sp, dp) = (s.as_ptr(), d.as_mut_ptr() as *mut u16);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for both slices; f16 is a transparent u16.
        unsafe {
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(sp.add(i)));
            _mm_storeu_si128(dp.add(i) as *mut __m128i, h);
        }
        i += 8;
    }
    for k in i..n {
        d[k] = f16::from_f32(s[k]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16_to_f32_f16c(s: &[f16], d: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = s.len().min(d.len());
    let (sp, dp) = (s.as_ptr() as *const u16, d.as_mut_ptr());
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for both slices; f16 is a transparent u16.
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(_mm_loadu_si128(sp.add(i) as *const __m128i))) };
        i += 8;
    }
    for k in i..n {
        d[k] = s[k].to_f32();
    }
}

/// Elementwise conversion of a slice in parallel chunks when it is large (the half-width types' branchy scalar
/// conversions otherwise ran on one core).
fn par_convert<A: Copy + Send + Sync, B: Copy + Send + Sync>(src: &[A], dst: &mut [B], f: impl Fn(A) -> B + Sync + Send) {
    if cheap_par(src.len()) {
        let n = src.len();
        crate::hot::for_chunks_mut(&mut dst[..n], CHEAP_CHUNK, |i, d| {
            for (o, &x) in d.iter_mut().zip(&src[i * CHEAP_CHUNK..]) {
                *o = f(x);
            }
        });
    } else {
        for (o, &x) in dst.iter_mut().zip(src) {
            *o = f(x);
        }
    }
}

/// Contiguous conversions between `f32` and `f16` / `bf16` (the casts of mixed-precision training), or None.
fn half_convert_fast(storage: &CpuStorage, layout: &Layout, dst: DType) -> Option<CpuStorage> {
    match (storage, dst) {
        (CpuStorage::F32(v), DType::F16) => {
            let s = &v[layout.contiguous_range_in(v.len())?];
            // a warm pooled buffer when one is free (fresh pages cost more than the conversion on Windows)
            let mut out = crate::pool::take::<f16>(s.len()).unwrap_or_else(|| vec![f16::ZERO; s.len()]);
            f32_to_f16_slice(s, &mut out);
            Some(CpuStorage::F16(out))
        }
        (CpuStorage::F32(v), DType::BF16) => {
            let s = &v[layout.contiguous_range_in(v.len())?];
            let mut out = crate::pool::take::<bf16>(s.len()).unwrap_or_else(|| vec![bf16::ZERO; s.len()]);
            par_convert(s, &mut out, bf16::from_f32);
            Some(CpuStorage::BF16(out))
        }
        (CpuStorage::F16(v), DType::F32) => {
            let s = &v[layout.contiguous_range_in(v.len())?];
            let mut out = crate::pool::take_f32(s.len()).unwrap_or_else(|| vec![0.0f32; s.len()]);
            f16_to_f32_slice(s, &mut out);
            Some(CpuStorage::F32(out))
        }
        (CpuStorage::BF16(v), DType::F32) => {
            let s = &v[layout.contiguous_range_in(v.len())?];
            let mut out = crate::pool::take_f32(s.len()).unwrap_or_else(|| vec![0.0f32; s.len()]);
            par_convert(s, &mut out, bf16::to_f32);
            Some(CpuStorage::F32(out))
        }
        _ => None,
    }
}

/// `acc[j] += row[j]` with the `f32` row converted to `f64`: a sum over many rows accumulates without the rounding of a long `f32` run.
#[inline]
fn add_f32_into_f64(acc: &mut [f64], row: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 was detected.
        unsafe { add_f32_into_f64_avx2(acc, row) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(row) {
        *a += v as f64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_f32_into_f64_avx2(acc: &mut [f64], row: &[f32]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(row.len());
    let (ap, rp) = (acc.as_mut_ptr(), row.as_ptr());
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for both slices.
        unsafe { _mm256_storeu_pd(ap.add(i), _mm256_add_pd(_mm256_loadu_pd(ap.add(i)), _mm256_cvtps_pd(_mm_loadu_ps(rp.add(i))))) };
        i += 4;
    }
    while i < n {
        unsafe { *ap.add(i) += *rp.add(i) as f64 };
        i += 1;
    }
}

/// Mean of an `f32` slice accumulated in `f64`: no rounding of a long `f32` running sum, so a row such as `1000 + noise` keeps its
/// mean to the last bit instead of to a few thousand ulps.
pub(crate) fn mean_f64(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    sum_f64_of_f32(x) / x.len() as f64
}

/// `sum(((x - hi) - lo)^2)` over a row, in `f32` lanes (eight partial sums, vectorized where AVX2 is available).
pub(crate) fn centered_sumsq(x: &[f32], hi: f32, lo: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected.
        return unsafe { centered_sumsq_avx2(x, hi, lo) };
    }
    let mut acc = [0.0f32; 8];
    let mut chunks = x.chunks_exact(8);
    for c in &mut chunks {
        for k in 0..8 {
            let d = (c[k] - hi) - lo;
            acc[k] += d * d;
        }
    }
    let tail: f32 = chunks.remainder().iter().map(|&v| ((v - hi) - lo) * ((v - hi) - lo)).sum();
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn centered_sumsq_avx2(x: &[f32], hi: f32, lo: f32) -> f32 {
    use std::arch::x86_64::*;
    let (n, p) = (x.len(), x.as_ptr());
    let (vhi, vlo) = (_mm256_set1_ps(hi), _mm256_set1_ps(lo));
    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n.
        let d0 = _mm256_sub_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(p.add(i)) }, vhi), vlo);
        let d1 = _mm256_sub_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(p.add(i + 8)) }, vhi), vlo);
        a0 = _mm256_fmadd_ps(d0, d0, a0);
        a1 = _mm256_fmadd_ps(d1, d1, a1);
        i += 16;
    }
    if i + 8 <= n {
        // SAFETY: i + 8 <= n.
        let d0 = _mm256_sub_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(p.add(i)) }, vhi), vlo);
        a0 = _mm256_fmadd_ps(d0, d0, a0);
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` holds eight f32.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(a0, a1)) };
    let mut total = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    while i < n {
        let d = (unsafe { *p.add(i) } - hi) - lo;
        total += d * d;
        i += 1;
    }
    total
}

/// Causal attention weights from raw scores `[rows / l, l, s]`: row `i` of each `[l, s]` block is `softmax(scale * scores[i, ..=i])`
/// over its first `min(i + 1, s)` entries and zero after (the top-left-aligned lower triangle). One pass in place of the scale, the
/// mask construction, the select and the softmax; `None` when a masked-in score is not finite (the composed path handles those).
/// The softmax of one row of finite values into `dst` (the row kernel of `softmax` over the last axis).
pub(crate) fn softmax_row_finite_f32(src_row: &[f32], dst_row: &mut [f32]) {
    if super::simd_x86::softmax_row_f32(src_row, dst_row) {
        return;
    }
    let mut m = f32::NEG_INFINITY;
    for &x in src_row {
        if x > m {
            m = x;
        }
    }
    // the exponentials in their own loop (it vectorizes); the ordered sum stays a separate scalar pass
    for (d, &x) in dst_row.iter_mut().zip(src_row.iter()) {
        *d = fast_exp_f32(x - m);
    }
    let mut sum = 0.0f32;
    for &e in dst_row.iter() {
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for d in dst_row.iter_mut() {
        *d *= inv;
    }
}

pub(crate) fn causal_scaled_softmax_f32(scores: &[f32], l: usize, s: usize, scale: f32) -> Option<Vec<f32>> {
    if l == 0 || s == 0 || scores.len() % (l * s) != 0 {
        return None;
    }
    let total = scores.len();
    let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
    let bad = std::sync::atomic::AtomicBool::new(false);
    let row = |r: usize, dst: &mut [f32]| {
        let valid = (r % l + 1).min(s);
        let src = &scores[r * s..r * s + valid];
        let mut tmp = [0.0f32; 1024];
        let mut heap;
        let tmp: &mut [f32] = if valid <= tmp.len() {
            &mut tmp[..valid]
        } else {
            heap = vec![0.0f32; valid];
            &mut heap[..]
        };
        let mut nonfinite = false;
        for (t, &x) in tmp.iter_mut().zip(src) {
            *t = x * scale;
            nonfinite |= !t.is_finite();
        }
        if nonfinite {
            bad.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let (head, tail) = dst.split_at_mut(valid);
        if !super::simd_x86::softmax_row_f32(tmp, head) {
            let m = tmp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (d, &x) in head.iter_mut().zip(tmp.iter()) {
                *d = fast_exp_f32(x - m);
                sum += *d;
            }
            let inv = 1.0 / sum;
            head.iter_mut().for_each(|d| *d *= inv);
        }
        tail.fill(0.0);
    };
    #[cfg(feature = "rayon")]
    if total >= 1 << 15 {
        let rows_per = (CHEAP_CHUNK / s).max(1);
        crate::hot::for_chunks_mut(&mut out, rows_per * s, |b, blk| {
            for (k, dst) in blk.chunks_mut(s).enumerate() {
                row(b * rows_per + k, dst);
            }
        });
        return if bad.load(std::sync::atomic::Ordering::Relaxed) { None } else { Some(out) };
    }
    for (r, dst) in out.chunks_mut(s).enumerate() {
        row(r, dst);
    }
    if bad.load(std::sync::atomic::Ordering::Relaxed) { None } else { Some(out) }
}

/// Sum of an `f32` slice accumulated in `f64` (vectorized with AVX2 where available).
pub(crate) fn sum_f64_of_f32(x: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 was detected.
        return unsafe { sum_f64_avx2(x) };
    }
    let mut acc = [0.0f64; 4];
    let mut chunks = x.chunks_exact(4);
    for c in &mut chunks {
        for k in 0..4 {
            acc[k] += c[k] as f64;
        }
    }
    let tail: f64 = chunks.remainder().iter().map(|&v| v as f64).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_f64_avx2(x: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let (n, p) = (x.len(), x.as_ptr());
    let mut i = 0usize;
    let mut acc = [_mm256_setzero_pd(); 4];
    while i + 16 <= n {
        for (k, a) in acc.iter_mut().enumerate() {
            // SAFETY: i + 16 <= n.
            *a = _mm256_add_pd(*a, _mm256_cvtps_pd(unsafe { _mm_loadu_ps(p.add(i + 4 * k)) }));
        }
        i += 16;
    }
    let sum4 = _mm256_add_pd(_mm256_add_pd(acc[0], acc[1]), _mm256_add_pd(acc[2], acc[3]));
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` holds four f64.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), sum4) };
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while i < n {
        total += unsafe { *p.add(i) } as f64;
        i += 1;
    }
    total
}

/// `sum(a[i] * b[i])` with the products and the sum carried out in `f64` (one rounding of the final result instead of one per
/// product and one per addition).
pub(crate) fn dot_f64_of_f32(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(feature = "rayon")]
    if n >= 65536 {
        // the chunk sums added in order (a parallel `sum` combines them in a tree shaped by the thread count)
        let mut parts = vec![0.0f64; n.div_ceil(16384)];
        let part = |i: usize, p: &mut f64| *p = dot_f64_chunk(&a[i * 16384..n.min((i + 1) * 16384)], &b[i * 16384..n.min((i + 1) * 16384)]);
        // below 2^18 only on warm threads: waking them cost 3x the scan. Same chunks either way, so the same result
        if n >= CHEAP_PAR_MIN || crate::hot::warm() {
            crate::hot::for_each_mut(&mut parts, part);
        } else {
            parts.iter_mut().enumerate().for_each(|(i, p)| part(i, p));
        }
        return parts.iter().sum::<f64>();
    }
    dot_f64_chunk(a, b)
}

/// `sum((a[i] - b[i])^2)`: the differences in `f32` (as a subtraction would store them), their squares and the sum in `f64`,
/// in blocks of 4096 added in order (so the result does not depend on the thread count).
pub(crate) fn sq_diff_sum_f64_of_f32(a: &[f32], b: &[f32]) -> f64 {
    diff_sum_f64_of_f32::<true>(a, b)
}

/// `sum(|a[i] - b[i]|)` with the differences in `f32` and the sum in `f64`, blocked as [`sq_diff_sum_f64_of_f32`].
pub(crate) fn abs_diff_sum_f64_of_f32(a: &[f32], b: &[f32]) -> f64 {
    diff_sum_f64_of_f32::<false>(a, b)
}

fn diff_sum_f64_of_f32<const SQ: bool>(a: &[f32], b: &[f32]) -> f64 {
    const C: usize = 4096;
    let n = a.len().min(b.len());
    let block = |i: usize| -> f64 {
        let (lo, hi) = (i * C, n.min((i + 1) * C));
        let mut buf = [0.0f32; C];
        let d = &mut buf[..hi - lo];
        for ((o, &x), &y) in d.iter_mut().zip(&a[lo..hi]).zip(&b[lo..hi]) {
            *o = x - y;
        }
        if SQ {
            dot_f64_chunk(d, d)
        } else {
            d.iter_mut().for_each(|v| *v = v.abs());
            sum_f64_of_f32(d)
        }
    };
    let blocks = n.div_ceil(C);
    #[cfg(feature = "rayon")]
    if n >= 1 << 15 {
        let mut parts = vec![0.0f64; blocks];
        crate::hot::for_each_mut(&mut parts, |i, p| *p = block(i));
        return parts.iter().sum();
    }
    (0..blocks).map(block).sum()
}

fn dot_f64_chunk(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected; both slices have the same length.
        return unsafe { dot_f64_avx2(a, b) };
    }
    let mut acc = [0.0f64; 4];
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for k in 0..4 {
            acc[k] += x[k] as f64 * y[k] as f64;
        }
    }
    let tail: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(&x, &y)| x as f64 * y as f64).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let (n, ap, bp) = (a.len().min(b.len()), a.as_ptr(), b.as_ptr());
    let mut i = 0usize;
    let mut acc = [_mm256_setzero_pd(); 4];
    while i + 16 <= n {
        for (k, s) in acc.iter_mut().enumerate() {
            // SAFETY: i + 16 <= n for both slices.
            let (x, y) = unsafe { (_mm256_cvtps_pd(_mm_loadu_ps(ap.add(i + 4 * k))), _mm256_cvtps_pd(_mm_loadu_ps(bp.add(i + 4 * k)))) };
            *s = _mm256_fmadd_pd(x, y, *s);
        }
        i += 16;
    }
    let sum4 = _mm256_add_pd(_mm256_add_pd(acc[0], acc[1]), _mm256_add_pd(acc[2], acc[3]));
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` holds four f64.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), sum4) };
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while i < n {
        total += unsafe { *ap.add(i) as f64 * *bp.add(i) as f64 };
        i += 1;
    }
    total
}

/// `acc[j] += a * x[j]` with the `f32` row widened to `f64` (the building block of a skinny matrix product that never materializes
/// an `f64` copy of the right-hand matrix).
pub(crate) fn axpy_f64_of_f32(acc: &mut [f64], x: &[f32], a: f64) {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected.
        unsafe { axpy_f64_avx2(acc, x, a) };
        return;
    }
    for (d, &v) in acc.iter_mut().zip(x) {
        *d += a * v as f64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f64_avx2(acc: &mut [f64], x: &[f32], a: f64) {
    use std::arch::x86_64::*;
    let n = acc.len().min(x.len());
    let (dp, xp) = (acc.as_mut_ptr(), x.as_ptr());
    let av = _mm256_set1_pd(a);
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for both slices.
        unsafe { _mm256_storeu_pd(dp.add(i), _mm256_fmadd_pd(av, _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i))), _mm256_loadu_pd(dp.add(i)))) };
        i += 4;
    }
    while i < n {
        unsafe { *dp.add(i) += a * *xp.add(i) as f64 };
        i += 1;
    }
}

/// The mean of a row as an unevaluated sum `hi + lo` of two `f32`s. `(x - hi) - lo` then centers a value with the accuracy of
/// the `f64` mean: `x - hi` is exact for values near the mean and `lo` carries what `f32` cannot hold of the mean.
pub(crate) fn center_split(x: &[f32]) -> (f32, f32) {
    let m = mean_f64(x);
    let hi = m as f32;
    (hi, (m - hi as f64) as f32)
}

/// `a op row` / `row op a` for a contiguous full-shape operand and a `[.., cols]` row broadcast over the leading dimensions
/// (a bias add, a per-feature scale): one vectorized slice kernel per row, rows in parallel. `None` when the layouts are
/// anything else, for the operation, or when no vector kernel exists on this machine.
fn f32_row_broadcast(a: &[f32], la: &Layout, b: &[f32], lb: &Layout, op: BinaryOp) -> Option<Vec<f32>> {
    let nd = la.ndim();
    if nd < 2 || lb.ndim() != nd || la.shape() != lb.shape() {
        return None;
    }
    // the vector kernels of this architecture (the x86 stubs do nothing on ARM and vice versa)
    #[cfg(target_arch = "aarch64")]
    use super::simd_arm as lanes;
    #[cfg(not(target_arch = "aarch64"))]
    use super::simd_x86 as lanes;
    let simd: fn(&[f32], &[f32], &mut [f32]) -> bool = match op {
        BinaryOp::Add => lanes::add_f32_slice,
        BinaryOp::Sub => lanes::sub_f32_slice,
        BinaryOp::Mul => lanes::mul_f32_slice,
        BinaryOp::Div => lanes::div_f32_slice,
        _ => return None,
    };
    #[cfg(target_arch = "aarch64")]
    let available = lanes::has_neon();
    #[cfg(not(target_arch = "aarch64"))]
    let available = lanes::has_avx2_fma();
    if !available {
        return None;
    }
    let cols = *la.shape().last()?;
    let total: usize = la.shape().iter().product();
    if cols < 8 || total < 4096 {
        return None;
    }
    let is_row = |l: &Layout| l.strides()[..nd - 1].iter().all(|&s| s == 0) && l.strides()[nd - 1] == 1;
    // (full operand, its range, row operand slice, the full operand is the left one)
    let (full, row, full_is_lhs): (&[f32], &[f32], bool) = if let Some(r) = la.contiguous_range_in(a.len())
        && is_row(lb)
        && lb.offset() + cols <= b.len()
    {
        (&a[r], &b[lb.offset()..lb.offset() + cols], true)
    } else if let Some(r) = lb.contiguous_range_in(b.len())
        && is_row(la)
        && la.offset() + cols <= a.len()
    {
        (&b[r], &a[la.offset()..la.offset() + cols], false)
    } else {
        return None;
    };
    let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
    // a kernel that declines a row leaves it unwritten, so any refusal abandons the whole fast path
    let declined = std::sync::atomic::AtomicBool::new(false);
    let kernel = |(o, f): (&mut [f32], &[f32])| {
        let handled = if full_is_lhs { simd(f, row, o) } else { simd(row, f, o) };
        if !handled {
            declined.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    #[cfg(feature = "rayon")]
    if cheap_par(total) {
        // row blocks of ~32K elements on the warm workers (rayon's wake-up and per-row splitting cost more than the rows)
        let rows_per = (CHEAP_CHUNK / cols).max(1);
        crate::hot::for_chunks_mut(&mut out[..], rows_per * cols, |ci, blk| {
            let f = &full[ci * rows_per * cols..][..blk.len()];
            blk.chunks_mut(cols).zip(f.chunks(cols)).for_each(kernel);
        });
        return (!declined.load(std::sync::atomic::Ordering::Relaxed)).then_some(out);
    }
    out.chunks_mut(cols).zip(full.chunks(cols)).for_each(kernel);
    (!declined.load(std::sync::atomic::Ordering::Relaxed)).then_some(out)
}

/// `(sum of e[i] over t[i] < 0 in f64, count of the other positions)`, eight lanes at a time with AVX2 where available.
fn sum_below_zero(t: &[f32], e: &[f32]) -> (f64, usize) {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 was detected; both slices have the same length.
        return unsafe { sum_below_zero_avx2(t, e) };
    }
    let (mut sum, mut other) = (0.0f64, 0usize);
    for (&t, &e) in t.iter().zip(e) {
        if t < 0.0 {
            sum += e as f64;
        } else {
            other += 1;
        }
    }
    (sum, other)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_below_zero_avx2(t: &[f32], e: &[f32]) -> (f64, usize) {
    use std::arch::x86_64::*;
    let n = t.len().min(e.len());
    let (tp, ep) = (t.as_ptr(), e.as_ptr());
    let zero = _mm256_setzero_ps();
    let (mut a0, mut a1) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let mut below = 0usize;
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for both slices.
        let (tv, ev) = unsafe { (_mm256_loadu_ps(tp.add(i)), _mm256_loadu_ps(ep.add(i))) };
        let m = _mm256_cmp_ps(tv, zero, _CMP_LT_OQ);
        let em = _mm256_and_ps(ev, m);
        a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm256_castps256_ps128(em)));
        a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(em)));
        below += _mm256_movemask_ps(m).count_ones() as usize;
        i += 8;
    }
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` holds four f64.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), _mm256_add_pd(a0, a1)) };
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while i < n {
        // SAFETY: i < n.
        let (tv, ev) = unsafe { (*tp.add(i), *ep.add(i)) };
        if tv < 0.0 {
            sum += ev as f64;
            below += 1;
        }
        i += 1;
    }
    (sum, n - below)
}

/// `dst[i] = ((src[i] as f64 - m as f64) - ln_sum) as f32`: four lanes at a time with AVX2 where available.
fn sub_shift_f64_f32(src: &[f32], dst: &mut [f32], m: f32, ln_sum: f64) {
    #[cfg(target_arch = "x86_64")]
    if super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 was detected.
        unsafe { sub_shift_f64_f32_avx2(src, dst, m, ln_sum) };
        return;
    }
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = ((x as f64 - m as f64) - ln_sum) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sub_shift_f64_f32_avx2(src: &[f32], dst: &mut [f32], m: f32, ln_sum: f64) {
    use std::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let (mv, lv) = (_mm256_set1_pd(m as f64), _mm256_set1_pd(ln_sum));
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for both slices.
        unsafe {
            let x = _mm256_cvtps_pd(_mm_loadu_ps(sp.add(i)));
            _mm_storeu_ps(dp.add(i), _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_sub_pd(x, mv), lv)));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: i < n.
        unsafe { *dp.add(i) = ((*sp.add(i) as f64 - m as f64) - ln_sum) as f32 };
        i += 1;
    }
}

/// Contiguous `f32` binary operation, one vectorized loop per operation (see [`f32_unary_contiguous`]).
fn f32_binary_contiguous(a: &[f32], b: &[f32], op: BinaryOp) -> Vec<f32> {
    macro_rules! arm {
        ($e:expr) => {
            f32_zip(a, b, |x, y| eval_bin_f32(x, y, $e))
        };
    }
    macro_rules! simd_bin {
        ($simd_fn:path) => {{
            let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
            #[cfg(feature = "rayon")]
            if cheap_par(a.len()) {
                crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, o| {
                    $simd_fn(&a[i * CHEAP_CHUNK..][..o.len()], &b[i * CHEAP_CHUNK..][..o.len()], o);
                });
                return out;
            }
            $simd_fn(a, b, &mut out);
            return out;
        }};
    }
    match op {
        BinaryOp::Add => {
            if super::simd_x86::has_avx2_fma() {
                simd_bin!(super::simd_x86::add_f32_slice);
            }
            if cfg!(target_arch = "aarch64") {
                simd_bin!(super::simd_arm::add_f32_slice);
            }
            arm!(BinaryOp::Add)
        }
        BinaryOp::Sub => {
            if super::simd_x86::has_avx2_fma() {
                simd_bin!(super::simd_x86::sub_f32_slice);
            }
            if cfg!(target_arch = "aarch64") {
                simd_bin!(super::simd_arm::sub_f32_slice);
            }
            arm!(BinaryOp::Sub)
        }
        BinaryOp::Mul => {
            if super::simd_x86::has_avx2_fma() {
                simd_bin!(super::simd_x86::mul_f32_slice);
            }
            if cfg!(target_arch = "aarch64") {
                simd_bin!(super::simd_arm::mul_f32_slice);
            }
            arm!(BinaryOp::Mul)
        }
        BinaryOp::Div => {
            if super::simd_x86::has_avx2_fma() {
                simd_bin!(super::simd_x86::div_f32_slice);
            }
            if cfg!(target_arch = "aarch64") {
                simd_bin!(super::simd_arm::div_f32_slice);
            }
            arm!(BinaryOp::Div)
        }
        BinaryOp::Maximum => arm!(BinaryOp::Maximum),
        BinaryOp::Minimum => arm!(BinaryOp::Minimum),
        BinaryOp::Pow => {
            if super::simd_x86::has_avx2_fma() {
                return pow_vec(a, b);
            }
            arm!(BinaryOp::Pow)
        }
        BinaryOp::Fmod => arm!(BinaryOp::Fmod),
        BinaryOp::Remainder => arm!(BinaryOp::Remainder),
        BinaryOp::FloorDiv => arm!(BinaryOp::FloorDiv),
    }
}

/// The smallest and largest storage index a layout can reach, or `None` if it has no elements.
fn layout_extent(l: &Layout) -> Option<(isize, isize)> {
    let (mut lo, mut hi) = (l.offset() as isize, l.offset() as isize);
    for (&d, &st) in l.shape().iter().zip(l.strides()) {
        if d == 0 {
            return None;
        }
        let span = (d as isize - 1) * st;
        if span < 0 { lo += span } else { hi += span }
    }
    Some((lo, hi))
}

/// A contiguous copy of a view whose second-to-last dimension is the unit-stride one (a transposed matrix or batch of
/// them), copied in 32 x 32 tiles: reading such a view row by row touches a new cache line for every element (a 512 x 512
/// transpose took about 200 us that way). `None` for any other layout.
fn tiled_transpose_copy<T: Copy + Send + Sync + 'static>(v: &[T], la: &Layout) -> Option<Vec<T>> {
    let shape = la.shape();
    let nd = shape.len();
    if nd < 2 {
        return None;
    }
    let (rows, cols) = (shape[nd - 2], shape[nd - 1]);
    let (sr, sc) = (la.strides()[nd - 2], la.strides()[nd - 1]);
    if sr != 1 || sc <= 1 || rows < 16 || cols < 16 {
        return None;
    }
    let total: usize = shape.iter().product();
    let (lo, hi) = layout_extent(la)?;
    if lo < 0 || hi as usize >= v.len() {
        return None;
    }
    let lead = &shape[..nd - 2];
    let ls = &la.strides()[..nd - 2];
    let plane = rows * cols;
    const TILE: usize = 32;
    let strips = rows.div_ceil(TILE);
    // one strip = TILE output rows of one plane, copied tile by tile (each tile stays in L1 on both sides)
    let copy_strip = |unit: usize, out: &mut [T]| {
        let (p, i0) = (unit / strips, (unit % strips) * TILE);
        let (mut base, mut rem) = (la.offset() as isize, p);
        for d in (0..lead.len()).rev() {
            base += (rem % lead[d]) as isize * ls[d];
            rem /= lead[d];
        }
        let h = out.len() / cols;
        // each tile staged on the stack: writing its columns straight into `out` put 32 rows a power of two apart into the
        // same few cache sets
        let mut tile = [v[lo as usize]; TILE * TILE];
        for j0 in (0..cols).step_by(TILE) {
            let w = TILE.min(cols - j0);
            for k in 0..w {
                let col = (base + (j0 + k) as isize * sc) as usize + i0;
                for (ii, &x) in v[col..col + h].iter().enumerate() {
                    tile[ii * TILE + k] = x;
                }
            }
            for ii in 0..h {
                out[ii * cols + j0..ii * cols + j0 + w].copy_from_slice(&tile[ii * TILE..ii * TILE + w]);
            }
        }
    };
    let mut out: Vec<T> = match crate::pool::take::<T>(total) {
        Some(b) => b,
        None => vec![v[lo as usize]; total],
    };
    if plane == 0 {
        return Some(out);
    }
    // strips never straddle planes: every plane is split on its own
    let units = |o: &mut [T], f: &(dyn Fn(usize, &mut [T]) + Sync)| {
        #[cfg(feature = "rayon")]
        if total >= 16384 {
            if total == plane {
                // one matrix: on the warm threads (waking the cold pool cost more than a 256 x 512 copy)
                crate::hot::for_chunks_mut(o, TILE * cols, f);
                return;
            }
            o.par_chunks_mut(plane).enumerate().for_each(|(p, pl)| {
                pl.par_chunks_mut(TILE * cols).enumerate().for_each(|(s, st)| f(p * strips + s, st));
            });
            return;
        }
        for (p, pl) in o.chunks_mut(plane).enumerate() {
            for (s, st) in pl.chunks_mut(TILE * cols).enumerate() {
                f(p * strips + s, st);
            }
        }
    };
    units(&mut out, &copy_strip);
    Some(out)
}

/// `f` over every element of a strided layout, one tight loop per row of the last dimension (a slice for stride 1, one
/// evaluation filled across the row for stride 0, `step_by` otherwise), rows in parallel when large. The per-element
/// odometer walk this replaces cost about 10x a contiguous pass (an expanded gradient, a transposed view, ...).
fn strided_map<T, U, F>(a: &[T], la: &Layout, f: F) -> Option<Vec<U>>
where
    T: Copy + Send + Sync,
    U: Copy + Default + Send + Sync + 'static,
    F: Fn(T) -> U + Sync,
{
    strided_map_core(a, la, f, None)
}

/// `f` of every element of the view `la`, written straight into `dst` (exactly the view's element count; the returned vector is
/// then empty), or into a new pooled buffer without one. `None` for a view this does not handle.
pub(crate) fn strided_map_into<T, U, F>(a: &[T], la: &Layout, f: F, dst: &mut [U]) -> bool
where
    T: Copy + Send + Sync,
    U: Copy + Default + Send + Sync + 'static,
    F: Fn(T) -> U + Sync,
{
    strided_map_core(a, la, f, Some(dst)).is_some()
}

fn strided_map_core<T, U, F>(a: &[T], la: &Layout, f: F, dst: Option<&mut [U]>) -> Option<Vec<U>>
where
    T: Copy + Send + Sync,
    U: Copy + Default + Send + Sync + 'static,
    F: Fn(T) -> U + Sync,
{
    if la.shape().is_empty() {
        return None;
    }
    // trailing size-1 dimensions do not move the address: without them the rows are the last real dimension (a
    // `narrow(-1, i, 1)` of `[..., n, 2]` pairs was gathered one element per row, 7x a contiguous copy's time)
    let keep = la.shape().iter().rposition(|&d| d != 1).map_or(1, |i| i + 1);
    let (shape, strides) = (&la.shape()[..keep], &la.strides()[..keep]);
    let nd = shape.len();
    let total: usize = shape.iter().product();
    let cols = shape[nd - 1];
    if total == 0 || cols == 0 {
        return Some(Vec::new());
    }
    let (lo, hi) = layout_extent(la)?;
    if lo < 0 || hi as usize >= a.len() {
        return None;
    }
    let s = strides[nd - 1];
    let lead = &shape[..nd - 1];
    let ls = &strides[..nd - 1];
    let o = la.offset() as isize;
    // the row starting at storage position `p`
    let row = |p: isize, out: &mut [U]| {
        let p = p as usize;
        match s {
            1 => out.iter_mut().zip(&a[p..p + cols]).for_each(|(dst, &x)| *dst = f(x)),
            0 => {
                let y = f(a[p]);
                out.iter_mut().for_each(|dst| *dst = y);
            }
            // every other element (`x[..., ::2]`): eight outputs from sixteen contiguous inputs, a fixed pattern the compiler
            // turns into shuffles (`step_by` loaded one element at a time)
            2 => {
                let full = cols / 8;
                let mut done = 0;
                for (blk, d) in out.chunks_exact_mut(8).enumerate().take(full) {
                    let Some(sv) = a.get(p + blk * 16..p + blk * 16 + 16) else { break };
                    for k in 0..8 {
                        d[k] = f(sv[2 * k]);
                    }
                    done = blk + 1;
                }
                for j in done * 8..cols {
                    out[j] = f(a[p + 2 * j]);
                }
            }
            s if s > 1 => out.iter_mut().zip(a[p..].iter().step_by(s as usize)).for_each(|(dst, &x)| *dst = f(x)),
            // a reversed row (flip): read the row's span backwards as a slice
            // (eight at a time from the end, a fixed-size reversal the compiler turns into shuffles)
            -1 => {
                let mut oc = out.chunks_exact_mut(8);
                let mut sc = a[p + 1 - cols..=p].rchunks_exact(8);
                for (d, sv) in (&mut oc).zip(&mut sc) {
                    for k in 0..8 {
                        d[k] = f(sv[7 - k]);
                    }
                }
                for (dst, &x) in oc.into_remainder().iter_mut().zip(sc.remainder().iter().rev()) {
                    *dst = f(x);
                }
            }
            _ => {
                for (j, dst) in out.iter_mut().enumerate() {
                    *dst = f(a[(p as isize + j as isize * s) as usize]);
                }
            }
        }
    };
    // every element is written below, so a pooled buffer's old contents never show
    let mut owned = Vec::new();
    let out: &mut [U] = match dst {
        Some(d) => {
            if d.len() != total {
                return None;
            }
            d
        }
        None => {
            owned = crate::pool::take::<U>(total).unwrap_or_else(|| vec![U::default(); total]);
            &mut owned[..]
        }
    };
    // short rows go to the threads in blocks (one task per row of a few elements cost more than the copy)
    // (32K-element blocks once the copy is big enough for several of them: smaller tasks were slower across the E-cores)
    let rows_per = if total >= 4 * CHEAP_CHUNK { (CHEAP_CHUNK / cols).max(1) } else { (4096 / cols).max(1) };
    // a block's first row position from its index, the rest by stepping the leading coordinates (a division per leading
    // dimension and row made a permuted copy with 2-element rows, `pixel_shuffle`, 2x the reference's time)
    let block = |b: usize, chunk: &mut [U]| {
        let mut coord = [0usize; 16];
        let nl = lead.len();
        let (mut p, mut rem) = (o, b * rows_per);
        if nl > coord.len() {
            // deeper than any real tensor: per-row positions
            for (i, r) in chunk.chunks_mut(cols).enumerate() {
                let (mut q, mut rem) = (o, b * rows_per + i);
                for d in (0..nl).rev() {
                    q += (rem % lead[d]) as isize * ls[d];
                    rem /= lead[d];
                }
                row(q, r);
            }
            return;
        }
        for d in (0..nl).rev() {
            coord[d] = rem % lead[d];
            rem /= lead[d];
            p += coord[d] as isize * ls[d];
        }
        for r in chunk.chunks_mut(cols) {
            row(p, r);
            for d in (0..nl).rev() {
                coord[d] += 1;
                p += ls[d];
                if coord[d] < lead[d] {
                    break;
                }
                p -= lead[d] as isize * ls[d];
                coord[d] = 0;
            }
        }
    };
    #[cfg(feature = "rayon")]
    if total >= 16384 {
        crate::hot::for_chunks_mut(out, cols * rows_per, block);
        return Some(owned);
    }
    out.chunks_mut(cols * rows_per).enumerate().for_each(|(b, chunk)| block(b, chunk));
    Some(owned)
}

/// Writes (or accumulates, per `f`) `src` into the contiguous `dst` of shape `shp` at the indices `idx` (already range
/// checked, negative ones wrap) along `ax`, in the index's row-major order.
///
/// Only entries that differ along `ax` alone can meet in one element, so the blocks before `ax` are independent tasks, and
/// with few of them (a scatter along the first axis) the columns after it are.
/// `false` when an index lies outside `[-dim, dim)`: that element is skipped (the caller discards `dst` and reports the error),
/// so the index is read once instead of a validation pass before the walk.
#[must_use]
fn scatter_walk<T: Copy + Send + Sync, F: Fn(&mut T, T) + Sync + Send>(dst: &mut [T], src: &[T], idx: &[i64], shp: &[usize], idx_shape: &[usize], ax: usize, f: F) -> bool {
    const BLOCK: usize = 8192;
    if idx.is_empty() {
        return true;
    }
    let (nd, dim, k) = (shp.len(), shp[ax], idx_shape[ax]);
    let prod = |s: &[usize]| s.iter().product::<usize>();
    assert!(idx_shape.len() == nd && (0..nd).all(|d| d == ax || idx_shape[d] <= shp[d]));
    assert!(dst.len() == prod(shp) && idx.len() == prod(idx_shape) && src.len() == idx.len());
    let (outer, inner, step) = (prod(&idx_shape[..ax]), prod(&idx_shape[ax + 1..]), prod(&shp[ax + 1..]));
    // where the `n`-th position of the index's dims `from..to` lies among the destination's
    let place = |mut n: usize, from: usize, to: usize| {
        let (mut at, mut stride) = (0, 1);
        for d in (from..to).rev() {
            at += n % idx_shape[d] * stride;
            n /= idx_shape[d];
            stride *= shp[d];
        }
        at
    };
    let same_outer = idx_shape[..ax] == shp[..ax];
    let cols: Option<Vec<usize>> = (idx_shape[ax + 1..] != shp[ax + 1..]).then(|| (0..inner).map(|j| place(j, ax + 1, nd)).collect());
    let base = dst.as_mut_ptr() as usize;
    let bad = std::sync::atomic::AtomicBool::new(false);
    let walk = |os: std::ops::Range<usize>, js: std::ops::Range<usize>| {
        for o in os {
            let at = (if same_outer { o } else { place(o, 0, ax) }) * dim * step;
            // SAFETY: `at` is the start of a block of `dim * step` elements of `dst`, `r < dim` is checked and `c < step`, so
            // the element is in bounds; no two tasks share an (outer block, column) pair, so none writes another's element.
            let put = |r: i64, c: usize, v: T| unsafe {
                let r = if r < 0 { r.wrapping_add(dim as i64) } else { r };
                if (r as u64) < dim as u64 {
                    f(&mut *(base as *mut T).add(at + r as usize * step + c), v);
                } else {
                    bad.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            };
            if inner == 1 {
                let at = o * k..(o + 1) * k;
                idx[at.clone()].iter().zip(&src[at]).for_each(|(&r, &v)| put(r, 0, v));
                continue;
            }
            for p in o * k..(o + 1) * k {
                let at = p * inner + js.start..p * inner + js.end;
                let row = idx[at.clone()].iter().zip(&src[at]).zip(js.clone());
                match &cols {
                    None => row.for_each(|((&r, &v), j)| put(r, j, v)),
                    Some(cols) => row.for_each(|((&r, &v), j)| put(r, cols[j], v)),
                }
            }
        }
    };
    // column strips at least 16 wide (a 64-byte line of f32, so no two tasks write one line): a 64 floor left one outer
    // block of 256 columns on 4 tasks
    let (blocks, width) = ((BLOCK / (k * inner)).max(1), (BLOCK / (k * outer)).max(16));
    if idx.len() >= 2 * BLOCK && outer >= 8 {
        crate::hot::for_each(outer.div_ceil(blocks), |t| walk(t * blocks..outer.min((t + 1) * blocks), 0..inner));
    } else if idx.len() >= 2 * BLOCK && inner > width {
        crate::hot::for_each(inner.div_ceil(width), |t| walk(0..outer, t * width..inner.min((t + 1) * width)));
    } else {
        walk(0..outer, 0..inner);
    }
    !bad.into_inner()
}

/// Whether the view `lv` lies inside a buffer of `n_out` elements and reaches none of them twice: taken by increasing
/// |stride|, each dimension steps past everything the smaller ones reach.
fn reaches_once(lv: &Layout, n_out: usize) -> bool {
    let mut dims: Vec<(usize, usize)> =
        lv.shape().iter().zip(lv.strides()).filter(|(n, _)| **n > 1).map(|(&n, &s)| (s.unsigned_abs(), n)).collect();
    dims.sort_unstable();
    let mut reach = 0usize;
    for &(s, n) in &dims {
        if s <= reach {
            return false;
        }
        match s.checked_mul(n - 1).and_then(|span| reach.checked_add(span)) {
            Some(r) => reach = r,
            None => return false,
        }
    }
    stays_inside(lv, n_out)
}

/// Whether the non-empty layout only touches elements of a buffer of `len`.
fn stays_inside(l: &Layout, len: usize) -> bool {
    layout_extent(l).is_some_and(|(lo, hi)| lo >= 0 && (hi as usize) < len)
}

/// `f(p, q)` for every row (last dimension) of two layouts of one shape, `p` and `q` the offsets of its first element in
/// each; blocks of rows in parallel when large.
fn for_rows(lv: &Layout, la: &Layout, f: impl Fn(isize, isize) + Sync + Send) {
    const BLOCK: usize = 8192;
    let shape = lv.shape();
    let k = shape.len().saturating_sub(1);
    let cols = shape.last().map_or(1, |&c| c.max(1));
    let rows: usize = shape[..k].iter().product();
    let run = |from: usize, to: usize| {
        for r in from..to {
            let (mut p, mut q, mut rem) = (lv.offset() as isize, la.offset() as isize, r);
            for d in (0..k).rev() {
                let c = (rem % shape[d]) as isize;
                rem /= shape[d];
                p += c * lv.strides()[d];
                q += c * la.strides()[d];
            }
            f(p, q);
        }
    };
    let per = (BLOCK / cols).max(1);
    if rows * cols >= 2 * BLOCK && rows > per {
        crate::hot::for_each(rows.div_ceil(per), |b| run(b * per, rows.min((b + 1) * per)));
    } else {
        run(0, rows);
    }
}

/// The view `lv` of `dst` `+= a` (layout `la`), in place. `false` (nothing done) when the shapes differ or an element would
/// be reached twice.
fn add_rows<T: Copy + std::ops::AddAssign + Send + Sync>(dst: &mut [T], lv: &Layout, a: &[T], la: &Layout) -> bool {
    if la.shape() != lv.shape() || !reaches_once(lv, dst.len()) || !stays_inside(la, a.len()) {
        return false;
    }
    let cols = lv.shape().last().copied().unwrap_or(1);
    let (s, t) = (lv.strides().last().copied().unwrap_or(1), la.strides().last().copied().unwrap_or(1));
    let base = dst.as_mut_ptr() as usize;
    for_rows(lv, la, |p, q| {
        // SAFETY: both layouts stay inside their buffers and no two positions of `lv` coincide (checked above), so the rows
        // added to in parallel are disjoint.
        unsafe {
            let d = (base as *mut T).offset(p);
            if s == 1 && t == 1 {
                let row = std::slice::from_raw_parts_mut(d, cols);
                row.iter_mut().zip(&a[q as usize..q as usize + cols]).for_each(|(o, &x)| *o += x);
            } else if s == 1 && t == 0 {
                let x = a[q as usize];
                std::slice::from_raw_parts_mut(d, cols).iter_mut().for_each(|o| *o += x);
            } else {
                for j in 0..cols as isize {
                    *d.offset(j * s) += *a.get_unchecked((q + j * t) as usize);
                }
            }
        }
    });
    true
}

/// `view_scatter`'s fast path: the rows (last dimension) of `a` written into the view `lv` of a zeroed contiguous output of
/// `n_out` elements, one slice copy per row where the view's rows are unit-stride, rows in parallel when large. The generic
/// walk it replaces cost about 10 ns per element, which made the backward of `h[:, :64]` on a 1M-element `h` 20x the
/// reference's. Only for views that reach no output element twice (slices, narrows, selects, flips), where writing equals
/// the generic walk's adding into zeros; `None` declines any other view.
fn scatter_rows<T: Copy + Default + Send + Sync + 'static>(a: &[T], la: &Layout, lv: &Layout, n_out: usize) -> Option<Vec<T>> {
    let shape = lv.shape();
    let total: usize = shape.iter().product();
    // (the source is read through its own layout: a broadcast gradient, of a `sum`, was written out in full first)
    if shape.is_empty() || la.shape() != shape || total == 0 || total > n_out || !reaches_once(lv, n_out) || !stays_inside(la, a.len()) {
        return None;
    }
    // a view with as many elements as the output covers all of it, so a pooled buffer needs no clearing
    let mut out = match crate::pool::take::<T>(n_out) {
        Some(mut b) => {
            if total < n_out {
                par_fill(&mut b, T::default());
            }
            b
        }
        None => vec![T::default(); n_out],
    };
    let last = shape.len() - 1;
    let (cols, s, t) = (shape[last], lv.strides()[last], la.strides()[last]);
    let base = out.as_mut_ptr() as usize;
    for_rows(lv, la, |p, q| {
        // SAFETY: both layouts stay inside their buffers and no two positions of `lv` coincide (checked above), so the rows
        // written in parallel are disjoint.
        unsafe {
            let d = (base as *mut T).offset(p);
            match (s, t) {
                (1, 1) => std::ptr::copy_nonoverlapping(a.as_ptr().offset(q), d, cols),
                (1, 0) => std::slice::from_raw_parts_mut(d, cols).fill(a[q as usize]),
                // a reversed row (`flip`), taken from its lowest address up
                (-1, 0) => std::slice::from_raw_parts_mut(d.offset(1 - cols as isize), cols).fill(a[q as usize]),
                (-1, 1) => {
                    let row = std::slice::from_raw_parts_mut(d.offset(1 - cols as isize), cols);
                    row.iter_mut().rev().zip(&a[q as usize..q as usize + cols]).for_each(|(o, &x)| *o = x);
                }
                _ => {
                    for j in 0..cols as isize {
                        *d.offset(j * s) = *a.get_unchecked((q + j * t) as usize);
                    }
                }
            }
        }
    });
    Some(out)
}

/// Binary kernel for two arbitrary layouts of one shape (broadcast dims have stride 0, views any stride): the leading
/// dimensions are walked row by row (in parallel for large outputs) and the last dimension runs as a tight loop, with
/// slice-based fast paths for the stride pairs that occur in practice. `None` if a layout does not fit its storage.
fn strided_binary<T, U, F>(a: &[T], la: &Layout, b: &[T], lb: &Layout, f: F) -> Option<Vec<U>>
where
    T: Copy + Send + Sync + 'static,
    U: Copy + Default + Send + Sync + 'static,
    F: Fn(T, T) -> U + Sync,
{
    let shape = la.shape();
    let nd = shape.len();
    if nd == 0 || shape != lb.shape() {
        return None;
    }
    let (alo, ahi) = layout_extent(la)?;
    let (blo, bhi) = layout_extent(lb)?;
    if alo < 0 || blo < 0 || ahi as usize >= a.len() || bhi as usize >= b.len() {
        return None;
    }
    let cols = shape[nd - 1];
    let total: usize = shape.iter().product();
    if let (Some(ra), Some(rb)) = (la.contiguous_range_in(a.len()), lb.contiguous_range_in(b.len())) {
        let sa = &a[ra];
        let sb = &b[rb];
        let mut out = crate::pool::take::<U>(total).unwrap_or_else(|| vec![U::default(); total]);
        #[cfg(feature = "rayon")]
        if total >= 16384 {
            crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                let (x, y) = (&sa[i * 8192..][..o.len()], &sb[i * 8192..][..o.len()]);
                for ((dst, &lhs), &rhs) in o.iter_mut().zip(x).zip(y) {
                    *dst = f(lhs, rhs);
                }
            });
            return Some(out);
        }
        for ((dst, &lhs), &rhs) in out.iter_mut().zip(sa).zip(sb) {
            *dst = f(lhs, rhs);
        }
        return Some(out);
    }
    let (sa, sb) = (la.strides()[nd - 1], lb.strides()[nd - 1]);
    let lead = &shape[..nd - 1];
    let (lsa, lsb) = (&la.strides()[..nd - 1], &lb.strides()[..nd - 1]);
    let (oa, ob) = (la.offset() as isize, lb.offset() as isize);
    // `out` is the piece of row `r` that starts at column `col`
    let row = |r: usize, col: usize, out: &mut [U]| {
        // storage offsets of the first element of row `r`
        let (mut pa, mut pb, mut rem) = (oa, ob, r);
        for d in (0..lead.len()).rev() {
            let c = (rem % lead[d]) as isize;
            rem /= lead[d];
            pa += c * lsa[d];
            pb += c * lsb[d];
        }
        let (pa, pb) = ((pa + col as isize * sa) as usize, (pb + col as isize * sb) as usize);
        let cols = out.len();
        match (sa, sb) {
            (1, 1) => out.iter_mut().zip(&a[pa..pa + cols]).zip(&b[pb..pb + cols]).for_each(|((o, &x), &y)| *o = f(x, y)),
            (1, 0) => {
                let y = b[pb];
                out.iter_mut().zip(&a[pa..pa + cols]).for_each(|(o, &x)| *o = f(x, y));
            }
            (0, 1) => {
                let x = a[pa];
                out.iter_mut().zip(&b[pb..pb + cols]).for_each(|(o, &y)| *o = f(x, y));
            }
            (sa, 1) if sa > 1 => out.iter_mut().zip(a[pa..].iter().step_by(sa as usize)).zip(&b[pb..pb + cols]).for_each(|((o, &x), &y)| *o = f(x, y)),
            (1, sb) if sb > 1 => out.iter_mut().zip(&a[pa..pa + cols]).zip(b[pb..].iter().step_by(sb as usize)).for_each(|((o, &x), &y)| *o = f(x, y)),
            _ => {
                for (j, o) in out.iter_mut().enumerate() {
                    let j = j as isize;
                    *o = f(a[(pa as isize + j * sa) as usize], b[(pb as isize + j * sb) as usize]);
                }
            }
        }
    };
    let mut out = crate::pool::take::<U>(total).unwrap_or_else(|| vec![U::default(); total]);
    #[cfg(feature = "rayon")]
    if cheap_par(total) {
        // 32K-element blocks (cache-sized tasks: more, smaller ones were slower across the E-cores), by element range so
        // that one long row (a 1-D strided operand) is shared out too
        crate::hot::for_chunks_mut(&mut out, CHEAP_CHUNK, |i, mut block| {
            let mut at = i * CHEAP_CHUNK;
            while !block.is_empty() {
                let len = (cols - at % cols).min(block.len());
                let (piece, rest) = block.split_at_mut(len);
                row(at / cols, at % cols, piece);
                block = rest;
                at += len;
            }
        });
        return Some(out);
    }
    out.chunks_mut(cols).enumerate().for_each(|(r, o)| row(r, 0, o));
    Some(out)
}

/// `where` over three arbitrary layouts of one shape, row by row: a row of stride 1 is used in place, any other is
/// splatted or gathered into a reused row buffer, so the selection loop stays branch-free. `None` if a layout does not
/// fit its storage (or is 0-d).
fn strided_select<T>(c: &[bool], lc: &Layout, t: &[T], lt: &Layout, f: &[T], lf: &Layout) -> Option<Vec<T>>
where
    T: Copy + Default + Send + Sync + 'static,
{
    let shape = lc.shape();
    let cols = *shape.last()?;
    let total: usize = shape.iter().product();
    if total == 0 {
        return Some(Vec::new());
    }
    for (l, len) in [(lc, c.len()), (lt, t.len()), (lf, f.len())] {
        let (lo, hi) = layout_extent(l)?;
        if lo < 0 || hi as usize >= len {
            return None;
        }
    }
    // `len` elements of row `r` from column `col`
    fn row<'a, U: Copy>(v: &'a [U], l: &Layout, mut r: usize, col: usize, len: usize, buf: &'a mut Vec<U>) -> &'a [U] {
        let (shape, strides) = (l.shape(), l.strides());
        let last = shape.len() - 1;
        let step = strides[last];
        let mut start = l.offset() as isize;
        for d in (0..last).rev() {
            start += (r % shape[d]) as isize * strides[d];
            r /= shape[d];
        }
        start += col as isize * step;
        if step == 1 {
            return &v[start as usize..][..len];
        }
        buf.clear();
        if step == 0 {
            buf.resize(len, v[start as usize]);
        } else {
            buf.extend((0..len as isize).map(|j| v[(start + j * step) as usize]));
        }
        buf
    }
    let run = |mut at: usize, mut block: &mut [T]| {
        let (mut bc, mut bt, mut bf) = (Vec::new(), Vec::new(), Vec::new());
        while !block.is_empty() {
            let (r, col) = (at / cols, at % cols);
            let len = (cols - col).min(block.len());
            let (out, rest) = block.split_at_mut(len);
            let (cr, tr, fr) = (row(c, lc, r, col, len, &mut bc), row(t, lt, r, col, len, &mut bt), row(f, lf, r, col, len, &mut bf));
            for (((o, &m), &x), &y) in out.iter_mut().zip(cr).zip(tr).zip(fr) {
                *o = if m { x } else { y };
            }
            block = rest;
            at += len;
        }
    };
    let mut out = crate::pool::take::<T>(total).unwrap_or_else(|| vec![T::default(); total]);
    #[cfg(feature = "rayon")]
    if cheap_par(total) {
        crate::hot::for_chunks_mut(&mut out, CHEAP_CHUNK, |i, block| run(i * CHEAP_CHUNK, block));
        return Some(out);
    }
    run(0, &mut out);
    Some(out)
}

/// Host-memory storage supporting all 8 [`DType`] variants.
#[derive(Clone, Debug, PartialEq)]
pub enum CpuStorage {
    Bool(Vec<bool>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    F16(Vec<f16>),
    BF16(Vec<bf16>),
    F8E4M3(Vec<f8e4m3>),
    F8E5M2(Vec<f8e5m2>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    C64(Vec<[f32; 2]>),
    C128(Vec<[f64; 2]>),
}

/// Exact `base^exp` for integer-pow validation, computed in i128 so any
/// overflow of the true value is observable. None when `exp < 0` (no
/// integer value) or the true value exceeds i128 (hence every dtype).
fn int_pow_exact(base: i64, exp: i64) -> Option<i128> {
    if exp < 0 {
        return None;
    }
    if exp == 0 {
        return Some(1);
    }
    if base == 0 || base == 1 {
        return Some(base as i128);
    }
    if base == -1 {
        return Some(if exp % 2 == 0 { 1 } else { -1 });
    }
    let mut k = u32::try_from(exp).ok()?;
    let mut result: i128 = 1;
    let mut b = base as i128;
    while k > 0 {
        if k & 1 == 1 {
            result = result.checked_mul(b)?;
        }
        k >>= 1;
        if k > 0 {
            b = b.checked_mul(b)?;
        }
    }
    Some(result)
}

/// Exact non-negative integer power for the pow kernels. The binary-op
/// pre-scan guarantees a valid exponent and a fitting result, so plain
/// arithmetic is correct — and would panic loudly in debug builds if
/// validation ever disagreed with the kernel.
fn int_pow_kernel(base: i64, exp: i64) -> i64 {
    debug_assert!(exp >= 0);
    let mut result = 1i64;
    let mut b = base;
    let mut e = exp as u64;
    while e > 0 {
        if e & 1 == 1 {
            result *= b;
        }
        e >>= 1;
        // Skip the last squaring: b^(2*2^floor(log2 e)) can exceed a
        // fitting result (e.g. (2^20)^3 fits i64, (2^20)^4 does not).
        if e > 0 {
            b *= b;
        }
    }
    result
}

/// Which unary op [`CpuStorage::unary_backward_f32`] differentiates, and whether its derivative is a function of the op's
/// input or of its output.
#[derive(Clone, Copy, Debug)]
pub(crate) enum UnaryBwd {
    TanhFromOutput,
    SigmoidFromOutput,
    ExpFromOutput,
    ReluFromInput,
    /// `x > 0 ? 1 : slope` (the reference's leaky_relu derivative, `slope` at 0)
    LeakyReluFromInput(f32),
    SquareFromInput,
    /// 1 where `lo < x < hi`, else 0 (also for NaN)
    ClampFromInput(f32, f32),
    /// 0 up to -3, 1 from 3, `x / 3 + 0.5` between
    HardswishFromInput,
    /// 1/6 strictly inside (-3, 3), else 0 (also for NaN)
    HardsigmoidFromInput,
    /// the derivative of `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`, the tanh from the vectorized kernel
    GeluTanhFromInput,
    /// `s * (1 + x * (1 - s))` with `s = sigmoid(x)`, the sigmoid from the vectorized kernel a chunk at a time
    SiluFromInput,
    /// `sigmoid(-x)` (log_sigmoid's derivative), the sigmoid from the vectorized kernel a chunk at a time
    LogSigmoidFromInput,
}

/// A contiguous copy of `$storage`'s view as `Vec<$t>`, written into a pooled buffer when the view is contiguous and one of
/// that length is free: the scatter / index-add kernels copy their destination every call (a gather's or an embedding's
/// backward scatters into a fresh zeros tensor each step), and faulting in new pages cost more than the scatter itself.
/// `x op s` (or `s op x` with `scalar_left`) for the arithmetic ops, vectorized per chunk and parallel for large inputs;
/// `None` for the other ops (the general path handles them).
fn f32_scalar_binary(x: &[f32], s: f32, op: BinaryOp, scalar_left: bool) -> Option<Vec<f32>> {
    #[inline(always)]
    fn apply(dst: &mut [f32], src: &[f32], s: f32, op: BinaryOp, left: bool) {
        match (op, left) {
            (BinaryOp::Add, _) => dst.iter_mut().zip(src).for_each(|(o, &v)| *o = v + s),
            (BinaryOp::Mul, _) => dst.iter_mut().zip(src).for_each(|(o, &v)| *o = v * s),
            (BinaryOp::Sub, false) => dst.iter_mut().zip(src).for_each(|(o, &v)| *o = v - s),
            (BinaryOp::Sub, true) => dst.iter_mut().zip(src).for_each(|(o, &v)| *o = s - v),
            (BinaryOp::Div, false) => dst.iter_mut().zip(src).for_each(|(o, &v)| *o = v / s),
            (BinaryOp::Div, true) => dst.iter_mut().zip(src).for_each(|(o, &v)| *o = s / v),
            _ => unreachable!("filtered by the caller"),
        }
    }
    if !matches!(op, BinaryOp::Add | BinaryOp::Mul | BinaryOp::Sub | BinaryOp::Div) {
        return None;
    }
    let mut out = crate::pool::take::<f32>(x.len()).unwrap_or_else(|| vec![0.0; x.len()]);
    #[cfg(feature = "rayon")]
    if cheap_par(x.len()) {
        crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, d| apply(d, &x[i * CHEAP_CHUNK..][..d.len()], s, op, scalar_left));
        return Some(out);
    }
    apply(&mut out, x, s, op, scalar_left);
    Some(out)
}

/// A scratch buffer that goes back to the buffer pool when dropped (so repeated temporaries reuse already-mapped pages).
struct PoolGuard<T: 'static + Send>(Vec<T>);
impl<T: 'static + Send> Drop for PoolGuard<T> {
    fn drop(&mut self) {
        crate::pool::give_typed(std::mem::take(&mut self.0));
    }
}

macro_rules! pooled_copy {
    ($storage:expr, $variant:ident, $t:ty, $layout:expr) => {{
        let pooled = match $storage {
            Self::$variant(sv) => $layout.contiguous_range_in(sv.len()).and_then(|r| {
                crate::pool::take::<$t>(r.len()).map(|mut buf| {
                    par_copy(&mut buf, &sv[r]);
                    buf
                })
            }),
            _ => None,
        };
        match pooled {
            Some(buf) => buf,
            None => $storage.to_vec::<$t>($layout),
        }
    }};
}

/// `x^p` for the exponents written as multiplications (1, 2, 3, -1, -2: the forms the reference library special-cases too; a
/// power of 3 can differ from `powf` in the last bit). `None` for every other exponent.
#[inline(always)]
fn small_int_pow<T: Copy + std::ops::Mul<Output = T> + std::ops::Div<Output = T> + From<u8>>(x: T, p: f64) -> Option<T> {
    if p == 1.0 {
        Some(x)
    } else if p == 2.0 {
        Some(x * x)
    } else if p == 3.0 {
        Some(x * x * x)
    } else if p == -1.0 {
        Some(T::from(1u8) / x)
    } else if p == -2.0 {
        Some(T::from(1u8) / (x * x))
    } else {
        None
    }
}

/// `n` copies of `value`, in a buffer from the pool when one of that length is free, else freshly (and fallibly) allocated.
fn pooled_filled<T: Clone + Send + Sync + 'static>(n: usize, value: T) -> Result<Vec<T>> {
    match crate::pool::take::<T>(n) {
        Some(mut v) => {
            par_fill(&mut v, value);
            Ok(v)
        }
        None => crate::layout::try_filled(n, value),
    }
}

/// Elements per parallel task of a fill or copy; buffers below `PAR_MEM_MIN` elements are done on the calling thread.
const PAR_MEM_CHUNK: usize = 1 << 16;
const PAR_MEM_MIN: usize = 1 << 18;

/// `dst.fill(value)`, across threads for large buffers (one thread does not saturate memory bandwidth: a 4 MB fill was
/// most of a max-pool backward step).
pub(crate) fn par_fill<T: Clone + Send + Sync>(dst: &mut [T], value: T) {
    if dst.len() >= PAR_MEM_MIN {
        crate::hot::for_chunks_mut(dst, PAR_MEM_CHUNK, |_, c| c.fill(value.clone()));
        return;
    }
    dst.fill(value);
}

/// `dst.copy_from_slice(src)`, across threads for large buffers (public for the Python bindings' host transfers).
#[doc(hidden)]
pub fn par_copy<T: Copy + Send + Sync>(dst: &mut [T], src: &[T]) {
    if dst.len() >= PAR_MEM_MIN {
        assert_eq!(dst.len(), src.len(), "par_copy: length mismatch");
        crate::hot::for_chunks_mut(dst, PAR_MEM_CHUNK, |i, d| d.copy_from_slice(&src[i * PAR_MEM_CHUNK..][..d.len()]));
        return;
    }
    dst.copy_from_slice(src);
}

/// Integer neg / abs / square / sign computed natively with the reference's two's-complement wrapping (the f64
/// round trip rounded past 2^53 and saturated: abs(i64::MIN) read i64::MAX, int32 square(MAX) read MIN instead of 1).
macro_rules! int_unary_exact {
    ($x:expr, $op:expr, signed) => {
        match $op {
            UnaryOp::Neg => Some($x.wrapping_neg()),
            UnaryOp::Abs => Some($x.wrapping_abs()),
            UnaryOp::Square => Some($x.wrapping_mul($x)),
            UnaryOp::Sign => Some($x.signum()),
            // whole scalars and clamp stay in the integer type (through f64, int64 lost the bits past 2^53)
            UnaryOp::AddScalar(s) if s.fract() == 0.0 && s.abs() < 9.2e18 => Some($x.wrapping_add(s as i64 as _)),
            UnaryOp::MulScalar(s) if s.fract() == 0.0 && s.abs() < 9.2e18 => Some($x.wrapping_mul(s as i64 as _)),
            UnaryOp::Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => Some($x.max(lo as _).min(hi as _)),
            _ => None,
        }
    };
    ($x:expr, $op:expr, unsigned) => {
        match $op {
            UnaryOp::Neg => Some($x.wrapping_neg()),
            UnaryOp::Abs => Some($x),
            UnaryOp::Square => Some($x.wrapping_mul($x)),
            UnaryOp::Sign => Some(($x != 0) as _),
            // whole scalars and clamp stay in the integer type (through f64, int64 lost the bits past 2^53)
            UnaryOp::AddScalar(s) if s.fract() == 0.0 && s.abs() < 9.2e18 => Some($x.wrapping_add(s as i64 as _)),
            UnaryOp::MulScalar(s) if s.fract() == 0.0 && s.abs() < 9.2e18 => Some($x.wrapping_mul(s as i64 as _)),
            UnaryOp::Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => Some($x.max(lo as _).min(hi as _)),
            _ => None,
        }
    };
}

impl CpuStorage {
    pub fn dtype(&self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::U8(_) => DType::U8,
            Self::I8(_) => DType::I8,
            Self::I16(_) => DType::I16,
            Self::U16(_) => DType::U16,
            Self::U32(_) => DType::U32,
            Self::U64(_) => DType::U64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
            Self::F8E4M3(_) => DType::F8E4M3,
            Self::F8E5M2(_) => DType::F8E5M2,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::C64(_) => DType::C64,
            Self::C128(_) => DType::C128,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::BF16(v) => v.len(),
            Self::F8E4M3(v) => v.len(),
            Self::F8E5M2(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::C64(v) => v.len(),
            Self::C128(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Detaches the buffer from its `Vec` without freeing it (the storage then holds an empty `U8` vector). Used for storage
    /// that aliases foreign memory.
    pub(crate) fn forget_buffer(&mut self) {
        let old = std::mem::replace(self, Self::U8(Vec::new()));
        std::mem::forget(old);
    }

    /// Raw pointer to the start of the underlying CPU buffer (never reallocates while pinned).
    pub fn raw_cpu_ptr(&self) -> *mut u8 {
        match self {
            Self::Bool(v) => v.as_ptr() as *mut u8,
            Self::U8(v) => v.as_ptr() as *mut u8,
            Self::I8(v) => v.as_ptr() as *mut u8,
            Self::I16(v) => v.as_ptr() as *mut u8,
            Self::U16(v) => v.as_ptr() as *mut u8,
            Self::U32(v) => v.as_ptr() as *mut u8,
            Self::U64(v) => v.as_ptr() as *mut u8,
            Self::I32(v) => v.as_ptr() as *mut u8,
            Self::I64(v) => v.as_ptr() as *mut u8,
            Self::F16(v) => v.as_ptr() as *mut u8,
            Self::BF16(v) => v.as_ptr() as *mut u8,
            Self::F8E4M3(v) => v.as_ptr() as *mut u8,
            Self::F8E5M2(v) => v.as_ptr() as *mut u8,
            Self::F32(v) => v.as_ptr() as *mut u8,
            Self::F64(v) => v.as_ptr() as *mut u8,
            Self::C64(v) => v.as_ptr() as *mut u8,
            Self::C128(v) => v.as_ptr() as *mut u8,
        }
    }

    /// Copies elements from `src` into `self` in-place without reallocating if variant and length match.
    pub fn copy_in_place_from(&mut self, src: &Self) -> bool {
        match (self, src) {
            (Self::Bool(d), Self::Bool(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::U8(d), Self::U8(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::I8(d), Self::I8(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::I16(d), Self::I16(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::U16(d), Self::U16(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::U32(d), Self::U32(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::U64(d), Self::U64(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::I32(d), Self::I32(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::I64(d), Self::I64(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::F16(d), Self::F16(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::BF16(d), Self::BF16(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::F8E4M3(d), Self::F8E4M3(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::F8E5M2(d), Self::F8E5M2(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::F32(d), Self::F32(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::F64(d), Self::F64(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::C64(d), Self::C64(s)) if d.len() == s.len() => par_copy(d, s),
            (Self::C128(d), Self::C128(s)) if d.len() == s.len() => par_copy(d, s),
            _ => return false,
        }
        true
    }

    /// Writes the contiguous, logical-order `src` into the positions of `layout` (a view of this buffer): whole runs at
    /// once where the view is contiguous (`x[:n]`) or its rows are (`x[:, 1:65]`), else element by element. `false` for
    /// a dtype mismatch or a length / position out of range.
    pub fn write_view(&mut self, layout: &Layout, src: &Self) -> bool {
        fn runs<T: Copy + Send + Sync>(d: &mut [T], layout: &Layout, s: &[T]) -> bool {
            let shape = layout.shape();
            if s.len() != layout.numel() {
                return false;
            }
            if let Some(r) = layout.contiguous_range_in(d.len()) {
                par_copy(&mut d[r], s);
                return true;
            }
            let Some(last) = shape.len().checked_sub(1) else { return false };
            let cols = shape[last];
            if layout.strides()[last] != 1 || cols < 8 {
                return false;
            }
            for (r, row) in s.chunks_exact(cols).enumerate() {
                let (mut start, mut rem) = (layout.offset() as isize, r);
                for dim in (0..last).rev() {
                    start += (rem % shape[dim]) as isize * layout.strides()[dim];
                    rem /= shape[dim];
                }
                let Some(to) = usize::try_from(start).ok().and_then(|p| d.get_mut(p..p + cols)) else { return false };
                to.copy_from_slice(row);
            }
            true
        }
        macro_rules! by_dtype {
            ($($v:ident),*) => {
                match (&mut *self, src) {
                    $((Self::$v(d), Self::$v(s)) => runs(d, layout, s),)*
                    _ => false,
                }
            };
        }
        if by_dtype!(Bool, U8, I8, I16, U16, U32, U64, I32, I64, F16, BF16, F8E4M3, F8E5M2, F32, F64, C64, C128) {
            return true;
        }
        let offsets: Vec<usize> = layout.storage_offsets().collect();
        self.write_at_offsets(&offsets, src)
    }

    /// Writes the contiguous `src` element by element to the storage positions `offsets` (a view's layout), leaving the
    /// rest of the buffer alone. Returns `false` (nothing written) for a dtype mismatch or a length/position out of range.
    pub fn write_at_offsets(&mut self, offsets: &[usize], src: &Self) -> bool {
        macro_rules! put {
            ($d:expr, $s:expr) => {{
                if $s.len() != offsets.len() || offsets.iter().any(|&o| o >= $d.len()) {
                    return false;
                }
                for (&o, v) in offsets.iter().zip($s.iter()) {
                    $d[o] = *v;
                }
            }};
        }
        match (self, src) {
            (Self::Bool(d), Self::Bool(s)) => put!(d, s),
            (Self::U8(d), Self::U8(s)) => put!(d, s),
            (Self::I8(d), Self::I8(s)) => put!(d, s),
            (Self::I16(d), Self::I16(s)) => put!(d, s),
            (Self::U16(d), Self::U16(s)) => put!(d, s),
            (Self::U32(d), Self::U32(s)) => put!(d, s),
            (Self::U64(d), Self::U64(s)) => put!(d, s),
            (Self::I32(d), Self::I32(s)) => put!(d, s),
            (Self::I64(d), Self::I64(s)) => put!(d, s),
            (Self::F16(d), Self::F16(s)) => put!(d, s),
            (Self::BF16(d), Self::BF16(s)) => put!(d, s),
            (Self::F8E4M3(d), Self::F8E4M3(s)) => put!(d, s),
            (Self::F8E5M2(d), Self::F8E5M2(s)) => put!(d, s),
            (Self::F32(d), Self::F32(s)) => put!(d, s),
            (Self::F64(d), Self::F64(s)) => put!(d, s),
            (Self::C64(d), Self::C64(s)) => put!(d, s),
            (Self::C128(d), Self::C128(s)) => put!(d, s),
            _ => return false,
        }
        true
    }

    pub fn all_finite(&self, layout: &Layout) -> bool {
        match self {
            Self::F32(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    #[cfg(feature = "rayon")]
                    if r.len() >= 16384 {
                        return v[r].par_iter().all(|x| x.is_finite());
                    }
                    v[r].iter().all(|x| x.is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i].is_finite())
                }
            }
            Self::F64(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    #[cfg(feature = "rayon")]
                    if r.len() >= 16384 {
                        return v[r].par_iter().all(|x| x.is_finite());
                    }
                    v[r].iter().all(|x| x.is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i].is_finite())
                }
            }
            Self::C64(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    v[r].iter().all(|x| x[0].is_finite() && x[1].is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i][0].is_finite() && v[i][1].is_finite())
                }
            }
            Self::C128(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    v[r].iter().all(|x| x[0].is_finite() && x[1].is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i][0].is_finite() && v[i][1].is_finite())
                }
            }
            Self::F16(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    v[r].iter().all(|x| x.to_f32().is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i].to_f32().is_finite())
                }
            }
            Self::BF16(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    v[r].iter().all(|x| x.to_f32().is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i].to_f32().is_finite())
                }
            }
            Self::F8E4M3(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    v[r].iter().all(|x| x.to_f32().is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i].to_f32().is_finite())
                }
            }
            Self::F8E5M2(v) => {
                if let Some(r) = layout.contiguous_range_in(v.len()) {
                    v[r].iter().all(|x| x.to_f32().is_finite())
                } else {
                    layout.storage_offsets().all(|i| v[i].to_f32().is_finite())
                }
            }
            _ => true,
        }
    }

    /// Takes `data` over as the storage when its element type is the storage type (no copy); converts it otherwise.
    pub fn from_vec<T: Element>(mut data: Vec<T>) -> Result<Self> {
        crate::limits::check_elements("cpu storage element count", &[data.len()])?;
        if data.capacity() > data.len() {
            data.shrink_to_fit(); // the pool counts a recycled buffer by its length
        }
        let mut any: Box<dyn std::any::Any> = Box::new(data);
        macro_rules! same {
            ($($variant:ident: $t:ty),*) => {
                $(any = match any.downcast::<Vec<$t>>() {
                    Ok(v) => return Ok(Self::$variant(*v)),
                    Err(other) => other,
                };)*
            };
        }
        same!(F32: f32, F64: f64, I64: i64, I32: i32, U8: u8, I8: i8, I16: i16, Bool: bool, F16: f16, BF16: bf16);
        match any.downcast::<Vec<T>>() {
            Ok(v) => Self::from_slice(&v),
            Err(_) => unreachable!("from_vec: the element type does not change"),
        }
    }

    pub fn from_slice<T: Element>(data: &[T]) -> Result<Self> {
        crate::limits::check_elements("cpu storage element count", &[data.len()])?;
        // the element type is the storage type (every upload of host data): a parallel copy into a pooled buffer instead
        // of an element-wise conversion through f64 on one thread into fresh pages (4 MB of f32 took 1.2 ms)
        macro_rules! same {
            ($($variant:ident: $t:ty),*) => {
                $(if std::any::TypeId::of::<T>() == std::any::TypeId::of::<$t>() {
                    // SAFETY: T and $t are the same type (TypeId equality), so the slice is reinterpreted as itself
                    let src: &[$t] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const $t, data.len()) };
                    let mut out: Vec<$t> = crate::pool::take::<$t>(src.len()).unwrap_or_default();
                    if out.len() != src.len() {
                        out = vec![<$t>::default(); src.len()];
                    }
                    par_copy(&mut out, src);
                    return Ok(Self::$variant(out));
                })*
            };
        }
        if data.len() >= 4096 {
            same!(F32: f32, F64: f64, I64: i64, I32: i32, U8: u8, I8: i8, I16: i16, Bool: bool, F16: f16, BF16: bf16);
        }
        Ok(match T::DTYPE {
            DType::Bool => Self::Bool(data.iter().map(|x| x.to_f64() != 0.0).collect()),
            DType::U8 => Self::U8(data.iter().map(|x| x.to_f64() as u8).collect()),
            DType::I8 => Self::I8(data.iter().map(|x| x.to_f64() as i8).collect()),
            DType::I16 => Self::I16(data.iter().map(|x| x.to_f64() as i16).collect()),
            DType::U16 => Self::U16(data.iter().map(|x| x.to_f64() as u16).collect()),
            DType::U32 => Self::U32(data.iter().map(|x| x.to_f64() as u32).collect()),
            DType::U64 => Self::U64(data.iter().map(|x| x.to_u64()).collect()),
            DType::I32 => Self::I32(data.iter().map(|x| x.to_f64() as i32).collect()),
            DType::I64 => Self::I64(data.iter().map(|x| x.to_i64()).collect()),
            DType::F16 => Self::F16(data.iter().map(|x| f16::from_f32(x.to_f32())).collect()),
            DType::BF16 => Self::BF16(data.iter().map(|x| bf16::from_f32(x.to_f32())).collect()),
            DType::F8E4M3 => Self::F8E4M3(data.iter().map(|x| f8e4m3::from_f32(x.to_f32())).collect()),
            DType::F8E5M2 => Self::F8E5M2(data.iter().map(|x| f8e5m2::from_f32(x.to_f32())).collect()),
            DType::F32 => Self::F32(data.iter().map(|x| x.to_f32()).collect()),
            DType::F64 => Self::F64(data.iter().map(|x| x.to_f64()).collect()),
            DType::C64 => Self::C64(data.iter().map(|x| [x.to_f32(), 0.0]).collect()),
            DType::C128 => Self::C128(data.iter().map(|x| [x.to_f64(), 0.0]).collect()),
        })
    }

    pub fn full(numel: usize, val: f64, dtype: DType) -> Result<Self> {
        crate::limits::check_elements("cpu storage element count", &[numel])?;
        // fallible fill (an allocation the OS refuses is an error, not an abort), into a recycled buffer when one of this length
        // is pooled (warm pages: filling it skips the page faults of a fresh one)
        Ok(match dtype {
            DType::Bool => Self::Bool(pooled_filled(numel, val != 0.0)?),
            DType::U8 => Self::U8(pooled_filled(numel, val as u8)?),
            DType::I8 => Self::I8(pooled_filled(numel, val as i8)?),
            DType::I16 => Self::I16(pooled_filled(numel, val as i16)?),
            DType::U16 => Self::U16(pooled_filled(numel, val as u16)?),
            DType::U32 => Self::U32(pooled_filled(numel, val as u32)?),
            DType::U64 => Self::U64(pooled_filled(numel, val as u64)?),
            DType::I32 => Self::I32(pooled_filled(numel, val as i32)?),
            DType::I64 => Self::I64(pooled_filled(numel, val as i64)?),
            DType::F16 => Self::F16(pooled_filled(numel, f16::from_f32(val as f32))?),
            DType::BF16 => Self::BF16(pooled_filled(numel, bf16::from_f32(val as f32))?),
            DType::F8E4M3 => Self::F8E4M3(pooled_filled(numel, f8e4m3::from_f32(val as f32))?),
            DType::F8E5M2 => Self::F8E5M2(pooled_filled(numel, f8e5m2::from_f32(val as f32))?),
            DType::F32 => Self::F32(pooled_filled(numel, val as f32)?),
            DType::F64 => Self::F64(pooled_filled(numel, val)?),
            DType::C64 => Self::C64(pooled_filled(numel, [val as f32, 0.0])?),
            DType::C128 => Self::C128(pooled_filled(numel, [val, 0.0])?),
        })
    }

    /// Reads the tensor view described by `layout` into a contiguous `Vec<T>`.
    pub fn to_vec<T: Element>(&self, layout: &Layout) -> Vec<T> {
        macro_rules! extract {
            ($vec:expr, $conv:expr) => {{
                if let Some(range) = layout.contiguous_range_in($vec.len()) {
                    let src = &$vec[range];
                    if src.len() >= HALF_CONVERT_PAR {
                        // large casts: a warm pooled buffer filled in parallel with the same conversion (a fresh buffer
                        // faulted in on one thread made bool -> int64 of 1M elements 1.3 ms)
                        let mut out: Vec<T> = crate::pool::take::<T>(src.len()).unwrap_or_default();
                        if out.len() != src.len() {
                            out = vec![T::default(); src.len()];
                        }
                        par_convert(src, &mut out, |x| ($conv)(&x));
                        out
                    } else {
                        src.iter().map($conv).collect()
                    }
                } else if layout.shape().len() == 2 && layout.shape()[0] * layout.shape()[1] < HALF_CONVERT_PAR {
                    // small 2-D views: a plain walk (large ones take the parallel row-wise `strided_map` below)
                    let rows = layout.shape()[0];
                    let cols = layout.shape()[1];
                    let s0 = layout.strides()[0];
                    let s1 = layout.strides()[1];
                    let offset = layout.offset();
                    let n = rows * cols;
                    let min_idx = offset as isize
                        + (if s0 < 0 { (rows as isize - 1) * s0 } else { 0 })
                        + (if s1 < 0 { (cols as isize - 1) * s1 } else { 0 });
                    let max_idx = offset as isize
                        + (if s0 > 0 { (rows as isize - 1) * s0 } else { 0 })
                        + (if s1 > 0 { (cols as isize - 1) * s1 } else { 0 });
                    if min_idx >= 0 && (max_idx as usize) < $vec.len() {
                        let mut out = Vec::with_capacity(n);
                        for r in 0..rows {
                            let mut idx = offset as isize + r as isize * s0;
                            for _ in 0..cols {
                                out.push(($conv)(&$vec[idx as usize]));
                                idx += s1;
                            }
                        }
                        out
                    } else {
                        layout
                            .storage_offsets()
                            .map(|i| ($conv)(&$vec[i]))
                            .collect()
                    }
                } else if let Some(out) = same_type_transpose(&$vec[..], layout) {
                    out
                } else if let Some(out) = strided_map(&$vec[..], layout, |x| ($conv)(&x)) {
                    out
                } else {
                    layout
                        .storage_offsets()
                        .map(|i| ($conv)(&$vec[i]))
                        .collect()
                }
            }};
        }
        /// A transposed view read without a conversion goes through the tiled kernel `to_contiguous` uses (row by row through
        /// `strided_map` it took 3x as long: `numpy()` of a 1024x1024 `x.t()`).
        fn same_type_transpose<S: Copy + Send + Sync + 'static, T: 'static>(v: &[S], layout: &Layout) -> Option<Vec<T>> {
            if std::any::TypeId::of::<S>() != std::any::TypeId::of::<T>() {
                return None;
            }
            let out: Box<dyn std::any::Any> = Box::new(tiled_transpose_copy(v, layout)?);
            out.downcast::<Vec<T>>().ok().map(|b| *b)
        }
        match self {
            Self::Bool(v) => extract!(v, |&x: &bool| T::from_f64(if x { 1.0 } else { 0.0 })),
            Self::U8(v) => extract!(v, |&x: &u8| T::from_f64(x as f64)),
            Self::I8(v) => extract!(v, |&x: &i8| T::from_f64(x as f64)),
            Self::I16(v) => extract!(v, |&x: &i16| T::from_f64(x as f64)),
            Self::U16(v) => extract!(v, |&x: &u16| T::from_f64(x as f64)),
            Self::U32(v) => extract!(v, |&x: &u32| T::from_f64(x as f64)),
            Self::U64(v) => extract!(v, |&x: &u64| T::from_u64(x)),
            Self::I32(v) => extract!(v, |&x: &i32| T::from_f64(x as f64)),
            Self::I64(v) => extract!(v, |&x: &i64| T::from_i64(x)),
            Self::F16(v) => extract!(v, |&x: &f16| T::from_f32(x.to_f32())),
            Self::BF16(v) => extract!(v, |&x: &bf16| T::from_f32(x.to_f32())),
            Self::F8E4M3(v) => extract!(v, |&x: &f8e4m3| T::from_f32(x.to_f32())),
            Self::F8E5M2(v) => extract!(v, |&x: &f8e5m2| T::from_f32(x.to_f32())),
            Self::F32(v) => extract!(v, |&x: &f32| T::from_f32(x)),
            Self::F64(v) => extract!(v, |&x: &f64| T::from_f64(x)),
            Self::C64(v) => extract!(v, |&x: &[f32; 2]| T::from_f32(x[0])),
            Self::C128(v) => extract!(v, |&x: &[f64; 2]| T::from_f64(x[0])),
        }
    }

    pub fn to_contiguous(&self, layout: &Layout) -> Result<Self> {
        macro_rules! copy_typed {
            ($variant:ident, $v:expr) => {{
                let n_out: usize = layout.shape().iter().product();
                if n_out >= 4096 && layout.strides().iter().all(|&st| st == 0) && layout.offset() < $v.len() {
                    // one broadcast value (the expanded scalar gradient of a `sum` / `mean` loss): a parallel fill of
                    // a pooled buffer, not an index walk per element
                    let x = $v[layout.offset()];
                    let mut buf = crate::pool::take(n_out).unwrap_or_else(|| vec![x; n_out]);
                    #[cfg(feature = "rayon")]
                    if cheap_par(n_out) {
                        crate::hot::for_chunks_mut(&mut buf, CHEAP_CHUNK, |_, c| c.fill(x));
                    } else {
                        buf.fill(x);
                    }
                    #[cfg(not(feature = "rayon"))]
                    buf.fill(x);
                    return Ok(Self::$variant(buf));
                }
                if let Some(range) = layout.contiguous_range_in($v.len()) {
                    // into a pooled buffer when one of this length is free (a fresh one faults in its pages: a 4 MB clone cost
                    // 0.56 ms that way, most of it page faults)
                    Ok(Self::$variant(match crate::pool::take(range.len()) {
                        Some(mut buf) => {
                            par_copy(&mut buf, &$v[range]);
                            buf
                        }
                        None => $v[range].to_vec(),
                    }))
                } else if let Some(out) = tiled_transpose_copy(&$v[..], layout) {
                    Ok(Self::$variant(out))
                } else if layout.shape().len() == 2
                    && let Some(out) = strided_map(&$v[..], layout, |x| x)
                {
                    // row-wise with slice fast paths (unit, reversed, broadcast rows) and a pooled output; the
                    // element-by-element 2-D walk below remains for layouts it declines
                    Ok(Self::$variant(out))
                } else if layout.shape().len() == 2 {
                    let rows = layout.shape()[0];
                    let cols = layout.shape()[1];
                    let s0 = layout.strides()[0];
                    let s1 = layout.strides()[1];
                    let offset = layout.offset();
                    let n = rows * cols;
                    let min_idx = offset as isize
                        + (if s0 < 0 { (rows as isize - 1) * s0 } else { 0 })
                        + (if s1 < 0 { (cols as isize - 1) * s1 } else { 0 });
                    let max_idx = offset as isize
                        + (if s0 > 0 { (rows as isize - 1) * s0 } else { 0 })
                        + (if s1 > 0 { (cols as isize - 1) * s1 } else { 0 });
                    if min_idx >= 0 && (max_idx as usize) < $v.len() {
                        let mut out = vec![Default::default(); n];
                        #[cfg(feature = "rayon")]
                        if n >= 16384 {
                            crate::hot::for_chunks_mut(&mut out, cols, |r, row_out| {
                                let mut idx = offset as isize + r as isize * s0;
                                for dst in row_out.iter_mut() {
                                    *dst = $v[idx as usize];
                                    idx += s1;
                                }
                            });
                        } else {
                            for (r, row_out) in out.chunks_mut(cols).enumerate() {
                                let mut idx = offset as isize + r as isize * s0;
                                for dst in row_out.iter_mut() {
                                    *dst = $v[idx as usize];
                                    idx += s1;
                                }
                            }
                        }
                        #[cfg(not(feature = "rayon"))]
                        for (r, row_out) in out.chunks_mut(cols).enumerate() {
                            let mut idx = offset as isize + r as isize * s0;
                            for dst in row_out.iter_mut() {
                                *dst = $v[idx as usize];
                                idx += s1;
                            }
                        }
                        Ok(Self::$variant(out))
                    } else {
                        Ok(Self::$variant(
                            layout.storage_offsets().map(|i| $v[i]).collect(),
                        ))
                    }
                } else if let Some(out) = strided_map(&$v[..], layout, |x| x) {
                    Ok(Self::$variant(out))
                } else {
                    Ok(Self::$variant(
                        layout.storage_offsets().map(|i| $v[i]).collect(),
                    ))
                }
            }};
        }
        match self {
            Self::Bool(v) => copy_typed!(Bool, v),
            Self::U8(v) => copy_typed!(U8, v),
            Self::I8(v) => copy_typed!(I8, v),
            Self::I16(v) => copy_typed!(I16, v),
            Self::U16(v) => copy_typed!(U16, v),
            Self::U32(v) => copy_typed!(U32, v),
            Self::U64(v) => copy_typed!(U64, v),
            Self::I32(v) => copy_typed!(I32, v),
            Self::I64(v) => copy_typed!(I64, v),
            Self::F16(v) => copy_typed!(F16, v),
            Self::BF16(v) => copy_typed!(BF16, v),
            Self::F8E4M3(v) => copy_typed!(F8E4M3, v),
            Self::F8E5M2(v) => copy_typed!(F8E5M2, v),
            Self::F32(v) => copy_typed!(F32, v),
            Self::F64(v) => copy_typed!(F64, v),
            Self::C64(v) => copy_typed!(C64, v),
            Self::C128(v) => copy_typed!(C128, v),
        }
    }

    pub fn to_dtype(&self, layout: &Layout, dst: DType) -> Result<Self> {
        if self.dtype() == dst {
            return self.to_contiguous(layout);
        }
        if let Some(out) = half_convert_fast(self, layout, dst) {
            return Ok(out);
        }
        match dst {
            DType::Bool => Ok(Self::Bool(self.to_vec::<bool>(layout))),
            DType::U8 => Ok(Self::U8(self.to_vec::<u8>(layout))),
            DType::I8 => Ok(Self::I8(self.to_vec::<i8>(layout))),
            DType::I16 => Ok(Self::I16(self.to_vec::<i16>(layout))),
            DType::U16 => Ok(Self::U16(self.to_vec::<u16>(layout))),
            DType::U32 => Ok(Self::U32(self.to_vec::<u32>(layout))),
            DType::U64 => Ok(Self::U64(self.to_vec::<u64>(layout))),
            DType::I32 => Ok(Self::I32(self.to_vec::<i32>(layout))),
            DType::I64 => Ok(Self::I64(self.to_vec::<i64>(layout))),
            DType::F16 => Ok(Self::F16(self.to_vec::<f16>(layout))),
            DType::BF16 => Ok(Self::BF16(self.to_vec::<bf16>(layout))),
            DType::F8E4M3 => Ok(Self::F8E4M3(self.to_vec::<f8e4m3>(layout))),
            DType::F8E5M2 => Ok(Self::F8E5M2(self.to_vec::<f8e5m2>(layout))),
            DType::F32 => Ok(Self::F32(self.to_vec::<f32>(layout))),
            DType::F64 => Ok(Self::F64(self.to_vec::<f64>(layout))),
            DType::C64 => match self {
                Self::C128(v) => {
                    let out = if let Some(r) = layout.contiguous_range_in(v.len()) {
                        v[r].iter().map(|x| [x[0] as f32, x[1] as f32]).collect()
                    } else {
                        layout.storage_offsets().map(|i| [v[i][0] as f32, v[i][1] as f32]).collect()
                    };
                    Ok(Self::C64(out))
                }
                _ => Ok(Self::C64(
                    self.to_vec::<f32>(layout).into_iter().map(|r| [r, 0.0]).collect(),
                )),
            },
            DType::C128 => match self {
                Self::C64(v) => {
                    let out = if let Some(r) = layout.contiguous_range_in(v.len()) {
                        v[r].iter().map(|x| [x[0] as f64, x[1] as f64]).collect()
                    } else {
                        layout.storage_offsets().map(|i| [v[i][0] as f64, v[i][1] as f64]).collect()
                    };
                    Ok(Self::C128(out))
                }
                _ => Ok(Self::C128(
                    self.to_vec::<f64>(layout).into_iter().map(|r| [r, 0.0]).collect(),
                )),
            },
        }
    }

    /// See [`crate::backend::Storage::add_into_view`].
    pub(crate) fn add_into_view(&mut self, view: &Layout, src: &Self, src_layout: &Layout) -> bool {
        match (self, src) {
            (Self::F32(d), Self::F32(s)) => add_rows(d, view, s, src_layout),
            (Self::F64(d), Self::F64(s)) => add_rows(d, view, s, src_layout),
            _ => false,
        }
    }

    /// Scatters elements from a `src_layout` tensor into a zero tensor of `spec.src_shape`.
    pub fn view_scatter(&self, src_layout: &Layout, spec: &ViewSpec) -> Result<Self> {
        if src_layout.shape() != spec.dst_shape.as_slice() {
            return Err(Error::ShapeMismatch {
                op: "view_scatter",
                expected: spec.dst_shape.clone(),
                got: src_layout.shape().to_vec(),
            });
        }
        let dst_layout = Layout::contiguous(spec.src_shape.clone());
        let scattered_view = spec.apply_layout(&dst_layout)?;
        // `ViewSpec` fields are pub: a hand-built spec can carry strides that
        // scatter past the fresh output below (index panic) instead of erroring.
        scattered_view.check_storage_bounds(dst_layout.numel(), "view_scatter")?;

        macro_rules! rows_fast {
            ($variant:ident, $v:expr) => {
                if let Some(out) = scatter_rows(&$v[..], src_layout, &scattered_view, dst_layout.numel()) {
                    return Ok(Self::$variant(out));
                }
            };
        }
        match self {
            Self::F32(v) => rows_fast!(F32, v),
            Self::F64(v) => rows_fast!(F64, v),
            Self::F16(v) => rows_fast!(F16, v),
            Self::BF16(v) => rows_fast!(BF16, v),
            Self::C64(v) => rows_fast!(C64, v),
            Self::C128(v) => rows_fast!(C128, v),
            Self::I64(v) => rows_fast!(I64, v),
            Self::I32(v) => rows_fast!(I32, v),
            _ => {}
        }

        macro_rules! scatter_typed {
            ($variant:ident, $v:expr, $zero:expr, $add:expr) => {{
                let mut out = vec![$zero; dst_layout.numel()];
                for (src_off, dst_off) in src_layout
                    .storage_offsets()
                    .zip(scattered_view.storage_offsets())
                {
                    $add(&mut out[dst_off], $v[src_off]);
                }
                Ok(Self::$variant(out))
            }};
        }

        match self {
            Self::Bool(v) => scatter_typed!(Bool, v, false, |a: &mut bool, b: bool| *a |= b),
            Self::U8(v) => scatter_typed!(U8, v, 0u8, |a: &mut u8, b: u8| *a = a.wrapping_add(b)),
            Self::I8(v) => scatter_typed!(I8, v, 0i8, |a: &mut i8, b: i8| *a = a.wrapping_add(b)),
            Self::I16(v) => scatter_typed!(I16, v, 0i16, |a: &mut i16, b: i16| *a = a.wrapping_add(b)),
            Self::U16(v) => scatter_typed!(U16, v, 0u16, |a: &mut u16, b: u16| *a = a.wrapping_add(b)),
            Self::U32(v) => scatter_typed!(U32, v, 0u32, |a: &mut u32, b: u32| *a = a.wrapping_add(b)),
            Self::U64(v) => scatter_typed!(U64, v, 0u64, |a: &mut u64, b: u64| *a = a.wrapping_add(b)),
            Self::I32(v) => {
                scatter_typed!(I32, v, 0i32, |a: &mut i32, b: i32| *a = a.wrapping_add(b))
            }
            Self::I64(v) => {
                scatter_typed!(I64, v, 0i64, |a: &mut i64, b: i64| *a = a.wrapping_add(b))
            }
            Self::F16(v) => scatter_typed!(F16, v, f16::ZERO, |a: &mut f16, b: f16| {
                *a = f16::from_f32(a.to_f32() + b.to_f32())
            }),
            Self::BF16(v) => scatter_typed!(BF16, v, bf16::ZERO, |a: &mut bf16, b: bf16| {
                *a = bf16::from_f32(a.to_f32() + b.to_f32())
            }),
            Self::F8E4M3(v) => scatter_typed!(F8E4M3, v, f8e4m3::ZERO, |a: &mut f8e4m3, b: f8e4m3| {
                *a = f8e4m3::from_f32(a.to_f32() + b.to_f32())
            }),
            Self::F8E5M2(v) => scatter_typed!(F8E5M2, v, f8e5m2::ZERO, |a: &mut f8e5m2, b: f8e5m2| {
                *a = f8e5m2::from_f32(a.to_f32() + b.to_f32())
            }),
            Self::F32(v) => scatter_typed!(F32, v, 0.0f32, |a: &mut f32, b: f32| *a += b),
            Self::F64(v) => scatter_typed!(F64, v, 0.0f64, |a: &mut f64, b: f64| *a += b),
            Self::C64(v) => scatter_typed!(C64, v, [0.0f32, 0.0f32], |a: &mut [f32; 2], b: [f32; 2]| {
                a[0] += b[0];
                a[1] += b[1];
            }),
            Self::C128(v) => scatter_typed!(C128, v, [0.0f64, 0.0f64], |a: &mut [f64; 2], b: [f64; 2]| {
                a[0] += b[0];
                a[1] += b[1];
            }),
        }
    }

    // -----------------------------------------------------------------------
    // Unary operations
    // -----------------------------------------------------------------------
    /// Fused single-pass last-axis softmax on contiguous `F32`/`F64` buffers when all rows are finite.
    /// Returns `None` on non-contiguous layouts, unsupported dtypes, or non-finite inputs (`+inf`/`NaN`)
    /// so the general path handles IEEE-754 edge cases identically.
    /// Fused last-axis `log_softmax` on contiguous `F32` storage: `(x - max) - ln(sum(exp(x - max)))` in two passes per row
    /// instead of the eight tensor operations of the composed form. `None` (use the composed path) for any non-finite
    /// element, other dtypes or non-contiguous layouts.
    pub fn log_softmax_last_axis(&self, layout: &Layout) -> Option<Self> {
        let Self::F32(v) = self else { return None };
        let cols = *layout.shape().last()?;
        if cols == 0 {
            return None;
        }
        let total: usize = layout.shape().iter().product();
        let src = &v[layout.contiguous_range_in(v.len())?];
        let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
        // `false` for a row with a non-finite element (the caller then takes the composed path). The test rides on the max
        // pass instead of a pass of its own over the whole input, a full extra read once the input outgrows the cache.
        let row_fn = |(src_row, dst_row): (&[f32], &mut [f32])| -> bool {
            let Some(m) = finite_max_f32(src_row) else { return false };
            // ln(sum exp(x - m)) with the elements equal to the maximum counted separately: their terms are exactly 1, so the
            // rest (`tail`) is summed on its own in f64 and a dominant element gives ln(1 + tail) = ln_1p(tail) instead of the
            // ln of a rounded 1.00001, which has lost most of its digits. The exponentials go through the SIMD kernel a block
            // at a time; the tail is summed in f64 lanes (one chain was latency-bound) folded in a fixed order, so the
            // result depends only on the row.
            let (mut tail, mut at_max) = (0.0f64, 0usize);
            let mut shifted = [0.0f32; 256];
            let mut e = [0.0f32; 256];
            for s_blk in src_row.chunks(256) {
                let n = s_blk.len();
                for (t, &x) in shifted[..n].iter_mut().zip(s_blk) {
                    *t = x - m;
                }
                if !super::simd_x86::exp_f32_slice(&shifted[..n], &mut e[..n]) {
                    e[..n].iter_mut().zip(&shifted[..n]).for_each(|(e, &t)| *e = fast_exp_f32(t));
                }
                let (sum, maxed) = sum_below_zero(&shifted[..n], &e[..n]);
                tail += sum;
                at_max += maxed;
            }
            let ln_sum = if at_max == 1 { tail.ln_1p() } else { (at_max as f64 + tail).ln() };
            // (x - m) is exact in f64, so the output is rounded once
            sub_shift_f64_f32(src_row, dst_row, m, ln_sum);
            true
        };
        #[cfg(feature = "rayon")]
        if total >= WARM_PAR_MIN {
            // row blocks of ~16K elements; compute-bound (exp), so the pool pays off from 64K elements even when cold
            let block = cols * ((CHEAP_CHUNK / 2) / cols).max(1);
            let bad = std::sync::atomic::AtomicBool::new(false);
            crate::hot::for_chunks_mut(&mut out, block, |i, d| {
                let s = &src[i * block..][..d.len()];
                if !s.chunks(cols).zip(d.chunks_mut(cols)).all(&row_fn) {
                    bad.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            return (!bad.load(std::sync::atomic::Ordering::Relaxed)).then_some(Self::F32(out));
        }
        let ok = src.chunks(cols).zip(out.chunks_mut(cols)).all(&row_fn);
        ok.then_some(Self::F32(out))
    }

    pub fn softmax_last_axis(&self, layout: &Layout) -> Option<Self> {
        let shape = layout.shape();
        let cols = *shape.last()?;
        if cols == 0 {
            return None;
        }
        let total: usize = shape.iter().product();
        match self {
            Self::F32(v) => {
                let range = layout.contiguous_range_in(v.len())?;
                let src = &v[range];
                // Fast scan: fall back if any element is non-finite (+inf/-inf/NaN)
                // (an OR over the exponent bits: unlike a short-circuiting `any` it vectorizes, and it runs in parallel)
                let non_finite = |c: &[f32]| c.iter().fold(false, |bad, x| bad | (x.to_bits() & 0x7f80_0000 == 0x7f80_0000));
                #[cfg(feature = "rayon")]
                let bad = if cheap_par(src.len()) {
                    let flag = std::sync::atomic::AtomicBool::new(false);
                    crate::hot::for_each(src.len().div_ceil(CHEAP_CHUNK), |i| {
                        if non_finite(&src[i * CHEAP_CHUNK..src.len().min((i + 1) * CHEAP_CHUNK)]) {
                            flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                    flag.load(std::sync::atomic::Ordering::Relaxed)
                } else {
                    non_finite(src)
                };
                #[cfg(not(feature = "rayon"))]
                let bad = non_finite(src);
                if bad {
                    return None;
                }
                let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
                let row_fn = |(src_row, dst_row): (&[f32], &mut [f32])| softmax_row_finite_f32(src_row, dst_row);
                #[cfg(feature = "rayon")]
                if total >= WARM_PAR_MIN {
                    // several rows per task, not one task per row; compute-bound (exp), so parallel from 64K elements even when cold
                    let block = cols * ((CHEAP_CHUNK / 2) / cols).max(1);
                    crate::hot::for_chunks_mut(&mut out, block, |i, d| src[i * block..][..d.len()].chunks(cols).zip(d.chunks_mut(cols)).for_each(row_fn));
                    return Some(Self::F32(out));
                }
                src.chunks(cols).zip(out.chunks_mut(cols)).for_each(row_fn);
                Some(Self::F32(out))
            }
            Self::F64(v) => {
                let range = layout.contiguous_range_in(v.len())?;
                let src = &v[range];
                // an OR over the exponent bits (it vectorizes, unlike a short-circuiting `any`), in parallel chunks when large
                let non_finite = |c: &[f64]| c.iter().fold(false, |bad, x| bad | (x.to_bits() & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000));
                let bad = if cheap_par(src.len()) {
                    let flag = std::sync::atomic::AtomicBool::new(false);
                    crate::hot::for_each(src.len().div_ceil(CHEAP_CHUNK), |i| {
                        if non_finite(&src[i * CHEAP_CHUNK..src.len().min((i + 1) * CHEAP_CHUNK)]) {
                            flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                    flag.load(std::sync::atomic::Ordering::Relaxed)
                } else {
                    non_finite(src)
                };
                if bad {
                    return None;
                }
                let mut out = crate::pool::take::<f64>(total).unwrap_or_else(|| vec![0.0f64; total]);
                let row_fn = |(src_row, dst_row): (&[f64], &mut [f64])| {
                    let mut m = f64::NEG_INFINITY;
                    for &x in src_row {
                        if x > m {
                            m = x;
                        }
                    }
                    let mut sum = 0.0f64;
                    for (d, &x) in dst_row.iter_mut().zip(src_row.iter()) {
                        let e = (x - m).exp();
                        *d = e;
                        sum += e;
                    }
                    let inv = 1.0f64 / sum;
                    for d in dst_row.iter_mut() {
                        *d *= inv;
                    }
                };
                if total >= WARM_PAR_MIN {
                    // several rows per task, not one task per row; compute-bound (exp), so parallel from 64K elements even when cold
                    let block = cols * ((CHEAP_CHUNK / 2) / cols).max(1);
                    crate::hot::for_chunks_mut(&mut out, block, |i, d| src[i * block..][..d.len()].chunks(cols).zip(d.chunks_mut(cols)).for_each(row_fn));
                    return Some(Self::F64(out));
                }
                src.chunks(cols).zip(out.chunks_mut(cols)).for_each(row_fn);
                Some(Self::F64(out))
            }
            _ => None,
        }
    }

    /// Fused single-pass last-axis `LayerNorm` on contiguous `F32` storage.
    pub fn layer_norm_last_axis(
        &self,
        layout: &Layout,
        weight: &Self,
        w_layout: &Layout,
        bias: &Self,
        b_layout: &Layout,
        eps: f64,
    ) -> Option<Self> {
        let d = w_layout.numel();
        if d == 0 || b_layout.numel() != d {
            return None;
        }
        let total = layout.numel();
        if total == 0 || total % d != 0 {
            return None;
        }
        match (self, weight, bias) {
            (Self::F32(xv), Self::F32(wv), Self::F32(bv)) => {
                let x_range = layout.contiguous_range_in(xv.len())?;
                let w_range = w_layout.contiguous_range_in(wv.len())?;
                let b_range = b_layout.contiguous_range_in(bv.len())?;
                if w_range.len() != d || b_range.len() != d {
                    return None;
                }
                let src = &xv[x_range];
                let ws = &wv[w_range];
                let bs = &bv[b_range];
                let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
                let row_fn = |(src_row, dst_row): (&[f32], &mut [f32])| {
                    if super::simd_x86::layer_norm_row_f32(src_row, ws, bs, dst_row, eps as f32) {
                        return;
                    }
                    let (hi, lo) = center_split(src_row);
                    let mut var_sum = 0.0f64;
                    for &x in src_row {
                        let diff = ((x - hi) - lo) as f64;
                        var_sum += diff * diff;
                    }
                    let inv32 = (1.0 / (var_sum / (d as f64) + eps).sqrt()) as f32;
                    for ((dst, &x), (&w, &b)) in dst_row.iter_mut().zip(src_row).zip(ws.iter().zip(bs)) {
                        *dst = ((x - hi) - lo) * inv32 * w + b;
                    }
                };
                #[cfg(feature = "rayon")]
                if total >= 16384 {
                    // blocks of rows (about 16K elements): a task per row is mostly scheduling for the usual 256-4096 wide rows
                    let block = d * (16384 / d).max(1);
                    crate::hot::for_chunks_mut(&mut out, block, |i, o| src[i * block..][..o.len()].chunks(d).zip(o.chunks_mut(d)).for_each(row_fn));
                    return Some(Self::F32(out));
                }
                src.chunks(d).zip(out.chunks_mut(d)).for_each(row_fn);
                Some(Self::F32(out))
            }
            _ => None,
        }
    }

    /// Fused single-pass GELU backward on contiguous `F32` storage:
    /// `g * (0.5 * (1 + erf(x / sqrt(2))) + x * inv_sqrt2pi * exp(-0.5 * x^2))`.
    pub fn gelu_backward_f32(&self, g_layout: &Layout, x: &Self, x_layout: &Layout) -> Option<Self> {
        let total = g_layout.numel();
        if total == 0 || g_layout.shape() != x_layout.shape() {
            return None;
        }
        match (self, x) {
            (Self::F32(gv), Self::F32(xv)) => {
                let xr = x_layout.contiguous_range_in(xv.len())?;
                let xs = &xv[xr];
                // `g` may be a broadcast scalar (all strides 0), the gradient of a `.sum()` loss: a chunk of copies stands in for
                // it (it used to send the backward to the composed form, eleven full-size passes)
                let scalar_g = g_layout.strides().iter().all(|&s| s == 0).then(|| gv.get(g_layout.offset()).copied()).flatten();
                let gs: &[f32] = match scalar_g {
                    Some(_) => &[],
                    None => &gv[g_layout.contiguous_range_in(gv.len())?],
                };
                const CHUNK: usize = 8192;
                let g_fill = scalar_g.map_or_else(Vec::new, |g| vec![g; total.min(CHUNK)]);
                let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
                const INV_SQRT2PI: f32 = 0.398_942_3;
                let chunk_fn = |(i, dst): (usize, &mut [f32])| {
                    let x_c = &xs[i * CHUNK..i * CHUNK + dst.len()];
                    let g_c = if scalar_g.is_some() { &g_fill[..dst.len()] } else { &gs[i * CHUNK..i * CHUNK + dst.len()] };
                    if super::simd_x86::gelu_backward_f32_slice(g_c, x_c, dst) {
                        return;
                    }
                    for ((o, &g), &xv) in dst.iter_mut().zip(g_c).zip(x_c) {
                        let cdf = fast_norm_cdf_f32(xv);
                        let pdf = exp_nonpos_ftz_f32(-0.5 * xv * xv) * INV_SQRT2PI;
                        *o = g * (cdf + xv * pdf);
                    }
                };
                #[cfg(feature = "rayon")]
                if total >= 16384 {
                    crate::hot::for_chunks_mut(&mut out[..], CHUNK, |i, o| chunk_fn((i, o)));
                    return Some(Self::F32(out));
                }
                out.chunks_mut(CHUNK).enumerate().for_each(chunk_fn);
                Some(Self::F32(out))
            }
            _ => None,
        }
    }

    /// Fused single-pass backward of a unary op on `F32` storage: `out = g * f(a)`, where `a` is the op's input or output
    /// (see [`UnaryBwd`]). `g` may also be a broadcast scalar (all strides 0), which is what `sum().backward()` hands down.
    pub(crate) fn unary_backward_f32(&self, g_layout: &Layout, a: &Self, a_layout: &Layout, kind: UnaryBwd) -> Option<Self> {
        let total = g_layout.numel();
        if total == 0 || g_layout.shape() != a_layout.shape() {
            return None;
        }
        let (Self::F32(gv), Self::F32(av)) = (self, a) else { return None };
        let a_s = &av[a_layout.contiguous_range_in(av.len())?];
        let scalar_g = g_layout.strides().iter().all(|&s| s == 0).then(|| gv.get(g_layout.offset()).copied()).flatten();
        let g_s: &[f32] = match scalar_g {
            Some(_) => &[],
            None => &gv[g_layout.contiguous_range_in(gv.len())?],
        };
        let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
        fn pass(out: &mut [f32], g_s: &[f32], scalar_g: Option<f32>, a_s: &[f32], f: impl Fn(f32) -> f32 + Sync) {
            // a few flops per element, memory-bound: one thread up to `CHEAP_PAR_MIN` like the other cheap elementwise ops (from
            // 16K elements, as before, waking the pool cost several times the pass itself)
            const CHUNK: usize = CHEAP_CHUNK;
            let body = |(i, dst): (usize, &mut [f32])| {
                let a_c = &a_s[i * CHUNK..i * CHUNK + dst.len()];
                match scalar_g {
                    Some(g) => dst.iter_mut().zip(a_c).for_each(|(o, &a)| *o = g * f(a)),
                    None => dst.iter_mut().zip(&g_s[i * CHUNK..i * CHUNK + a_c.len()]).zip(a_c).for_each(|((o, &g), &a)| *o = g * f(a)),
                }
            };
            #[cfg(feature = "rayon")]
            if cheap_par(out.len()) {
                crate::hot::for_chunks_mut(&mut out[..], CHUNK, |i, o| body((i, o)));
                return;
            }
            out.chunks_mut(CHUNK).enumerate().for_each(body);
        }
        match kind {
            UnaryBwd::TanhFromOutput => pass(&mut out, g_s, scalar_g, a_s, |y| 1.0 - y * y),
            UnaryBwd::SigmoidFromOutput => pass(&mut out, g_s, scalar_g, a_s, |y| y * (1.0 - y)),
            UnaryBwd::ExpFromOutput => pass(&mut out, g_s, scalar_g, a_s, |y| y),
            UnaryBwd::ReluFromInput => pass(&mut out, g_s, scalar_g, a_s, |x| if x > 0.0 { 1.0 } else { 0.0 }),
            UnaryBwd::LeakyReluFromInput(slope) => pass(&mut out, g_s, scalar_g, a_s, move |x| if x > 0.0 { 1.0 } else { slope }),
            UnaryBwd::SquareFromInput => pass(&mut out, g_s, scalar_g, a_s, |x| 2.0 * x),
            UnaryBwd::ClampFromInput(lo, hi) => {
                pass(&mut out, g_s, scalar_g, a_s, move |x| if x > lo && x < hi { 1.0 } else { 0.0 })
            }
            UnaryBwd::HardswishFromInput => {
                pass(&mut out, g_s, scalar_g, a_s, |x| if x <= -3.0 { 0.0 } else if x >= 3.0 { 1.0 } else { x / 3.0 + 0.5 })
            }
            UnaryBwd::HardsigmoidFromInput => {
                pass(&mut out, g_s, scalar_g, a_s, |x| if x > -3.0 && x < 3.0 { 1.0 / 6.0 } else { 0.0 })
            }
            UnaryBwd::GeluTanhFromInput => {
                const CHUNK: usize = 4096;
                let c = std::f32::consts::FRAC_2_PI.sqrt();
                let body = |(i, dst): (usize, &mut [f32])| {
                    let a_c = &a_s[i * CHUNK..i * CHUNK + dst.len()];
                    let mut u = [0.0f32; CHUNK];
                    u.iter_mut().zip(a_c).for_each(|(u, &x)| *u = c * (x + 0.044715 * (x * x * x)));
                    if !super::simd_x86::tanh_f32_slice(&u[..a_c.len()], dst) {
                        dst.iter_mut().zip(&u).for_each(|(t, &u)| *t = u.tanh());
                    }
                    let d = |t: f32, x: f32| 0.5 * ((1.0 + t) + x * (1.0 - t * t) * (c * (1.0 + 3.0 * 0.044715 * (x * x))));
                    match scalar_g {
                        Some(g) => dst.iter_mut().zip(a_c).for_each(|(t, &x)| *t = g * d(*t, x)),
                        None => dst.iter_mut().zip(&g_s[i * CHUNK..i * CHUNK + a_c.len()]).zip(a_c).for_each(|((t, &g), &x)| *t = g * d(*t, x)),
                    }
                };
                #[cfg(feature = "rayon")]
                if out.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], CHUNK, |i, o| body((i, o)));
                    return Some(Self::F32(out));
                }
                out.chunks_mut(CHUNK).enumerate().for_each(body);
            }
            UnaryBwd::SiluFromInput => {
                // the sigmoid is written into the output chunk by the vectorized kernel and the derivative formed in place: the
                // operations of the composed backward (seven full-size passes) in their order, so the same bits
                const CHUNK: usize = 8192;
                let body = |(i, dst): (usize, &mut [f32])| {
                    let a_c = &a_s[i * CHUNK..i * CHUNK + dst.len()];
                    if !super::simd_x86::sigmoid_f32_slice(a_c, dst) {
                        dst.iter_mut().zip(a_c).for_each(|(s, &x)| *s = fast_sigmoid_f32(x));
                    }
                    let d = |s: f32, x: f32| s * (1.0 + x * (1.0 - s));
                    match scalar_g {
                        Some(g) => dst.iter_mut().zip(a_c).for_each(|(s, &x)| *s = g * d(*s, x)),
                        None => dst.iter_mut().zip(&g_s[i * CHUNK..i * CHUNK + a_c.len()]).zip(a_c).for_each(|((s, &g), &x)| *s = g * d(*s, x)),
                    }
                };
                #[cfg(feature = "rayon")]
                if out.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], CHUNK, |i, o| body((i, o)));
                    return Some(Self::F32(out));
                }
                out.chunks_mut(CHUNK).enumerate().for_each(body);
            }
            UnaryBwd::LogSigmoidFromInput => {
                // the composed backward's negation, sigmoid and product in one pass (three full-size passes before)
                const CHUNK: usize = 8192;
                let body = |(i, dst): (usize, &mut [f32])| {
                    let a_c = &a_s[i * CHUNK..i * CHUNK + dst.len()];
                    let mut neg = [0.0f32; CHUNK];
                    neg.iter_mut().zip(a_c).for_each(|(n, &x)| *n = -x);
                    let neg = &neg[..a_c.len()];
                    if !super::simd_x86::sigmoid_f32_slice(neg, dst) {
                        dst.iter_mut().zip(neg).for_each(|(s, &x)| *s = fast_sigmoid_f32(x));
                    }
                    match scalar_g {
                        Some(g) => dst.iter_mut().for_each(|s| *s *= g),
                        None => dst.iter_mut().zip(&g_s[i * CHUNK..i * CHUNK + a_c.len()]).for_each(|(s, &g)| *s *= g),
                    }
                };
                #[cfg(feature = "rayon")]
                if out.len() >= SIMD_TRANSCENDENTAL_PAR_MIN {
                    crate::hot::for_chunks_mut(&mut out[..], CHUNK, |i, o| body((i, o)));
                    return Some(Self::F32(out));
                }
                out.chunks_mut(CHUNK).enumerate().for_each(body);
            }
        }
        Some(Self::F32(out))
    }

    /// A half-width float tensor as `f32` storage (exact; F16C eight lanes at a time for `f16`) together with the layout to read it
    /// by: the whole storage converted once and the caller's layout kept, so a broadcast scalar or a strided view stays as it is
    /// (materializing the logical elements of a broadcast operand cost more than the arithmetic); a view reading a small part of
    /// a much larger storage is materialized instead. `None` for any other dtype.
    fn half_to_f32(&self, layout: &Layout) -> Option<(Self, Layout)> {
        let n_view: usize = layout.shape().iter().product();
        let len = self.len();
        if !matches!(self, Self::F16(_) | Self::BF16(_)) {
            return None;
        }
        if len > 4 * n_view + 4096 {
            return Some((Self::F32(self.to_vec::<f32>(layout)), Layout::contiguous(layout.shape().to_vec())));
        }
        let out = match self {
            Self::F16(v) => {
                let mut out = crate::pool::take_f32(len).unwrap_or_default();
                if out.len() != len {
                    out = vec![0.0f32; len];
                }
                f16_to_f32_slice(v, &mut out);
                out
            }
            Self::BF16(v) => {
                let mut out = crate::pool::take_f32(len).unwrap_or_default();
                if out.len() != len {
                    out = vec![0.0f32; len];
                }
                par_convert(v, &mut out, |x: bf16| x.to_f32());
                out
            }
            _ => return None,
        };
        Some((Self::F32(out), layout.clone()))
    }

    /// The `f32` result `y` of an operation on [`Self::half_to_f32`] data rounded back to the half-width dtype of `like` (round to
    /// nearest even, as the per-element path did); any other result (a mask, positions) passes through.
    fn f32_into_half_like(y: Self, like: &Self) -> Self {
        match (y, like) {
            (Self::F32(v), Self::F16(_)) => {
                let mut out = crate::pool::take::<f16>(v.len()).unwrap_or_default();
                if out.len() != v.len() {
                    out = vec![f16::ZERO; v.len()];
                }
                f32_to_f16_slice(&v, &mut out);
                crate::pool::give(v);
                Self::F16(out)
            }
            (Self::F32(v), Self::BF16(_)) => {
                let mut out = crate::pool::take::<bf16>(v.len()).unwrap_or_default();
                if out.len() != v.len() {
                    out = vec![bf16::ZERO; v.len()];
                }
                par_convert(&v, &mut out, bf16::from_f32);
                crate::pool::give(v);
                Self::BF16(out)
            }
            (y, _) => y,
        }
    }

    /// A contiguous copy of a large transposed (or permuted) f32 / f64 / i32 / i64 view, for the element-wise kernels: read in
    /// place such a view touches a new cache line per element (`a.t() + b` took 10-16x a contiguous pass), while the tiled
    /// copy costs about as much as the operation. `None` for other views; give the copy back with [`Self::recycle`].
    fn untransposed(&self, layout: &Layout) -> Option<(Self, Layout)> {
        let n: usize = layout.shape().iter().product();
        if n < 1 << 14 {
            return None;
        }
        let copy = match self {
            Self::F32(v) => Self::F32(tiled_transpose_copy(v, layout)?),
            Self::F64(v) => Self::F64(tiled_transpose_copy(v, layout)?),
            Self::I32(v) => Self::I32(tiled_transpose_copy(v, layout)?),
            Self::I64(v) => Self::I64(tiled_transpose_copy(v, layout)?),
            _ => return None,
        };
        Some((copy, Layout::contiguous(layout.shape().to_vec())))
    }

    /// Hands a temporary buffer back to the pool.
    fn recycle(self) {
        match self {
            Self::F32(v) => crate::pool::give(v),
            Self::F64(v) => crate::pool::give_typed(v),
            Self::I32(v) => crate::pool::give_typed(v),
            Self::I64(v) => crate::pool::give_typed(v),
            _ => {}
        }
    }

    pub fn unary_op(&self, layout: &Layout, op: UnaryOp) -> Result<Self> {
        if let Some((x, xl)) = self.untransposed(layout) {
            let y = x.unary_op(&xl, op);
            x.recycle();
            return y;
        }
        // any other strided f32 view (a `chunk` or `narrow` of the last dimension): the vector kernels need contiguous input,
        // and compacting costs a fraction of the per-element path (`sigmoid` of a half was 5x its contiguous time)
        if let Self::F32(v) = self {
            let n: usize = layout.shape().iter().product();
            if n >= 64 && layout.contiguous_range_in(v.len()).is_none() {
                let mut buf = crate::pool::take::<f32>(n).unwrap_or_else(|| vec![0.0; n]);
                if strided_map_into(v, layout, |x| x, &mut buf) {
                    let x = Self::F32(buf);
                    let y = x.unary_op(&Layout::contiguous(layout.shape().to_vec()), op);
                    x.recycle();
                    return y;
                }
                crate::pool::give(buf);
            }
        }
        // half-width floats: the operation runs on an `f32` copy through the vectorized kernels and is rounded back once (the
        // per-element path converted with software `f16` arithmetic: 5-17x the reference's time)
        if matches!(self, Self::F16(_) | Self::BF16(_)) && op != UnaryOp::LogicalNot && layout.shape().iter().product::<usize>() >= 4096 {
            if let Some((x32, xl)) = self.half_to_f32(layout) {
                let y = x32.unary_op(&xl, op)?;
                if let Self::F32(v) = x32 {
                    crate::pool::give(v);
                }
                return Ok(Self::f32_into_half_like(y, self));
            }
        }
        if op == UnaryOp::LogicalNot {
            let b = self.to_vec::<bool>(layout);
            return Ok(Self::Bool(b.into_iter().map(|x| !x).collect()));
        }
        macro_rules! run_unary {
            ($variant:ident, $v:expr, $map_fn:expr) => {{
                if let Some(range) = layout.contiguous_range_in($v.len()) {
                    let src = &$v[range];
                    if let Some(mut out) = crate::pool::take(src.len()) {
                        #[cfg(feature = "rayon")]
                        if src.len() >= 16384 {
                            crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                                let s = &src[i * 8192..][..o.len()];
                                for (dst, &x) in o.iter_mut().zip(s) {
                                    *dst = ($map_fn)(x);
                                }
                            });
                            return Ok(Self::$variant(out));
                        }
                        for (dst, &x) in out.iter_mut().zip(src) {
                            *dst = ($map_fn)(x);
                        }
                        return Ok(Self::$variant(out));
                    }
                    #[cfg(feature = "rayon")]
                    if src.len() >= 16384 {
                        let mut out = vec![Default::default(); src.len()];
                        crate::hot::for_chunks_mut(&mut out[..], 8192, |i, o| {
                            let s = &src[i * 8192..][..o.len()];
                            for (dst, &x) in o.iter_mut().zip(s) {
                                *dst = ($map_fn)(x);
                            }
                        });
                        return Ok(Self::$variant(out));
                    }
                    return Ok(Self::$variant(src.iter().map(|&x| ($map_fn)(x)).collect()));
                }
                if layout.shape().len() == 2 {
                    let rows = layout.shape()[0];
                    let cols = layout.shape()[1];
                    let s0 = layout.strides()[0];
                    let s1 = layout.strides()[1];
                    let offset = layout.offset();
                    let n = rows * cols;
                    let min_idx = offset as isize
                        + (if s0 < 0 { (rows as isize - 1) * s0 } else { 0 })
                        + (if s1 < 0 { (cols as isize - 1) * s1 } else { 0 });
                    let max_idx = offset as isize
                        + (if s0 > 0 { (rows as isize - 1) * s0 } else { 0 })
                        + (if s1 > 0 { (cols as isize - 1) * s1 } else { 0 });
                    if min_idx >= 0 && (max_idx as usize) < $v.len() {
                        let mut out = vec![Default::default(); n];
                        #[cfg(feature = "rayon")]
                        if n >= 16384 {
                            crate::hot::for_chunks_mut(&mut out, cols, |r, row_out| {
                                let mut idx = offset as isize + r as isize * s0;
                                for dst in row_out.iter_mut() {
                                    *dst = ($map_fn)($v[idx as usize]);
                                    idx += s1;
                                }
                            });
                            return Ok(Self::$variant(out));
                        }
                        for (r, row_out) in out.chunks_mut(cols).enumerate() {
                            let mut idx = offset as isize + r as isize * s0;
                            for dst in row_out.iter_mut() {
                                *dst = ($map_fn)($v[idx as usize]);
                                idx += s1;
                            }
                        }
                        return Ok(Self::$variant(out));
                    }
                }
                if let Some(out) = strided_map(&$v[..], layout, $map_fn) {
                    return Ok(Self::$variant(out));
                }
                let out = layout.storage_offsets().map(|i| ($map_fn)($v[i])).collect();
                Ok(Self::$variant(out))
            }};
        }
        match self {
            Self::F32(v) => {
                if op != UnaryOp::LogicalNot
                    && let Some(range) = layout.contiguous_range_in(v.len())
                {
                    return Ok(Self::F32(f32_unary_contiguous(&v[range], op)));
                }
                // a large strided view (one half of a `chunk`, a transpose): packed once in parallel into a pooled
                // buffer, then the vectorized contiguous kernels (the per-element strided walk was 3x them for sigmoid),
                // and the same values a contiguous input of these elements gets
                if op != UnaryOp::LogicalNot
                    && layout.shape().iter().product::<usize>() >= 16384
                    && let Some(packed) = strided_map(&v[..], layout, |x: f32| x)
                {
                    let out = f32_unary_contiguous(&packed, op);
                    crate::pool::give(packed);
                    return Ok(Self::F32(out));
                }
                run_unary!(F32, v, |x: f32| eval_unary_f32(x, op))
            }
            // the operation fixed outside the element loop for the common ones (the generic closure re-matched it per element)
            Self::F64(v) => match op {
                UnaryOp::Relu => run_unary!(F64, v, |x: f64| if x < 0.0 { 0.0 } else { x }),
                UnaryOp::Neg => run_unary!(F64, v, |x: f64| -x),
                UnaryOp::Abs => run_unary!(F64, v, |x: f64| x.abs()),
                UnaryOp::Square => run_unary!(F64, v, |x: f64| x * x),
                UnaryOp::Sqrt => run_unary!(F64, v, |x: f64| x.sqrt()),
                UnaryOp::Exp => run_unary!(F64, v, |x: f64| x.exp()),
                UnaryOp::AddScalar(sc) => run_unary!(F64, v, |x: f64| x + sc),
                UnaryOp::MulScalar(sc) => run_unary!(F64, v, |x: f64| x * sc),
                _ => run_unary!(F64, v, |x: f64| eval_unary_f64(x, op)),
            },
            Self::C64(_) | Self::C128(_) if !complex_unary_supported(op) => Err(Error::UnsupportedDType {
                op: "unary_op (no complex definition)",
                dtype: self.dtype(),
            }),
            Self::C64(v) => {
                if op == UnaryOp::Abs {
                    let out = if let Some(r) = layout.contiguous_range_in(v.len()) {
                        v[r].iter().map(|&[re, im]| re.hypot(im)).collect()
                    } else {
                        layout.storage_offsets().map(|i| v[i][0].hypot(v[i][1])).collect()
                    };
                    return Ok(Self::F32(out));
                }
                run_unary!(C64, v, |x: [f32; 2]| eval_unary_c64(x, op))
            }
            Self::C128(v) => {
                if op == UnaryOp::Abs {
                    let out = if let Some(r) = layout.contiguous_range_in(v.len()) {
                        v[r].iter().map(|&[re, im]| re.hypot(im)).collect()
                    } else {
                        layout.storage_offsets().map(|i| v[i][0].hypot(v[i][1])).collect()
                    };
                    return Ok(Self::F64(out));
                }
                run_unary!(C128, v, |x: [f64; 2]| eval_unary_c128(x, op))
            }
            Self::F16(v) => run_unary!(F16, v, |x: f16| f16::from_f32(eval_unary_f32(x.to_f32(), op))),
            Self::BF16(v) => run_unary!(BF16, v, |x: bf16| bf16::from_f32(eval_unary_f32(x.to_f32(), op))),
            Self::F8E4M3(v) => run_unary!(F8E4M3, v, |x: f8e4m3| f8e4m3::from_f32(eval_unary_f32(x.to_f32(), op))),
            Self::F8E5M2(v) => run_unary!(F8E5M2, v, |x: f8e5m2| f8e5m2::from_f32(eval_unary_f32(x.to_f32(), op))),
            Self::I32(v) => match op {
                // a whole scalar picks its loop once (matching the op per element made `ints * 3` 11x `ints + ints`)
                UnaryOp::MulScalar(k) if k.fract() == 0.0 && k.abs() < 9.2e18 => {
                    let k = k as i64 as i32;
                    run_unary!(I32, v, |x: i32| x.wrapping_mul(k))
                }
                UnaryOp::AddScalar(k) if k.fract() == 0.0 && k.abs() < 9.2e18 => {
                    let k = k as i64 as i32;
                    run_unary!(I32, v, |x: i32| x.wrapping_add(k))
                }
                UnaryOp::Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => {
                    let (lo, hi) = (lo as i32, hi as i32);
                    run_unary!(I32, v, |x: i32| x.max(lo).min(hi))
                }
                _ => run_unary!(I32, v, |x: i32| int_unary_exact!(x, op, signed).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as i32)),
            },
            Self::I64(v) => match op {
                // a whole scalar picks its loop once (matching the op per element made `ints * 3` 11x `ints + ints`)
                UnaryOp::MulScalar(k) if k.fract() == 0.0 && k.abs() < 9.2e18 => {
                    let k = k as i64;
                    run_unary!(I64, v, |x: i64| x.wrapping_mul(k))
                }
                UnaryOp::AddScalar(k) if k.fract() == 0.0 && k.abs() < 9.2e18 => {
                    let k = k as i64;
                    run_unary!(I64, v, |x: i64| x.wrapping_add(k))
                }
                UnaryOp::Clamp(lo, hi) if !lo.is_nan() && !hi.is_nan() => {
                    let (lo, hi) = (lo as i64, hi as i64);
                    run_unary!(I64, v, |x: i64| x.max(lo).min(hi))
                }
                _ => run_unary!(I64, v, |x: i64| int_unary_exact!(x, op, signed).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64)),
            },
            Self::U8(v) => run_unary!(U8, v, |x: u8| int_unary_exact!(x, op, unsigned).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as u8)),
            Self::I8(v) => run_unary!(I8, v, |x: i8| int_unary_exact!(x, op, signed).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as i8)),
            Self::I16(v) => run_unary!(I16, v, |x: i16| int_unary_exact!(x, op, signed).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as i16)),
            Self::U16(v) => run_unary!(U16, v, |x: u16| int_unary_exact!(x, op, unsigned).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as u16)),
            Self::U32(v) => run_unary!(U32, v, |x: u32| int_unary_exact!(x, op, unsigned).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as u32)),
            Self::U64(v) => run_unary!(U64, v, |x: u64| int_unary_exact!(x, op, unsigned).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as u64)),
            Self::Bool(_) => Err(Error::UnsupportedDType {
                op: "unary_op",
                dtype: DType::Bool,
            }),
        }
    }

    // -----------------------------------------------------------------------
    // Binary operations (assuming `lhs_layout` and `rhs_layout` share shape)
    // -----------------------------------------------------------------------
    /// Whether an integer storage holds a zero inside the view `l`, read in place: a broadcast scalar is one element and a
    /// contiguous view one parallel scan (the check used to expand the view into an i64 copy first: 1 ms of a 1.8 ms
    /// `int64 // 7` on 512K elements). Non-integer storages answer false.
    fn int_view_has_zero(&self, l: &Layout) -> bool {
        if l.shape().iter().product::<usize>() == 0 {
            return false;
        }
        macro_rules! chk {
            ($v:expr) => {{
                let v = &$v[..];
                if l.strides().iter().all(|&s| s == 0) {
                    return v[l.offset()] == Default::default();
                }
                if let Some(r) = l.contiguous_range_in(v.len()) {
                    let src = &v[r];
                    #[cfg(feature = "rayon")]
                    if src.len() >= CHEAP_PAR_MIN {
                        return src.par_chunks(CHEAP_CHUNK).any(|c| c.iter().any(|x| *x == Default::default()));
                    }
                    return src.iter().any(|x| *x == Default::default());
                }
                l.storage_offsets().any(|i| v[i] == Default::default())
            }};
        }
        match self {
            Self::I64(v) => chk!(v),
            Self::I32(v) => chk!(v),
            Self::I16(v) => chk!(v),
            Self::I8(v) => chk!(v),
            Self::U8(v) => chk!(v),
            Self::U16(v) => chk!(v),
            Self::U32(v) => chk!(v),
            Self::U64(v) => chk!(v),
            _ => false,
        }
    }

    pub fn binary_op(
        &self,
        lhs_l: &Layout,
        rhs: &Self,
        rhs_l: &Layout,
        op: BinaryOp,
    ) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                op: "binary_op",
                expected: self.dtype(),
                got: rhs.dtype(),
            });
        }
        if lhs_l.shape() != rhs_l.shape() {
            return Err(Error::ShapeMismatch {
                op: "binary_op",
                expected: lhs_l.shape().to_vec(),
                got: rhs_l.shape().to_vec(),
            });
        }
        if let Some((a, al)) = self.untransposed(lhs_l) {
            let y = a.binary_op(&al, rhs, rhs_l, op);
            a.recycle();
            return y;
        }
        if let Some((b, bl)) = rhs.untransposed(rhs_l) {
            let y = self.binary_op(lhs_l, &b, &bl, op);
            b.recycle();
            return y;
        }
        // half-width floats: both operands as `f32`, the vectorized kernels, one rounding back (see `unary_op`)
        if matches!(self, Self::F16(_) | Self::BF16(_)) && lhs_l.shape().iter().product::<usize>() >= 4096 {
            if let (Some((a32, al)), Some((b32, bl))) = (self.half_to_f32(lhs_l), rhs.half_to_f32(rhs_l)) {
                let y = a32.binary_op(&al, &b32, &bl, op)?;
                for t in [a32, b32] {
                    if let Self::F32(v) = t {
                        crate::pool::give(v);
                    }
                }
                return Ok(Self::f32_into_half_like(y, self));
            }
        }
        // Boolean div/pow have no meaning; returning lhs silently hid type errors.
        if matches!(self, Self::Bool(_)) && matches!(op, BinaryOp::Div | BinaryOp::Pow | BinaryOp::Fmod | BinaryOp::Remainder | BinaryOp::FloorDiv) {
            return Err(Error::Msg("boolean div, pow and remainders are not supported".into()));
        }
        // Integer division by zero is an error, not a panic. Only denominators
        // inside the (pre-broadcast) view count. MIN/-1 keeps wrapping
        // semantics via wrapping_div below (the wrapped quotient is MIN).
        if matches!(op, BinaryOp::Div | BinaryOp::Fmod | BinaryOp::Remainder | BinaryOp::FloorDiv) && matches!(self, Self::I32(_) | Self::I64(_) | Self::U8(_) | Self::I8(_) | Self::I16(_) | Self::U16(_) | Self::U32(_) | Self::U64(_))
        {
            if rhs.int_view_has_zero(rhs_l) {
                return Err(Error::Msg("integer division by zero".into()));
            }
        }
        // Integer pow is exact: negative exponents have no integer value and
        // silently saturated/wrapped huge powers hid bugs, so both are errors.
        if matches!(op, BinaryOp::Pow) && matches!(self, Self::I32(_) | Self::I64(_) | Self::U8(_) | Self::I8(_) | Self::I16(_) | Self::U16(_) | Self::U32(_) | Self::U64(_))
        {
            let (lo, hi) = match self {
                Self::I32(_) => (i32::MIN as i128, i32::MAX as i128),
                Self::I64(_) => (i64::MIN as i128, i64::MAX as i128),
                Self::U8(_) => (0, u8::MAX as i128),
                Self::I8(_) => (i8::MIN as i128, i8::MAX as i128),
                Self::I16(_) => (i16::MIN as i128, i16::MAX as i128),
                Self::U16(_) => (0, u16::MAX as i128),
                Self::U32(_) => (0, u32::MAX as i128),
                Self::U64(_) => (0, u64::MAX as i128),
                _ => unreachable!("guarded by the outer matches"),
            };
            let fits = move |b: i64, e: i64| {
                e >= 0
                    && u32::try_from(e).ok().and_then(|k| b.checked_pow(k)).map(i128::from).or_else(|| int_pow_exact(b, e)).is_some_and(|v| v >= lo && v <= hi)
            };
            let all = |v: Vec<bool>| v.iter().fold(true, |a, &b| a & b);
            let checked = match (self, rhs) {
                (Self::I64(a), Self::I64(b)) => strided_binary(a, lhs_l, b, rhs_l, fits).map(all),
                (Self::I32(a), Self::I32(b)) => strided_binary(a, lhs_l, b, rhs_l, move |b: i32, e: i32| fits(b.into(), e.into())).map(all),
                _ => None,
            };
            let (bases, exps) = if checked == Some(true) { (Vec::new(), Vec::new()) } else { (self.to_vec::<i64>(lhs_l), rhs.to_vec::<i64>(rhs_l)) };
            for (&b, &e) in bases.iter().zip(exps.iter()) {
                if e < 0 {
                    return Err(Error::Msg(format!(
                        "integer pow with negative exponent ({b}^{e}) is not supported"
                    )));
                }
                match int_pow_exact(b, e) {
                    Some(v) if v >= lo && v <= hi => {}
                    _ => {
                        return Err(Error::Msg(format!(
                            "integer pow overflow ({b}^{e} exceeds the dtype range)"
                        )));
                    }
                }
            }
        }

        macro_rules! run_bin {
            ($variant:ident, $a:expr, $b:expr, $f:expr) => {{
                match (
                    lhs_l.contiguous_range_in($a.len()),
                    rhs_l.contiguous_range_in($b.len()),
                ) {
                    (Some(ra), Some(rb)) => {
                        let sa = &$a[ra];
                        let sb = &$b[rb];
                        if let Some(mut out) = crate::pool::take(sa.len().min(sb.len())) {
                            if cheap_par(out.len()) {
                                crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |ci, o| {
                                    let st = ci * CHEAP_CHUNK;
                                    for ((d, &x), &y) in o.iter_mut().zip(&sa[st..]).zip(&sb[st..]) {
                                        *d = ($f)(x, y);
                                    }
                                });
                            } else {
                                for ((d, &x), &y) in out.iter_mut().zip(sa).zip(sb) {
                                    *d = ($f)(x, y);
                                }
                            }
                            return Ok(Self::$variant(out));
                        }
                        #[cfg(feature = "rayon")]
                        if sa.len() >= 16384 {
                            return Ok(Self::$variant(
                                sa.par_iter()
                                    .zip(sb.par_iter())
                                    .map(|(&x, &y)| ($f)(x, y))
                                    .collect(),
                            ));
                        }
                        Ok(Self::$variant(
                            sa.iter()
                                .zip(sb.iter())
                                .map(|(&x, &y)| ($f)(x, y))
                                .collect(),
                        ))
                    }
                    _ => {
                        let shape = lhs_l.shape();
                        let total_n = shape.iter().product::<usize>();
                        // 1. Scalar broadcast RHS: RHS has all strides 0
                        if rhs_l.strides().iter().all(|&s| s == 0)
                            && lhs_l.contiguous_range_in($a.len()).is_some()
                        {
                            let ra = lhs_l.contiguous_range_in($a.len()).unwrap();
                            let b_val = $b[rhs_l.offset()];
                            let sa = &$a[ra];
                            if let Some(mut out) = crate::pool::take(sa.len()) {
                                if cheap_par(out.len()) {
                                    crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |ci, o| {
                                        for (d, &x) in o.iter_mut().zip(&sa[ci * CHEAP_CHUNK..]) {
                                            *d = ($f)(x, b_val);
                                        }
                                    });
                                } else {
                                    for (d, &x) in out.iter_mut().zip(sa) {
                                        *d = ($f)(x, b_val);
                                    }
                                }
                                return Ok(Self::$variant(out));
                            }
                            #[cfg(feature = "rayon")]
                            if sa.len() >= 16384 {
                                return Ok(Self::$variant(
                                    sa.par_iter().map(|&x| ($f)(x, b_val)).collect(),
                                ));
                            }
                            return Ok(Self::$variant(
                                sa.iter().map(|&x| ($f)(x, b_val)).collect(),
                            ));
                        }
                        // 2. Scalar broadcast LHS: LHS has all strides 0
                        if lhs_l.strides().iter().all(|&s| s == 0)
                            && rhs_l.contiguous_range_in($b.len()).is_some()
                        {
                            let rb = rhs_l.contiguous_range_in($b.len()).unwrap();
                            let a_val = $a[lhs_l.offset()];
                            let sb = &$b[rb];
                            if let Some(mut out) = crate::pool::take(sb.len()) {
                                if cheap_par(out.len()) {
                                    crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |ci, o| {
                                        for (d, &y) in o.iter_mut().zip(&sb[ci * CHEAP_CHUNK..]) {
                                            *d = ($f)(a_val, y);
                                        }
                                    });
                                } else {
                                    for (d, &y) in out.iter_mut().zip(sb) {
                                        *d = ($f)(a_val, y);
                                    }
                                }
                                return Ok(Self::$variant(out));
                            }
                            #[cfg(feature = "rayon")]
                            if sb.len() >= 16384 {
                                return Ok(Self::$variant(
                                    sb.par_iter().map(|&y| ($f)(a_val, y)).collect(),
                                ));
                            }
                            return Ok(Self::$variant(
                                sb.iter().map(|&y| ($f)(a_val, y)).collect(),
                            ));
                        }
                        // One side contiguous, the other constant over a run of trailing dims (a per-channel scale or shift
                        // `[1, C, 1, 1]` against `[N, C, H, W]`): one scalar per run, a straight loop over each run (the
                        // row-wise path below looped over every 56-wide row with its own offset walk: 3x the reference)
                        if let Some(out) = run_broadcast_binary(&$a[..], lhs_l, &$b[..], rhs_l, $f) {
                            return Ok(Self::$variant(out));
                        }
                        // Any other pair of strided / broadcast layouts: one tight loop per row of the last dimension
                        if let Some(out) = strided_binary(&$a[..], lhs_l, &$b[..], rhs_l, $f) {
                            return Ok(Self::$variant(out));
                        }
                        // 3. Trailing row broadcast RHS: [.., cols] where RHS has stride 1 on last dim and 0 on preceding dims
                        if !shape.is_empty()
                            && rhs_l.strides().last() == Some(&1)
                            && rhs_l.strides()[..shape.len() - 1].iter().all(|&s| s == 0)
                            && lhs_l.contiguous_range_in($a.len()).is_some()
                        {
                            let ra = lhs_l.contiguous_range_in($a.len()).unwrap();
                            let cols = shape[shape.len() - 1];
                            if cols > 0 && rhs_l.offset() + cols <= $b.len() {
                                let mut out = vec![Default::default(); total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                        let b_row = &$b[rhs_l.offset()..rhs_l.offset() + cols];
                                        for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                            *o = ($f)(x, y);
                                        }
                                    });
                                    return Ok(Self::$variant(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                    let b_row = &$b[rhs_l.offset()..rhs_l.offset() + cols];
                                    for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                        *o = ($f)(x, y);
                                    }
                                }
                                return Ok(Self::$variant(out));
                            }
                        }
                        // 4. Trailing row broadcast LHS: symmetric case
                        if !shape.is_empty()
                            && lhs_l.strides().last() == Some(&1)
                            && lhs_l.strides()[..shape.len() - 1].iter().all(|&s| s == 0)
                            && rhs_l.contiguous_range_in($b.len()).is_some()
                        {
                            let rb = rhs_l.contiguous_range_in($b.len()).unwrap();
                            let cols = shape[shape.len() - 1];
                            if cols > 0 && lhs_l.offset() + cols <= $a.len() {
                                let mut out = vec![Default::default(); total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let a_row = &$a[lhs_l.offset()..lhs_l.offset() + cols];
                                        let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                        for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                            *o = ($f)(x, y);
                                        }
                                    });
                                    return Ok(Self::$variant(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let a_row = &$a[lhs_l.offset()..lhs_l.offset() + cols];
                                    let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                    for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                        *o = ($f)(x, y);
                                    }
                                }
                                return Ok(Self::$variant(out));
                            }
                        }
                        // 5. Column broadcast RHS: 2D [rows, cols] where RHS has stride 0 on the trailing dim
                        if shape.len() == 2
                            && rhs_l.strides()[1] == 0
                            && lhs_l.contiguous_range_in($a.len()).is_some()
                        {
                            let ra = lhs_l.contiguous_range_in($a.len()).unwrap();
                            let rows = shape[0];
                            let cols = shape[1];
                            let s0 = rhs_l.strides()[0];
                            let min_b = rhs_l.offset() as isize + (if s0 < 0 { (rows as isize - 1) * s0 } else { 0 });
                            let max_b = rhs_l.offset() as isize + (if s0 > 0 { (rows as isize - 1) * s0 } else { 0 });
                            if min_b >= 0 && (max_b as usize) < $b.len() {
                                let mut out = vec![Default::default(); total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let b_idx = (rhs_l.offset() as isize + r as isize * s0) as usize;
                                        let b_val = $b[b_idx];
                                        let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                        for (o, &x) in out_row.iter_mut().zip(a_row) {
                                            *o = ($f)(x, b_val);
                                        }
                                    });
                                    return Ok(Self::$variant(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let b_idx = (rhs_l.offset() as isize + r as isize * s0) as usize;
                                    let b_val = $b[b_idx];
                                    let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                    for (o, &x) in out_row.iter_mut().zip(a_row) {
                                        *o = ($f)(x, b_val);
                                    }
                                }
                                return Ok(Self::$variant(out));
                            }
                        }
                        // 6. Column broadcast LHS: symmetric case
                        if shape.len() == 2
                            && lhs_l.strides()[1] == 0
                            && rhs_l.contiguous_range_in($b.len()).is_some()
                        {
                            let rb = rhs_l.contiguous_range_in($b.len()).unwrap();
                            let rows = shape[0];
                            let cols = shape[1];
                            let s0 = lhs_l.strides()[0];
                            let min_a = lhs_l.offset() as isize + (if s0 < 0 { (rows as isize - 1) * s0 } else { 0 });
                            let max_a = lhs_l.offset() as isize + (if s0 > 0 { (rows as isize - 1) * s0 } else { 0 });
                            if min_a >= 0 && (max_a as usize) < $a.len() {
                                let mut out = vec![Default::default(); total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let a_idx = (lhs_l.offset() as isize + r as isize * s0) as usize;
                                        let a_val = $a[a_idx];
                                        let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                        for (o, &y) in out_row.iter_mut().zip(b_row) {
                                            *o = ($f)(a_val, y);
                                        }
                                    });
                                    return Ok(Self::$variant(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let a_idx = (lhs_l.offset() as isize + r as isize * s0) as usize;
                                    let a_val = $a[a_idx];
                                    let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                    for (o, &y) in out_row.iter_mut().zip(b_row) {
                                        *o = ($f)(a_val, y);
                                    }
                                }
                                return Ok(Self::$variant(out));
                            }
                        }
                        // General fallback
                        Ok(Self::$variant(
                            lhs_l
                                .storage_offsets()
                                .zip(rhs_l.storage_offsets())
                                .map(|(ia, ib)| ($f)($a[ia], $b[ib]))
                                .collect(),
                        ))
                    }
                }
            }};
        }

        match (self, rhs) {
            (Self::F32(a), Self::F32(b)) => {
                if let (Some(ra), Some(rb)) = (lhs_l.contiguous_range_in(a.len()), rhs_l.contiguous_range_in(b.len())) {
                    return Ok(Self::F32(f32_binary_contiguous(&a[ra], &b[rb], op)));
                }
                // one operand a single broadcast value (a 0-d tensor, or the expanded scalar gradient of `sum` / `mean`
                // in every loss backward): a vectorized parallel scalar loop. The per-run path below took 70 us for
                // 131k elements here (the reference: 7 us).
                if rhs_l.strides().iter().all(|&st| st == 0) {
                    if let Some(ra) = lhs_l.contiguous_range_in(a.len()) {
                        if let Some(out) = f32_scalar_binary(&a[ra], b[rhs_l.offset()], op, false) {
                            return Ok(Self::F32(out));
                        }
                    }
                }
                if lhs_l.strides().iter().all(|&st| st == 0) {
                    if let Some(rb) = rhs_l.contiguous_range_in(b.len()) {
                        if let Some(out) = f32_scalar_binary(&b[rb], a[lhs_l.offset()], op, true) {
                            return Ok(Self::F32(out));
                        }
                    }
                }
                // a per-run scalar operand (per-channel scale / shift) before the row-wise path; the operation is a constant
                // in each closure so every run is one vectorized loop
                macro_rules! per_run {
                    ($op:expr) => {
                        run_broadcast_binary(&a[..], lhs_l, &b[..], rhs_l, |x: f32, y: f32| eval_bin_f32(x, y, $op))
                    };
                }
                let run_out = match op {
                    BinaryOp::Add => per_run!(BinaryOp::Add),
                    BinaryOp::Sub => per_run!(BinaryOp::Sub),
                    BinaryOp::Mul => per_run!(BinaryOp::Mul),
                    BinaryOp::Div => per_run!(BinaryOp::Div),
                    BinaryOp::Maximum => per_run!(BinaryOp::Maximum),
                    BinaryOp::Minimum => per_run!(BinaryOp::Minimum),
                    _ => per_run!(op),
                };
                if let Some(out) = run_out {
                    return Ok(Self::F32(out));
                }
                if let Some(out) = f32_row_broadcast(a, lhs_l, b, rhs_l, op) {
                    return Ok(Self::F32(out));
                }
                // any other strided pair (`diff`, a slice against a slice): the operation constant in each closure, so each row is one
                // vectorized loop instead of a call of the generic `eval_bin_f32` per element
                macro_rules! strided {
                    ($op:expr) => {
                        strided_binary(&a[..], lhs_l, &b[..], rhs_l, |x: f32, y: f32| eval_bin_f32(x, y, $op))
                    };
                }
                let strided_out = match op {
                    BinaryOp::Add => strided!(BinaryOp::Add),
                    BinaryOp::Sub => strided!(BinaryOp::Sub),
                    BinaryOp::Mul => strided!(BinaryOp::Mul),
                    BinaryOp::Div => strided!(BinaryOp::Div),
                    BinaryOp::Maximum => strided!(BinaryOp::Maximum),
                    BinaryOp::Minimum => strided!(BinaryOp::Minimum),
                    _ => None,
                };
                if let Some(out) = strided_out {
                    return Ok(Self::F32(out));
                }
                run_bin!(F32, a, b, |x: f32, y: f32| eval_bin_f32(x, y, op))
            }
            // the operation fixed outside the element loop for the arithmetic ones (the generic closure re-matched it per element)
            (Self::F64(a), Self::F64(b)) => match op {
                BinaryOp::Add => run_bin!(F64, a, b, |x: f64, y: f64| x + y),
                BinaryOp::Sub => run_bin!(F64, a, b, |x: f64, y: f64| x - y),
                BinaryOp::Mul => run_bin!(F64, a, b, |x: f64, y: f64| x * y),
                BinaryOp::Div => run_bin!(F64, a, b, |x: f64, y: f64| x / y),
                _ => run_bin!(F64, a, b, |x: f64, y: f64| eval_bin_f64(x, y, op)),
            },
            // complex: the arithmetic of `eval_bin_c128` (done in f64 for `c64`, rounded once), the operation fixed per loop
            (Self::C64(a), Self::C64(b)) => match op {
                BinaryOp::Add => run_bin!(C64, a, b, |x: [f32; 2], y: [f32; 2]| [x[0] + y[0], x[1] + y[1]]),
                BinaryOp::Sub => run_bin!(C64, a, b, |x: [f32; 2], y: [f32; 2]| [x[0] - y[0], x[1] - y[1]]),
                BinaryOp::Mul => run_bin!(C64, a, b, |x: [f32; 2], y: [f32; 2]| {
                    let (a0, a1, b0, b1) = (x[0] as f64, x[1] as f64, y[0] as f64, y[1] as f64);
                    [(a0 * b0 - a1 * b1) as f32, (a0 * b1 + a1 * b0) as f32]
                }),
                _ => run_bin!(C64, a, b, |x: [f32; 2], y: [f32; 2]| eval_bin_c64(x, y, op)),
            },
            (Self::C128(a), Self::C128(b)) => match op {
                BinaryOp::Add => run_bin!(C128, a, b, |x: [f64; 2], y: [f64; 2]| [x[0] + y[0], x[1] + y[1]]),
                BinaryOp::Sub => run_bin!(C128, a, b, |x: [f64; 2], y: [f64; 2]| [x[0] - y[0], x[1] - y[1]]),
                BinaryOp::Mul => run_bin!(C128, a, b, |x: [f64; 2], y: [f64; 2]| [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]]),
                _ => run_bin!(C128, a, b, |x: [f64; 2], y: [f64; 2]| eval_bin_c128(x, y, op)),
            },
            (Self::F16(a), Self::F16(b)) => run_bin!(F16, a, b, |x: f16, y: f16| {
                f16::from_f32(eval_bin_f32(x.to_f32(), y.to_f32(), op))
            }),
            (Self::BF16(a), Self::BF16(b)) => run_bin!(BF16, a, b, |x: bf16, y: bf16| {
                bf16::from_f32(eval_bin_f32(x.to_f32(), y.to_f32(), op))
            }),
            (Self::F8E4M3(a), Self::F8E4M3(b)) => run_bin!(F8E4M3, a, b, |x: f8e4m3, y: f8e4m3| {
                f8e4m3::from_f32(eval_bin_f32(x.to_f32(), y.to_f32(), op))
            }),
            (Self::F8E5M2(a), Self::F8E5M2(b)) => run_bin!(F8E5M2, a, b, |x: f8e5m2, y: f8e5m2| {
                f8e5m2::from_f32(eval_bin_f32(x.to_f32(), y.to_f32(), op))
            }),
            // the op is matched once, outside the element loop, so each arm is a tight (vectorisable) loop; the per-element
            // `match op` ran int64 add at 2x the reference
            (Self::I32(a), Self::I32(b)) => match op {
                BinaryOp::Add => run_bin!(I32, a, b, |x: i32, y: i32| x.wrapping_add(y)),
                BinaryOp::Sub => run_bin!(I32, a, b, |x: i32, y: i32| x.wrapping_sub(y)),
                BinaryOp::Mul => run_bin!(I32, a, b, |x: i32, y: i32| x.wrapping_mul(y)),
                BinaryOp::Div => run_bin!(I32, a, b, |x: i32, y: i32| x.wrapping_div(y)),
                BinaryOp::Maximum => run_bin!(I32, a, b, |x: i32, y: i32| x.max(y)),
                BinaryOp::Minimum => run_bin!(I32, a, b, |x: i32, y: i32| x.min(y)),
                BinaryOp::Pow => run_bin!(I32, a, b, |x: i32, y: i32| int_pow_kernel(x as i64, y as i64) as i32),
                BinaryOp::Fmod => run_bin!(I32, a, b, |x: i32, y: i32| x.wrapping_rem(y)),
                BinaryOp::Remainder => run_bin!(I32, a, b, |x: i32, y: i32| int_remainder_i64(i64::from(x), i64::from(y)) as i32),
                BinaryOp::FloorDiv => run_bin!(I32, a, b, |x: i32, y: i32| int_floor_div_i64(i64::from(x), i64::from(y)) as i32),
            },
            // the op is matched once, outside the element loop, so each arm is a tight (vectorisable) loop; the per-element
            // `match op` ran int64 add at 2x the reference
            (Self::I64(a), Self::I64(b)) => match op {
                BinaryOp::Add => run_bin!(I64, a, b, |x: i64, y: i64| x.wrapping_add(y)),
                BinaryOp::Sub => run_bin!(I64, a, b, |x: i64, y: i64| x.wrapping_sub(y)),
                BinaryOp::Mul => run_bin!(I64, a, b, |x: i64, y: i64| x.wrapping_mul(y)),
                BinaryOp::Div => run_bin!(I64, a, b, |x: i64, y: i64| x.wrapping_div(y)),
                BinaryOp::Maximum => run_bin!(I64, a, b, |x: i64, y: i64| x.max(y)),
                BinaryOp::Minimum => run_bin!(I64, a, b, |x: i64, y: i64| x.min(y)),
                BinaryOp::Pow => run_bin!(I64, a, b, |x: i64, y: i64| int_pow_kernel(x, y)),
                BinaryOp::Fmod => run_bin!(I64, a, b, |x: i64, y: i64| x.wrapping_rem(y)),
                BinaryOp::Remainder => run_bin!(I64, a, b, |x: i64, y: i64| int_remainder_i64(x, y)),
                BinaryOp::FloorDiv => run_bin!(I64, a, b, |x: i64, y: i64| int_floor_div_i64(x, y)),
            },
            (Self::U8(a), Self::U8(b)) => run_bin!(U8, a, b, |x: u8, y: u8| match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Sub => x.wrapping_sub(y),
                BinaryOp::Mul => x.wrapping_mul(y),
                BinaryOp::Div => x.wrapping_div(y),
                BinaryOp::Maximum => x.max(y),
                BinaryOp::Minimum => x.min(y),
                BinaryOp::Pow => int_pow_kernel(x as i64, y as i64) as u8,
                BinaryOp::Fmod | BinaryOp::Remainder => x % y,
                BinaryOp::FloorDiv => x / y,
            }),
            (Self::I8(a), Self::I8(b)) => run_bin!(I8, a, b, |x: i8, y: i8| match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Sub => x.wrapping_sub(y),
                BinaryOp::Mul => x.wrapping_mul(y),
                BinaryOp::Div => x.wrapping_div(y),
                BinaryOp::Maximum => x.max(y),
                BinaryOp::Minimum => x.min(y),
                BinaryOp::Pow => int_pow_kernel(x as i64, y as i64) as i8,
                // signed: fmod truncates, remainder and floor_divide floor (they truncated, so -7 % 2 read -1, not 1)
                BinaryOp::Fmod => x.wrapping_rem(y),
                BinaryOp::Remainder => int_remainder_i64(x as i64, y as i64) as i8,
                BinaryOp::FloorDiv => int_floor_div_i64(x as i64, y as i64) as i8,
            }),
            (Self::I16(a), Self::I16(b)) => run_bin!(I16, a, b, |x: i16, y: i16| match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Sub => x.wrapping_sub(y),
                BinaryOp::Mul => x.wrapping_mul(y),
                BinaryOp::Div => x.wrapping_div(y),
                BinaryOp::Maximum => x.max(y),
                BinaryOp::Minimum => x.min(y),
                BinaryOp::Pow => int_pow_kernel(x as i64, y as i64) as i16,
                // signed: fmod truncates, remainder and floor_divide floor (they truncated, so -7 % 2 read -1, not 1)
                BinaryOp::Fmod => x.wrapping_rem(y),
                BinaryOp::Remainder => int_remainder_i64(x as i64, y as i64) as i16,
                BinaryOp::FloorDiv => int_floor_div_i64(x as i64, y as i64) as i16,
            }),
            (Self::U16(a), Self::U16(b)) => run_bin!(U16, a, b, |x: u16, y: u16| match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Sub => x.wrapping_sub(y),
                BinaryOp::Mul => x.wrapping_mul(y),
                BinaryOp::Div => x.wrapping_div(y),
                BinaryOp::Maximum => x.max(y),
                BinaryOp::Minimum => x.min(y),
                BinaryOp::Pow => int_pow_kernel(x as i64, y as i64) as u16,
                BinaryOp::Fmod | BinaryOp::Remainder => x % y,
                BinaryOp::FloorDiv => x / y,
            }),
            (Self::U32(a), Self::U32(b)) => run_bin!(U32, a, b, |x: u32, y: u32| match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Sub => x.wrapping_sub(y),
                BinaryOp::Mul => x.wrapping_mul(y),
                BinaryOp::Div => x.wrapping_div(y),
                BinaryOp::Maximum => x.max(y),
                BinaryOp::Minimum => x.min(y),
                BinaryOp::Pow => int_pow_kernel(x as i64, y as i64) as u32,
                BinaryOp::Fmod | BinaryOp::Remainder => x % y,
                BinaryOp::FloorDiv => x / y,
            }),
            (Self::U64(a), Self::U64(b)) => run_bin!(U64, a, b, |x: u64, y: u64| match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Sub => x.wrapping_sub(y),
                BinaryOp::Mul => x.wrapping_mul(y),
                BinaryOp::Div => x.wrapping_div(y),
                BinaryOp::Maximum => x.max(y),
                BinaryOp::Minimum => x.min(y),
                BinaryOp::Pow => int_pow_kernel(x as i64, y as i64) as u64,
                BinaryOp::Fmod | BinaryOp::Remainder => x % y,
                BinaryOp::FloorDiv => x / y,
            }),
            (Self::Bool(a), Self::Bool(b)) => run_bin!(Bool, a, b, |x: bool, y: bool| match op {
                BinaryOp::Add | BinaryOp::Maximum => x || y,
                BinaryOp::Mul | BinaryOp::Minimum => x && y,
                BinaryOp::Sub => x && !y,
                _ => x,
            }),
            _ => unreachable!(),
        }
    }

    pub fn cmp_op(&self, lhs_l: &Layout, rhs: &Self, rhs_l: &Layout, op: CmpOp) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                op: "cmp_op",
                expected: self.dtype(),
                got: rhs.dtype(),
            });
        }
        // Like binary_op, callers pre-broadcast; unequal shapes would zip-truncate.
        if lhs_l.shape() != rhs_l.shape() {
            return Err(Error::ShapeMismatch {
                op: "cmp_op",
                expected: lhs_l.shape().to_vec(),
                got: rhs_l.shape().to_vec(),
            });
        }

        macro_rules! run_cmp {
            ($a:expr, $b:expr, $cmp_fn:expr) => {{
                match (
                    lhs_l.contiguous_range_in($a.len()),
                    rhs_l.contiguous_range_in($b.len()),
                ) {
                    (Some(ra), Some(rb)) => {
                        let (sa, sb) = (&$a[ra], &$b[rb]);
                        Ok(Self::Bool(cmp_fill(sa.len(), |i, o: &mut [bool]| {
                            for ((d, &x), &y) in o.iter_mut().zip(&sa[i..]).zip(&sb[i..]) {
                                *d = ($cmp_fn)(x, y);
                            }
                        })))
                    }
                    _ => {
                        let shape = lhs_l.shape();
                        let total_n = shape.iter().product::<usize>();
                        // 1. Scalar broadcast RHS
                        if rhs_l.strides().iter().all(|&s| s == 0)
                            && lhs_l.contiguous_range_in($a.len()).is_some()
                        {
                            let ra = lhs_l.contiguous_range_in($a.len()).unwrap();
                            let b_val = $b[rhs_l.offset()];
                            let sa = &$a[ra];
                            return Ok(Self::Bool(cmp_fill(sa.len(), |i, o: &mut [bool]| {
                                for (d, &x) in o.iter_mut().zip(&sa[i..]) {
                                    *d = ($cmp_fn)(x, b_val);
                                }
                            })));
                        }
                        // 2. Scalar broadcast LHS
                        if lhs_l.strides().iter().all(|&s| s == 0)
                            && rhs_l.contiguous_range_in($b.len()).is_some()
                        {
                            let rb = rhs_l.contiguous_range_in($b.len()).unwrap();
                            let a_val = $a[lhs_l.offset()];
                            let sb = &$b[rb];
                            return Ok(Self::Bool(cmp_fill(sb.len(), |i, o: &mut [bool]| {
                                for (d, &y) in o.iter_mut().zip(&sb[i..]) {
                                    *d = ($cmp_fn)(a_val, y);
                                }
                            })));
                        }
                        // 3. Trailing row broadcast RHS
                        if !shape.is_empty()
                            && rhs_l.strides().last() == Some(&1)
                            && rhs_l.strides()[..shape.len() - 1].iter().all(|&s| s == 0)
                            && lhs_l.contiguous_range_in($a.len()).is_some()
                        {
                            let ra = lhs_l.contiguous_range_in($a.len()).unwrap();
                            let cols = shape[shape.len() - 1];
                            if cols > 0 && rhs_l.offset() + cols <= $b.len() {
                                let mut out = vec![false; total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                        let b_row = &$b[rhs_l.offset()..rhs_l.offset() + cols];
                                        for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                            *o = ($cmp_fn)(x, y);
                                        }
                                    });
                                    return Ok(Self::Bool(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                    let b_row = &$b[rhs_l.offset()..rhs_l.offset() + cols];
                                    for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                        *o = ($cmp_fn)(x, y);
                                    }
                                }
                                return Ok(Self::Bool(out));
                            }
                        }
                        // 4. Trailing row broadcast LHS
                        if !shape.is_empty()
                            && lhs_l.strides().last() == Some(&1)
                            && lhs_l.strides()[..shape.len() - 1].iter().all(|&s| s == 0)
                            && rhs_l.contiguous_range_in($b.len()).is_some()
                        {
                            let rb = rhs_l.contiguous_range_in($b.len()).unwrap();
                            let cols = shape[shape.len() - 1];
                            if cols > 0 && lhs_l.offset() + cols <= $a.len() {
                                let mut out = vec![false; total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let a_row = &$a[lhs_l.offset()..lhs_l.offset() + cols];
                                        let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                        for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                            *o = ($cmp_fn)(x, y);
                                        }
                                    });
                                    return Ok(Self::Bool(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let a_row = &$a[lhs_l.offset()..lhs_l.offset() + cols];
                                    let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                    for ((o, &x), &y) in out_row.iter_mut().zip(a_row).zip(b_row) {
                                        *o = ($cmp_fn)(x, y);
                                    }
                                }
                                return Ok(Self::Bool(out));
                            }
                        }
                        // 5. Column broadcast RHS
                        if shape.len() == 2
                            && rhs_l.strides()[1] == 0
                            && lhs_l.contiguous_range_in($a.len()).is_some()
                        {
                            let ra = lhs_l.contiguous_range_in($a.len()).unwrap();
                            let rows = shape[0];
                            let cols = shape[1];
                            let s0 = rhs_l.strides()[0];
                            let min_b = rhs_l.offset() as isize + (if s0 < 0 { (rows as isize - 1) * s0 } else { 0 });
                            let max_b = rhs_l.offset() as isize + (if s0 > 0 { (rows as isize - 1) * s0 } else { 0 });
                            if min_b >= 0 && (max_b as usize) < $b.len() {
                                let mut out = vec![false; total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let b_idx = (rhs_l.offset() as isize + r as isize * s0) as usize;
                                        let b_val = $b[b_idx];
                                        let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                        for (o, &x) in out_row.iter_mut().zip(a_row) {
                                            *o = ($cmp_fn)(x, b_val);
                                        }
                                    });
                                    return Ok(Self::Bool(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let b_idx = (rhs_l.offset() as isize + r as isize * s0) as usize;
                                    let b_val = $b[b_idx];
                                    let a_row = &$a[ra.start + r * cols..ra.start + (r + 1) * cols];
                                    for (o, &x) in out_row.iter_mut().zip(a_row) {
                                        *o = ($cmp_fn)(x, b_val);
                                    }
                                }
                                return Ok(Self::Bool(out));
                            }
                        }
                        // 6. Column broadcast LHS
                        if shape.len() == 2
                            && lhs_l.strides()[1] == 0
                            && rhs_l.contiguous_range_in($b.len()).is_some()
                        {
                            let rb = rhs_l.contiguous_range_in($b.len()).unwrap();
                            let rows = shape[0];
                            let cols = shape[1];
                            let s0 = lhs_l.strides()[0];
                            let min_a = lhs_l.offset() as isize + (if s0 < 0 { (rows as isize - 1) * s0 } else { 0 });
                            let max_a = lhs_l.offset() as isize + (if s0 > 0 { (rows as isize - 1) * s0 } else { 0 });
                            if min_a >= 0 && (max_a as usize) < $a.len() {
                                let mut out = vec![false; total_n];
                                #[cfg(feature = "rayon")]
                                if total_n >= 16384 {
                                    crate::hot::for_chunks_mut(&mut out, cols, |r, out_row| {
                                        let a_idx = (lhs_l.offset() as isize + r as isize * s0) as usize;
                                        let a_val = $a[a_idx];
                                        let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                        for (o, &y) in out_row.iter_mut().zip(b_row) {
                                            *o = ($cmp_fn)(a_val, y);
                                        }
                                    });
                                    return Ok(Self::Bool(out));
                                }
                                for (r, out_row) in out.chunks_mut(cols).enumerate() {
                                    let a_idx = (lhs_l.offset() as isize + r as isize * s0) as usize;
                                    let a_val = $a[a_idx];
                                    let b_row = &$b[rb.start + r * cols..rb.start + (r + 1) * cols];
                                    for (o, &y) in out_row.iter_mut().zip(b_row) {
                                        *o = ($cmp_fn)(a_val, y);
                                    }
                                }
                                return Ok(Self::Bool(out));
                            }
                        }
                        // General fallback (e.g. `row < column` masks): row by row; a 0-d pair takes the offset walk
                        Ok(Self::Bool(strided_binary(&$a[..], lhs_l, &$b[..], rhs_l, $cmp_fn).unwrap_or_else(|| {
                            lhs_l.storage_offsets().zip(rhs_l.storage_offsets()).map(|(ia, ib)| ($cmp_fn)($a[ia], $b[ib])).collect()
                        })))
                    }
                }
            }};
        }

        match (self, rhs) {
            (Self::F32(a), Self::F32(b)) => {
                if let Some(r) = f32_cmp_fast(a, lhs_l, b, rhs_l, op) {
                    return Ok(r);
                }
                run_cmp!(a, b, |x: f32, y: f32| eval_cmp(x, y, op))
            }
            (Self::F64(a), Self::F64(b)) => {
                run_cmp!(a, b, |x: f64, y: f64| eval_cmp(x, y, op))
            }
            (Self::C64(a), Self::C64(b)) if matches!(op, CmpOp::Eq | CmpOp::Ne) => {
                let eq = op == CmpOp::Eq;
                run_cmp!(a, b, |x: [f32; 2], y: [f32; 2]| (x == y) == eq)
            }
            (Self::C128(a), Self::C128(b)) if matches!(op, CmpOp::Eq | CmpOp::Ne) => {
                let eq = op == CmpOp::Eq;
                run_cmp!(a, b, |x: [f64; 2], y: [f64; 2]| (x == y) == eq)
            }
            (Self::I64(a), Self::I64(b)) => {
                run_cmp!(a, b, |x: i64, y: i64| eval_cmp(x, y, op))
            }
            (Self::I32(a), Self::I32(b)) => {
                run_cmp!(a, b, |x: i32, y: i32| eval_cmp(x, y, op))
            }
            (Self::U8(a), Self::U8(b)) => {
                run_cmp!(a, b, |x: u8, y: u8| eval_cmp(x, y, op))
            }
            (Self::I8(a), Self::I8(b)) => {
                run_cmp!(a, b, |x: i8, y: i8| eval_cmp(x, y, op))
            }
            (Self::I16(a), Self::I16(b)) => {
                run_cmp!(a, b, |x: i16, y: i16| eval_cmp(x, y, op))
            }
            (Self::U16(a), Self::U16(b)) => {
                run_cmp!(a, b, |x: u16, y: u16| eval_cmp(x, y, op))
            }
            (Self::U32(a), Self::U32(b)) => {
                run_cmp!(a, b, |x: u32, y: u32| eval_cmp(x, y, op))
            }
            (Self::U64(a), Self::U64(b)) => {
                run_cmp!(a, b, |x: u64, y: u64| eval_cmp(x, y, op))
            }
            (Self::Bool(a), Self::Bool(b)) => {
                run_cmp!(a, b, |x: bool, y: bool| eval_cmp(x, y, op))
            }
            (Self::F16(a), Self::F16(b)) => {
                run_cmp!(a, b, |x: f16, y: f16| eval_cmp(x.to_f32(), y.to_f32(), op))
            }
            (Self::BF16(a), Self::BF16(b)) => {
                run_cmp!(a, b, |x: bf16, y: bf16| eval_cmp(x.to_f32(), y.to_f32(), op))
            }
            (Self::F8E4M3(a), Self::F8E4M3(b)) => {
                run_cmp!(a, b, |x: f8e4m3, y: f8e4m3| eval_cmp(x.to_f32(), y.to_f32(), op))
            }
            (Self::F8E5M2(a), Self::F8E5M2(b)) => {
                run_cmp!(a, b, |x: f8e5m2, y: f8e5m2| eval_cmp(x.to_f32(), y.to_f32(), op))
            }
            _ => unreachable!(),
        }
    }

    pub fn bitwise_op(
        &self,
        lhs_l: &Layout,
        rhs: &Self,
        rhs_l: &Layout,
        op: BitOp,
    ) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                op: "bitwise_op",
                expected: self.dtype(),
                got: rhs.dtype(),
            });
        }
        // Like binary_op, callers pre-broadcast; unequal shapes would zip-truncate.
        if lhs_l.shape() != rhs_l.shape() {
            return Err(Error::ShapeMismatch {
                op: "bitwise_op",
                expected: lhs_l.shape().to_vec(),
                got: rhs_l.shape().to_vec(),
            });
        }
        macro_rules! bit_typed {
            ($variant:ident, $av:expr, $bv:expr) => {{
                // contiguous operands: a straight (parallel) zip; the offset walk below cost 2 ms for 512K bools (7x the
                // reference)
                if let (Some(ra), Some(rb)) = (lhs_l.contiguous_range_in($av.len()), rhs_l.contiguous_range_in($bv.len())) {
                    let (sa, sb) = (&$av[ra], &$bv[rb]);
                    let f = |x, y| match op {
                        BitOp::And => x & y,
                        BitOp::Or => x | y,
                        BitOp::Xor => x ^ y,
                    };
                    let mut out = crate::pool::take(sa.len()).unwrap_or_else(|| vec![Default::default(); sa.len()]);
                    #[cfg(feature = "rayon")]
                    if cheap_par(sa.len()) {
                        crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, o| {
                            let (a, b) = (&sa[i * CHEAP_CHUNK..][..o.len()], &sb[i * CHEAP_CHUNK..][..o.len()]);
                            o.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (&x, &y))| *o = f(x, y))
                        });
                        return Ok(Self::$variant(out));
                    }
                    out.iter_mut().zip(sa.iter().zip(sb)).for_each(|(o, (&x, &y))| *o = f(x, y));
                    return Ok(Self::$variant(out));
                }
                let f = |x, y| match op {
                    BitOp::And => x & y,
                    BitOp::Or => x | y,
                    BitOp::Xor => x ^ y,
                };
                let out = strided_binary(&$av[..], lhs_l, &$bv[..], rhs_l, f)
                    .unwrap_or_else(|| lhs_l.storage_offsets().zip(rhs_l.storage_offsets()).map(|(i, j)| f($av[i], $bv[j])).collect());
                Ok(Self::$variant(out))
            }};
        }
        // Native-width ops: no f64 roundtrip, so i64 bit patterns stay exact.
        // Floats are rejected (the reference library raises `NotImplementedError` there too).
        match (self, rhs) {
            (Self::Bool(a), Self::Bool(b)) => bit_typed!(Bool, a, b),
            (Self::U8(a), Self::U8(b)) => bit_typed!(U8, a, b),
            (Self::I8(a), Self::I8(b)) => bit_typed!(I8, a, b),
            (Self::I16(a), Self::I16(b)) => bit_typed!(I16, a, b),
            (Self::U16(a), Self::U16(b)) => bit_typed!(U16, a, b),
            (Self::U32(a), Self::U32(b)) => bit_typed!(U32, a, b),
            (Self::U64(a), Self::U64(b)) => bit_typed!(U64, a, b),
            (Self::I32(a), Self::I32(b)) => bit_typed!(I32, a, b),
            (Self::I64(a), Self::I64(b)) => bit_typed!(I64, a, b),
            _ => Err(Error::UnsupportedDType {
                op: "bitwise_op",
                dtype: self.dtype(),
            }),
        }
    }

    pub fn logical_op(
        &self,
        lhs_l: &Layout,
        rhs: &Self,
        rhs_l: &Layout,
        op: LogicOp,
    ) -> Result<Self> {
        // Unlike value ops (add/cmp/bitwise), mixed dtypes are fine here: each
        // side reduces to truthiness independently, so no promotion rule is
        // needed. the reference library allows mixed logical operands too.
        if lhs_l.shape() != rhs_l.shape() {
            return Err(Error::ShapeMismatch {
                op: "logical_op",
                expected: lhs_l.shape().to_vec(),
                got: rhs_l.shape().to_vec(),
            });
        }
        // Truthiness is `!= 0` on every dtype (NaN is truthy).
        let a = self.to_vec::<bool>(lhs_l);
        let b = rhs.to_vec::<bool>(rhs_l);
        let mut out: Vec<bool> = crate::pool::take::<bool>(a.len()).unwrap_or_default();
        if out.len() != a.len() {
            out = vec![false; a.len()];
        }
        let run = |start: usize, o: &mut [bool]| {
            let it = o.iter_mut().zip(&a[start..]).zip(&b[start..]);
            match op {
                LogicOp::And => it.for_each(|((d, &x), &y)| *d = x & y),
                LogicOp::Or => it.for_each(|((d, &x), &y)| *d = x | y),
                LogicOp::Xor => it.for_each(|((d, &x), &y)| *d = x ^ y),
            }
        };
        if cheap_par(out.len()) {
            crate::hot::for_chunks_mut(&mut out, CHEAP_CHUNK, |i, o| run(i * CHEAP_CHUNK, o));
        } else {
            run(0, &mut out);
        }
        Ok(Self::Bool(out))
    }

    pub fn pred_op(&self, layout: &Layout, op: PredOp) -> Result<Self> {
        // the reference library defines these on every dtype: integers/bools are never NaN or
        // infinite and always finite.
        if !matches!(
            self.dtype(),
            DType::F16 | DType::BF16 | DType::F32 | DType::F64
        ) {
            let n: usize = layout.shape().iter().product();
            return Ok(Self::Bool(vec![matches!(op, PredOp::IsFinite); n]));
        }
        // contiguous data: a typed test per element into a pooled buffer, in chunks across threads (widening every
        // element to f64 into a fresh buffer first and collecting the flags cost 1 ms for 512K f32, 40x the reference)
        fn flags<T: Copy + Send + Sync>(src: &[T], f: impl Fn(T) -> bool + Sync) -> Vec<bool> {
            let n = src.len();
            let mut out: Vec<bool> = crate::pool::take::<bool>(n).unwrap_or_default();
            if out.len() != n {
                out = vec![false; n];
            }
            let run = |start: usize, o: &mut [bool]| {
                let len = o.len();
                for (d, &x) in o.iter_mut().zip(&src[start..start + len]) {
                    *d = f(x);
                }
            };
            #[cfg(feature = "rayon")]
            if cheap_par(n) {
                crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, o| run(i * CHEAP_CHUNK, o));
                return out;
            }
            run(0, &mut out);
            out
        }
        macro_rules! typed_flags {
            ($v:expr, $conv:expr) => {{
                if let Some(r) = layout.contiguous_range_in($v.len()) {
                    let conv = $conv;
                    return Ok(Self::Bool(match op {
                        PredOp::IsNan => flags(&$v[r], |x| conv(x).is_nan()),
                        PredOp::IsInf => flags(&$v[r], |x| conv(x).is_infinite()),
                        PredOp::IsFinite => flags(&$v[r], |x| conv(x).is_finite()),
                    }));
                }
                // strided views walk their rows in place (they were widened into an f64 buffer on one thread, 14x the
                // reference's time)
                let conv = $conv;
                let n: usize = layout.shape().iter().product();
                let mut out = vec![false; n];
                let done = match op {
                    PredOp::IsNan => strided_map_into($v, layout, |x| conv(x).is_nan(), &mut out),
                    PredOp::IsInf => strided_map_into($v, layout, |x| conv(x).is_infinite(), &mut out),
                    PredOp::IsFinite => strided_map_into($v, layout, |x| conv(x).is_finite(), &mut out),
                };
                if done {
                    return Ok(Self::Bool(out));
                }
            }};
        }
        match self {
            Self::F32(v) => typed_flags!(v, |x: f32| x),
            Self::F64(v) => typed_flags!(v, |x: f64| x),
            Self::F16(v) => typed_flags!(v, |x: f16| x.to_f32()),
            Self::BF16(v) => typed_flags!(v, |x: bf16| x.to_f32()),
            _ => {}
        }
        // any layout left: f16/f32 widen to f64 losslessly, preserving NaN/inf exactly.
        let out: Vec<bool> = self
            .to_vec::<f64>(layout)
            .into_iter()
            .map(|x| match op {
                PredOp::IsNan => x.is_nan(),
                PredOp::IsInf => x.is_infinite(),
                PredOp::IsFinite => x.is_finite(),
            })
            .collect();
        Ok(Self::Bool(out))
    }

    pub fn bitwise_not(&self, layout: &Layout) -> Result<Self> {
        macro_rules! not_typed {
            ($variant:ident, $v:expr) => {{
                // the pooled, parallel row map (`~mask` walked storage offsets one element at a time: 40x the reference)
                Ok(Self::$variant(match strided_map(&$v[..], layout, |x| !x) {
                    Some(out) => out,
                    None => layout.storage_offsets().map(|i| !$v[i]).collect(),
                }))
            }};
        }
        match self {
            Self::Bool(v) => not_typed!(Bool, v),
            Self::U8(v) => not_typed!(U8, v),
            Self::I8(v) => not_typed!(I8, v),
            Self::I16(v) => not_typed!(I16, v),
            Self::U16(v) => not_typed!(U16, v),
            Self::U32(v) => not_typed!(U32, v),
            Self::U64(v) => not_typed!(U64, v),
            Self::I32(v) => not_typed!(I32, v),
            Self::I64(v) => not_typed!(I64, v),
            _ => Err(Error::UnsupportedDType {
                op: "bitwise_not",
                dtype: self.dtype(),
            }),
        }
    }

    /// Index validation for the index_* family: negatives wrap (deliberate
    /// divergence — the reference library rejects negatives in these four ops, but wrapping
    /// matches take/advanced indexing and is pinned by three `ops::tests`);
    /// still-OOB indices error.
    pub(crate) fn check_index(op: &'static str, raw: i64, dim: usize) -> Result<usize> {
        let norm = if raw < 0 { dim as i64 + raw } else { raw };
        if norm < 0 || norm as usize >= dim {
            return Err(Error::IndexOutOfBounds {
                op,
                index: raw as isize,
                dim_size: dim,
            });
        }
        Ok(norm as usize)
    }

    /// [`check_index`](Self::check_index) of every entry, the error naming the first bad one. The pass is branch-free (the
    /// sign bit of `v | (2 dim - 1 - v)`, `v = r + dim`, is set exactly outside `[-dim, dim)`), so it vectorizes: checking
    /// element by element was half of a `scatter`.
    fn check_indices(op: &'static str, idx: &[i64], dim: usize) -> Result<()> {
        let (d, top) = (dim as i64, (dim as i64).wrapping_mul(2).wrapping_sub(1));
        let bad = |idx: &[i64]| {
            idx.iter().fold(0i64, |acc, &r| {
                let v = r.wrapping_add(d);
                acc | v | top.wrapping_sub(v)
            }) < 0
        };
        const BLOCK: usize = 16384;
        let any_bad = if idx.len() > 2 * BLOCK {
            let found = std::sync::atomic::AtomicBool::new(false);
            crate::hot::for_each(idx.len().div_ceil(BLOCK), |b| {
                if bad(&idx[b * BLOCK..idx.len().min((b + 1) * BLOCK)]) {
                    found.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            found.into_inner()
        } else {
            bad(idx)
        };
        if any_bad {
            for &r in idx {
                Self::check_index(op, r, dim)?;
            }
        }
        Ok(())
    }

    /// Typed (exact-width, no f64 roundtrip) `index_select` gather core.
    pub fn index_select_vals(&self, layout: &Layout, ax: usize, idx: &[i64]) -> Result<Self> {
        const OP: &str = "index_select";
        let shape = layout.shape();
        let dim = shape[ax];
        let outer: usize = shape[..ax].iter().product();
        let inner: usize = shape[ax + 1..].iter().product();
        // one gathered element per index from a contiguous source with in-range indices (the mask-select shape): a
        // parallel gather straight from `idx`, without the normalized copy or the per-element slice copies
        #[cfg(feature = "rayon")]
        if outer == 1 && inner == 1 && idx.len() >= 1 << 15 && layout.is_contiguous() && idx.par_iter().all(|&r| r >= 0 && (r as usize) < dim) {
            macro_rules! gather1 {
                ($variant:ident, $t:ty) => {{
                    let Self::$variant(v) = self else { unreachable!() };
                    if let Some(rg) = layout.contiguous_range_in(v.len()) {
                        let src: &[$t] = &v[rg];
                        let mut out: Vec<$t> = crate::pool::take(idx.len()).unwrap_or_default();
                        if out.len() != idx.len() {
                            out = vec![Default::default(); idx.len()];
                        }
                        out.par_iter_mut().zip(idx.par_iter()).with_min_len(4096).for_each(|(o, &i)| *o = src[i as usize]);
                        return Ok(Self::$variant(out));
                    }
                }};
            }
            match self {
                Self::F32(_) => gather1!(F32, f32),
                Self::F64(_) => gather1!(F64, f64),
                Self::I64(_) => gather1!(I64, i64),
                Self::I32(_) => gather1!(I32, i32),
                _ => {}
            }
        }
        let norm: Vec<usize> = idx
            .iter()
            .map(|&r| Self::check_index(OP, r, dim))
            .collect::<Result<_>>()?;
        macro_rules! select_typed {
            ($variant:ident, $t:ty) => {{
                // read the source in place when it is contiguous; only strided views are gathered first
                let Self::$variant(v) = self else { unreachable!() };
                let owned;
                let src: &[$t] = match layout.contiguous_range_in(v.len()) {
                    Some(r) => &v[r],
                    None => {
                        owned = self.to_vec::<$t>(layout);
                        &owned
                    }
                };
                let n = outer * norm.len() * inner;
                let mut out: Vec<$t> = crate::pool::take(n).unwrap_or_default();
                if out.len() != n {
                    out = vec![Default::default(); n];
                }
                if inner == 1 && norm.len() > 0 {
                    // the last axis: output row `o` gathers `norm` from source row `o`, rows in parallel (a one-element
                    // slice copy with a division per element was 8x the same selection on an outer axis)
                    let per = norm.len();
                    let row = |(o, dst): (usize, &mut [$t])| {
                        let s = &src[o * dim..(o + 1) * dim];
                        for (d, &i) in dst.iter_mut().zip(&norm) {
                            *d = s[i];
                        }
                    };
                    #[cfg(feature = "rayon")]
                    if n >= 65536 {
                        out.par_chunks_mut(per).enumerate().with_min_len((EW_CHUNK / per).max(1)).for_each(row);
                        return Ok(Self::$variant(out));
                    }
                    out.chunks_mut(per).enumerate().for_each(row);
                    return Ok(Self::$variant(out));
                }
                if inner > 0 {
                    // slice `k` of the output is slice `norm[k % idx]` of outer block `k / idx` of the source
                    let per = norm.len();
                    let copy = |(k, dst): (usize, &mut [$t])| {
                        let start = ((k / per) * dim + norm[k % per]) * inner;
                        dst.copy_from_slice(&src[start..start + inner]);
                    };
                    #[cfg(feature = "rayon")]
                    if n >= 65536 {
                        // about 8 chunks of work per task, but never fewer than 16 tasks (512 rows of 1024 floats was 4 tasks)
                        let group = (8 * EW_CHUNK / inner).min((n / inner).div_ceil(16)).max(1);
                        crate::hot::for_chunks_mut(&mut out, inner * group, |gi, block| block.chunks_mut(inner).enumerate().for_each(|(j, d)| copy((gi * group + j, d))));
                    } else {
                        out.chunks_mut(inner).enumerate().for_each(copy);
                    }
                    #[cfg(not(feature = "rayon"))]
                    out.chunks_mut(inner).enumerate().for_each(copy);
                }
                Ok(Self::$variant(out))
            }};
        }
        match self {
            Self::Bool(_) => select_typed!(Bool, bool),
            Self::U8(_) => select_typed!(U8, u8),
            Self::I8(_) => select_typed!(I8, i8),
            Self::I16(_) => select_typed!(I16, i16),
            Self::U16(_) => select_typed!(U16, u16),
            Self::U32(_) => select_typed!(U32, u32),
            Self::U64(_) => select_typed!(U64, u64),
            Self::I32(_) => select_typed!(I32, i32),
            Self::I64(_) => select_typed!(I64, i64),
            Self::F16(_) => select_typed!(F16, f16),
            Self::BF16(_) => select_typed!(BF16, bf16),
            Self::F8E4M3(_) => select_typed!(F8E4M3, f8e4m3),
            Self::F8E5M2(_) => select_typed!(F8E5M2, f8e5m2),
            Self::F32(_) => select_typed!(F32, f32),
            Self::F64(_) => select_typed!(F64, f64),
            Self::C64(_) => {
                let src = self.to_contiguous(layout)?;
                let Self::C64(src) = src else { unreachable!() };
                let mut out = Vec::with_capacity(outer * norm.len() * inner);
                for o in 0..outer {
                    for &i in &norm {
                        let start = (o * dim + i) * inner;
                        out.extend_from_slice(&src[start..start + inner]);
                    }
                }
                Ok(Self::C64(out))
            }
            Self::C128(_) => {
                let src = self.to_contiguous(layout)?;
                let Self::C128(src) = src else { unreachable!() };
                let mut out = Vec::with_capacity(outer * norm.len() * inner);
                for o in 0..outer {
                    for &i in &norm {
                        let start = (o * dim + i) * inner;
                        out.extend_from_slice(&src[start..start + inner]);
                    }
                }
                Ok(Self::C128(out))
            }
        }
    }

    /// Typed `index_add` core: same-dtype sources, wrapping integer adds and
    /// OR-combined bools (reference behaviour, mirroring `view_scatter`).
    pub fn index_add_vals(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        ax: usize,
        idx: &[i64],
    ) -> Result<Self> {
        self.index_add_impl(layout, other, other_layout, ax, idx, false, false)
    }

    /// `index_copy`: a copy of `self` whose slice `idx[k]` along `ax` is slice `k` of `other` (the last one wins when an
    /// index repeats), by the `index_add` walk with a copy instead of the add.
    pub fn index_copy_vals(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        ax: usize,
        idx: &[i64],
    ) -> Result<Self> {
        self.index_add_impl(layout, other, other_layout, ax, idx, false, true)
    }

    /// `index_add` into a zero tensor of `dst_layout`'s (contiguous) shape without building and copying that zero
    /// tensor first: the gradient of `index_select` / `embedding` (a large table with a few rows touched paid a full
    /// memset plus a full copy). `src` carries the dtype; complex dtypes are not supported here.
    pub fn index_add_into_zeros(src: &Self, dst_layout: &Layout, src_layout: &Layout, ax: usize, idx: &[i64]) -> Result<Self> {
        if matches!(src, Self::C64(_) | Self::C128(_)) {
            return Err(Error::Msg("index_add_into_zeros: complex dtypes are not supported".into()));
        }
        src.index_add_impl(dst_layout, src, src_layout, ax, idx, true, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn index_add_impl(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        ax: usize,
        idx: &[i64],
        zero_base: bool,
        copy: bool,
    ) -> Result<Self> {
        const OP: &str = "index_add";
        if self.dtype() != other.dtype() {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: self.dtype(),
                got: other.dtype(),
            });
        }
        let dim = layout.shape()[ax];
        let outer: usize = layout.shape()[..ax].iter().product();
        let inner: usize = layout.shape()[ax + 1..].iter().product();
        // 1-D walks `idx` itself (checked here), without a second index buffer (the complex arms below still read `norm`)
        let plain_1d = inner == 1 && outer == 1 && !matches!(self, Self::C64(_) | Self::C128(_));
        let norm: Vec<usize> = if plain_1d {
            Self::check_indices(OP, idx, dim)?;
            Vec::new()
        } else {
            idx.iter().map(|&r| Self::check_index(OP, r, dim)).collect::<Result<_>>()?
        };
        macro_rules! add_typed {
            ($variant:ident, $t:ty, $add:expr) => {{
                let mut dst: Vec<$t> = if zero_base {
                    // SAFETY: every element type here is plain data whose all-zero bit pattern is its zero value
                    let zero: $t = unsafe { std::mem::zeroed::<$t>() };
                    let len = layout.shape().iter().product::<usize>();
                    // a recycled (already mapped) buffer cleared in parallel: a fresh zeroed allocation took a page fault
                    // per touched page, which cost more than the adds for a large table
                    match crate::pool::take::<$t>(len) {
                        Some(mut buf) => {
                            #[cfg(feature = "rayon")]
                            buf.par_chunks_mut(1 << 16).for_each(|c| c.fill(zero));
                            #[cfg(not(feature = "rayon"))]
                            buf.fill(zero);
                            buf
                        }
                        None => vec![zero; len],
                    }
                } else {
                    pooled_copy!(self, $variant, $t, layout)
                };
                // the source borrowed in place when contiguous (a copy was a fresh full-size buffer)
                let owned: Vec<$t>;
                let guard: PoolGuard<$t>;
                let src: &[$t] = match other {
                    Self::$variant(sv) if other_layout.contiguous_range_in(sv.len()).is_some() => {
                        &sv[other_layout.contiguous_range_in(sv.len()).unwrap_or(0..0)]
                    }
                    // a strided (e.g. broadcast `sum` gradient) source: the pooled parallel row copy (`to_vec` was serial)
                    Self::$variant(sv) => {
                        let total: usize = other_layout.shape().iter().product();
                        let mut buf = crate::pool::take::<$t>(total).unwrap_or_default();
                        if buf.len() != total {
                            buf = vec![<$t>::default(); total];
                        }
                        if strided_map_into(sv, other_layout, |x| x, &mut buf) {
                            // handed back to the pool afterwards: a fresh 4 MB temporary faulted in page by page each call
                            guard = PoolGuard(buf);
                            &guard.0
                        } else {
                            owned = other.to_vec::<$t>(other_layout);
                            &owned
                        }
                    }
                    _ => {
                        owned = other.to_vec::<$t>(other_layout);
                        &owned
                    }
                };
                let add = $add; // the closure itself: behind a `fn` pointer it was a call per element
                let k_len = norm.len();
                if plain_1d {
                    // 1-D (`x[idx] = values`, adding scalars at indices): a plain loop, not a slice pair per index
                    for (&i, &v) in idx.iter().zip(src) {
                        let i = if i < 0 { i + dim as i64 } else { i } as usize;
                        if copy {
                            dst[i] = v;
                        } else {
                            add(&mut dst[i], v);
                        }
                    }
                    return Ok(Self::$variant(dst));
                }
                // columns [j0, j1) of every slice of one outer block: disjoint for different column ranges and for
                // different outer blocks, so repeated indices never race (one thread walked everything: 26x the reference)
                let block = |o: usize, d: &mut [$t], j0: usize, j1: usize| {
                    for (k, &i) in norm.iter().enumerate() {
                        let src_start = (o * k_len + k) * inner;
                        let (dr, sr) = (&mut d[i * inner + j0..i * inner + j1], &src[src_start + j0..src_start + j1]);
                        if copy {
                            dr.copy_from_slice(sr);
                        } else {
                            for (a, &b) in dr.iter_mut().zip(sr) {
                                add(a, b);
                            }
                        }
                    }
                };
                #[cfg(feature = "rayon")]
                let work = outer * k_len * inner;
                #[cfg(feature = "rayon")]
                if work >= 1 << 15 && dim * inner > 0 {
                    if outer >= 8 {
                        // outer blocks grouped into tasks of about 32K elements (a task per block of a few dozen elements, the
                        // last-axis `index_select` gradient of a padded image, cost more than the adds)
                        let per = (32768 / (dim * inner)).max(1);
                        crate::hot::for_chunks_mut(&mut dst, per * dim * inner, |ci, big| {
                            for (r, d) in big.chunks_mut(dim * inner).enumerate() {
                                block(ci * per + r, d, 0, inner);
                            }
                        });
                        return Ok(Self::$variant(dst));
                    }
                    if inner >= 64 {
                        // few outer blocks: destination rows in parallel, each adding its own sources in ascending k (the
                        // inverse of `norm` as CSR), the same summation order as the serial walk
                        let mut start = vec![0usize; dim + 1];
                        for &i in &norm {
                            start[i + 1] += 1;
                        }
                        for i in 0..dim {
                            start[i + 1] += start[i];
                        }
                        let mut fill = start.clone();
                        let mut by_row = vec![0usize; k_len];
                        for (k, &i) in norm.iter().enumerate() {
                            by_row[fill[i]] = k;
                            fill[i] += 1;
                        }
                        for o in 0..outer {
                            let d = &mut dst[o * dim * inner..(o + 1) * dim * inner];
                            crate::hot::for_chunks_mut(d, inner, |i, row| {
                                for &k in &by_row[start[i]..start[i + 1]] {
                                    let s0 = (o * k_len + k) * inner;
                                    if copy {
                                        row.copy_from_slice(&src[s0..s0 + inner]);
                                    } else {
                                        for (a, &b) in row.iter_mut().zip(&src[s0..s0 + inner]) {
                                            add(a, b);
                                        }
                                    }
                                }
                            });
                        }
                        return Ok(Self::$variant(dst));
                    }
                }
                for (o, d) in dst.chunks_mut((dim * inner).max(1)).enumerate().take(outer) {
                    block(o, d, 0, inner);
                }
                Ok(Self::$variant(dst))
            }};
        }
        match (self, other) {
            (Self::Bool(_), Self::Bool(_)) => {
                add_typed!(Bool, bool, |a: &mut bool, b: bool| *a |= b)
            }
            (Self::U8(_), Self::U8(_)) => {
                add_typed!(U8, u8, |a: &mut u8, b: u8| *a = a.wrapping_add(b))
            }
            (Self::I8(_), Self::I8(_)) => {
                add_typed!(I8, i8, |a: &mut i8, b: i8| *a = a.wrapping_add(b))
            }
            (Self::I16(_), Self::I16(_)) => {
                add_typed!(I16, i16, |a: &mut i16, b: i16| *a = a.wrapping_add(b))
            }
            (Self::U16(_), Self::U16(_)) => {
                add_typed!(U16, u16, |a: &mut u16, b: u16| *a = a.wrapping_add(b))
            }
            (Self::U32(_), Self::U32(_)) => {
                add_typed!(U32, u32, |a: &mut u32, b: u32| *a = a.wrapping_add(b))
            }
            (Self::U64(_), Self::U64(_)) => {
                add_typed!(U64, u64, |a: &mut u64, b: u64| *a = a.wrapping_add(b))
            }
            (Self::I32(_), Self::I32(_)) => {
                add_typed!(I32, i32, |a: &mut i32, b: i32| *a = a.wrapping_add(b))
            }
            (Self::I64(_), Self::I64(_)) => {
                add_typed!(I64, i64, |a: &mut i64, b: i64| *a = a.wrapping_add(b))
            }
            (Self::F16(_), Self::F16(_)) => add_typed!(F16, f16, |a: &mut f16, b: f16| {
                *a = f16::from_f32(a.to_f32() + b.to_f32())
            }),
            (Self::BF16(_), Self::BF16(_)) => {
                add_typed!(BF16, bf16, |a: &mut bf16, b: bf16| {
                    *a = bf16::from_f32(a.to_f32() + b.to_f32())
                })
            }
            (Self::F8E4M3(_), Self::F8E4M3(_)) => {
                add_typed!(F8E4M3, f8e4m3, |a: &mut f8e4m3, b: f8e4m3| {
                    *a = f8e4m3::from_f32(a.to_f32() + b.to_f32())
                })
            }
            (Self::F8E5M2(_), Self::F8E5M2(_)) => {
                add_typed!(F8E5M2, f8e5m2, |a: &mut f8e5m2, b: f8e5m2| {
                    *a = f8e5m2::from_f32(a.to_f32() + b.to_f32())
                })
            }
            (Self::F32(_), Self::F32(_)) => {
                add_typed!(F32, f32, |a: &mut f32, b: f32| *a += b)
            }
            (Self::F64(_), Self::F64(_)) => {
                add_typed!(F64, f64, |a: &mut f64, b: f64| *a += b)
            }
            (Self::C64(_), Self::C64(_)) => {
                let Ok(Self::C64(mut dst)) = self.to_contiguous(layout) else { unreachable!() };
                let Ok(Self::C64(src)) = other.to_contiguous(other_layout) else { unreachable!() };
                for o in 0..outer {
                    for (k, &i) in norm.iter().enumerate() {
                        let dst_start = (o * dim + i) * inner;
                        let src_start = (o * norm.len() + k) * inner;
                        for j in 0..inner {
                            if copy {
                                dst[dst_start + j] = src[src_start + j];
                            } else {
                                dst[dst_start + j][0] += src[src_start + j][0];
                                dst[dst_start + j][1] += src[src_start + j][1];
                            }
                        }
                    }
                }
                Ok(Self::C64(dst))
            }
            (Self::C128(_), Self::C128(_)) => {
                let Ok(Self::C128(mut dst)) = self.to_contiguous(layout) else { unreachable!() };
                let Ok(Self::C128(src)) = other.to_contiguous(other_layout) else { unreachable!() };
                for o in 0..outer {
                    for (k, &i) in norm.iter().enumerate() {
                        let dst_start = (o * dim + i) * inner;
                        let src_start = (o * norm.len() + k) * inner;
                        for j in 0..inner {
                            if copy {
                                dst[dst_start + j] = src[src_start + j];
                            } else {
                                dst[dst_start + j][0] += src[src_start + j][0];
                                dst[dst_start + j][1] += src[src_start + j][1];
                            }
                        }
                    }
                }
                Ok(Self::C128(dst))
            }
            _ => Err(Error::DTypeMismatch {
                op: OP,
                expected: self.dtype(),
                got: other.dtype(),
            }),
        }
    }

    /// Typed same-rank `gather` core.
    pub fn gather_vals(
        &self,
        layout: &Layout,
        ax: usize,
        idx_shape: &[usize],
        idx: &[i64],
    ) -> Result<Self> {
        const OP: &str = "gather";
        let dim = layout.shape()[ax];
        // validated first, then normalized on the fly: a normalized copy of a large index is a fresh allocation whose page
        // faults cost more than the gather. Large indices are range-checked in parallel; the serial pass below only runs to
        // name the offending entry.
        #[cfg(feature = "rayon")]
        let all_ok = idx.len() >= 1 << 16 && {
            let d = dim as i64;
            // an OR over the chunks (no early exit, so it vectorizes) on the warm workers
            let bad = std::sync::atomic::AtomicBool::new(false);
            crate::hot::for_each(idx.len().div_ceil(1 << 14), |i| {
                let c = &idx[i * (1 << 14)..idx.len().min((i + 1) * (1 << 14))];
                if c.iter().fold(false, |b, &r| b | (r < -d || r >= d)) {
                    bad.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            !bad.load(std::sync::atomic::Ordering::Relaxed)
        };
        #[cfg(not(feature = "rayon"))]
        let all_ok = false;
        if !all_ok {
            for &r in idx {
                Self::check_index(OP, r, dim)?;
            }
        }
        let wrap = |r: i64| (if r < 0 { r + dim as i64 } else { r }) as usize;
        macro_rules! gather_typed {
            ($variant:ident, $t:ty, $v:expr) => {{
                // a contiguous source is read in place (the whole tensor was copied to pick out the indexed elements:
                // cross-entropy over [N, vocab] logits copied N x vocab values to read N)
                let owned: Vec<$t>;
                let src: &[$t] = match layout.contiguous_range_in($v.len()) {
                    Some(r) => &$v[r],
                    None => {
                        owned = self.to_vec::<$t>(layout);
                        &owned
                    }
                };
                let shp = layout.shape();
                // the index has the source's shape except along `ax` (max-pool indices, cross-entropy targets): element n sits
                // at (outer, i, inner) of the source directly, no per-element coordinate walk, rows in parallel when large
                if (0..shp.len()).all(|d| d == ax || idx_shape[d] == shp[d]) {
                    let inner: usize = shp[ax + 1..].iter().product();
                    let k = idx_shape[ax];
                    let at = |n: usize| -> $t {
                        let (o, j) = (n / (k * inner).max(1), n % inner.max(1));
                        src[(o * dim + wrap(idx[n])) * inner + j]
                    };
                    if idx.is_empty() {
                        return Ok(Self::$variant(Vec::new()));
                    }
                    let mut out: Vec<$t> = crate::pool::take(idx.len()).unwrap_or_else(|| vec![src[0]; idx.len()]);
                    if inner == 1 && k > 0 {
                        // gathering along the last axis (top-k / sampling / cross-entropy rows): one source row per output
                        // row, no per-element division (small gathers too: 8192 picks took 25 us, 2.6x the reference)
                        let rows_per = (8192 / k).max(1);
                        let body = |b: usize, oblk: &mut [$t]| {
                            for (r, orow) in oblk.chunks_mut(k).enumerate() {
                                let o = b * rows_per + r;
                                let srow = &src[o * dim..(o + 1) * dim];
                                for (v, &i) in orow.iter_mut().zip(&idx[o * k..(o + 1) * k]) {
                                    *v = srow[wrap(i)];
                                }
                            }
                        };
                        if idx.len() >= 16384 {
                            crate::hot::for_chunks_mut(&mut out, rows_per * k, body);
                        } else {
                            out.chunks_mut(rows_per * k).enumerate().for_each(|(b, o)| body(b, o));
                        }
                        return Ok(Self::$variant(out));
                    }
                    #[cfg(feature = "rayon")]
                    if idx.len() >= 16384 {
                        crate::hot::for_chunks_mut(&mut out, 4096, |c, o| {
                            o.iter_mut().enumerate().for_each(|(m, v)| *v = at(c * 4096 + m));
                        });
                        return Ok(Self::$variant(out));
                    }
                    out.iter_mut().enumerate().for_each(|(n, v)| *v = at(n));
                    return Ok(Self::$variant(out));
                }
                let strides = Layout::contiguous(layout.shape().to_vec())
                    .strides()
                    .to_vec();
                let mut out = Vec::with_capacity(idx.len());
                let mut coord = vec![0usize; layout.shape().len()];
                for i in idx.iter().map(|&r| wrap(r)) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    out.push(src[off as usize]);
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                Ok(Self::$variant(out))
            }};
        }
        match self {
            Self::Bool(v) => gather_typed!(Bool, bool, v),
            Self::U8(v) => gather_typed!(U8, u8, v),
            Self::I8(v) => gather_typed!(I8, i8, v),
            Self::I16(v) => gather_typed!(I16, i16, v),
            Self::U16(v) => gather_typed!(U16, u16, v),
            Self::U32(v) => gather_typed!(U32, u32, v),
            Self::U64(v) => gather_typed!(U64, u64, v),
            Self::I32(v) => gather_typed!(I32, i32, v),
            Self::I64(v) => gather_typed!(I64, i64, v),
            Self::F16(v) => gather_typed!(F16, f16, v),
            Self::BF16(v) => gather_typed!(BF16, bf16, v),
            Self::F8E4M3(v) => gather_typed!(F8E4M3, f8e4m3, v),
            Self::F8E5M2(v) => gather_typed!(F8E5M2, f8e5m2, v),
            Self::F32(v) => gather_typed!(F32, f32, v),
            Self::F64(v) => gather_typed!(F64, f64, v),
            Self::C64(_) => {
                let Ok(Self::C64(src)) = self.to_contiguous(layout) else { unreachable!() };
                let strides = Layout::contiguous(layout.shape().to_vec()).strides().to_vec();
                let mut out = Vec::with_capacity(idx.len());
                let mut coord = vec![0usize; layout.shape().len()];
                for i in idx.iter().map(|&r| wrap(r)) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    out.push(src[off as usize]);
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                Ok(Self::C64(out))
            }
            Self::C128(_) => {
                let Ok(Self::C128(src)) = self.to_contiguous(layout) else { unreachable!() };
                let strides = Layout::contiguous(layout.shape().to_vec()).strides().to_vec();
                let mut out = Vec::with_capacity(idx.len());
                let mut coord = vec![0usize; layout.shape().len()];
                for i in idx.iter().map(|&r| wrap(r)) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    out.push(src[off as usize]);
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                Ok(Self::C128(out))
            }
        }
    }

    pub fn scatter_add_vals(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        idx_shape: &[usize],
        ax: usize,
        idx: &[i64],
    ) -> Result<Self> {
        self.scatter_impl(layout, other, other_layout, idx_shape, ax, idx, true)
    }

    /// Plain writes in the index's row-major order, so duplicate indices resolve last-write-wins deterministically.
    pub fn scatter_vals(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        idx_shape: &[usize],
        ax: usize,
        idx: &[i64],
    ) -> Result<Self> {
        self.scatter_impl(layout, other, other_layout, idx_shape, ax, idx, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_impl(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        idx_shape: &[usize],
        ax: usize,
        idx: &[i64],
        accumulate: bool,
    ) -> Result<Self> {
        let op: &'static str = if accumulate { "scatter_add" } else { "scatter" };
        if self.dtype() != other.dtype() {
            return Err(Error::DTypeMismatch {
                op,
                expected: self.dtype(),
                got: other.dtype(),
            });
        }
        let shp = layout.shape();
        let dim = shp[ax];
        // normalized and range-checked during the walk (no normalized copy, no separate validation pass); on a bad index the
        // validation reports the same error as before
        let invalid = || Self::check_indices(op, idx, dim).err().unwrap_or_else(|| Error::Msg(format!("{op}: index out of range")));
        macro_rules! scatter_typed {
            ($variant:ident, $t:ty, $add:expr) => {{
                let mut dst: Vec<$t> = pooled_copy!(self, $variant, $t, layout);
                let owned: Vec<$t>;
                let guard: PoolGuard<$t>;
                let src: &[$t] = match other {
                    Self::$variant(sv) if other_layout.contiguous_range_in(sv.len()).is_some() => {
                        &sv[other_layout.contiguous_range_in(sv.len()).unwrap_or(0..0)]
                    }
                    // a strided (e.g. broadcast `sum` gradient) source: the pooled parallel row copy (`to_vec` was serial)
                    Self::$variant(sv) => {
                        let total: usize = other_layout.shape().iter().product();
                        let mut buf = crate::pool::take::<$t>(total).unwrap_or_default();
                        if buf.len() != total {
                            buf = vec![<$t>::default(); total];
                        }
                        if strided_map_into(sv, other_layout, |x| x, &mut buf) {
                            // handed back to the pool afterwards: a fresh 4 MB temporary faulted in page by page each call
                            guard = PoolGuard(buf);
                            &guard.0
                        } else {
                            owned = other.to_vec::<$t>(other_layout);
                            &owned
                        }
                    }
                    _ => {
                        owned = other.to_vec::<$t>(other_layout);
                        &owned
                    }
                };
                // two closures, so each combine is inlined into its loop (a function pointer was called per element)
                let ok = if accumulate {
                    scatter_walk(&mut dst, src, idx, shp, idx_shape, ax, $add)
                } else {
                    scatter_walk(&mut dst, src, idx, shp, idx_shape, ax, |a: &mut $t, b: $t| *a = b)
                };
                if ok { Ok(Self::$variant(dst)) } else { Err(invalid()) }
            }};
        }
        macro_rules! scatter_complex {
            ($variant:ident, $t:ty) => {{
                let Ok(Self::$variant(mut dst)) = self.to_contiguous(layout) else { unreachable!() };
                let Ok(Self::$variant(src)) = other.to_contiguous(other_layout) else { unreachable!() };
                let ok = if accumulate {
                    scatter_walk(&mut dst, &src, idx, shp, idx_shape, ax, |a: &mut [$t; 2], b: [$t; 2]| {
                        a[0] += b[0];
                        a[1] += b[1];
                    })
                } else {
                    scatter_walk(&mut dst, &src, idx, shp, idx_shape, ax, |a: &mut [$t; 2], b: [$t; 2]| *a = b)
                };
                if ok { Ok(Self::$variant(dst)) } else { Err(invalid()) }
            }};
        }
        match (self, other) {
            (Self::Bool(_), Self::Bool(_)) => {
                scatter_typed!(Bool, bool, |a: &mut bool, b: bool| *a |= b)
            }
            (Self::U8(_), Self::U8(_)) => {
                scatter_typed!(U8, u8, |a: &mut u8, b: u8| *a = a.wrapping_add(b))
            }
            (Self::I8(_), Self::I8(_)) => {
                scatter_typed!(I8, i8, |a: &mut i8, b: i8| *a = a.wrapping_add(b))
            }
            (Self::I16(_), Self::I16(_)) => {
                scatter_typed!(I16, i16, |a: &mut i16, b: i16| *a = a.wrapping_add(b))
            }
            (Self::U16(_), Self::U16(_)) => {
                scatter_typed!(U16, u16, |a: &mut u16, b: u16| *a = a.wrapping_add(b))
            }
            (Self::U32(_), Self::U32(_)) => {
                scatter_typed!(U32, u32, |a: &mut u32, b: u32| *a = a.wrapping_add(b))
            }
            (Self::U64(_), Self::U64(_)) => {
                scatter_typed!(U64, u64, |a: &mut u64, b: u64| *a = a.wrapping_add(b))
            }
            (Self::I32(_), Self::I32(_)) => {
                scatter_typed!(I32, i32, |a: &mut i32, b: i32| *a = a.wrapping_add(b))
            }
            (Self::I64(_), Self::I64(_)) => {
                scatter_typed!(I64, i64, |a: &mut i64, b: i64| *a = a.wrapping_add(b))
            }
            (Self::F16(_), Self::F16(_)) => {
                scatter_typed!(F16, f16, |a: &mut f16, b: f16| {
                    *a = f16::from_f32(a.to_f32() + b.to_f32())
                })
            }
            (Self::BF16(_), Self::BF16(_)) => {
                scatter_typed!(BF16, bf16, |a: &mut bf16, b: bf16| {
                    *a = bf16::from_f32(a.to_f32() + b.to_f32())
                })
            }
            (Self::F8E4M3(_), Self::F8E4M3(_)) => {
                scatter_typed!(F8E4M3, f8e4m3, |a: &mut f8e4m3, b: f8e4m3| {
                    *a = f8e4m3::from_f32(a.to_f32() + b.to_f32())
                })
            }
            (Self::F8E5M2(_), Self::F8E5M2(_)) => {
                scatter_typed!(F8E5M2, f8e5m2, |a: &mut f8e5m2, b: f8e5m2| {
                    *a = f8e5m2::from_f32(a.to_f32() + b.to_f32())
                })
            }
            (Self::F32(_), Self::F32(_)) => {
                scatter_typed!(F32, f32, |a: &mut f32, b: f32| *a += b)
            }
            (Self::F64(_), Self::F64(_)) => {
                scatter_typed!(F64, f64, |a: &mut f64, b: f64| *a += b)
            }
            (Self::C64(_), Self::C64(_)) => scatter_complex!(C64, f32),
            (Self::C128(_), Self::C128(_)) => scatter_complex!(C128, f64),
            _ => Err(Error::DTypeMismatch {
                op,
                expected: self.dtype(),
                got: other.dtype(),
            }),
        }
    }

    pub fn where_cond(
        cond: &Self,
        cond_l: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        if t.dtype() != f.dtype() {
            return Err(Error::DTypeMismatch {
                op: "where_cond",
                expected: t.dtype(),
                got: f.dtype(),
            });
        }
        // Like binary_op, callers pre-broadcast; unequal shapes would zip-truncate.
        if cond_l.shape() != t_l.shape() || t_l.shape() != f_l.shape() {
            return Err(Error::ShapeMismatch {
                op: "where_cond",
                expected: cond_l.shape().to_vec(),
                got: t_l.shape().to_vec(),
            });
        }
        // fast path: a contiguous boolean condition with contiguous or scalar-broadcast branches (the common
        // `where(mask, x, y)` / `where(mask, x, 0.0)`), a straight slice loop; any broadcast or strided operand (the
        // `[L, L]` mask of a `[B, H, L, L]` score tensor, `row < column` masks) is selected row by row instead
        macro_rules! select_fast {
            ($variant:ident, $tv:expr, $fv:expr) => {{
                if let Self::Bool(cv) = cond {
                    let src = |v: &[_], l: &Layout| {
                        if let Some(r) = l.contiguous_range_in(v.len()) {
                            Some((Some(r), None))
                        } else if l.strides().iter().all(|&s| s == 0) && l.offset() < v.len() {
                            Some((None, Some(l.offset())))
                        } else {
                            None
                        }
                    };
                    if let (Some(cr), Some((tr, ti)), Some((fr, fi))) = (cond_l.contiguous_range_in(cv.len()), src(&$tv[..], t_l), src(&$fv[..], f_l)) {
                        // one branch-free loop per slice / scalar combination into a pooled buffer, chunked across
                        // threads only for large tensors (the per-element closure match and the fresh collected Vec were 8x
                        // the reference)
                        return Ok(Self::$variant(select_into(&cv[cr], sel_src(&$tv[..], &tr, ti), sel_src(&$fv[..], &fr, fi))));
                    }
                    if let Some(out) = strided_select(&cv[..], cond_l, &$tv[..], t_l, &$fv[..], f_l) {
                        return Ok(Self::$variant(out));
                    }
                }
            }};
        }
        match (t, f) {
            (Self::F32(tv), Self::F32(fv)) => select_fast!(F32, tv, fv),
            (Self::F64(tv), Self::F64(fv)) => select_fast!(F64, tv, fv),
            (Self::F16(tv), Self::F16(fv)) => select_fast!(F16, tv, fv),
            (Self::BF16(tv), Self::BF16(fv)) => select_fast!(BF16, tv, fv),
            (Self::I64(tv), Self::I64(fv)) => select_fast!(I64, tv, fv),
            (Self::I32(tv), Self::I32(fv)) => select_fast!(I32, tv, fv),
            (Self::Bool(tv), Self::Bool(fv)) => select_fast!(Bool, tv, fv),
            _ => {}
        }
        let c_vec = cond.to_vec::<bool>(cond_l);
        macro_rules! select_typed {
            ($variant:ident, $tv:expr, $fv:expr) => {{
                let out = c_vec
                    .iter()
                    .zip(t_l.storage_offsets().zip(f_l.storage_offsets()))
                    .map(|(&c, (it, jf))| if c { $tv[it] } else { $fv[jf] })
                    .collect();
                Ok(Self::$variant(out))
            }};
        }
        match (t, f) {
            (Self::Bool(tv), Self::Bool(fv)) => select_typed!(Bool, tv, fv),
            (Self::U8(tv), Self::U8(fv)) => select_typed!(U8, tv, fv),
            (Self::I8(tv), Self::I8(fv)) => select_typed!(I8, tv, fv),
            (Self::I16(tv), Self::I16(fv)) => select_typed!(I16, tv, fv),
            (Self::U16(tv), Self::U16(fv)) => select_typed!(U16, tv, fv),
            (Self::U32(tv), Self::U32(fv)) => select_typed!(U32, tv, fv),
            (Self::U64(tv), Self::U64(fv)) => select_typed!(U64, tv, fv),
            (Self::I32(tv), Self::I32(fv)) => select_typed!(I32, tv, fv),
            (Self::I64(tv), Self::I64(fv)) => select_typed!(I64, tv, fv),
            (Self::F16(tv), Self::F16(fv)) => select_typed!(F16, tv, fv),
            (Self::BF16(tv), Self::BF16(fv)) => select_typed!(BF16, tv, fv),
            (Self::F8E4M3(tv), Self::F8E4M3(fv)) => select_typed!(F8E4M3, tv, fv),
            (Self::F8E5M2(tv), Self::F8E5M2(fv)) => select_typed!(F8E5M2, tv, fv),
            (Self::F32(tv), Self::F32(fv)) => select_typed!(F32, tv, fv),
            (Self::F64(tv), Self::F64(fv)) => select_typed!(F64, tv, fv),
            (Self::C64(tv), Self::C64(fv)) => select_typed!(C64, tv, fv),
            (Self::C128(tv), Self::C128(fv)) => select_typed!(C128, tv, fv),
            _ => unreachable!(),
        }
    }

    // -----------------------------------------------------------------------
    // Multi-axis reductions
    // -----------------------------------------------------------------------
    pub fn reduce_op(&self, layout: &Layout, axes: &[usize], op: ReduceOp) -> Result<Self> {
        let shape = layout.shape();
        let ndim = shape.len();
        let mut is_red = vec![false; ndim];
        for &a in axes {
            if a >= ndim {
                return Err(Error::Msg(format!(
                    "reduce_op: axis {a} out of range for rank {ndim}"
                )));
            }
            is_red[a] = true;
        }
        // half-width floats: reduced as `f32` (the vectorized kernels accumulate in f64) and rounded back once
        if matches!(self, Self::F16(_) | Self::BF16(_)) && shape.iter().product::<usize>() >= 4096 {
            if let Some((x32, xl)) = self.half_to_f32(layout) {
                let y = x32.reduce_op(&xl, axes, op)?;
                if let Self::F32(v) = x32 {
                    crate::pool::give(v);
                }
                return Ok(Self::f32_into_half_like(y, self));
            }
        }
        // a strided or broadcast layout (a transposed / permuted tensor, a step slice, the expanded gradient of a `sum`): the generic
        // gather below walked it element by element (55x the reference for the sum of a transposed matrix). A permutation of a
        // contiguous layout is reduced in storage order (the reduced axes map onto the trailing / middle / leading fast paths), and
        // any other view is copied out once first.
        if ndim > 0 && layout.contiguous_range_in(self.len()).is_none() && shape.iter().product::<usize>() > 0 {
            let mut perm: Vec<usize> = (0..ndim).collect();
            perm.sort_by_key(|&d| (shape[d] == 1, std::cmp::Reverse(layout.strides()[d])));
            if let Ok(pl) = layout.permute(&perm)
                && pl.contiguous_range_in(self.len()).is_some()
            {
                let axes_p: Vec<usize> = perm.iter().enumerate().filter(|&(_, &d)| is_red[d]).map(|(i, _)| i).collect();
                let res = self.reduce_op(&pl, &axes_p, op)?;
                let kept_p: Vec<usize> = perm.iter().copied().filter(|&d| !is_red[d]).collect();
                let kept_o: Vec<usize> = (0..ndim).filter(|&d| !is_red[d]).collect();
                if kept_p == kept_o {
                    return Ok(res);
                }
                let res_shape: Vec<usize> = kept_p.iter().map(|&d| shape[d]).collect();
                let q: Vec<usize> = kept_o.iter().map(|d| kept_p.iter().position(|x| x == d).unwrap_or(0)).collect();
                let rl = Layout::contiguous(res_shape).permute(&q)?;
                return res.to_contiguous(&rl);
            }
            let dense = self.to_contiguous(layout)?;
            let out = dense.reduce_op(&Layout::contiguous(shape.to_vec()), axes, op);
            // the scratch copy goes back to the buffer pool (a fresh multi-MB buffer page-faulted on every call)
            match dense {
                Self::F32(v) => crate::pool::give(v),
                Self::F64(v) => crate::pool::give_typed(v),
                _ => {}
            }
            return out;
        }
        let mut kept_dims = Vec::new();
        let mut red_dims = Vec::new();
        for (d, &red) in is_red.iter().enumerate() {
            if red {
                red_dims.push(d);
            } else {
                kept_dims.push(d);
            }
        }

        // Permute layout so kept dims come first, reduced dims come last.
        let mut perm = kept_dims.clone();
        perm.extend_from_slice(&red_dims);
        let perm_layout = layout.permute(&perm)?;
        let outer: usize = kept_dims.iter().map(|&d| shape[d]).product();
        let inner: usize = red_dims.iter().map(|&d| shape[d]).product();

        if let Some(range) = layout.contiguous_range_in(self.len()) {
            // Fast-path 1: Full reduction across all axes
            if kept_dims.is_empty() {
                match self {
                    Self::F32(v) => {
                        let slice = &v[range];
                        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                            let mut best_idx = 0usize;
                            let mut best_val = slice.first().copied().unwrap_or(0.0);
                            for (k, &x) in slice.iter().enumerate().skip(1) {
                                let better = match op {
                                    ReduceOp::ArgMax => x > best_val || (x.is_nan() && !best_val.is_nan()),
                                    ReduceOp::ArgMin => x < best_val || (x.is_nan() && !best_val.is_nan()),
                                    _ => false,
                                };
                                if better {
                                    best_val = x;
                                    best_idx = k;
                                }
                            }
                            return Ok(Self::I64(vec![best_idx as i64]));
                        }
                        return Ok(Self::F32(vec![reduce_slice_f32(slice, op)]));
                    }
                    Self::F64(v) => {
                        let slice = &v[range];
                        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                            let mut best_idx = 0usize;
                            let mut best_val = slice.first().copied().unwrap_or(0.0);
                            for (k, &x) in slice.iter().enumerate().skip(1) {
                                let better = match op {
                                    ReduceOp::ArgMax => x > best_val || (x.is_nan() && !best_val.is_nan()),
                                    ReduceOp::ArgMin => x < best_val || (x.is_nan() && !best_val.is_nan()),
                                    _ => false,
                                };
                                if better {
                                    best_val = x;
                                    best_idx = k;
                                }
                            }
                            return Ok(Self::I64(vec![best_idx as i64]));
                        }
                        return Ok(Self::F64(vec![reduce_slice_f64(slice, op)]));
                    }
                    _ => {}
                }
            }

            // Fast-path 2: Trailing reduction (all kept dims precede all reduced dims)
            let is_trailing = kept_dims.iter().enumerate().all(|(i, &d)| d == i)
                && red_dims.iter().enumerate().all(|(i, &d)| d == kept_dims.len() + i);
            if is_trailing {
                match self {
                    Self::F32(v) => {
                        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                            let mut out = vec![0i64; outer];
                            let max = op == ReduceOp::ArgMax;
                            let run_o = |o: usize| arg_extremum_f32(&v[range.start + o * inner..range.start + (o + 1) * inner], max) as i64;
                            #[cfg(feature = "rayon")]
                            if outer >= 2 && outer * inner >= 1 << 16 {
                                let rows_per = (16384 / inner.max(1)).max(1);
                                crate::hot::for_chunks_mut(&mut out, rows_per, |ci, os| {
                                    for (j, dst) in os.iter_mut().enumerate() {
                                        *dst = run_o(ci * rows_per + j);
                                    }
                                });
                                return Ok(Self::I64(out));
                            }
                            for (o, dst) in out.iter_mut().enumerate() {
                                *dst = run_o(o);
                            }
                            return Ok(Self::I64(out));
                        }
                        let mut out = vec![0.0f32; outer];
                        let run_o = |o: usize| {
                            let slice = &v[range.start + o * inner..range.start + (o + 1) * inner];
                            reduce_slice_f32(slice, op)
                        };
                        #[cfg(feature = "rayon")]
                        if outer >= 2 && outer * inner >= 1 << 16 {
                            // blocks of ~16K elements on the warm workers (rayon's wake-up + per-row splitting cost more than the rows)
                            let rows_per = (16384 / inner.max(1)).max(1);
                            crate::hot::for_chunks_mut(&mut out, rows_per, |ci, o| {
                                for (j, dst) in o.iter_mut().enumerate() {
                                    *dst = run_o(ci * rows_per + j);
                                }
                            });
                            return Ok(Self::F32(out));
                        }
                        for (o, dst) in out.iter_mut().enumerate() {
                            *dst = run_o(o);
                        }
                        return Ok(Self::F32(out));
                    }
                    Self::F64(v) => {
                        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                            let mut out = vec![0i64; outer];
                            let run_o = |o: usize| {
                                let slice = &v[range.start + o * inner..range.start + (o + 1) * inner];
                                let mut best_idx = 0usize;
                                let mut best_val = slice[0];
                                for (k, &val) in slice.iter().enumerate().skip(1) {
                                    let better = match op {
                                        ReduceOp::ArgMax => val > best_val || (val.is_nan() && !best_val.is_nan()),
                                        ReduceOp::ArgMin => val < best_val || (val.is_nan() && !best_val.is_nan()),
                                        _ => false,
                                    };
                                    if better {
                                        best_val = val;
                                        best_idx = k;
                                    }
                                }
                                best_idx as i64
                            };
                            #[cfg(feature = "rayon")]
                            if outer >= 64 {
                                out.par_iter_mut().enumerate().for_each(|(o, dst)| *dst = run_o(o));
                                return Ok(Self::I64(out));
                            }
                            for (o, dst) in out.iter_mut().enumerate() {
                                *dst = run_o(o);
                            }
                            return Ok(Self::I64(out));
                        }
                        let mut out = vec![0.0f64; outer];
                        let run_o = |o: usize| {
                            let slice = &v[range.start + o * inner..range.start + (o + 1) * inner];
                            reduce_slice_f64(slice, op)
                        };
                        #[cfg(feature = "rayon")]
                        if outer >= 64 {
                            out.par_iter_mut().enumerate().for_each(|(o, dst)| *dst = run_o(o));
                            return Ok(Self::F64(out));
                        }
                        for (o, dst) in out.iter_mut().enumerate() {
                            *dst = run_o(o);
                        }
                        return Ok(Self::F64(out));
                    }
                    _ => {}
                }
            }

            // Fast-path 2a: integer sum / max / min along the trailing axes (`i32` `max(dim=1)` of a [512, 1024] matrix took ~14x the
            // reference's time in the generic gather): a straight fold of each contiguous row, rows on the warm workers
            if is_trailing && matches!(op, ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min) && inner > 0 {
                macro_rules! int_rows {
                    ($variant:ident, $t:ty, $v:expr) => {{
                        let mut out = vec![0 as $t; outer];
                        let rows_per = (16384 / inner).max(1);
                        crate::hot::for_chunks_mut(&mut out, rows_per, |ci, os| {
                            for (j, d) in os.iter_mut().enumerate() {
                                let o = ci * rows_per + j;
                                let row = &$v[range.start + o * inner..range.start + (o + 1) * inner];
                                *d = match op {
                                    ReduceOp::Sum => row.iter().fold(0 as $t, |a, &x| a.wrapping_add(x)),
                                    ReduceOp::Max => row.iter().copied().max().unwrap_or(<$t>::MIN),
                                    _ => row.iter().copied().min().unwrap_or(<$t>::MAX),
                                };
                            }
                        });
                        return Ok(Self::$variant(out));
                    }};
                }
                match self {
                    Self::I64(v) => int_rows!(I64, i64, v),
                    Self::I32(v) if op != ReduceOp::Sum => int_rows!(I32, i32, v),
                    _ => {}
                }
            }

            // the positions of the first maximum / minimum of every contiguous integer row (`argmax` / `argmin`, and so `max(dim)`)
            if is_trailing && matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) && inner > 0 {
                macro_rules! int_arg_rows {
                    ($v:expr) => {{
                        let is_max = op == ReduceOp::ArgMax;
                        let mut out = vec![0i64; outer];
                        let rows_per = (16384 / inner).max(1);
                        crate::hot::for_chunks_mut(&mut out, rows_per, |ci, os| {
                            for (j, d) in os.iter_mut().enumerate() {
                                let o = ci * rows_per + j;
                                let row = &$v[range.start + o * inner..range.start + (o + 1) * inner];
                                let (mut best, mut at) = (row[0], 0usize);
                                for (k, &x) in row.iter().enumerate().skip(1) {
                                    if (is_max && x > best) || (!is_max && x < best) {
                                        best = x;
                                        at = k;
                                    }
                                }
                                *d = at as i64;
                            }
                        });
                        return Ok(Self::I64(out));
                    }};
                }
                match self {
                    Self::I64(v) => int_arg_rows!(v),
                    Self::I32(v) => int_arg_rows!(v),
                    _ => {}
                }
            }

            // Fast-path 2b: one block of reduced dims between kept dims ([pre, red, post] -> [pre, post]), sums and means: the
            // pooling over a sequence or spatial axis of a `[B, T, C]` tensor, which the generic gather below took ~40x as long for
            let first_red = red_dims.first().copied().unwrap_or(0);
            let last_red = red_dims.last().copied().unwrap_or(0);
            let is_middle = !red_dims.is_empty()
                && first_red > 0
                && last_red + 1 < ndim
                && red_dims.windows(2).all(|w| w[1] == w[0] + 1);
            if is_middle && matches!(op, ReduceOp::Sum | ReduceOp::Mean) {
                let pre: usize = shape[..first_red].iter().product();
                let post: usize = shape[last_red + 1..].iter().product();
                let mean = op == ReduceOp::Mean;
                match self {
                    Self::F32(v) => {
                        return Ok(Self::F32(reduce_middle(&v[range.clone()], pre, inner, post, mean, add_f32_into_f64, |a| a as f32)));
                    }
                    Self::F64(v) => {
                        let add = |acc: &mut [f64], row: &[f64]| {
                            for (a, &x) in acc.iter_mut().zip(row) {
                                *a += x;
                            }
                        };
                        return Ok(Self::F64(reduce_middle(&v[range.clone()], pre, inner, post, mean, add, |a| a)));
                    }
                    _ => {}
                }
            }

            // the same block for max / min and their positions (`max(dim=1)` of a [32, 256, 128] tensor took 2.6 ms in the
            // generic gather, 130x the time of its sum)
            if is_middle && matches!(op, ReduceOp::Max | ReduceOp::Min | ReduceOp::ArgMax | ReduceOp::ArgMin) {
                let pre: usize = shape[..first_red].iter().product();
                let post: usize = shape[last_red + 1..].iter().product();
                match self {
                    Self::F32(v) => {
                        return Ok(match extrema_middle(&v[range.clone()], pre, inner, post, op, f32::NEG_INFINITY, f32::INFINITY) {
                            Ok(vals) => Self::F32(vals),
                            Err(idx) => Self::I64(idx),
                        });
                    }
                    Self::F64(v) => {
                        return Ok(match extrema_middle(&v[range.clone()], pre, inner, post, op, f64::NEG_INFINITY, f64::INFINITY) {
                            Ok(vals) => Self::F64(vals),
                            Err(idx) => Self::I64(idx),
                        });
                    }
                    _ => {}
                }
            }

            // Fast-path 2c: one block of kept dims between a reduced block before and one after it ([pre, kept, post], summed over
            // `pre` and `post`): the bias gradient of an NCHW tensor, `sum(axes 0, 2, 3)`, which the generic gather below took 30x the
            // reference's time for. Each kept element sums its `post` contiguous values in f64 and adds them over `pre`.
            if matches!(op, ReduceOp::Max | ReduceOp::Min) && !kept_dims.is_empty() && kept_dims.windows(2).all(|w| w[1] == w[0] + 1) {
                // the same block structure for max / min of host f32 (NaN propagates through the vectorized row extremum)
                if let Self::F32(v) = self {
                    let (fk, lk) = (kept_dims[0], kept_dims[kept_dims.len() - 1]);
                    let pre: usize = shape[..fk].iter().product();
                    let kk: usize = shape[fk..=lk].iter().product();
                    let post: usize = shape[lk + 1..].iter().product();
                    if pre > 1 && post >= 16 {
                        let is_max = op == ReduceOp::Max;
                        let kc = (16384 / (pre * post)).max(1);
                        let mut acc = vec![if is_max { f32::NEG_INFINITY } else { f32::INFINITY }; kk];
                        crate::hot::for_chunks_mut(&mut acc, kc, |ci, chunk| {
                            for r in 0..pre {
                                for (j, a) in chunk.iter_mut().enumerate() {
                                    let base = range.start + (r * kk + ci * kc + j) * post;
                                    let m = extremum_f32(&v[base..base + post], is_max);
                                    *a = if is_max { a.nmax(m) } else { a.nmin(m) };
                                }
                            }
                        });
                        return Ok(Self::F32(acc));
                    }
                }
            }
            if matches!(op, ReduceOp::Sum | ReduceOp::Mean) && !kept_dims.is_empty() && kept_dims.windows(2).all(|w| w[1] == w[0] + 1) {
                let (fk, lk) = (kept_dims[0], kept_dims[kept_dims.len() - 1]);
                let pre: usize = shape[..fk].iter().product();
                let kk: usize = shape[fk..=lk].iter().product();
                let post: usize = shape[lk + 1..].iter().product();
                if pre > 1 && post >= 16 {
                    let denom = if op == ReduceOp::Mean { (pre * post) as f64 } else { 1.0 };
                    let kc = (16384 / (pre * post)).max(1);
                    let mut acc = vec![0.0f64; kk];
                    match self {
                        Self::F32(v) => {
                            crate::hot::for_chunks_mut(&mut acc, kc, |ci, chunk| {
                                for r in 0..pre {
                                    for (j, a) in chunk.iter_mut().enumerate() {
                                        let base = range.start + (r * kk + ci * kc + j) * post;
                                        *a += sum_f64_of_f32(&v[base..base + post]);
                                    }
                                }
                            });
                            return Ok(Self::F32(acc.iter().map(|&x| (x / denom) as f32).collect()));
                        }
                        Self::F64(v) => {
                            crate::hot::for_chunks_mut(&mut acc, kc, |ci, chunk| {
                                for r in 0..pre {
                                    for (j, a) in chunk.iter_mut().enumerate() {
                                        let base = range.start + (r * kk + ci * kc + j) * post;
                                        *a += reduce_slice_f64(&v[base..base + post], ReduceOp::Sum);
                                    }
                                }
                            });
                            return Ok(Self::F64(acc.iter().map(|&x| x / denom).collect()));
                        }
                        _ => {}
                    }
                }
            }

            // Fast-path 3: Leading reduction (all reduced dims precede all kept dims)
            let is_leading = red_dims.iter().enumerate().all(|(i, &d)| d == i)
                && kept_dims.iter().enumerate().all(|(i, &d)| d == red_dims.len() + i);
            if is_leading {
                match self {
                    Self::F32(v) => {
                        let block_size = leading_block(outer);
                        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                            let mut out = vec![0i64; outer];
                            let run_chunk = |b_idx: usize, chunk: &mut [i64]| {
                                let c_start = b_idx * block_size;
                                let w = chunk.len();
                                let mut best_val = vec![if op == ReduceOp::ArgMax { f32::NEG_INFINITY } else { f32::INFINITY }; w];
                                let mut best_idx = vec![0i64; w];
                                for r in 0..inner {
                                    let row_offset = range.start + r * outer + c_start;
                                    let row_slice = &v[row_offset..row_offset + w];
                                    for (j, &val) in row_slice.iter().enumerate() {
                                        let better = (if op == ReduceOp::ArgMax { val > best_val[j] } else { val < best_val[j] }) || (val.is_nan() && !best_val[j].is_nan());
                                        if better {
                                            best_val[j] = val;
                                            best_idx[j] = r as i64;
                                        }
                                    }
                                }
                                chunk.copy_from_slice(&best_idx);
                            };
                            #[cfg(feature = "rayon")]
                            if outer >= 64 {
                                crate::hot::for_chunks_mut(&mut out, block_size, |b_idx, chunk| run_chunk(b_idx, chunk));
                                return Ok(Self::I64(out));
                            }
                            for (b_idx, chunk) in out.chunks_mut(block_size).enumerate() {
                                run_chunk(b_idx, chunk);
                            }
                            return Ok(Self::I64(out));
                        }
                        if matches!(op, ReduceOp::Max | ReduceOp::Min) && inner >= 64 && outer <= 1 << 16 {
                            // many rows folding to a short output: the row-group split of the middle-axis kernel (pre = 1)
                            if let Ok(out) = extrema_middle(&v[range.start..range.start + inner * outer], 1, inner, outer, op, f32::NEG_INFINITY, f32::INFINITY) {
                                return Ok(Self::F32(out));
                            }
                        }
                        let mut out = vec![0.0f32; outer];
                        let run_chunk = |b_idx: usize, chunk: &mut [f32]| {
                            let c_start = b_idx * block_size;
                            let w = chunk.len();
                            match op {
                                ReduceOp::Sum | ReduceOp::Mean => {
                                    // f64 accumulators: summing 1000 rows in f32 loses several bits (and far more with a common offset)
                                    let mut acc = vec![0.0f64; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        add_f32_into_f64(&mut acc, &v[row_offset..row_offset + w]);
                                    }
                                    let denom = if op == ReduceOp::Mean { inner as f64 } else { 1.0 };
                                    for (dst, sum) in chunk.iter_mut().zip(acc) {
                                        *dst = (sum / denom) as f32;
                                    }
                                }
                                ReduceOp::Max => {
                                    let mut acc = vec![f32::NEG_INFINITY; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a = a.nmax(val);
                                        }
                                    }
                                    chunk.copy_from_slice(&acc);
                                }
                                ReduceOp::Min => {
                                    let mut acc = vec![f32::INFINITY; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a = a.nmin(val);
                                        }
                                    }
                                    chunk.copy_from_slice(&acc);
                                }
                                ReduceOp::Prod => {
                                    let mut acc = vec![1.0f32; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a *= val;
                                        }
                                    }
                                    chunk.copy_from_slice(&acc);
                                }
                                _ => unreachable!(),
                            }
                        };
                        #[cfg(feature = "rayon")]
                        if outer >= 64 {
                            crate::hot::for_chunks_mut(&mut out, block_size, |b_idx, chunk| run_chunk(b_idx, chunk));
                            return Ok(Self::F32(out));
                        }
                        for (b_idx, chunk) in out.chunks_mut(block_size).enumerate() {
                            run_chunk(b_idx, chunk);
                        }
                        return Ok(Self::F32(out));
                    }
                    Self::F64(v) => {
                        let block_size = leading_block(outer);
                        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                            let mut out = vec![0i64; outer];
                            let run_chunk = |b_idx: usize, chunk: &mut [i64]| {
                                let c_start = b_idx * block_size;
                                let w = chunk.len();
                                let mut best_val = vec![if op == ReduceOp::ArgMax { f64::NEG_INFINITY } else { f64::INFINITY }; w];
                                let mut best_idx = vec![0i64; w];
                                for r in 0..inner {
                                    let row_offset = range.start + r * outer + c_start;
                                    let row_slice = &v[row_offset..row_offset + w];
                                    for (j, &val) in row_slice.iter().enumerate() {
                                        let better = (if op == ReduceOp::ArgMax { val > best_val[j] } else { val < best_val[j] }) || (val.is_nan() && !best_val[j].is_nan());
                                        if better {
                                            best_val[j] = val;
                                            best_idx[j] = r as i64;
                                        }
                                    }
                                }
                                chunk.copy_from_slice(&best_idx);
                            };
                            #[cfg(feature = "rayon")]
                            if outer >= 64 {
                                crate::hot::for_chunks_mut(&mut out, block_size, |b_idx, chunk| run_chunk(b_idx, chunk));
                                return Ok(Self::I64(out));
                            }
                            for (b_idx, chunk) in out.chunks_mut(block_size).enumerate() {
                                run_chunk(b_idx, chunk);
                            }
                            return Ok(Self::I64(out));
                        }
                        let mut out = vec![0.0f64; outer];
                        let run_chunk = |b_idx: usize, chunk: &mut [f64]| {
                            let c_start = b_idx * block_size;
                            let w = chunk.len();
                            match op {
                                ReduceOp::Sum => {
                                    let mut acc = vec![0.0f64; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a += val;
                                        }
                                    }
                                    chunk.copy_from_slice(&acc);
                                }
                                ReduceOp::Mean => {
                                    let mut acc = vec![0.0f64; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a += val;
                                        }
                                    }
                                    let denom = inner as f64;
                                    for (dst, sum) in chunk.iter_mut().zip(acc) {
                                        *dst = sum / denom;
                                    }
                                }
                                ReduceOp::Max => {
                                    let mut acc = vec![f64::NEG_INFINITY; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a = a.nmax(val);
                                        }
                                    }
                                    chunk.copy_from_slice(&acc);
                                }
                                ReduceOp::Min => {
                                    let mut acc = vec![f64::INFINITY; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a = a.nmin(val);
                                        }
                                    }
                                    chunk.copy_from_slice(&acc);
                                }
                                ReduceOp::Prod => {
                                    let mut acc = vec![1.0f64; w];
                                    for r in 0..inner {
                                        let row_offset = range.start + r * outer + c_start;
                                        let row_slice = &v[row_offset..row_offset + w];
                                        for (a, &val) in acc.iter_mut().zip(row_slice) {
                                            *a *= val;
                                        }
                                    }
                                    chunk.copy_from_slice(&acc);
                                }
                                _ => unreachable!(),
                            }
                        };
                        #[cfg(feature = "rayon")]
                        if outer >= 64 {
                            crate::hot::for_chunks_mut(&mut out, block_size, |b_idx, chunk| run_chunk(b_idx, chunk));
                            return Ok(Self::F64(out));
                        }
                        for (b_idx, chunk) in out.chunks_mut(block_size).enumerate() {
                            run_chunk(b_idx, chunk);
                        }
                        return Ok(Self::F64(out));
                    }
                    _ => {}
                }
            }
        }

        // int64 / uint64: exact wrapping integer arithmetic, rows in parallel (the f64 path below rounded past 2^53:
        // sum([2^53, 1, 1]) read 2^53, an overflowing product read i64::MIN, argmax could pick a smaller neighbour; and it
        // was one thread over a fresh f64 copy, 40x a float sum)
        // reduced dims all ahead of the kept ones in contiguous data: rows of `outer` values fold column-wise
        let leading = red_dims.iter().enumerate().all(|(i, &d)| d == i) && layout.contiguous_range_in(self.len()).is_some();
        let exact = match self {
            Self::I64(v) => int_reduce(v, &perm_layout, layout, leading, outer, inner, op),
            Self::U64(v) => int_reduce(v, &perm_layout, layout, leading, outer, inner, op),
            _ => None,
        };
        if let Some(s) = exact {
            return Ok(s);
        }

        if matches!(self, Self::C64(_) | Self::C128(_)) {
            if !matches!(op, ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Prod) {
                return Err(Error::UnsupportedDType {
                    op: "reduce_op",
                    dtype: self.dtype(),
                });
            }
            match self {
                Self::C64(v) => {
                    let data: Vec<[f32; 2]> = perm_layout.storage_offsets().map(|i| v[i]).collect();
                    let mut out = Vec::with_capacity(outer);
                    for o in 0..outer {
                        let slice = &data[o * inner..(o + 1) * inner];
                        let val = match op {
                            ReduceOp::Sum => {
                                let (mut sr, mut si) = (0.0f64, 0.0f64);
                                for &[r, i] in slice {
                                    sr += r as f64;
                                    si += i as f64;
                                }
                                [sr as f32, si as f32]
                            }
                            ReduceOp::Mean => {
                                let (mut sr, mut si) = (0.0f64, 0.0f64);
                                for &[r, i] in slice {
                                    sr += r as f64;
                                    si += i as f64;
                                }
                                let n = inner as f64;
                                [(sr / n) as f32, (si / n) as f32]
                            }
                            ReduceOp::Prod => {
                                let mut acc = [1.0f64, 0.0f64];
                                for &[r, i] in slice {
                                    let (ar, ai) = (acc[0], acc[1]);
                                    acc = [ar * r as f64 - ai * i as f64, ar * i as f64 + ai * r as f64];
                                }
                                [acc[0] as f32, acc[1] as f32]
                            }
                            _ => unreachable!(),
                        };
                        out.push(val);
                    }
                    return Ok(Self::C64(out));
                }
                Self::C128(v) => {
                    let data: Vec<[f64; 2]> = perm_layout.storage_offsets().map(|i| v[i]).collect();
                    let mut out = Vec::with_capacity(outer);
                    for o in 0..outer {
                        let slice = &data[o * inner..(o + 1) * inner];
                        let val = match op {
                            ReduceOp::Sum => {
                                let (mut sr, mut si) = (0.0f64, 0.0f64);
                                for &[r, i] in slice {
                                    sr += r;
                                    si += i;
                                }
                                [sr, si]
                            }
                            ReduceOp::Mean => {
                                let (mut sr, mut si) = (0.0f64, 0.0f64);
                                for &[r, i] in slice {
                                    sr += r;
                                    si += i;
                                }
                                let n = inner as f64;
                                [sr / n, si / n]
                            }
                            ReduceOp::Prod => {
                                let mut acc = [1.0f64, 0.0f64];
                                for &[r, i] in slice {
                                    let (ar, ai) = (acc[0], acc[1]);
                                    acc = [ar * r - ai * i, ar * i + ai * r];
                                }
                                acc
                            }
                            _ => unreachable!(),
                        };
                        out.push(val);
                    }
                    return Ok(Self::C128(out));
                }
                _ => unreachable!(),
            }
        }

        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
            let data = self.to_vec::<f64>(&perm_layout);
            let mut out = vec![0i64; outer];
            for o in 0..outer {
                let slice = &data[o * inner..(o + 1) * inner];
                let mut best_idx = 0usize;
                let mut best_val = slice[0];
                for (k, &v) in slice.iter().enumerate().skip(1) {
                    let better = match op {
                        ReduceOp::ArgMax => v > best_val || (v.is_nan() && !best_val.is_nan()),
                        ReduceOp::ArgMin => v < best_val || (v.is_nan() && !best_val.is_nan()),
                        _ => false,
                    };
                    if better {
                        best_val = v;
                        best_idx = k;
                    }
                }
                out[o] = best_idx as i64;
            }
            return Ok(Self::I64(out));
        }

        if self.dtype() == DType::F32 {
            let data = self.to_vec::<f32>(&perm_layout);
            let mut out = vec![0.0f32; outer];
            for (o, dst) in out.iter_mut().enumerate() {
                let slice = &data[o * inner..(o + 1) * inner];
                *dst = match op {
                    // Accumulate in f64: a running f32 total drifts ~1% over
                    // a million values; the cast back is a single rounding.
                    ReduceOp::Sum => slice.iter().map(|&v| v as f64).sum::<f64>() as f32,
                    ReduceOp::Mean => {
                        (slice.iter().map(|&v| v as f64).sum::<f64>() / (inner as f64)) as f32
                    }
                    ReduceOp::Max => slice.iter().copied().fold(f32::NEG_INFINITY, NanProp::nmax),
                    ReduceOp::Min => slice.iter().copied().fold(f32::INFINITY, NanProp::nmin),
                    ReduceOp::Prod => prod_f32(slice),
                    _ => unreachable!(),
                };
            }
            return Ok(Self::F32(out));
        }

        let data = self.to_vec::<f64>(&perm_layout);
        let mut out = vec![0.0f64; outer];
        for (o, dst) in out.iter_mut().enumerate() {
            let slice = &data[o * inner..(o + 1) * inner];
            *dst = match op {
                ReduceOp::Sum => slice.iter().sum(),
                ReduceOp::Mean => slice.iter().sum::<f64>() / (inner as f64),
                ReduceOp::Max => slice.iter().copied().fold(f64::NEG_INFINITY, NanProp::nmax),
                ReduceOp::Min => slice.iter().copied().fold(f64::INFINITY, NanProp::nmin),
                ReduceOp::Prod => slice.iter().product(),
                _ => unreachable!(),
            };
        }
        let res_storage = Self::F64(out);
        res_storage.to_dtype(&Layout::contiguous(vec![outer]), self.dtype())
    }

    // -----------------------------------------------------------------------
    // Strided Batched Matmul
    // -----------------------------------------------------------------------
    pub fn matmul(&self, lhs_l: &Layout, rhs: &Self, rhs_l: &Layout) -> Result<(Self, Vec<usize>)> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                op: "matmul",
                expected: self.dtype(),
                got: rhs.dtype(),
            });
        }
        let (ar, br) = (lhs_l.ndim(), rhs_l.ndim());
        if ar < 2 || br < 2 {
            return Err(Error::Msg(format!(
                "matmul requires rank >= 2, got {:?} and {:?}",
                lhs_l.shape(),
                rhs_l.shape()
            )));
        }
        let (m, k) = (lhs_l.shape()[ar - 2], lhs_l.shape()[ar - 1]);
        let (k2, n) = (rhs_l.shape()[br - 2], rhs_l.shape()[br - 1]);
        if k != k2 {
            return Err(Error::Msg(format!(
                "matmul: shape mismatch ({:?} and {:?}, inner dims {k} != {k2})",
                lhs_l.shape(),
                rhs_l.shape()
            )));
        }
        // a matrix broadcast along a row or column (the gradient of a `.sum()` loss is a scalar expanded to the output shape) is
        // copied out first: the GEMM's packing of a zero-stride operand cost more than the copy (256 x 1024 @ 1024 x 1024: 971 us
        // against 813 contiguous, the copy 7 us)
        let bcast = |l: &Layout, r: usize, c: usize| {
            let st = l.strides();
            (st[st.len() - 2] == 0 && r > 1) || (st[st.len() - 1] == 0 && c > 1)
        };
        if matches!(self, Self::F32(_) | Self::F64(_)) && (bcast(lhs_l, m, k) || bcast(rhs_l, k, n)) {
            let copy = |t: &Self, l: &Layout| Ok::<_, Error>((t.to_contiguous(l)?, Layout::contiguous(l.shape().to_vec())));
            let ca = if bcast(lhs_l, m, k) { Some(copy(self, lhs_l)?) } else { None };
            let cb = if bcast(rhs_l, k, n) { Some(copy(rhs, rhs_l)?) } else { None };
            let (a, al) = ca.as_ref().map_or((self, lhs_l), |(t, l)| (t, l));
            let (b, bl) = cb.as_ref().map_or((rhs, rhs_l), |(t, l)| (t, l));
            let out = a.matmul(al, b, bl);
            // the copies back to the pool: dropped, every call would fault in a fresh buffer's pages (0.25 ms per MB)
            for (t, _) in [ca, cb].into_iter().flatten() {
                match t {
                    Self::F32(v) => crate::pool::give_typed(v),
                    Self::F64(v) => crate::pool::give_typed(v),
                    _ => {}
                }
            }
            return out;
        }

        let batch_shape =
            broadcast_shapes("matmul", &lhs_l.shape()[..ar - 2], &rhs_l.shape()[..br - 2])?;
        let mut lhs_target = batch_shape.clone();
        lhs_target.extend([m, k]);
        let mut rhs_target = batch_shape.clone();
        rhs_target.extend([k, n]);

        let lhs_b = lhs_l.broadcast_to(&lhs_target)?;
        let rhs_b = rhs_l.broadcast_to(&rhs_target)?;

        let b_rank = batch_shape.len();
        let rs_a = lhs_b.strides()[b_rank];
        let cs_a = lhs_b.strides()[b_rank + 1];
        let rs_b = rhs_b.strides()[b_rank];
        let cs_b = rhs_b.strides()[b_rank + 1];

        let batch_layout_a = Layout::new(
            batch_shape.clone(),
            lhs_b.strides()[..b_rank].to_vec(),
            lhs_b.offset(),
        );
        let batch_layout_b = Layout::new(
            batch_shape.clone(),
            rhs_b.strides()[..b_rank].to_vec(),
            rhs_b.offset(),
        );
        let batch_offsets: Vec<(usize, usize)> = batch_layout_a
            .storage_offsets()
            .zip(batch_layout_b.storage_offsets())
            .collect();

        let mut out_shape = batch_shape;
        out_shape.extend([m, n]);
        // Refuse outputs that can never fit BEFORE the GEMM reserves nb*m*n:
        // broadcast batch x independent m/n can exceed memory on validated
        // operands.
        crate::limits::check_elements("matmul", &out_shape)?;

        match (self, rhs) {
            (Self::F32(a), Self::F32(b)) => {
                let c = batched_gemm_f32(a, rs_a, cs_a, b, rs_b, cs_b, &batch_offsets, m, k, n);
                Ok((Self::F32(c), out_shape))
            }
            (Self::F64(a), Self::F64(b)) => {
                let c = batched_gemm_f64(a, rs_a, cs_a, b, rs_b, cs_b, &batch_offsets, m, k, n);
                Ok((Self::F64(c), out_shape))
            }
            (Self::C64(a), Self::C64(b)) => Ok((Self::C64(complex_gemm(a, rs_a, cs_a, b, rs_b, cs_b, &batch_offsets, m, k, n, |x| x as f32)), out_shape)),
            (Self::C128(a), Self::C128(b)) => Ok((Self::C128(complex_gemm(a, rs_a, cs_a, b, rs_b, cs_b, &batch_offsets, m, k, n, |x| x)), out_shape)),
            (Self::F16(_), Self::F16(_)) | (Self::BF16(_), Self::BF16(_)) => {
                let a_f32 = self.to_dtype(lhs_l, DType::F32)?;
                let b_f32 = rhs.to_dtype(rhs_l, DType::F32)?;
                let la = Layout::contiguous(lhs_l.shape().to_vec());
                let lb = Layout::contiguous(rhs_l.shape().to_vec());
                let (c_f32, shape) = a_f32.matmul(&la, &b_f32, &lb)?;
                let lc = Layout::contiguous(shape.clone());
                Ok((c_f32.to_dtype(&lc, self.dtype())?, shape))
            }
            (Self::F8E4M3(_), Self::F8E4M3(_)) => {
                let a_f32 = self.to_dtype(lhs_l, DType::F32)?;
                let b_f32 = rhs.to_dtype(rhs_l, DType::F32)?;
                let la = Layout::contiguous(lhs_l.shape().to_vec());
                let lb = Layout::contiguous(rhs_l.shape().to_vec());
                let (c_f32, shape) = a_f32.matmul(&la, &b_f32, &lb)?;
                let lc = Layout::contiguous(shape.clone());
                Ok((c_f32.to_dtype(&lc, self.dtype())?, shape))
            }
            (Self::F8E5M2(_), Self::F8E5M2(_)) => {
                let a_f32 = self.to_dtype(lhs_l, DType::F32)?;
                let b_f32 = rhs.to_dtype(rhs_l, DType::F32)?;
                let la = Layout::contiguous(lhs_l.shape().to_vec());
                let lb = Layout::contiguous(rhs_l.shape().to_vec());
                let (c_f32, shape) = a_f32.matmul(&la, &b_f32, &lb)?;
                let lc = Layout::contiguous(shape.clone());
                Ok((c_f32.to_dtype(&lc, self.dtype())?, shape))
            }
            _ if self.dtype().is_int() => {
                // wrapping integer GEMM: through f64 an overflow saturated and int64 lost the bits past 2^53
                let (a, b) = (self.to_vec::<i64>(&lhs_b), rhs.to_vec::<i64>(&rhs_b));
                let mut c = vec![0i64; batch_offsets.len() * m * n];
                let row = |i: usize, out: &mut [i64]| {
                    let (batch, r) = (i / m, i % m);
                    for p in 0..k {
                        let x = a[(batch * m + r) * k + p];
                        for (o, &y) in out.iter_mut().zip(&b[(batch * k + p) * n..][..n]) {
                            *o = o.wrapping_add(x.wrapping_mul(y));
                        }
                    }
                };
                #[cfg(feature = "rayon")]
                crate::hot::for_chunks_mut(&mut c, n.max(1), row);
                #[cfg(not(feature = "rayon"))]
                c.chunks_mut(n.max(1)).enumerate().for_each(|(i, out)| row(i, out));
                let lc = Layout::contiguous(out_shape.clone());
                Ok((Self::I64(c).to_dtype(&lc, self.dtype())?, out_shape))
            }
            _ => {
                let a_f64 = self.to_dtype(lhs_l, DType::F64)?;
                let b_f64 = rhs.to_dtype(rhs_l, DType::F64)?;
                let la = Layout::contiguous(lhs_l.shape().to_vec());
                let lb = Layout::contiguous(rhs_l.shape().to_vec());
                let (c_f64, shape) = a_f64.matmul(&la, &b_f64, &lb)?;
                let lc = Layout::contiguous(shape.clone());
                Ok((c_f64.to_dtype(&lc, self.dtype())?, shape))
            }
        }
    }
}

/// `exp` for `f32` without a library call or a branch, so loops over it vectorize (the system `expf` is a scalar call
/// that pins every exponential, sigmoid and softmax to one element at a time). Cephes' `expf` scheme: `x = n ln2 + r`
/// with `|r| <= ln2 / 2`, a degree-5 polynomial for `e^r - 1 - r`, and the scale `2^n` applied in two halves so results
/// in the subnormal range underflow gradually. Within 1 ulp of the correctly rounded value on the normal range;
/// `exp(NaN) = NaN`, overflow gives `inf`, large negative inputs give 0.
#[inline(always)]
#[allow(clippy::manual_clamp)] // max/min also map NaN into range; `clamp` would keep it and the int cast below needs a finite value
pub(crate) fn fast_exp_f32(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const C1: f32 = 0.693_359_4; // ln 2 split in a short high part and a correction
    const C2: f32 = -2.121_944_4e-4;
    const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23: adding and subtracting it rounds to the nearest integer
    let input = x;
    let x = x.max(-150.0).min(89.0); // also maps NaN into range; it is restored at the end
    let n = (x * LOG2E + ROUND) - ROUND;
    let r = x - n * C1 - n * C2;
    let mut p = 1.987_569_1e-4f32;
    p = p * r + 1.398_2e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 5.0e-1;
    let y = p * r * r + r + 1.0;
    // SAFETY: after the clamp `n` is an integer in [-217, 129], which fits an `i32` (the checked `as` cast would add a
    // saturation sequence to every element for a case that cannot occur).
    let ni = unsafe { n.to_int_unchecked::<i32>() };
    let n1 = ni >> 1;
    let n2 = ni - n1;
    let s1 = f32::from_bits(((n1 + 127) as u32) << 23);
    let s2 = f32::from_bits(((n2 + 127) as u32) << 23);
    let out = y * s1 * s2;
    if input.is_nan() { input } else { out }
}

/// Logistic function on top of [`fast_exp_f32`], branch-free: `e = exp(-|x|)` never overflows, and the two halves
/// `1 / (1 + e)` and `e / (1 + e)` are chosen by sign.
#[inline(always)]
pub(crate) fn fast_sigmoid_f32(x: f32) -> f32 {
    // zero where `e^-|x|` is subnormal (as the vectorized kernel does)
    let e = if x.abs() > 87.0 { 0.0 } else { fast_exp_f32(-x.abs()) };
    let s = 1.0 / (1.0 + e);
    if x >= 0.0 { s } else { e * s }
}

/// [`fast_exp_f32`] of a non-positive argument, zero below -80 (and for NaN) like the vectorized gelu kernels' exponential: its
/// products in the gelu tails then stay normal floats instead of subnormal ones, which cost a microcode assist per operation.
#[inline(always)]
pub(crate) fn exp_nonpos_ftz_f32(a: f32) -> f32 {
    if a >= -80.0 { fast_exp_f32(a) } else { 0.0 }
}

/// Standard normal CDF `0.5 * erfc(-x / sqrt(2))` for `f32`, branch-free on top of [`fast_exp_f32`]: the Chebyshev fit
/// of `erfc` from Numerical Recipes (`erfcc`), whose *relative* error is below 1.2e-7 for every argument, so the left
/// tail (where `1 + erf` would cancel) keeps its precision.
#[inline(always)]
pub(crate) fn fast_norm_cdf_f32(x: f32) -> f32 {
    let u = -x * std::f32::consts::FRAC_1_SQRT_2; // cdf = 0.5 * erfc(u)
    let z = u.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -1.265_512_2
        + t * (1.000_023_7
            + t * (0.374_091_96
                + t * (0.096_784_18 + t * (-0.186_288_06 + t * (0.278_868_07 + t * (-1.135_204 + t * (1.488_515_9 + t * (-0.822_152_26 + t * 0.170_872_77))))))));
    let erfc_abs = t * exp_nonpos_ftz_f32(-z * z + poly); // erfc(|u|)
    0.5 * if u >= 0.0 { erfc_abs } else { 2.0 - erfc_abs }
}

#[inline(always)]
pub(crate) fn eval_unary_f32(x: f32, op: UnaryOp) -> f32 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        UnaryOp::Exp => fast_exp_f32(x),
        UnaryOp::Ln => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => fast_sigmoid_f32(x),
        // not `x.max(0.0)`: that maps NaN to 0 and hides a diverged activation (relu propagates NaN)
        UnaryOp::Relu => if x < 0.0 { 0.0 } else { x },
        UnaryOp::LeakyRelu(s) => {
            if x > 0.0 {
                x
            } else {
                (s as f32) * x
            }
        }
        UnaryOp::Gelu => {
            // Exact GELU via erf: 0.5 * x * (1 + erf(x / sqrt(2)))
            x * fast_norm_cdf_f32(x)
        }
        UnaryOp::Silu => {
            // the sigmoid is written out (not a recursive call): a recursive function cannot be inlined into the
            // per-operation loops, and every element would pay a call plus the whole `match`
            x * fast_sigmoid_f32(x)
        }
        UnaryOp::Elu(alpha) => {
            if x > 0.0 {
                x
            } else {
                (alpha as f32) * x.exp_m1()
            }
        }
        UnaryOp::Softplus => softplus_f32(x),
        UnaryOp::Square => x * x,
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Floor => x.floor(),
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Round => x.round_ties_even(), // half to even, like round / numpy.round / WGSL round
        UnaryOp::Erf => erf_f32(x),
        UnaryOp::Powf(p) => small_int_pow(x, p).unwrap_or_else(|| x.powf(p as f32)),
        UnaryOp::AddScalar(s) => x + (s as f32),
        UnaryOp::MulScalar(s) => x * (s as f32),
        UnaryOp::Clamp(lo, hi) => x.clamp(lo as f32, hi as f32),
        UnaryOp::LogicalNot => {
            if x == 0.0 {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[inline]
pub(crate) fn eval_unary_f64(x: f64, op: UnaryOp) -> f64 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        UnaryOp::Exp => x.exp(),
        UnaryOp::Ln => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => {
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            }
        }
        // not `x.max(0.0)`: that maps NaN to 0 and hides a diverged activation (relu propagates NaN)
        UnaryOp::Relu => if x < 0.0 { 0.0 } else { x },
        UnaryOp::LeakyRelu(s) => {
            if x > 0.0 {
                x
            } else {
                s * x
            }
        }
        UnaryOp::Gelu => 0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2)),
        UnaryOp::Silu => x * eval_unary_f64(x, UnaryOp::Sigmoid),
        UnaryOp::Elu(alpha) => {
            if x > 0.0 {
                x
            } else {
                alpha * x.exp_m1()
            }
        }
        UnaryOp::Softplus => {
            if x > 20.0 {
                x
            } else {
                x.exp().ln_1p()
            }
        }
        UnaryOp::Square => x * x,
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Floor => x.floor(),
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Round => x.round_ties_even(), // half to even, like round / numpy.round / WGSL round
        UnaryOp::Erf => libm::erf(x),
        UnaryOp::Powf(p) => small_int_pow(x, p).unwrap_or_else(|| x.powf(p)),
        UnaryOp::AddScalar(s) => x + s,
        UnaryOp::MulScalar(s) => x * s,
        UnaryOp::Clamp(lo, hi) => x.clamp(lo, hi),
        UnaryOp::LogicalNot => {
            if x == 0.0 {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// NaN-propagating max / min of an `f32` slice, eight lanes x four accumulators with AVX2 (a NaN anywhere gives NaN).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn extremum_f32_avx2<const MAX: bool>(x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let (n, p) = (x.len(), x.as_ptr());
    let init = if MAX { f32::NEG_INFINITY } else { f32::INFINITY };
    let mut acc = [_mm256_set1_ps(init); 4];
    let mut nan = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        for (k, a) in acc.iter_mut().enumerate() {
            // SAFETY: i + 32 <= n.
            let v = unsafe { _mm256_loadu_ps(p.add(i + 8 * k)) };
            nan = _mm256_or_ps(nan, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
            *a = if MAX { _mm256_max_ps(*a, v) } else { _mm256_min_ps(*a, v) };
        }
        i += 32;
    }
    let m = if MAX {
        _mm256_max_ps(_mm256_max_ps(acc[0], acc[1]), _mm256_max_ps(acc[2], acc[3]))
    } else {
        _mm256_min_ps(_mm256_min_ps(acc[0], acc[1]), _mm256_min_ps(acc[2], acc[3]))
    };
    if _mm256_movemask_ps(nan) != 0 {
        return f32::NAN;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` holds eight f32.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), m) };
    let mut r = init;
    for l in lanes {
        r = if MAX { r.max(l) } else { r.min(l) };
    }
    while i < n {
        let v = unsafe { *p.add(i) };
        if v.is_nan() {
            return v;
        }
        r = if MAX { r.max(v) } else { r.min(v) };
        i += 1;
    }
    r
}

/// Max / min of an `f32` slice (AVX2 where available, else 16 scalar lanes).
pub(crate) fn extremum_f32(s: &[f32], max: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if s.len() >= 32 && super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 was detected.
        return unsafe { if max { extremum_f32_avx2::<true>(s) } else { extremum_f32_avx2::<false>(s) } };
    }
    if max { lanes_fold(s, f32::NEG_INFINITY, NanProp::nmax) } else { lanes_fold(s, f32::INFINITY, NanProp::nmin) }
}

/// Index of the first extremal element of an `f32` slice (a NaN counts as extremal, the first NaN winning): the vectorized
/// extremum first, then a vectorized scan for its first position.
fn arg_extremum_f32(s: &[f32], max: bool) -> usize {
    let m = extremum_f32(s, max);
    if m.is_nan() {
        return s.iter().position(|v| v.is_nan()).unwrap_or(0);
    }
    #[cfg(target_arch = "x86_64")]
    if s.len() >= 16 && super::simd_x86::has_avx2_fma() {
        // SAFETY: AVX2 was detected.
        return unsafe { first_eq_f32_avx2(s, m) };
    }
    s.iter().position(|&v| v == m).unwrap_or(0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn first_eq_f32_avx2(x: &[f32], m: f32) -> usize {
    use std::arch::x86_64::*;
    let (n, p) = (x.len(), x.as_ptr());
    let mv = _mm256_set1_ps(m);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        let bits = _mm256_movemask_ps(_mm256_cmp_ps(unsafe { _mm256_loadu_ps(p.add(i)) }, mv, _CMP_EQ_OQ));
        if bits != 0 {
            return i + bits.trailing_zeros() as usize;
        }
        i += 8;
    }
    while i < n {
        if unsafe { *p.add(i) } == m {
            return i;
        }
        i += 1;
    }
    0
}

#[cfg(feature = "rayon")]
fn reduce_slice_f32(slice: &[f32], op: ReduceOp) -> f32 {
    // sums and means accumulate in f64 (the final rounding to f32 is then the only rounding of the result)
    // one core sums ~16 elements per ns here and waking the pool costs ~20 us: a parallel sum only pays off from ~384K
    // elements (65K elements took 22.9 us in parallel against 3.9 us on one thread); max / min cross over near 160K
    let sum_f64 = || -> f64 {
        if slice.len() >= 384 * 1024 {
            // the chunk sums added in order: a parallel `sum` combines them in a tree shaped by the thread count
            let mut parts = vec![0.0f64; slice.len().div_ceil(16384)];
            crate::hot::for_each_mut(&mut parts, |i, p| *p = sum_f64_of_f32(&slice[i * 16384..slice.len().min((i + 1) * 16384)]));
            parts.iter().sum::<f64>()
        } else {
            sum_f64_of_f32(slice)
        }
    };
    match op {
        ReduceOp::Sum => sum_f64() as f32,
        ReduceOp::Mean => (sum_f64() / slice.len() as f64) as f32,
        ReduceOp::Max => {
            if slice.len() >= 160 * 1024 {
                slice.par_chunks(16384).map(|c| extremum_f32(c, true)).reduce(|| f32::NEG_INFINITY, NanProp::nmax)
            } else {
                extremum_f32(slice, true)
            }
        }
        ReduceOp::Min => {
            if slice.len() >= 160 * 1024 {
                slice.par_chunks(16384).map(|c| extremum_f32(c, false)).reduce(|| f32::INFINITY, NanProp::nmin)
            } else {
                extremum_f32(slice, false)
            }
        }
        ReduceOp::Prod => slice.iter().product(),
        _ => unreachable!(),
    }
}

#[cfg(not(feature = "rayon"))]
fn reduce_slice_f32(slice: &[f32], op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => slice.iter().map(|&x| x as f64).sum::<f64>() as f32,
        ReduceOp::Mean => (slice.iter().map(|&x| x as f64).sum::<f64>() / slice.len() as f64) as f32,
        ReduceOp::Max => lanes_fold(slice, f32::NEG_INFINITY, NanProp::nmax),
        ReduceOp::Min => lanes_fold(slice, f32::INFINITY, NanProp::nmin),
        ReduceOp::Prod => slice.iter().product(),
        _ => unreachable!(),
    }
}

#[cfg(feature = "rayon")]
fn reduce_slice_f64(slice: &[f64], op: ReduceOp) -> f64 {
    match op {
        ReduceOp::Sum => {
            if slice.len() >= 16384 {
                slice.par_chunks(16384).map(|c| c.iter().sum::<f64>()).collect::<Vec<f64>>().iter().sum::<f64>()
            } else {
                slice.iter().sum::<f64>()
            }
        }
        ReduceOp::Mean => {
            let sum: f64 = if slice.len() >= 16384 {
                slice.par_chunks(16384).map(|c| c.iter().sum::<f64>()).collect::<Vec<f64>>().iter().sum::<f64>()
            } else {
                slice.iter().sum::<f64>()
            };
            sum / slice.len() as f64
        }
        ReduceOp::Max => {
            if slice.len() >= 16384 {
                slice.par_iter().copied().reduce(|| f64::NEG_INFINITY, NanProp::nmax)
            } else {
                slice.iter().copied().fold(f64::NEG_INFINITY, NanProp::nmax)
            }
        }
        ReduceOp::Min => {
            if slice.len() >= 16384 {
                slice.par_iter().copied().reduce(|| f64::INFINITY, NanProp::nmin)
            } else {
                slice.iter().copied().fold(f64::INFINITY, NanProp::nmin)
            }
        }
        ReduceOp::Prod => slice.iter().product(),
        _ => unreachable!(),
    }
}

#[cfg(not(feature = "rayon"))]
fn reduce_slice_f64(slice: &[f64], op: ReduceOp) -> f64 {
    match op {
        ReduceOp::Sum => slice.iter().sum(),
        ReduceOp::Mean => slice.iter().sum::<f64>() / slice.len() as f64,
        ReduceOp::Max => slice.iter().copied().fold(f64::NEG_INFINITY, NanProp::nmax),
        ReduceOp::Min => slice.iter().copied().fold(f64::INFINITY, NanProp::nmin),
        ReduceOp::Prod => slice.iter().product(),
        _ => unreachable!(),
    }
}

#[inline]
fn eval_cmp<T: PartialOrd>(x: T, y: T, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => x == y,
        CmpOp::Ne => x != y,
        CmpOp::Lt => x < y,
        CmpOp::Le => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::Ge => x >= y,
    }
}

#[inline]
pub(crate) fn eval_bin_f32(x: f32, y: f32, op: BinaryOp) -> f32 {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        // NaN propagates (maximum/minimum parity). Rust's `f32::max`
        // would silently return the non-NaN operand instead.
        BinaryOp::Maximum => {
            if x.is_nan() || y.is_nan() {
                f32::NAN
            } else {
                x.max(y)
            }
        }
        BinaryOp::Minimum => {
            if x.is_nan() || y.is_nan() {
                f32::NAN
            } else {
                x.min(y)
            }
        }
        BinaryOp::Pow => x.powf(y),
        BinaryOp::Fmod => fmod_f32(x, y),
        BinaryOp::Remainder => remainder_f32(x, y),
        BinaryOp::FloorDiv => floor_div_f32(x, y),
    }
}

#[inline]
pub(crate) fn eval_bin_f64(x: f64, y: f64, op: BinaryOp) -> f64 {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        // NaN propagates (maximum/minimum parity). Rust's `f64::max`
        // would silently return the non-NaN operand instead.
        BinaryOp::Maximum => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.max(y)
            }
        }
        BinaryOp::Minimum => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.min(y)
            }
        }
        BinaryOp::Pow => x.powf(y),
        BinaryOp::Fmod => x % y,
        BinaryOp::Remainder => remainder_f64(x, y),
        BinaryOp::FloorDiv => floor_div_f64(x, y),
    }
}

impl Default for DimMap {
    fn default() -> Self {
        Self::Selected { index: 0 }
    }
}

/// Maximum / minimum that propagate NaN (`f64::max` ignores it), matching `max` / `amax`: a slice
/// containing NaN reduces to NaN instead of looking like a normal extremum.
/// `f(a, b)` where one operand is contiguous and the other has stride 0 over the trailing dims `k..` (and any strides
/// before): the trailing block of `run` elements combines with a single value of the broadcast side. `None` for other
/// layouts or runs shorter than 8.
fn run_broadcast_binary<T: Copy + Send + Sync, U: Copy + Default + Send + Sync + 'static>(
    a: &[T],
    la: &Layout,
    b: &[T],
    lb: &Layout,
    f: impl Fn(T, T) -> U + Sync,
) -> Option<Vec<U>> {
    let shape = la.shape();
    if shape != lb.shape() || shape.len() < 2 {
        return None;
    }
    // (contiguous side, broadcast side, whether the broadcast side is the left operand)
    let (big, big_r, small, ls, small_left) = match (la.contiguous_range_in(a.len()), lb.contiguous_range_in(b.len())) {
        (Some(r), None) => (a, r, b, lb, false),
        (None, Some(r)) => (b, r, a, la, true),
        _ => return None,
    };
    let st = ls.strides();
    let mut k = shape.len();
    while k > 0 && st[k - 1] == 0 {
        k -= 1;
    }
    if k == 0 || k == shape.len() {
        return None;
    }
    let run: usize = shape[k..].iter().product();
    let total: usize = shape.iter().product();
    if run < 8 || total == 0 {
        return None;
    }
    let (outer_shape, outer_st, off0) = (&shape[..k], &st[..k], ls.offset() as isize);
    // the broadcast side must stay inside its buffer for every outer index
    let (mut lo, mut hi) = (off0, off0);
    for (&n, &s) in outer_shape.iter().zip(outer_st) {
        let span = (n as isize - 1) * s;
        if span < 0 { lo += span } else { hi += span }
    }
    if lo < 0 || hi as usize >= small.len() {
        return None;
    }
    let src = &big[big_r];
    let mut out: Vec<U> = crate::pool::take::<U>(total).unwrap_or_default();
    if out.len() != total {
        out = vec![U::default(); total];
    }
    let value_at = |r: usize| -> T {
        let (mut rem, mut p) = (r, off0);
        for d in (0..k).rev() {
            p += (rem % outer_shape[d]) as isize * outer_st[d];
            rem /= outer_shape[d];
        }
        small[p as usize]
    };
    let block = |r: usize, o: &mut [U]| {
        let v = value_at(r);
        let x = &src[r * run..(r + 1) * run];
        if small_left {
            for (d, &y) in o.iter_mut().zip(x) {
                *d = f(v, y);
            }
        } else {
            for (d, &y) in o.iter_mut().zip(x) {
                *d = f(y, v);
            }
        }
    };
    #[cfg(feature = "rayon")]
    if cheap_par(total) {
        let rows_per = (CHEAP_CHUNK / run).max(1);
        crate::hot::for_chunks_mut(&mut out, rows_per * run, |ci, blk| blk.chunks_mut(run).enumerate().for_each(|(k, o)| block(ci * rows_per + k, o)));
        return Some(out);
    }
    out.chunks_mut(run).enumerate().for_each(|(r, o)| block(r, o));
    Some(out)
}

/// 64-bit integers reduced exactly (wrapping on overflow, like the reference).
trait ExactInt: Copy + Default + Ord + Send + Sync + 'static {
    const ZERO: Self;
    const ONE: Self;
    fn wadd(self, o: Self) -> Self;
    fn wmul(self, o: Self) -> Self;
    fn store(v: Vec<Self>) -> CpuStorage;
}

impl ExactInt for i64 {
    const ZERO: Self = 0;
    const ONE: Self = 1;
    fn wadd(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    fn wmul(self, o: Self) -> Self {
        self.wrapping_mul(o)
    }
    fn store(v: Vec<Self>) -> CpuStorage {
        CpuStorage::I64(v)
    }
}

impl ExactInt for u64 {
    const ZERO: Self = 0;
    const ONE: Self = 1;
    fn wadd(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    fn wmul(self, o: Self) -> Self {
        self.wrapping_mul(o)
    }
    fn store(v: Vec<Self>) -> CpuStorage {
        CpuStorage::U64(v)
    }
}

/// `op` over the trailing `inner` elements of each of `outer` rows of `v` read through `perm` (kept dims first, reduced
/// dims last): sum / prod wrap, max / min / argmax / argmin compare exactly (argmax / argmin report the first extremum).
/// `None` for a mean (the float path keeps its semantics) and for an empty extremum.
fn int_reduce<T: ExactInt>(
    v: &[T],
    perm: &Layout,
    layout: &Layout,
    leading: bool,
    outer: usize,
    inner: usize,
    op: ReduceOp,
) -> Option<CpuStorage> {
    let extremum = matches!(op, ReduceOp::Max | ReduceOp::Min | ReduceOp::ArgMax | ReduceOp::ArgMin);
    if matches!(op, ReduceOp::Mean) || (extremum && inner == 0) {
        return None;
    }
    if leading && outer > 1 && matches!(op, ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min) {
        // [inner, outer] row-major: fold each row into the column accumulators, columns split across threads (the
        // transposing copy below cost 20x the fold)
        let src = &v[layout.contiguous_range_in(v.len())?];
        let fold = |c0: usize, acc: &mut [T]| {
            let w = acc.len();
            match op {
                ReduceOp::Sum => acc.iter_mut().for_each(|a| *a = T::ZERO),
                ReduceOp::Prod => acc.iter_mut().for_each(|a| *a = T::ONE),
                // an extremum has inner >= 1 (checked above); a sum over zero rows has no first row to read
                _ => acc.copy_from_slice(&src[c0..c0 + w]),
            }
            let start = if extremum { 1 } else { 0 };
            for r in start..inner {
                let row = &src[r * outer + c0..r * outer + c0 + w];
                match op {
                    ReduceOp::Sum => acc.iter_mut().zip(row).for_each(|(a, &x)| *a = a.wadd(x)),
                    ReduceOp::Prod => acc.iter_mut().zip(row).for_each(|(a, &x)| *a = a.wmul(x)),
                    ReduceOp::Max => acc.iter_mut().zip(row).for_each(|(a, &x)| *a = (*a).max(x)),
                    _ => acc.iter_mut().zip(row).for_each(|(a, &x)| *a = (*a).min(x)),
                }
            }
        };
        let mut out = vec![T::ZERO; outer];
        let block = leading_block(outer);
        #[cfg(feature = "rayon")]
        if outer * inner >= 1 << 15 {
            crate::hot::for_chunks_mut(&mut out, block, |b, acc| fold(b * block, acc));
            return Some(T::store(out));
        }
        out.chunks_mut(block).enumerate().for_each(|(b, acc)| fold(b * block, acc));
        return Some(T::store(out));
    }
    let owned: Vec<T>;
    let data: &[T] = match perm.contiguous_range_in(v.len()) {
        Some(r) => &v[r],
        None => {
            owned = strided_map(v, perm, |x| x).unwrap_or_else(|| perm.storage_offsets().map(|i| v[i]).collect());
            &owned
        }
    };
    let row = |o: usize| &data[o * inner..(o + 1) * inner];
    fn rows<U: Copy + Default + Send + Sync>(outer: usize, par: bool, f: impl Fn(usize) -> U + Sync) -> Vec<U> {
        let mut out = vec![U::default(); outer];
        #[cfg(feature = "rayon")]
        if par {
            out.par_iter_mut().enumerate().for_each(|(o, d)| *d = f(o));
            return out;
        }
        let _ = par;
        out.iter_mut().enumerate().for_each(|(o, d)| *d = f(o));
        out
    }
    let par = outer > 1 && outer * inner >= 1 << 15;
    Some(match op {
        ReduceOp::Sum => T::store(rows(outer, par, |o| row(o).iter().fold(T::ZERO, |a, &x| a.wadd(x)))),
        ReduceOp::Prod => T::store(rows(outer, par, |o| row(o).iter().fold(T::ONE, |a, &x| a.wmul(x)))),
        ReduceOp::Max => T::store(rows(outer, par, |o| *row(o).iter().max().unwrap())),
        ReduceOp::Min => T::store(rows(outer, par, |o| *row(o).iter().min().unwrap())),
        ReduceOp::ArgMax | ReduceOp::ArgMin => {
            let max = op == ReduceOp::ArgMax;
            CpuStorage::I64(rows(outer, par, |o| {
                let r = row(o);
                let mut best = 0usize;
                for (k, x) in r.iter().enumerate().skip(1) {
                    if (max && *x > r[best]) || (!max && *x < r[best]) {
                        best = k;
                    }
                }
                best as i64
            }))
        }
        _ => return None,
    })
}

/// A `where` operand: a contiguous slice of the output's length, or one broadcast value.
#[derive(Clone, Copy)]
enum SelSrc<'a, T> {
    Slice(&'a [T]),
    Scalar(T),
}

/// The operand for a contiguous range (`r`) or a broadcast element at offset `o`.
fn sel_src<'a, T: Copy>(v: &'a [T], r: &Option<std::ops::Range<usize>>, o: Option<usize>) -> SelSrc<'a, T> {
    match (r, o) {
        (Some(r), _) => SelSrc::Slice(&v[r.clone()]),
        (None, Some(o)) => SelSrc::Scalar(v[o]),
        _ => unreachable!("a where operand is either contiguous or a broadcast scalar"),
    }
}

/// `out[i] = if cond[i] { a[i] } else { b[i] }` for slice / scalar operands, a straight loop per combination so it
/// vectorizes, into a pooled buffer, in 32K chunks across threads above `CHEAP_PAR_MIN` elements.
fn select_into<T: Copy + Default + Send + Sync + 'static>(cond: &[bool], a: SelSrc<'_, T>, b: SelSrc<'_, T>) -> Vec<T> {
    let n = cond.len();
    let mut out: Vec<T> = crate::pool::take::<T>(n).unwrap_or_default();
    if out.len() != n {
        out = vec![T::default(); n];
    }
    let run = |start: usize, o: &mut [T]| {
        let c = &cond[start..start + o.len()];
        let len = o.len();
        // a branch-free select (a plain `if` stayed a branch, which a random mask mispredicted half the time: 2.4x the
        // reference, 10x at 128K elements)
        match (a, b) {
            (SelSrc::Slice(x), SelSrc::Slice(y)) => {
                for (((o, &c), &x), &y) in o.iter_mut().zip(c).zip(&x[start..start + len]).zip(&y[start..start + len]) {
                    *o = std::hint::select_unpredictable(c, x, y);
                }
            }
            (SelSrc::Slice(x), SelSrc::Scalar(y)) => {
                for ((o, &c), &x) in o.iter_mut().zip(c).zip(&x[start..start + len]) {
                    *o = std::hint::select_unpredictable(c, x, y);
                }
            }
            (SelSrc::Scalar(x), SelSrc::Slice(y)) => {
                for ((o, &c), &y) in o.iter_mut().zip(c).zip(&y[start..start + len]) {
                    *o = std::hint::select_unpredictable(c, x, y);
                }
            }
            (SelSrc::Scalar(x), SelSrc::Scalar(y)) => {
                for (o, &c) in o.iter_mut().zip(c) {
                    *o = std::hint::select_unpredictable(c, x, y);
                }
            }
        }
    };
    #[cfg(feature = "rayon")]
    if cheap_par(n) {
        crate::hot::for_chunks_mut(&mut out[..], CHEAP_CHUNK, |i, o| run(i * CHEAP_CHUNK, o));
        return out;
    }
    run(0, &mut out);
    out
}

/// NaN-propagating max / min of a slice over 16 independent lanes, so the comparisons vectorize (a sequential fold is
/// one long dependency chain the compiler may not reorder). A NaN is sticky in its lane and wins the final combine.
fn lanes_fold<T: NanProp + Copy>(s: &[T], init: T, f: fn(T, T) -> T) -> T {
    let mut acc = [init; 16];
    let mut chunks = s.chunks_exact(16);
    for c in &mut chunks {
        for j in 0..16 {
            acc[j] = f(acc[j], c[j]);
        }
    }
    let mut r = chunks.remainder().iter().copied().fold(init, f);
    for a in acc {
        r = f(r, a);
    }
    r
}

/// `[pre, red, post] -> [pre, post]` max / min (`Ok`, NaN-propagating like the other paths) or argmax / argmin (`Err`, the first
/// extremal position, a NaN counting as extremal) of a contiguous block: each output row is folded down the `red` rows of
/// its slab, 256 columns at a time, slabs and column blocks in parallel when large.
fn extrema_middle<T: NanProp + PartialOrd + Send + Sync>(v: &[T], pre: usize, red: usize, post: usize, op: ReduceOp, neg_inf: T, pos_inf: T) -> std::result::Result<Vec<T>, Vec<i64>> {
    let is_max = matches!(op, ReduceOp::Max | ReduceOp::ArgMax);
    let vals = matches!(op, ReduceOp::Max | ReduceOp::Min);
    if pre * post == 0 {
        return if vals { Ok(Vec::new()) } else { Err(Vec::new()) };
    }
    #[allow(clippy::eq_op)]
    let nan = |x: T| x != x;
    // columns c0..c0 + w of slab p
    let fold_vals = |p: usize, c0: usize, out: &mut [T]| {
        out.fill(if is_max { neg_inf } else { pos_inf });
        // the direction decided outside the loops, so each is one vectorized select chain
        if is_max {
            for r in 0..red {
                let row = &v[(p * red + r) * post + c0..][..out.len()];
                for (a, &x) in out.iter_mut().zip(row) {
                    *a = a.nmax(x);
                }
            }
        } else {
            for r in 0..red {
                let row = &v[(p * red + r) * post + c0..][..out.len()];
                for (a, &x) in out.iter_mut().zip(row) {
                    *a = a.nmin(x);
                }
            }
        }
    };
    let fold_idx = |p: usize, c0: usize, out: &mut [i64]| {
        let mut best = vec![if is_max { neg_inf } else { pos_inf }; out.len()];
        if red > u32::MAX as usize {
            out.fill(0);
            for r in 0..red {
                let row = &v[(p * red + r) * post + c0..][..out.len()];
                for ((b, i), &x) in best.iter_mut().zip(out.iter_mut()).zip(row) {
                    if (if is_max { x > *b } else { x < *b }) || (nan(x) && !nan(*b)) {
                        *b = x;
                        *i = r as i64;
                    }
                }
            }
            return;
        }
        // unconditional selects on 32-bit positions (a conditional store did not vectorize), the direction outside the loops
        let mut pos = vec![0u32; out.len()];
        for r in 0..red {
            let row = &v[(p * red + r) * post + c0..][..out.len()];
            let rr = r as u32;
            if is_max {
                for ((b, i), &x) in best.iter_mut().zip(pos.iter_mut()).zip(row) {
                    let better = (x > *b) | (nan(x) & !nan(*b));
                    *b = if better { x } else { *b };
                    *i = if better { rr } else { *i };
                }
            } else {
                for ((b, i), &x) in best.iter_mut().zip(pos.iter_mut()).zip(row) {
                    let better = (x < *b) | (nan(x) & !nan(*b));
                    *b = if better { x } else { *b };
                    *i = if better { rr } else { *i };
                }
            }
        }
        for (o, &i) in out.iter_mut().zip(&pos) {
            *o = i as i64;
        }
    };
    let parallel = pre * red * post >= 1 << 15 && !crate::hot::in_parallel();
    // runs `f(p, c0, block)` over the output's slabs and column blocks
    fn blocks<U: Send>(out: &mut [U], post: usize, parallel: bool, f: impl Fn(usize, usize, &mut [U]) + Sync + Send) {
        const CB: usize = 256;
        // column blocks that divide the slab width, narrow enough for >= 16 tasks (a [512, 1024] fold was 4 tasks of 256
        // columns: 3x the reference's time), run on the warm workers
        #[cfg(feature = "rayon")]
        if parallel {
            let sizes = [256usize, 128, 64, 32, 16];
            let cb = sizes.iter().copied().find(|&c| post % c == 0 && out.len() / c >= 16).or_else(|| sizes.iter().copied().find(|&c| post % c == 0));
            if let Some(cb) = cb {
                crate::hot::for_chunks_mut(out, cb, |i, oc| {
                    let off = i * cb;
                    f(off / post, off % post, oc)
                });
                return;
            }
        }
        #[cfg(feature = "rayon")]
        if parallel {
            use rayon::prelude::*;
            out.par_chunks_mut(post).enumerate().for_each(|(p, o)| o.par_chunks_mut(CB).enumerate().for_each(|(b, oc)| f(p, b * CB, oc)));
            return;
        }
        let _ = parallel;
        for (p, o) in out.chunks_mut(post).enumerate() {
            for (b, oc) in o.chunks_mut(CB).enumerate() {
                f(p, b * CB, oc);
            }
        }
    }
    #[cfg(feature = "rayon")]
    if vals && parallel && red >= 64 && pre * post <= 1 << 16 {
        // a short output over many rows: the rows split into groups that each fold their contiguous run into a partial
        // result, the partials combined in group order (column blocks read `red` strided 256-byte pieces: the row pitch of a
        // power-of-two width maps them all to the same cache sets)
        let width = pre * post;
        let g = 16usize.min(red / 4).max(1);
        let rg = red.div_ceil(g);
        let init = if is_max { neg_inf } else { pos_inf };
        let mut parts = vec![init; g * width];
        crate::hot::for_chunks_mut(&mut parts, width, |k, part| {
            let (r0, r1) = (k * rg, ((k + 1) * rg).min(red));
            for p in 0..pre {
                let o = &mut part[p * post..(p + 1) * post];
                for r in r0..r1 {
                    let row = &v[(p * red + r) * post..][..post];
                    if is_max {
                        for (a, &x) in o.iter_mut().zip(row) {
                            *a = a.nmax(x);
                        }
                    } else {
                        for (a, &x) in o.iter_mut().zip(row) {
                            *a = a.nmin(x);
                        }
                    }
                }
            }
        });
        let mut out = parts[..width].to_vec();
        for part in parts.chunks(width).skip(1) {
            for (a, &x) in out.iter_mut().zip(part) {
                *a = if is_max { a.nmax(x) } else { a.nmin(x) };
            }
        }
        return Ok(out);
    }
    if vals {
        let mut out = vec![neg_inf; pre * post];
        blocks(&mut out, post, parallel, fold_vals);
        Ok(out)
    } else {
        let mut out = vec![0i64; pre * post];
        blocks(&mut out, post, parallel, fold_idx);
        Err(out)
    }
}

trait NanProp: Copy {
    fn nmax(self, other: Self) -> Self;
    fn nmin(self, other: Self) -> Self;
}

macro_rules! impl_nan_prop {
    ($t:ty) => {
        impl NanProp for $t {
            #[inline]
            fn nmax(self, other: Self) -> Self {
                // two selects (they vectorize): the larger, ties keep `self`; a NaN on either side wins (`other > NaN`
                // is false, so a NaN `self` stays). Same results as the old `>=` / `>` / `self + other` chain.
                let m = if other > self { other } else { self };
                if other.is_nan() { other } else { m }
            }
            #[inline]
            fn nmin(self, other: Self) -> Self {
                let m = if other < self { other } else { self };
                if other.is_nan() { other } else { m }
            }
        }
    };
}
impl_nan_prop!(f32);
impl_nan_prop!(f64);

// `remainder` / `floor_divide` kernels (c10::div_floor_floating and the modulo adjustment), exact per element
// instead of `a - floor(a / b) * b`, which is off by one near exact multiples.
macro_rules! float_division_kernels {
    ($t:ty, $fmod:expr, $remainder:ident, $floor_div:ident) => {
        #[inline]
        fn $remainder(x: $t, y: $t) -> $t {
            let m = $fmod(x, y);
            if m != 0.0 && ((m < 0.0) != (y < 0.0)) { m + y } else { m }
        }

        #[inline]
        fn $floor_div(x: $t, y: $t) -> $t {
            if y == 0.0 {
                return x / y;
            }
            let m = $fmod(x, y);
            let mut div = (x - m) / y;
            if m != 0.0 && ((y < 0.0) != (m < 0.0)) {
                div -= 1.0;
            }
            if div != 0.0 {
                let fl = div.floor();
                if div - fl > 0.5 { fl + 1.0 } else { fl }
            } else {
                (0.0 as $t).copysign(x / y)
            }
        }
    };
}
float_division_kernels!(f32, fmod_f32, remainder_f32, floor_div_f32);
float_division_kernels!(f64, std::ops::Rem::rem, remainder_f64, floor_div_f64);

/// `x % y` (still exact) without the libm `fmodf` call, 5x the reference, when the quotient is below 2^28: there the `f64`
/// quotient of the two `f32` truncates to the true integer part (a non-integer one is at least `2^-24` from an integer,
/// more than the rounding error) and `q * y` is exact in `f64`. Zero, infinite and NaN arguments take `%`.
#[inline]
fn fmod_f32(x: f32, y: f32) -> f32 {
    let (a, b) = (x as f64, y as f64);
    let q = a / b;
    if q.abs() < f64::from(1u32 << 28) && b.abs() < f64::INFINITY {
        ((a - (q as i64) as f64 * b) as f32).copysign(x)
    } else {
        x % y
    }
}

#[inline]
fn int_remainder_i64(x: i64, y: i64) -> i64 {
    let r = x.wrapping_rem(y);
    if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r }
}

#[inline]
fn int_floor_div_i64(x: i64, y: i64) -> i64 {
    let (q, r) = (x.wrapping_div(y), x.wrapping_rem(y));
    if r != 0 && ((r < 0) != (y < 0)) { q - 1 } else { q }
}

#[inline]
fn eval_unary_c128(x: [f64; 2], op: UnaryOp) -> [f64; 2] {
    let (re, im) = (x[0], x[1]);
    match op {
        UnaryOp::Neg => [-re, -im],
        UnaryOp::Square => [re * re - im * im, 2.0 * re * im],
        UnaryOp::Recip => {
            let d = re * re + im * im;
            [re / d, -im / d]
        }
        UnaryOp::Exp => {
            let e = re.exp();
            [e * im.cos(), e * im.sin()]
        }
        UnaryOp::Ln => [re.hypot(im).ln(), im.atan2(re)],
        UnaryOp::Sqrt => {
            let r = re.hypot(im);
            let sr = ((r + re) * 0.5).max(0.0).sqrt();
            let si = ((r - re) * 0.5).max(0.0).sqrt().copysign(im);
            [sr, si]
        }
        UnaryOp::Sin => [re.sin() * im.cosh(), re.cos() * im.sinh()],
        UnaryOp::Cos => [re.cos() * im.cosh(), -re.sin() * im.sinh()],
        UnaryOp::Tanh => {
            let (s, c) = (re.sin() * im.cosh(), re.cos() * im.sinh());
            let (cs, cc) = (re.cos() * im.cosh(), -re.sin() * im.sinh());
            let (sr, si) = (re.sinh() * im.cos(), re.cosh() * im.sin());
            let (cr, ci) = (re.cosh() * im.cos(), re.sinh() * im.sin());
            let _ = (s, c, cs, cc);
            let d = cr * cr + ci * ci;
            [(sr * cr + si * ci) / d, (si * cr - sr * ci) / d]
        }
        UnaryOp::AddScalar(s) => [re + s, im],
        UnaryOp::MulScalar(s) => [re * s, im * s],
        UnaryOp::Sigmoid => {
            // 1 / (1 + exp(-z))
            let e = (-re).exp();
            let (dr, di) = (1.0 + e * (-im).cos(), e * (-im).sin());
            let d = dr * dr + di * di;
            [dr / d, -di / d]
        }
        UnaryOp::Silu => {
            let [sr, si] = eval_unary_c128(x, UnaryOp::Sigmoid);
            [re * sr - im * si, re * si + im * sr]
        }
        UnaryOp::Sign => {
            // sgn: z / |z|, and 0 at 0
            let r = re.hypot(im);
            if r == 0.0 { [0.0, 0.0] } else { [re / r, im / r] }
        }
        UnaryOp::Rsqrt => eval_unary_c128(eval_unary_c128(x, UnaryOp::Sqrt), UnaryOp::Recip),
        UnaryOp::Powf(p) => {
            if re == 0.0 && im == 0.0 {
                return if p == 0.0 { [1.0, 0.0] } else { [0.0, 0.0] };
            }
            let (lr, li) = (re.hypot(im).ln(), im.atan2(re));
            let e = (p * lr).exp();
            [e * (p * li).cos(), e * (p * li).sin()]
        }
        // every other op is refused before evaluation (complex_unary_supported); it used to return z unchanged
        _ => [f64::NAN, f64::NAN],
    }
}

/// Unary ops with a complex definition; the others (relu, floor, clamp, erf, ...) raise on complex input, as in the
/// reference library, instead of returning the input unchanged.
fn complex_unary_supported(op: UnaryOp) -> bool {
    matches!(
        op,
        UnaryOp::Neg
            | UnaryOp::Abs
            | UnaryOp::Sign
            | UnaryOp::Exp
            | UnaryOp::Ln
            | UnaryOp::Sqrt
            | UnaryOp::Rsqrt
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Tanh
            | UnaryOp::Sigmoid
            | UnaryOp::Silu
            | UnaryOp::Square
            | UnaryOp::Recip
            | UnaryOp::Powf(_)
            | UnaryOp::AddScalar(_)
            | UnaryOp::MulScalar(_)
    )
}

#[inline]
fn eval_unary_c64(x: [f32; 2], op: UnaryOp) -> [f32; 2] {
    let [r, i] = eval_unary_c128([x[0] as f64, x[1] as f64], op);
    [r as f32, i as f32]
}

#[inline]
fn eval_bin_c128(a: [f64; 2], b: [f64; 2], op: BinaryOp) -> [f64; 2] {
    match op {
        BinaryOp::Add => [a[0] + b[0], a[1] + b[1]],
        BinaryOp::Sub => [a[0] - b[0], a[1] - b[1]],
        BinaryOp::Mul => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]],
        BinaryOp::Div => {
            let d = b[0] * b[0] + b[1] * b[1];
            [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]
        }
        BinaryOp::Pow => {
            if a[0] == 0.0 && a[1] == 0.0 && b[0] == 0.0 && b[1] == 0.0 {
                return [1.0, 0.0];
            }
            let ln_r = a[0].hypot(a[1]).ln();
            let ln_i = a[1].atan2(a[0]);
            let exp_r = b[0] * ln_r - b[1] * ln_i;
            let exp_i = b[0] * ln_i + b[1] * ln_r;
            let e = exp_r.exp();
            [e * exp_i.cos(), e * exp_i.sin()]
        }
        _ => [f64::NAN, f64::NAN],
    }
}

#[inline]
fn eval_bin_c64(a: [f32; 2], b: [f32; 2], op: BinaryOp) -> [f32; 2] {
    let [r, i] = eval_bin_c128([a[0] as f64, a[1] as f64], [b[0] as f64, b[1] as f64], op);
    [r as f32, i as f32]
}

#[cfg(test)]
mod half_convert_tests {
    use super::*;

    #[test]
    fn half_fast_paths_match_scalar_conversions() {
        let mut xs: Vec<f32> = vec![0.0, -0.0, 1.0, -1.5, 65504.0, 65520.0, 1e6, -1e6, f32::INFINITY, f32::NEG_INFINITY,
                                    6.0e-8, 3.0e-8, 2.9e-8, 6.1e-5, 1.0 / 3.0, 0.1, 2049.0, 2051.0, 1e-40];
        let mut state = 12345u32;
        for _ in 0..70_000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = f32::from_bits(state); // every exponent, overflow to inf and the f16 subnormal range included
            if !x.is_nan() {
                xs.push(x);
            }
        }
        let mut h = vec![f16::ZERO; xs.len()];
        f32_to_f16_slice(&xs, &mut h);
        for (k, (&x, &got)) in xs.iter().zip(&h).enumerate() {
            assert_eq!(got.to_bits(), f16::from_f32(x).to_bits(), "f16 of {x} at {k}");
        }
        let mut back = vec![0.0f32; h.len()];
        f16_to_f32_slice(&h, &mut back);
        for (&a, &b) in h.iter().zip(&back) {
            assert_eq!(a.to_f32().to_bits(), b.to_bits());
        }
        let nan = [f32::NAN; 9];
        let mut hn = vec![f16::ZERO; 9];
        f32_to_f16_slice(&nan, &mut hn);
        assert!(hn.iter().all(|v| v.to_f32().is_nan()));
        let s = CpuStorage::F32(xs.clone());
        let lay = Layout::contiguous(vec![xs.len()]);
        match s.to_dtype(&lay, DType::BF16).unwrap() {
            CpuStorage::BF16(b) => assert!(b.iter().zip(&xs).all(|(v, &x)| v.to_bits() == bf16::from_f32(x).to_bits())),
            _ => panic!("dtype"),
        }
    }
}
