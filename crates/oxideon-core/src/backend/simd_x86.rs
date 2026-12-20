//! Runtime-dispatched x86_64 AVX2 + FMA vector kernels for `f32`.
//!
//! All public functions check `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
//! at runtime and return `false` / `None` on CPUs without AVX2+FMA so callers fall back cleanly.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Vectorized `exp(x)` on 8 `f32` lanes using AVX2 (matching `fast_exp_f32` constants & range).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_ps_avx2(x: __m256) -> __m256 {
    let hi_bound = _mm256_set1_ps(89.0);
    let lo_bound = _mm256_set1_ps(-150.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let c1 = _mm256_set1_ps(0.693_359_4);
    let c2 = _mm256_set1_ps(-2.121_944_4e-4);
    let round = _mm256_set1_ps(12_582_912.0);
    let bias = _mm256_set1_epi32(127);

    // Match `x.max(-150.0).min(89.0)` (clamp finite range; NaN restored at end)
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo_bound), hi_bound);
    // fused multiply-adds shorten the dependent chain (the function is compiled with FMA enabled)
    let n = _mm256_sub_ps(_mm256_fmadd_ps(xc, log2e, round), round);
    let r = _mm256_fnmadd_ps(n, c2, _mm256_fnmadd_ps(n, c1, xc));

    // Estrin form of the degree-5 polynomial (a shorter dependency chain than Horner, same coefficients)
    let r2 = _mm256_mul_ps(r, r);
    let r4 = _mm256_mul_ps(r2, r2);
    let e0 = _mm256_fmadd_ps(_mm256_set1_ps(1.666_666_5e-1), r, _mm256_set1_ps(5.0e-1));
    let e1 = _mm256_fmadd_ps(_mm256_set1_ps(8.333_452e-3), r, _mm256_set1_ps(4.166_579_6e-2));
    let e2 = _mm256_fmadd_ps(_mm256_set1_ps(1.987_569_1e-4), r, _mm256_set1_ps(1.398_2e-3));
    let p = _mm256_fmadd_ps(e2, r4, _mm256_fmadd_ps(e1, r2, e0));
    // 1 + r + r^2 p with a single final rounding: `1 + r` is split into its rounded sum and the exact residual (|r| < 1) instead
    // of letting the rounding of `1 + r` add half an ulp to the result
    let one = _mm256_set1_ps(1.0);
    let s1 = _mm256_add_ps(r, one);
    let resid = _mm256_sub_ps(r, _mm256_sub_ps(s1, one));
    let y = _mm256_add_ps(s1, _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, resid));

    let ni = _mm256_cvttps_epi32(n);
    let n1 = _mm256_srai_epi32(ni, 1);
    let n2 = _mm256_sub_epi32(ni, n1);
    let s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
    let s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));
    let out = _mm256_mul_ps(_mm256_mul_ps(y, s1), s2);

    let isnan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    _mm256_blendv_ps(out, x, isnan)
}

/// [`exp_ps_avx2`] for arguments that are never positive (the gelu tail exponent `poly - z^2`): no upper clamp, and no NaN restore, so
/// a NaN argument gives a finite value here and the caller must let the NaN come from elsewhere (`x * cdf` does). Zero below -80
/// (`e^-80` = 1.8e-35, so the gelu products after it stay normal floats): a subnormal lane costs a microcode assist in every later
/// operation on it, the matrix product of a backward included (`gelu(linear(x))` forward and backward 5x slower than with zeros),
/// and the reference library returns zero there too.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_nonpos_ps_avx2(x: __m256) -> __m256 {
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let c1 = _mm256_set1_ps(0.693_359_4);
    let c2 = _mm256_set1_ps(-2.121_944_4e-4);
    let round = _mm256_set1_ps(12_582_912.0);
    let bias = _mm256_set1_epi32(127);
    let keep = _mm256_cmp_ps(x, _mm256_set1_ps(-80.0), _CMP_GE_OQ);
    let xc = _mm256_max_ps(x, _mm256_set1_ps(-80.0));
    let n = _mm256_sub_ps(_mm256_fmadd_ps(xc, log2e, round), round);
    let r = _mm256_fnmadd_ps(n, c2, _mm256_fnmadd_ps(n, c1, xc));
    let r2 = _mm256_mul_ps(r, r);
    let r4 = _mm256_mul_ps(r2, r2);
    let e0 = _mm256_fmadd_ps(_mm256_set1_ps(1.666_666_5e-1), r, _mm256_set1_ps(5.0e-1));
    let e1 = _mm256_fmadd_ps(_mm256_set1_ps(8.333_452e-3), r, _mm256_set1_ps(4.166_579_6e-2));
    let e2 = _mm256_fmadd_ps(_mm256_set1_ps(1.987_569_1e-4), r, _mm256_set1_ps(1.398_2e-3));
    let p = _mm256_fmadd_ps(e2, r4, _mm256_fmadd_ps(e1, r2, e0));
    let one = _mm256_set1_ps(1.0);
    let s1 = _mm256_add_ps(r, one);
    let resid = _mm256_sub_ps(r, _mm256_sub_ps(s1, one));
    let y = _mm256_add_ps(s1, _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, resid));
    let ni = _mm256_cvttps_epi32(n);
    let n1 = _mm256_srai_epi32(ni, 1);
    let n2 = _mm256_sub_epi32(ni, n1);
    let sc1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
    let sc2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));
    _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(y, sc1), sc2), keep)
}

/// `e^x` as an unevaluated sum `hi + lo` of two `f32` lanes (`hi` is the correctly rounded value up to the last bit, `lo` what the
/// rounding left behind), for callers that divide or subtract it and would otherwise add its half-ulp error to their own. Valid
/// where the result is a normal number (`-87 < x < 88`); outside it `lo` is meaningless.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[cfg_attr(not(test), allow(dead_code))] // the kernels now use `exp_hilo_tab_ps_avx2`; this one stays as the tested reference
unsafe fn exp_hilo_ps_avx2(x: __m256) -> (__m256, __m256) {
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let c1 = _mm256_set1_ps(0.693_359_4);
    let c2 = _mm256_set1_ps(-2.121_944_4e-4);
    let round = _mm256_set1_ps(12_582_912.0);
    let bias = _mm256_set1_epi32(127);
    let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
    let n = _mm256_sub_ps(_mm256_fmadd_ps(xc, log2e, round), round);
    // r = rh + rl: the reduced argument as a pair, so the reduction itself adds no rounding error
    let r1 = _mm256_fnmadd_ps(n, c1, xc);
    let rh = _mm256_fnmadd_ps(n, c2, r1);
    let rl = _mm256_fnmadd_ps(n, c2, _mm256_sub_ps(r1, rh)); // exact: (r1 - rh) - n*c2
    // e^rh = 1 + rh + rh^2/2 + rh^3 * q(rh); the leading terms are kept as exact pairs, only the (small) rh^3 term is rounded
    let mut q = _mm256_set1_ps(1.989_925_4e-4);
    q = _mm256_fmadd_ps(q, rh, _mm256_set1_ps(1.392_615_1e-3));
    q = _mm256_fmadd_ps(q, rh, _mm256_set1_ps(8.333_301e-3));
    q = _mm256_fmadd_ps(q, rh, _mm256_set1_ps(4.166_655_6e-2));
    q = _mm256_fmadd_ps(q, rh, _mm256_set1_ps(1.666_666_7e-1));
    let one = _mm256_set1_ps(1.0);
    let r2h = _mm256_mul_ps(rh, rh);
    let r2l = _mm256_fmsub_ps(rh, rh, r2h);
    let half = _mm256_set1_ps(0.5);
    let s1 = _mm256_add_ps(rh, one);
    let e1 = _mm256_sub_ps(rh, _mm256_sub_ps(s1, one)); // exact: s1 + e1 == 1 + rh (the rounding error of the sum; |1| >= |rh|)
    let h2 = _mm256_mul_ps(half, r2h);
    let y1 = _mm256_add_ps(s1, h2);
    let e2 = _mm256_sub_ps(h2, _mm256_sub_ps(y1, s1)); // Fast2Sum: |s1| >= |h2|
    let c3 = _mm256_mul_ps(_mm256_mul_ps(r2h, rh), q);
    // everything below the f32 grid of y1: rounding of s1 and h2, the low half of rh^2/2, the low part of r, and the cubic term
    let small = _mm256_add_ps(
        _mm256_add_ps(_mm256_add_ps(e1, e2), _mm256_fmadd_ps(half, r2l, _mm256_mul_ps(rl, s1))),
        c3,
    );
    let y = _mm256_add_ps(y1, small);
    let ylo = _mm256_add_ps(_mm256_sub_ps(y1, y), small); // Fast2Sum: |y1| >= |small|
    let ni = _mm256_cvttps_epi32(n);
    let n1 = _mm256_srai_epi32(ni, 1);
    let n2 = _mm256_sub_epi32(ni, n1);
    let sc1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
    let sc2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));
    (_mm256_mul_ps(_mm256_mul_ps(y, sc1), sc2), _mm256_mul_ps(_mm256_mul_ps(ylo, sc1), sc2))
}

/// `2^(j/8)` for `j = 0..8` as float32 pairs `hi + lo` (the low halves carry the rest of the f64 value).
#[cfg(target_arch = "x86_64")]
const EXP2_EIGHTHS_HI: [f32; 8] = [1.0, 1.0905077, 1.1892071, 1.2968396, std::f32::consts::SQRT_2, 1.5422108, 1.6817929, 1.8340081];
#[cfg(target_arch = "x86_64")]
const EXP2_EIGHTHS_LO: [f32; 8] = [0.0, -1.307754e-08, 3.7976353e-08, -4.0189995e-08, 2.4203235e-08, 8.070905e-09, -2.4755327e-08, -1.1239278e-08];

/// The `(hi, lo)` exponential of [`exp_hilo_ps_avx2`] with about a third fewer instructions and a tenth of its error, for `x` in
/// `[-87, 88]` (callers clamp): `x = (8k + j) ln2/8 + r` with `|r| <= ln2/16`, `2^(j/8)` from an in-register table (one permute
/// each for the high and low halves), and `e^r = 1 + rh + q` where `rh` is exact and only the small `q` (|q| < 0.001) is a
/// rounded polynomial. One power-of-two scale covers the range. `hi + lo` is within about 0.003 ulp of `e^x` (above about
/// `-83`, where `lo` is still a normal float).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_hilo_tab_ps_avx2(x: __m256) -> (__m256, __m256) {
    let round = _mm256_set1_ps(12_582_912.0);
    let nf = _mm256_sub_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(8.0 * std::f32::consts::LOG2_E), round), round);
    // r = x - n ln2/8 as rh + rl with ln2 = c1 + c2 + c3 (Cody-Waite): c1 (9 significant bits) and c2 (12) times n (|n| < 1100)
    // are exact and so are both subtractions (the results are small multiples of ulp(x)); only the last, tiny n c3 (< 3e-7) is
    // rounded, so `r2 - rh` is exact up to ulp(n c3) and rl recovers the rounding error of rh. (A full-width c2 left that
    // difference as large as 0.03 and its rounding cost 0.016 ulp near x = -80.)
    let r1 = _mm256_fnmadd_ps(nf, _mm256_set1_ps(0.693_359_4 / 8.0), x);
    let r2 = _mm256_fnmadd_ps(nf, _mm256_set1_ps(-2.121_925_4e-4 / 8.0), r1);
    let c3 = _mm256_set1_ps(-1.904_654_2e-9 / 8.0);
    let rh = _mm256_fnmadd_ps(nf, c3, r2);
    let rl = _mm256_fnmadd_ps(nf, c3, _mm256_sub_ps(r2, rh));
    let ni = _mm256_cvtps_epi32(nf);
    let j = _mm256_and_si256(ni, _mm256_set1_epi32(7));
    let k = _mm256_srai_epi32(ni, 3);
    let th = _mm256_permutevar8x32_ps(unsafe { _mm256_loadu_ps(EXP2_EIGHTHS_HI.as_ptr()) }, j);
    let tl = _mm256_permutevar8x32_ps(unsafe { _mm256_loadu_ps(EXP2_EIGHTHS_LO.as_ptr()) }, j);
    // q = rl + rh^2 (1/2 + rh/6 + rh^2/24 + rh^3/120): truncation below 1e-11
    let mut p = _mm256_fmadd_ps(_mm256_set1_ps(1.0 / 120.0), rh, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, rh, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, rh, _mm256_set1_ps(0.5));
    let q = _mm256_fmadd_ps(_mm256_mul_ps(rh, rh), p, rl);
    // (th + tl)(1 + rh + q): the leading th (1 + rh) is rounded once and its rounding error recovered by an FMA (th - hi is exact,
    // the two are within 5% of each other); the rest is below 0.2% of the result, so its own rounding is about 2^-33 of it
    let hi = _mm256_fmadd_ps(th, rh, th);
    let e1 = _mm256_fmadd_ps(th, rh, _mm256_sub_ps(th, hi));
    let lo = _mm256_fmadd_ps(th, q, _mm256_add_ps(_mm256_fmadd_ps(tl, rh, tl), e1));
    // renormalised (Fast2Sum, |hi| >= |lo|): the consumers correct a quotient to first order in lo / hi
    let h2 = _mm256_add_ps(hi, lo);
    let lo = _mm256_add_ps(_mm256_sub_ps(hi, h2), lo);
    let hi = h2;
    let sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    (_mm256_mul_ps(hi, sc), _mm256_mul_ps(lo, sc))
}

/// `num / (1 + e)` for `e = eh + el` and a numerator `num` (itself exact), as `(q, corr)` with `q + corr` correct to well below a
/// half-ulp: one quotient, then a correction from the exact residual that also carries the rounding error of `1 + eh` and `el`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn div_one_plus_hilo(num: __m256, eh: __m256, el: __m256) -> (__m256, __m256) {
    let one = _mm256_set1_ps(1.0);
    let d = _mm256_add_ps(one, eh);
    let d_lo = _mm256_add_ps(_mm256_sub_ps(eh, _mm256_sub_ps(d, one)), el); // 1 + eh + el = d + d_lo
    let inv = _mm256_div_ps(one, d);
    let q0 = _mm256_mul_ps(num, inv);
    let resid = _mm256_fnmadd_ps(q0, d_lo, _mm256_fnmadd_ps(q0, d, num)); // num - q0 * (d + d_lo)
    (q0, _mm256_mul_ps(resid, inv))
}

/// sigmoid as `(hi, lo)` with `hi` the nearest `f32` to `hi + lo` (about 0.5 ulp from the true value in the worst case).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sigmoid_hilo_ps_avx2(x: __m256) -> (__m256, __m256) {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let neg_abs = _mm256_xor_ps(_mm256_and_ps(x, abs_mask), _mm256_set1_ps(-0.0));
    let (eh0, el0) = unsafe { exp_hilo_tab_ps_avx2(_mm256_max_ps(neg_abs, _mm256_set1_ps(-87.0))) };
    // below -87 the exponential is subnormal: zero instead, as in the reference library (whose `1 / (1 + e^-x)` overflows to it). A
    // subnormal sigmoid made `silu` subnormal too, and every later operation on such a lane a microcode assist.
    let deep = _mm256_cmp_ps(neg_abs, _mm256_set1_ps(-87.0), _CMP_LT_OQ);
    let (eh, el) = (_mm256_andnot_ps(deep, eh0), _mm256_andnot_ps(deep, el0));
    let one = _mm256_set1_ps(1.0);
    // x >= 0: 1 / (1 + e^-x); x < 0: e^x / (1 + e^x) with the numerator e = eh + el carried as two terms
    let is_neg = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    let (q0, c0) = unsafe { div_one_plus_hilo(_mm256_blendv_ps(one, eh, is_neg), eh, el) };
    // the low half of a negative-side numerator: el / (1 + e), to first order el * inv
    let inv = _mm256_div_ps(one, _mm256_add_ps(one, eh));
    let c = _mm256_add_ps(c0, _mm256_and_ps(_mm256_mul_ps(el, inv), is_neg));
    let hi = _mm256_add_ps(q0, c);
    let lo = _mm256_add_ps(_mm256_sub_ps(q0, hi), c);
    (hi, lo)
}

/// Vectorized standard normal CDF `0.5 * erfc(-x / sqrt(2))` on 8 `f32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn norm_cdf_ps_avx2(x: __m256) -> __m256 {
    let neg_inv_sqrt2 = _mm256_set1_ps(-std::f32::consts::FRAC_1_SQRT_2);
    let u = _mm256_mul_ps(x, neg_inv_sqrt2);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let z = _mm256_and_ps(u, abs_mask);

    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let t = _mm256_div_ps(one, _mm256_fmadd_ps(half, z, one));

    // degree-9 polynomial in t, Estrin form: the same coefficients as a Horner chain, but a dependency chain of about half the length
    let t2 = _mm256_mul_ps(t, t);
    let t4 = _mm256_mul_ps(t2, t2);
    let t8 = _mm256_mul_ps(t4, t4);
    let pair = |hi: f32, lo: f32| _mm256_fmadd_ps(_mm256_set1_ps(hi), t, _mm256_set1_ps(lo));
    let q0 = pair(1.000_023_7, -1.265_512_2);
    let q1 = pair(0.096_784_18, 0.374_091_96);
    let q2 = pair(0.278_868_07, -0.186_288_06);
    let q3 = pair(1.488_515_9, -1.135_204);
    let q4 = pair(0.170_872_77, -0.822_152_26);
    let r0 = _mm256_fmadd_ps(q1, t2, q0);
    let r1 = _mm256_fmadd_ps(q3, t2, q2);
    let poly = _mm256_fmadd_ps(q4, t8, _mm256_fmadd_ps(r1, t4, r0));

    let arg = _mm256_fnmadd_ps(z, z, poly);
    // the cdf is half of erfc: the 0.5 goes into the factor `t` (a power-of-two scaling, so exact) that is ready long before the exponential
    let h = _mm256_mul_ps(_mm256_mul_ps(half, t), unsafe { exp_nonpos_ps_avx2(arg) });
    let u_neg = _mm256_cmp_ps(u, _mm256_setzero_ps(), _CMP_LT_OQ);
    _mm256_blendv_ps(h, _mm256_sub_ps(one, h), u_neg)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let r = unsafe { exp_ps_avx2(v) };
        unsafe { _mm256_storeu_ps(dp.add(i), r) };
        i += 8;
    }
    while i < n {
        unsafe { *dp.add(i) = super::cpu::fast_exp_f32(*sp.add(i)) };
        i += 1;
    }
}

/// Standard normal CDF for `PrecisionMode::Fastest`: the five-term Abramowitz-Stegun erfc (absolute error about 1.5e-7) instead of the
/// degree-9 fit with relative accuracy in the tails.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn norm_cdf_fast_ps_avx2(x: __m256) -> __m256 {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let u = _mm256_mul_ps(x, _mm256_set1_ps(-std::f32::consts::FRAC_1_SQRT_2));
    let z = _mm256_and_ps(u, abs_mask);
    let one = _mm256_set1_ps(1.0);
    let t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.327_591_1), z, one));
    let mut p = _mm256_set1_ps(1.061_405_4);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453_152));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421_413_8));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284_496_74));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254_829_6));
    let e = unsafe { exp_nonpos_ps_avx2(_mm256_xor_ps(_mm256_mul_ps(z, z), _mm256_set1_ps(-0.0))) };
    let erfc_abs = _mm256_mul_ps(_mm256_mul_ps(p, t), e);
    let neg = _mm256_sub_ps(_mm256_set1_ps(2.0), erfc_abs);
    let erfc = _mm256_blendv_ps(erfc_abs, neg, _mm256_cmp_ps(u, _mm256_setzero_ps(), _CMP_LT_OQ));
    _mm256_mul_ps(_mm256_set1_ps(0.5), erfc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_fast_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0usize;
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    while i + 16 <= n {
        let (x0, x1) = unsafe { (_mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(sp.add(i + 8))) };
        let (c0, c1) = unsafe { (norm_cdf_fast_ps_avx2(x0), norm_cdf_fast_ps_avx2(x1)) };
        unsafe {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(x0, c0));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(x1, c1));
        }
        i += 16;
    }
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(x, norm_cdf_fast_ps_avx2(x))) };
        i += 8;
    }
    while i < n {
        let x = unsafe { *sp.add(i) };
        unsafe { *dp.add(i) = x * super::cpu::fast_norm_cdf_f32(x) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 16 <= n {
        let (x0, x1) = unsafe { (_mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(sp.add(i + 8))) };
        let (c0, c1) = unsafe { (norm_cdf_ps_avx2(x0), norm_cdf_ps_avx2(x1)) };
        unsafe {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(x0, c0));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(x1, c1));
        }
        i += 16;
    }
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let cdf = unsafe { norm_cdf_ps_avx2(x) };
        let r = _mm256_mul_ps(x, cdf);
        unsafe { _mm256_storeu_ps(dp.add(i), r) };
        i += 8;
    }
    while i < n {
        let x = unsafe { *sp.add(i) };
        unsafe { *dp.add(i) = x * super::cpu::fast_norm_cdf_f32(x) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_backward_f32_avx2_impl(g: &[f32], x: &[f32], dst: &mut [f32]) {
    let n = x.len();
    let mut i = 0usize;
    let gp = g.as_ptr();
    let xp = x.as_ptr();
    let dp = dst.as_mut_ptr();
    let neg_half = _mm256_set1_ps(-0.5);
    let inv_sqrt2pi = _mm256_set1_ps(0.398_942_3);
    while i + 8 <= n {
        let gv = unsafe { _mm256_loadu_ps(gp.add(i)) };
        let xv = unsafe { _mm256_loadu_ps(xp.add(i)) };
        let cdf = unsafe { norm_cdf_ps_avx2(xv) };
        let x2 = _mm256_mul_ps(xv, xv);
        let pdf = _mm256_mul_ps(unsafe { exp_nonpos_ps_avx2(_mm256_mul_ps(neg_half, x2)) }, inv_sqrt2pi);
        let deriv = _mm256_fmadd_ps(xv, pdf, cdf);
        let out = _mm256_mul_ps(gv, deriv);
        unsafe { _mm256_storeu_ps(dp.add(i), out) };
        i += 8;
    }
    while i < n {
        let xv = unsafe { *xp.add(i) };
        let gv = unsafe { *gp.add(i) };
        let cdf = super::cpu::fast_norm_cdf_f32(xv);
        let pdf = super::cpu::exp_nonpos_ftz_f32(-0.5 * xv * xv) * 0.398_942_3;
        unsafe { *dp.add(i) = gv * (cdf + xv * pdf) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hmax256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehdup_ps(m128);
    let m64 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_movehl_ps(m64, m64);
    _mm_cvtss_f32(_mm_max_ss(m64, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_f32_avx2_impl(src: &[f32]) -> f32 {
    let n = src.len();
    let sp = src.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    while i + 32 <= n {
        acc0 = _mm256_add_ps(acc0, unsafe { _mm256_loadu_ps(sp.add(i)) });
        acc1 = _mm256_add_ps(acc1, unsafe { _mm256_loadu_ps(sp.add(i + 8)) });
        acc2 = _mm256_add_ps(acc2, unsafe { _mm256_loadu_ps(sp.add(i + 16)) });
        acc3 = _mm256_add_ps(acc3, unsafe { _mm256_loadu_ps(sp.add(i + 24)) });
        i += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        acc0 = _mm256_add_ps(acc0, unsafe { _mm256_loadu_ps(sp.add(i)) });
        i += 8;
    }
    let mut total = unsafe { hsum256_ps(acc0) };
    while i < n {
        total += unsafe { *sp.add(i) };
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_row_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();

    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        vmax = _mm256_max_ps(vmax, unsafe { _mm256_loadu_ps(sp.add(i)) });
        i += 8;
    }
    let mut m = unsafe { hmax256_ps(vmax) };
    while i < n {
        let x = unsafe { *sp.add(i) };
        if x > m {
            m = x;
        }
        i += 1;
    }

    let vm = _mm256_set1_ps(m);
    let mut vsum = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        // x - m rounds; its exact rounding error (TwoSum) scales the result: exp(x - m) = exp(d) (1 + err). Without it the
        // relative error of a probability grows with |x - m| (about |x - m| half-ulps, i.e. dozens for logits spread over 100)
        let d = _mm256_sub_ps(x, vm);
        let bb = _mm256_sub_ps(d, x);
        let err = _mm256_add_ps(_mm256_sub_ps(x, _mm256_sub_ps(d, bb)), _mm256_sub_ps(_mm256_setzero_ps(), _mm256_add_ps(vm, bb)));
        let e0 = unsafe { exp_ps_avx2(d) };
        let e = _mm256_fmadd_ps(e0, err, e0);
        unsafe { _mm256_storeu_ps(dp.add(i), e) };
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(vsum) };
    while i < n {
        let e = super::cpu::fast_exp_f32(unsafe { *sp.add(i) } - m);
        unsafe { *dp.add(i) = e };
        sum += e;
        i += 1;
    }

    let inv = 1.0f32 / sum;
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let e = unsafe { _mm256_loadu_ps(dp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(e, vinv)) };
        i += 8;
    }
    while i < n {
        unsafe { *dp.add(i) *= inv };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_row_f32_avx2_impl(src: &[f32], w: &[f32], b: &[f32], dst: &mut [f32], eps: f32) {
    let n = src.len();
    let sp = src.as_ptr();
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();

    // the mean as hi + lo (accumulated in f64): centring a row such as 1000 + noise would otherwise lose the noise
    let (hi, lo) = super::cpu::center_split(src);
    let (vhi, vlo) = (_mm256_set1_ps(hi), _mm256_set1_ps(lo));

    let mut vvar0 = _mm256_setzero_ps();
    let mut vvar1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_sub_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(sp.add(i)) }, vhi), vlo);
        let d1 = _mm256_sub_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(sp.add(i + 8)) }, vhi), vlo);
        vvar0 = _mm256_fmadd_ps(d0, d0, vvar0);
        vvar1 = _mm256_fmadd_ps(d1, d1, vvar1);
        i += 16;
    }
    vvar0 = _mm256_add_ps(vvar0, vvar1);
    while i + 8 <= n {
        let d0 = _mm256_sub_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(sp.add(i)) }, vhi), vlo);
        vvar0 = _mm256_fmadd_ps(d0, d0, vvar0);
        i += 8;
    }
    let mut var_sum = unsafe { hsum256_ps(vvar0) };
    while i < n {
        let d = (unsafe { *sp.add(i) } - hi) - lo;
        var_sum += d * d;
        i += 1;
    }

    let inv_std = 1.0f32 / (var_sum / (n as f32) + eps).sqrt();
    let vinv = _mm256_set1_ps(inv_std);
    i = 0;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let wv = unsafe { _mm256_loadu_ps(wp.add(i)) };
        let bv = unsafe { _mm256_loadu_ps(bp.add(i)) };
        let xhat = _mm256_mul_ps(_mm256_sub_ps(_mm256_sub_ps(x, vhi), vlo), vinv);
        let out = _mm256_fmadd_ps(xhat, wv, bv);
        unsafe { _mm256_storeu_ps(dp.add(i), out) };
        i += 8;
    }
    while i < n {
        let x = unsafe { *sp.add(i) };
        let wv = unsafe { *wp.add(i) };
        let bv = unsafe { *bp.add(i) };
        unsafe { *dp.add(i) = ((x - hi) - lo) * inv_std * wv + bv };
        i += 1;
    }
}

pub fn exp_f32_slice(src: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { exp_f32_avx2_impl(src, dst) };
        return true;
    }
    #[cfg(target_arch = "aarch64")]
    {
        return super::simd_arm::exp_f32_slice(src, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// GELU forward; `fast` selects the cheaper five-term erfc used by `PrecisionMode::Fastest` (the caller reads the mode once per tensor).
pub fn gelu_f32_slice(src: &[f32], dst: &mut [f32], fast: bool) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        if fast {
            unsafe { gelu_fast_f32_avx2_impl(src, dst) };
        } else {
            unsafe { gelu_f32_avx2_impl(src, dst) };
        }
        return true;
    }
    false
}

pub fn gelu_backward_f32_slice(g: &[f32], x: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(g.len(), x.len());
    debug_assert_eq!(x.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { gelu_backward_f32_avx2_impl(g, x, dst) };
        return true;
    }
    false
}

pub fn sum_f32_slice(src: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return Some(unsafe { sum_f32_avx2_impl(src) });
    }
    #[cfg(target_arch = "aarch64")]
    {
        return super::simd_arm::sum_f32_slice(src);
    }
    #[cfg(not(target_arch = "aarch64"))]
    None
}

pub fn softmax_row_f32(src: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { softmax_row_f32_avx2_impl(src, dst) };
        return true;
    }
    false
}

pub fn layer_norm_row_f32(src: &[f32], w: &[f32], b: &[f32], dst: &mut [f32], eps: f32) -> bool {
    debug_assert_eq!(src.len(), w.len());
    debug_assert_eq!(src.len(), b.len());
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { layer_norm_row_f32_avx2_impl(src, w, b, dst, eps) };
        return true;
    }
    false
}

/// The lanes `i` of an 8-wide load at input column `c + i` (`c` may be negative) that fall inside a row of `w` columns.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
fn conv_row_mask(c: isize, w: usize) -> __m256i {
    let idx = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(c as i32));
    _mm256_and_si256(_mm256_cmpgt_epi32(idx, _mm256_set1_epi32(-1)), _mm256_cmpgt_epi32(_mm256_set1_epi32(w as i32), idx))
}

/// Four output channels of one image of a stride-1, dilation-1 convolution (`src`: `[c_in, h, w]`, `w_block`:
/// `[4, c_in, kh, kw]`, `out_block`: `[4, out_h, out_w]`). Every output is one FMA chain: the bias, then the taps in (channel,
/// row, column) order. Each output row is cut into column chunks: 24 or 16 columns with plain loads where the whole window
/// lies inside the input row, 16 columns with masked loads (lanes outside the row read as zero) and masked stores elsewhere;
/// kernel rows above or below the input are skipped. (The border columns used to be scalar: with a 5 x 5 kernel on 32
/// columns that was a quarter of the columns at about ten times the cost each, and most of the layer's time.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_oc_block4_s1d1_avx2_impl(
    src: &[f32],
    w_block: &[f32],
    b_block: [f32; 4],
    out_block: &mut [f32],
    c_in: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    ph: usize,
    pw: usize,
    out_h: usize,
    out_w: usize,
) {
    let (l, hw, khw) = (out_h * out_w, h * w, kh * kw);
    let kdim = c_in * khw;
    assert!(kh > 0 && kw > 0 && src.len() >= c_in * hw && w_block.len() >= 4 * kdim && out_block.len() >= 4 * l);
    // stride-1 windows start at most `ph` / `pw` before the input and end at most that far after it; the masks count columns
    // in i32
    assert!(out_h + kh <= h + 2 * ph + 1 && out_w + kw <= w + 2 * pw + 1 && w + 2 * pw + 32 < i32::MAX as usize);
    const MAXK: usize = 32; // kernel widths whose load masks are computed once per chunk (wider ones per tap)
    let (sp, op) = (src.as_ptr(), out_block.as_mut_ptr());
    let wk: [*const f32; 4] = std::array::from_fn(|k| w_block.as_ptr().wrapping_add(k * kdim));
    // (no closure around the intrinsics: a closure does not get the function's target features)
    let vb = [_mm256_set1_ps(b_block[0]), _mm256_set1_ps(b_block[1]), _mm256_set1_ps(b_block[2]), _mm256_set1_ps(b_block[3])];
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    // the columns whose whole window lies inside the input row: [pw, ow_safe_hi)
    let ow_safe_hi = (w + pw).saturating_sub(kw - 1).min(out_w);
    let mut masks = [[_mm256_setzero_si256(); 2]; MAXK];
    // SAFETY (whole body): taps `kr + s < kdim` of the four filter rows are inside `w_block`; input rows `oh + r - ph` are in
    // [0, h) (r_lo..r_hi); the plain loads read columns `ow - pw + s + j <= ow_safe_hi - pw + kw - 2 < w` of their row and the
    // masked ones only lanes inside [0, w) (`conv_row_mask`); plain stores write columns below `ow_safe_hi <= out_w` and the
    // others are masked to `out_w`. All checked against the slice lengths above.
    unsafe {
        for oh in 0..out_h {
            // kernel rows whose input row exists: 0 <= oh + r - ph < h
            let (r_lo, r_hi) = (ph.saturating_sub(oh).min(kh), (h + ph).saturating_sub(oh).min(kh));
            let row_off = oh * out_w;
            let mut ow = 0;
            while ow < out_w {
                if ow >= pw && ow + 24 <= ow_safe_hi {
                    let mut a = [[vb[0]; 3], [vb[1]; 3], [vb[2]; 3], [vb[3]; 3]];
                    for ic in 0..c_in {
                        for r in r_lo..r_hi {
                            let x = sp.add(ic * hw + (oh + r - ph) * w + ow - pw);
                            let kr = ic * khw + r * kw;
                            for s in 0..kw {
                                let xs = [_mm256_loadu_ps(x.add(s)), _mm256_loadu_ps(x.add(s + 8)), _mm256_loadu_ps(x.add(s + 16))];
                                for (ak, wp) in a.iter_mut().zip(&wk) {
                                    let wv = _mm256_broadcast_ss(&*wp.add(kr + s));
                                    for (acc, xv) in ak.iter_mut().zip(&xs) {
                                        *acc = _mm256_fmadd_ps(*xv, wv, *acc);
                                    }
                                }
                            }
                        }
                    }
                    for (k, ak) in a.iter().enumerate() {
                        let d = op.add(k * l + row_off + ow);
                        for (j, v) in ak.iter().enumerate() {
                            _mm256_storeu_ps(d.add(8 * j), *v);
                        }
                    }
                    ow += 24;
                    continue;
                }
                // 16 columns, 8 accumulators: enough independent chains to keep both FMA units busy
                let mut a = [[vb[0]; 2], [vb[1]; 2], [vb[2]; 2], [vb[3]; 2]];
                if ow >= pw && ow + 16 <= ow_safe_hi {
                    for ic in 0..c_in {
                        for r in r_lo..r_hi {
                            let x = sp.add(ic * hw + (oh + r - ph) * w + ow - pw);
                            let kr = ic * khw + r * kw;
                            for s in 0..kw {
                                let xs = [_mm256_loadu_ps(x.add(s)), _mm256_loadu_ps(x.add(s + 8))];
                                for (ak, wp) in a.iter_mut().zip(&wk) {
                                    let wv = _mm256_broadcast_ss(&*wp.add(kr + s));
                                    for (acc, xv) in ak.iter_mut().zip(&xs) {
                                        *acc = _mm256_fmadd_ps(*xv, wv, *acc);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let c0 = ow as isize - pw as isize; // input column of tap 0, lane 0
                    for (s, m) in masks.iter_mut().enumerate().take(kw.min(MAXK)) {
                        *m = [conv_row_mask(c0 + s as isize, w), conv_row_mask(c0 + s as isize + 8, w)];
                    }
                    for ic in 0..c_in {
                        for r in r_lo..r_hi {
                            let x = sp.add(ic * hw + (oh + r - ph) * w);
                            let kr = ic * khw + r * kw;
                            for s in 0..kw {
                                let c = c0 + s as isize;
                                let m = if s < MAXK { masks[s] } else { [conv_row_mask(c, w), conv_row_mask(c + 8, w)] };
                                let xs = [_mm256_maskload_ps(x.wrapping_offset(c), m[0]), _mm256_maskload_ps(x.wrapping_offset(c + 8), m[1])];
                                for (ak, wp) in a.iter_mut().zip(&wk) {
                                    let wv = _mm256_broadcast_ss(&*wp.add(kr + s));
                                    for (acc, xv) in ak.iter_mut().zip(&xs) {
                                        *acc = _mm256_fmadd_ps(*xv, wv, *acc);
                                    }
                                }
                            }
                        }
                    }
                }
                let left = out_w - ow;
                for (k, ak) in a.iter().enumerate() {
                    let d = op.add(k * l + row_off + ow);
                    for (j, v) in ak.iter().enumerate() {
                        match left.saturating_sub(8 * j).min(8) {
                            8 => _mm256_storeu_ps(d.add(8 * j), *v),
                            0 => {}
                            n => _mm256_maskstore_ps(d.wrapping_add(8 * j), _mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), lane), *v),
                        }
                    }
                }
                ow += 16;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn conv2d_oc_block4_s1d1_f32(
    src: &[f32],
    w_block: &[f32],
    b_block: [f32; 4],
    out_block: &mut [f32],
    c_in: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    ph: usize,
    pw: usize,
    out_h: usize,
    out_w: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && out_w >= 8 {
        unsafe {
            conv2d_oc_block4_s1d1_avx2_impl(src, w_block, b_block, out_block, c_in, h, w, kh, kw, ph, pw, out_h, out_w);
        }
        return true;
    }
    false
}

/// Stride-2 direct convolution of one image for a block of four output channels, read from the image's zero-padded
/// column-phase planes `phase` (`[c_in, hp, 2, wh]`: padded row `R`, parity `C % 2`, index `C / 2` of padded column `C`), so
/// tap `s` of output column `ow` is the contiguous run `phase[.., 2 oh + r, s % 2, ow + s / 2 ..]`. Needs
/// `wh >= round_up(out_w, 8) + (kw - 1) / 2` and `hp >= 2 (out_h - 1) + kh` (every 8-wide load inside its row); `false`
/// without AVX2 + FMA.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_oc_block4_s2_phase_f32(
    phase: &[f32],
    w_block: &[f32],
    b_block: [f32; 4],
    out_block: &mut [f32],
    c_in: usize,
    hp: usize,
    wh: usize,
    kh: usize,
    kw: usize,
    out_h: usize,
    out_w: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            conv2d_oc_block4_s2_phase_avx2_impl(phase, w_block, b_block, out_block, c_in, hp, wh, kh, kw, out_h, out_w);
        }
        return true;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_oc_block4_s2_phase_avx2_impl(
    phase: &[f32],
    w_block: &[f32],
    b_block: [f32; 4],
    out_block: &mut [f32],
    c_in: usize,
    hp: usize,
    wh: usize,
    kh: usize,
    kw: usize,
    out_h: usize,
    out_w: usize,
) {
    let (l, khw, row) = (out_h * out_w, kh * kw, 2 * wh);
    let kdim = c_in * khw;
    assert!(kh > 0 && kw > 0 && out_h > 0 && wh >= out_w.next_multiple_of(8) + (kw - 1) / 2 && hp >= 2 * (out_h - 1) + kh);
    assert!(phase.len() >= c_in * hp * row && w_block.len() >= 4 * kdim && out_block.len() >= 4 * l);
    let (pp, op) = (phase.as_ptr(), out_block.as_mut_ptr());
    let wk: [*const f32; 4] = std::array::from_fn(|k| w_block.as_ptr().wrapping_add(k * kdim));
    let vb = [_mm256_set1_ps(b_block[0]), _mm256_set1_ps(b_block[1]), _mm256_set1_ps(b_block[2]), _mm256_set1_ps(b_block[3])];
    // SAFETY (whole body): rows `2 oh + r < hp` of channels `ic < c_in` are inside `phase`; loads read indices
    // `ow + s / 2 + j <= round_up(out_w, 8) - 1 + (kw - 1) / 2 < wh` of their parity half; taps `kr + s < kdim` of the four
    // filter rows are inside `w_block`; stores write columns below `out_w` of rows below `out_h` (a partial chunk through a
    // scratch row). All checked by the asserts above.
    unsafe {
        for oh in 0..out_h {
            let row_off = oh * out_w;
            let mut ow = 0;
            while ow < out_w {
                // 16 columns, 8 accumulators: enough independent chains to keep both FMA units busy
                if ow + 16 <= out_w {
                    let mut a = [[vb[0]; 2], [vb[1]; 2], [vb[2]; 2], [vb[3]; 2]];
                    for ic in 0..c_in {
                        for r in 0..kh {
                            let x = pp.add((ic * hp + 2 * oh + r) * row + ow);
                            let kr = ic * khw + r * kw;
                            for s in 0..kw {
                                let xp = x.add((s & 1) * wh + s / 2);
                                let xs = [_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8))];
                                for (ak, wp) in a.iter_mut().zip(&wk) {
                                    let wv = _mm256_broadcast_ss(&*wp.add(kr + s));
                                    for (acc, xv) in ak.iter_mut().zip(&xs) {
                                        *acc = _mm256_fmadd_ps(*xv, wv, *acc);
                                    }
                                }
                            }
                        }
                    }
                    for (k, ak) in a.iter().enumerate() {
                        let d = op.add(k * l + row_off + ow);
                        _mm256_storeu_ps(d, ak[0]);
                        _mm256_storeu_ps(d.add(8), ak[1]);
                    }
                    ow += 16;
                    continue;
                }
                // 8 columns, the last chunk possibly partial
                let mut a = vb;
                for ic in 0..c_in {
                    for r in 0..kh {
                        let x = pp.add((ic * hp + 2 * oh + r) * row + ow);
                        let kr = ic * khw + r * kw;
                        for s in 0..kw {
                            let xv = _mm256_loadu_ps(x.add((s & 1) * wh + s / 2));
                            for (acc, wp) in a.iter_mut().zip(&wk) {
                                *acc = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(&*wp.add(kr + s)), *acc);
                            }
                        }
                    }
                }
                let n = (out_w - ow).min(8);
                for (k, v) in a.iter().enumerate() {
                    let d = op.add(k * l + row_off + ow);
                    if n == 8 {
                        _mm256_storeu_ps(d, *v);
                    } else {
                        let mut t = [0.0f32; 8];
                        _mm256_storeu_ps(t.as_mut_ptr(), *v);
                        std::ptr::copy_nonoverlapping(t.as_ptr(), d, n);
                    }
                }
                ow += 8;
            }
        }
    }
}

/// Direct L2-resident AVX2+FMA 2D convolution for `stride=(1,1), dilation=(1,1), out_w >= 8`
/// on a single image (`src`: `[c_in, h, w]`, `wv`: `[c_out, c_in, kh, kw]`, `out`: `[c_out, out_h, out_w]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_image_s1d1_avx2_impl(
    src: &[f32],
    wv: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    ph: usize,
    pw: usize,
    out_h: usize,
    out_w: usize,
) {
    let l = out_h * out_w;
    let hw = h * w;
    let kdim = c_in * kh * kw;
    let sp = src.as_ptr();
    let wp = wv.as_ptr();
    let op = out.as_mut_ptr();

    let mut oc = 0usize;
    while oc + 4 <= c_out {
        let w0 = unsafe { wp.add(oc * kdim) };
        let w1 = unsafe { wp.add((oc + 1) * kdim) };
        let w2 = unsafe { wp.add((oc + 2) * kdim) };
        let w3 = unsafe { wp.add((oc + 3) * kdim) };
        let b0 = bias.map_or(0.0, |bv| bv[oc]);
        let b1 = bias.map_or(0.0, |bv| bv[oc + 1]);
        let b2 = bias.map_or(0.0, |bv| bv[oc + 2]);
        let b3 = bias.map_or(0.0, |bv| bv[oc + 3]);
        let vb0 = _mm256_set1_ps(b0);
        let vb1 = _mm256_set1_ps(b1);
        let vb2 = _mm256_set1_ps(b2);
        let vb3 = _mm256_set1_ps(b3);

        for oh in 0..out_h {
            let out_row_off = oh * out_w;
            // Fast 8-wide interior columns where `ow + s - pw` is in `[0, w - 1]` for all `s in 0..kw`
            let ow_safe_lo = pw;
            let ow_safe_hi = (w + pw).saturating_sub(kw - 1).min(out_w);

            // Left border (scalar)
            let left_end = ow_safe_lo.min(out_w);
            for ow in 0..left_end {
                let mut s0 = b0;
                let mut s1 = b1;
                let mut s2 = b2;
                let mut s3 = b3;
                for ic in 0..c_in {
                    let in_plane = unsafe { sp.add(ic * hw) };
                    let k_off = ic * kh * kw;
                    for r in 0..kh {
                        let ih = (oh + r) as isize - ph as isize;
                        if ih < 0 || ih as usize >= h {
                            continue;
                        }
                        let in_row = unsafe { in_plane.add(ih as usize * w) };
                        for s in 0..kw {
                            let iw = (ow + s) as isize - pw as isize;
                            if iw >= 0 && (iw as usize) < w {
                                let x = unsafe { *in_row.add(iw as usize) };
                                let ki = k_off + r * kw + s;
                                s0 += x * unsafe { *w0.add(ki) };
                                s1 += x * unsafe { *w1.add(ki) };
                                s2 += x * unsafe { *w2.add(ki) };
                                s3 += x * unsafe { *w3.add(ki) };
                            }
                        }
                    }
                }
                unsafe {
                    *op.add(oc * l + out_row_off + ow) = s0;
                    *op.add((oc + 1) * l + out_row_off + ow) = s1;
                    *op.add((oc + 2) * l + out_row_off + ow) = s2;
                    *op.add((oc + 3) * l + out_row_off + ow) = s3;
                }
            }

            // Vectorized 24-wide (3x8) + 8-wide interior (zero bounds checks!)
            let mut ow = left_end;
            while ow + 24 <= ow_safe_hi {
                let (mut a00, mut a01, mut a02) = (vb0, vb0, vb0);
                let (mut a10, mut a11, mut a12) = (vb1, vb1, vb1);
                let (mut a20, mut a21, mut a22) = (vb2, vb2, vb2);
                let (mut a30, mut a31, mut a32) = (vb3, vb3, vb3);
                for ic in 0..c_in {
                    let in_plane = unsafe { sp.add(ic * hw) };
                    let k_off = ic * kh * kw;
                    for r in 0..kh {
                        let ih = (oh + r) as isize - ph as isize;
                        if ih < 0 || ih as usize >= h {
                            continue;
                        }
                        let in_row = unsafe { in_plane.add(ih as usize * w) };
                        let iw_base = ow - pw;
                        for s in 0..kw {
                            let x0 = unsafe { _mm256_loadu_ps(in_row.add(iw_base + s)) };
                            let x1 = unsafe { _mm256_loadu_ps(in_row.add(iw_base + s + 8)) };
                            let x2 = unsafe { _mm256_loadu_ps(in_row.add(iw_base + s + 16)) };
                            let ki = k_off + r * kw + s;
                            let vw0 = _mm256_set1_ps(unsafe { *w0.add(ki) });
                            a00 = _mm256_fmadd_ps(x0, vw0, a00);
                            a01 = _mm256_fmadd_ps(x1, vw0, a01);
                            a02 = _mm256_fmadd_ps(x2, vw0, a02);
                            let vw1 = _mm256_set1_ps(unsafe { *w1.add(ki) });
                            a10 = _mm256_fmadd_ps(x0, vw1, a10);
                            a11 = _mm256_fmadd_ps(x1, vw1, a11);
                            a12 = _mm256_fmadd_ps(x2, vw1, a12);
                            let vw2 = _mm256_set1_ps(unsafe { *w2.add(ki) });
                            a20 = _mm256_fmadd_ps(x0, vw2, a20);
                            a21 = _mm256_fmadd_ps(x1, vw2, a21);
                            a22 = _mm256_fmadd_ps(x2, vw2, a22);
                            let vw3 = _mm256_set1_ps(unsafe { *w3.add(ki) });
                            a30 = _mm256_fmadd_ps(x0, vw3, a30);
                            a31 = _mm256_fmadd_ps(x1, vw3, a31);
                            a32 = _mm256_fmadd_ps(x2, vw3, a32);
                        }
                    }
                }
                unsafe {
                    _mm256_storeu_ps(op.add(oc * l + out_row_off + ow), a00);
                    _mm256_storeu_ps(op.add(oc * l + out_row_off + ow + 8), a01);
                    _mm256_storeu_ps(op.add(oc * l + out_row_off + ow + 16), a02);
                    _mm256_storeu_ps(op.add((oc + 1) * l + out_row_off + ow), a10);
                    _mm256_storeu_ps(op.add((oc + 1) * l + out_row_off + ow + 8), a11);
                    _mm256_storeu_ps(op.add((oc + 1) * l + out_row_off + ow + 16), a12);
                    _mm256_storeu_ps(op.add((oc + 2) * l + out_row_off + ow), a20);
                    _mm256_storeu_ps(op.add((oc + 2) * l + out_row_off + ow + 8), a21);
                    _mm256_storeu_ps(op.add((oc + 2) * l + out_row_off + ow + 16), a22);
                    _mm256_storeu_ps(op.add((oc + 3) * l + out_row_off + ow), a30);
                    _mm256_storeu_ps(op.add((oc + 3) * l + out_row_off + ow + 8), a31);
                    _mm256_storeu_ps(op.add((oc + 3) * l + out_row_off + ow + 16), a32);
                }
                ow += 24;
            }
            while ow + 8 <= ow_safe_hi {
                let mut acc0 = vb0;
                let mut acc1 = vb1;
                let mut acc2 = vb2;
                let mut acc3 = vb3;
                for ic in 0..c_in {
                    let in_plane = unsafe { sp.add(ic * hw) };
                    let k_off = ic * kh * kw;
                    for r in 0..kh {
                        let ih = (oh + r) as isize - ph as isize;
                        if ih < 0 || ih as usize >= h {
                            continue;
                        }
                        let in_row = unsafe { in_plane.add(ih as usize * w) };
                        let iw_base = ow - pw;
                        for s in 0..kw {
                            let xv = unsafe { _mm256_loadu_ps(in_row.add(iw_base + s)) };
                            let ki = k_off + r * kw + s;
                            acc0 = _mm256_fmadd_ps(xv, _mm256_set1_ps(unsafe { *w0.add(ki) }), acc0);
                            acc1 = _mm256_fmadd_ps(xv, _mm256_set1_ps(unsafe { *w1.add(ki) }), acc1);
                            acc2 = _mm256_fmadd_ps(xv, _mm256_set1_ps(unsafe { *w2.add(ki) }), acc2);
                            acc3 = _mm256_fmadd_ps(xv, _mm256_set1_ps(unsafe { *w3.add(ki) }), acc3);
                        }
                    }
                }
                unsafe {
                    _mm256_storeu_ps(op.add(oc * l + out_row_off + ow), acc0);
                    _mm256_storeu_ps(op.add((oc + 1) * l + out_row_off + ow), acc1);
                    _mm256_storeu_ps(op.add((oc + 2) * l + out_row_off + ow), acc2);
                    _mm256_storeu_ps(op.add((oc + 3) * l + out_row_off + ow), acc3);
                }
                ow += 8;
            }

            // Right tail (scalar)
            while ow < out_w {
                let mut s0 = b0;
                let mut s1 = b1;
                let mut s2 = b2;
                let mut s3 = b3;
                for ic in 0..c_in {
                    let in_plane = unsafe { sp.add(ic * hw) };
                    let k_off = ic * kh * kw;
                    for r in 0..kh {
                        let ih = (oh + r) as isize - ph as isize;
                        if ih < 0 || ih as usize >= h {
                            continue;
                        }
                        let in_row = unsafe { in_plane.add(ih as usize * w) };
                        for s in 0..kw {
                            let iw = (ow + s) as isize - pw as isize;
                            if iw >= 0 && (iw as usize) < w {
                                let x = unsafe { *in_row.add(iw as usize) };
                                let ki = k_off + r * kw + s;
                                s0 += x * unsafe { *w0.add(ki) };
                                s1 += x * unsafe { *w1.add(ki) };
                                s2 += x * unsafe { *w2.add(ki) };
                                s3 += x * unsafe { *w3.add(ki) };
                            }
                        }
                    }
                }
                unsafe {
                    *op.add(oc * l + out_row_off + ow) = s0;
                    *op.add((oc + 1) * l + out_row_off + ow) = s1;
                    *op.add((oc + 2) * l + out_row_off + ow) = s2;
                    *op.add((oc + 3) * l + out_row_off + ow) = s3;
                }
                ow += 1;
            }
        }
        oc += 4;
    }

    // Remaining < 4 output channels
    while oc < c_out {
        let w0 = unsafe { wp.add(oc * kdim) };
        let b0 = bias.map_or(0.0, |bv| bv[oc]);
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut s0 = b0;
                for ic in 0..c_in {
                    let in_plane = unsafe { sp.add(ic * hw) };
                    let k_off = ic * kh * kw;
                    for r in 0..kh {
                        let ih = (oh + r) as isize - ph as isize;
                        if ih < 0 || ih as usize >= h {
                            continue;
                        }
                        let in_row = unsafe { in_plane.add(ih as usize * w) };
                        for s in 0..kw {
                            let iw = (ow + s) as isize - pw as isize;
                            if iw >= 0 && (iw as usize) < w {
                                s0 += unsafe { *in_row.add(iw as usize) * *w0.add(k_off + r * kw + s) };
                            }
                        }
                    }
                }
                unsafe { *op.add(oc * l + oh * out_w + ow) = s0 };
            }
        }
        oc += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn conv2d_image_s1d1_f32(
    src: &[f32],
    wv: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    ph: usize,
    pw: usize,
    out_h: usize,
    out_w: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && out_w >= 8 {
        unsafe {
            conv2d_image_s1d1_avx2_impl(src, wv, bias, out, c_in, h, w, c_out, kh, kw, ph, pw, out_h, out_w);
        }
        return true;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_into_f32_avx2_impl(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = unsafe { _mm256_loadu_ps(dp.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let d1 = unsafe { _mm256_loadu_ps(dp.add(i + 8)) };
        let s1 = unsafe { _mm256_loadu_ps(sp.add(i + 8)) };
        unsafe {
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d0, s0));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_add_ps(d1, s1));
        }
        i += 16;
    }
    while i + 8 <= n {
        let d0 = unsafe { _mm256_loadu_ps(dp.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(sp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d0, s0)) };
        i += 8;
    }
    while i < n {
        unsafe { *dp.add(i) += *sp.add(i) };
        i += 1;
    }
}

pub fn add_into_f32_slice(dst: &mut [f32], src: &[f32]) -> bool {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { add_into_f32_avx2_impl(dst, src) };
        return true;
    }
    false
}

macro_rules! impl_bin_avx2 {
    ($fn_impl:ident, $fn_pub:ident, $mm:ident, $op:tt) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fn_impl(a: &[f32], b: &[f32], dst: &mut [f32]) {
            let n = a.len();
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let a0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
                let b0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
                let a1 = unsafe { _mm256_loadu_ps(ap.add(i + 8)) };
                let b1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
                unsafe {
                    _mm256_storeu_ps(dp.add(i), $mm(a0, b0));
                    _mm256_storeu_ps(dp.add(i + 8), $mm(a1, b1));
                }
                i += 16;
            }
            while i + 8 <= n {
                let a0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
                let b0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
                unsafe { _mm256_storeu_ps(dp.add(i), $mm(a0, b0)) };
                i += 8;
            }
            while i < n {
                unsafe { *dp.add(i) = *ap.add(i) $op *bp.add(i) };
                i += 1;
            }
        }

        pub fn $fn_pub(a: &[f32], b: &[f32], dst: &mut [f32]) -> bool {
            debug_assert_eq!(a.len(), b.len());
            debug_assert_eq!(a.len(), dst.len());
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                unsafe { $fn_impl(a, b, dst) };
                return true;
            }
            false
        }
    };
}

impl_bin_avx2!(add_f32_avx2_impl, add_f32_slice, _mm256_add_ps, +);
impl_bin_avx2!(sub_f32_avx2_impl, sub_f32_slice, _mm256_sub_ps, -);
impl_bin_avx2!(mul_f32_avx2_impl, mul_f32_slice, _mm256_mul_ps, *);
impl_bin_avx2!(div_f32_avx2_impl, div_f32_slice, _mm256_div_ps, /);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sigmoid_ps_avx2(x: __m256) -> __m256 {
    let (hi, _) = unsafe { sigmoid_hilo_ps_avx2(x) };
    let isnan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    _mm256_blendv_ps(hi, x, isnan)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), sigmoid_ps_avx2(x)) };
        i += 8;
    }
    while i < n {
        unsafe { *dp.add(i) = super::cpu::fast_sigmoid_f32(*sp.add(i)) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let (sh, sl) = unsafe { sigmoid_hilo_ps_avx2(x) };
        // x * (sh + sl) with one rounding: the product's rounding error is recovered by an FMA
        let t = _mm256_mul_ps(x, sh);
        let terr = _mm256_fmsub_ps(x, sh, t);
        let r = _mm256_add_ps(t, _mm256_fmadd_ps(x, sl, terr));
        // an infinite input makes the FMA residual NaN; the plain product (inf, or NaN for a NaN input) is the answer there
        let bad = _mm256_cmp_ps(r, r, _CMP_UNORD_Q);
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_blendv_ps(r, t, bad)) };
        i += 8;
    }
    while i < n {
        let x = unsafe { *sp.add(i) };
        unsafe { *dp.add(i) = x * super::cpu::fast_sigmoid_f32(x) };
        i += 1;
    }
}

/// `out[i] = a[i] op b[i]` (0 or 1 bytes) for `f32`, 32 elements per step: four compares packed to bytes. `b` is a slice of the
/// same length, or `None` for the scalar `s`. NaN compares as the scalar operators do (`!=` true, the rest false).
/// `op`: 0 `==`, 1 `!=`, 2 `<`, 3 `<=`, 4 `>`, 5 `>=`.
pub fn cmp_f32_slice(a: &[f32], b: Option<&[f32]>, s: f32, out: &mut [u8], op: u8) -> bool {
    debug_assert_eq!(a.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            match op {
                0 => cmp_f32_avx2_impl::<0>(a, b, s, out),
                1 => cmp_f32_avx2_impl::<4>(a, b, s, out),
                2 => cmp_f32_avx2_impl::<17>(a, b, s, out),
                3 => cmp_f32_avx2_impl::<18>(a, b, s, out),
                4 => cmp_f32_avx2_impl::<30>(a, b, s, out),
                _ => cmp_f32_avx2_impl::<29>(a, b, s, out),
            }
        }
        return true;
    }
    let _ = (a, b, s, out, op);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cmp_f32_block<const P: i32>(ap: *const f32, bp: Option<*const f32>, bs: __m256, op: *mut u8) {
    let mut m = [_mm256_setzero_si256(); 4];
    for (k, mk) in m.iter_mut().enumerate() {
        let x = unsafe { _mm256_loadu_ps(ap.add(8 * k)) };
        let y = match bp {
            Some(p) => unsafe { _mm256_loadu_ps(p.add(8 * k)) },
            None => bs,
        };
        *mk = _mm256_castps_si256(_mm256_cmp_ps::<P>(x, y));
    }
    let p = _mm256_packs_epi16(_mm256_packs_epi32(m[0], m[1]), _mm256_packs_epi32(m[2], m[3]));
    // the packs interleave the two 128-bit halves: dwords 0,4,1,5,2,6,3,7 restore the element order
    let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    unsafe { _mm256_storeu_si256(op as *mut __m256i, _mm256_and_si256(p, _mm256_set1_epi8(1))) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cmp_f32_avx2_impl<const P: i32>(a: &[f32], b: Option<&[f32]>, s: f32, out: &mut [u8]) {
    let n = a.len();
    let bs = _mm256_set1_ps(s);
    let mut i = 0usize;
    while i + 32 <= n {
        unsafe { cmp_f32_block::<P>(a.as_ptr().add(i), b.map(|b| b.as_ptr().add(i)), bs, out.as_mut_ptr().add(i)) };
        i += 32;
    }
    if i < n {  // the tail through zero-padded blocks (the padding results are dropped)
        let (mut ta, mut tb, mut to) = ([0.0f32; 32], [0.0f32; 32], [0u8; 32]);
        ta[..n - i].copy_from_slice(&a[i..]);
        if let Some(b) = b {
            tb[..n - i].copy_from_slice(&b[i..]);
        }
        unsafe { cmp_f32_block::<P>(ta.as_ptr(), b.map(|_| tb.as_ptr()), bs, to.as_mut_ptr()) };
        out[i..].copy_from_slice(&to[..n - i]);
    }
}

/// `pos * x` where `x > 0`, else `neg * expm1(inner * x)` (ELU, CELU, SELU), eight lanes at a time: polynomial for
/// `expm1` on [-1, 1] and `exp(t) - 1` outside it (about 1 ulp). NaN stays NaN, `-inf` gives `-neg`.
pub fn elu_f32_slice(src: &[f32], dst: &mut [f32], pos: f32, neg: f32, inner: f32) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { elu_f32_avx2_impl(src, dst, pos, neg, inner) };
        return true;
    }
    let _ = (src, dst, pos, neg, inner);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn elu_ps_avx2(x: __m256, pos: __m256, neg: __m256, inner: __m256, t_positive: bool) -> __m256 {
    let t = _mm256_mul_ps(x, inner);
    // small |t|: expm1(t) = t + t^2/2 + t^3 R(t), the first two terms summed with their rounding error (Fast2Sum)
    let t2 = _mm256_mul_ps(t, t);
    let t2l = _mm256_fmsub_ps(t, t, t2);
    let h = _mm256_mul_ps(_mm256_set1_ps(0.5), t2);
    let s = _mm256_add_ps(t, h);
    let c = _mm256_sub_ps(h, _mm256_sub_ps(s, t));
    let mut q = _mm256_set1_ps(2.812_654_6e-6);
    for k in [2.535_864_4e-5, 1.983_698_6e-4, 1.388_539_4e-3, 8.333_345e-3, 4.166_673_5e-2, 1.666_666_7e-1] {
        q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(k));
    }
    let tail = _mm256_fmadd_ps(_mm256_mul_ps(t2, t), q, _mm256_fmadd_ps(_mm256_set1_ps(0.5), t2l, c));
    let poly = _mm256_add_ps(s, tail);
    // outside: exp(t) - 1, from the hi + lo exponential on the (usual) negative side (it is within 0.003 ulp, so from |t| = 0.25
    // on only the final rounding is left; the plain exp of the positive side needs the polynomial up to |t| = 1)
    let one = _mm256_set1_ps(1.0);
    let big = if t_positive {
        _mm256_sub_ps(unsafe { exp_ps_avx2(t) }, one)
    } else {
        let tc = _mm256_min_ps(_mm256_max_ps(t, _mm256_set1_ps(-87.0)), _mm256_setzero_ps());
        let (eh, el) = unsafe { exp_hilo_tab_ps_avx2(tc) };
        let d = _mm256_sub_ps(eh, one);
        _mm256_add_ps(d, _mm256_add_ps(el, _mm256_sub_ps(eh, _mm256_add_ps(d, one))))
    };
    // "not greater than 1", so a NaN takes the polynomial and stays NaN
    let limit = _mm256_set1_ps(if t_positive { 1.0 } else { 0.25 });
    let near = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0), t), limit, _CMP_NGT_UQ);
    let low = _mm256_mul_ps(neg, _mm256_blendv_ps(big, poly, near));
    _mm256_blendv_ps(low, _mm256_mul_ps(pos, x), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn elu_f32_avx2_impl(src: &[f32], dst: &mut [f32], pos: f32, neg: f32, inner: f32) {
    let n = src.len();
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    // only a negative alpha makes the argument of expm1 positive on the side that is used
    let t_positive = inner < 0.0;
    let (pos, neg, inner) = (_mm256_set1_ps(pos), _mm256_set1_ps(neg), _mm256_set1_ps(inner));
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe { _mm256_storeu_ps(dp.add(i), elu_ps_avx2(_mm256_loadu_ps(sp.add(i)), pos, neg, inner, t_positive)) };
        i += 8;
    }
    if i < n {
        let mut buf = [0.0f32; 8];
        buf[..n - i].copy_from_slice(&src[i..]);
        let r = unsafe { elu_ps_avx2(_mm256_loadu_ps(buf.as_ptr()), pos, neg, inner, t_positive) };
        unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), r) };
        dst[i..].copy_from_slice(&buf[..n - i]);
    }
}

/// `sin` (`cos == false`) or `cos` of every element: quadrant by round(x * 2/pi), a three-part fused reduction to
/// `[-pi/4, pi/4]`, then the Cephes `sinf` / `cosf` polynomials (about 1 ulp). A vector holding any NaN, infinity or
/// `|x| > 8192` goes through the scalar libm instead (the reduction constants are good to about 2^13 quadrants).
pub fn sincos_f32_slice(src: &[f32], dst: &mut [f32], cos: bool) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            if cos {
                sincos_f32_avx2_impl::<true>(src, dst)
            } else {
                sincos_f32_avx2_impl::<false>(src, dst)
            }
        };
        return true;
    }
    let _ = (src, dst, cos);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sincos_ps_avx2<const COS: bool>(x: __m256) -> __m256 {
    let kf = _mm256_round_ps::<0x08>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::FRAC_2_PI)));
    let k = _mm256_cvtps_epi32(kf);
    // x - kf pi/2 with pi/2 = C1 + C2 + C3 + C4, the first three short enough (8, 11, 11 bits) that kf * Ci is exact for kf < 2^13 and
    // the first two subtractions are exact; the rest is carried as hi + lo so the result of sin / cos is rounded once
    let r1 = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.570_312_5), x);
    let r2 = _mm256_fnmadd_ps(kf, _mm256_set1_ps(4.837_512_969_970_703e-4), r1);
    // r2 - kf C3 - kf C4 as r + lo with both rounding errors kept (two-sum): near a multiple of pi/2 the result is far smaller than
    // the terms, and a single rounding of kf C3 + kf C4 lost most of its digits
    let sub_exact = |a: __m256, b: __m256| {
        let d = _mm256_sub_ps(a, b);
        let bb = _mm256_sub_ps(d, a);
        (d, _mm256_sub_ps(_mm256_sub_ps(a, _mm256_sub_ps(d, bb)), _mm256_add_ps(b, bb)))
    };
    let (s, e1) = sub_exact(r2, _mm256_mul_ps(kf, _mm256_set1_ps(7.549_533_620_476_723e-8)));
    let e = _mm256_fnmadd_ps(kf, _mm256_set1_ps(2.563_344_068_257_09e-12), e1);
    let r = _mm256_add_ps(s, e);
    let lo = _mm256_sub_ps(e, _mm256_sub_ps(r, s));
    let z = _mm256_mul_ps(r, r);
    let mut p = _mm256_set1_ps(2.725_023_7e-6);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-1.984_009e-4));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(8.333_332e-3));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-1.666_666_7e-1));
    // sin(r + lo) = r + (r z P + lo (1 - z/2))
    let lo_s = _mm256_fnmadd_ps(lo, _mm256_mul_ps(_mm256_set1_ps(0.5), z), lo);
    let sp = _mm256_add_ps(r, _mm256_fmadd_ps(p, _mm256_mul_ps(z, r), lo_s));
    let mut q = _mm256_set1_ps(2.443_221_8e-5);
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(-1.388_741_1e-3));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(4.166_664_9e-2));
    // cos(r + lo) = w + ((1 - w) - z/2 + z^2 Q - lo r - zl/2) with w = 1 - z/2 rounded and zl the rounding of z = r r
    let hz = _mm256_mul_ps(_mm256_set1_ps(0.5), z);
    let w = _mm256_sub_ps(_mm256_set1_ps(1.0), hz);
    let zl = _mm256_fmsub_ps(r, r, z);
    let corr = _mm256_fnmadd_ps(_mm256_set1_ps(0.5), zl, _mm256_fnmadd_ps(lo, r, _mm256_mul_ps(_mm256_mul_ps(q, z), z)));
    let cp = _mm256_add_ps(w, _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(_mm256_set1_ps(1.0), w), hz), corr));
    let one = _mm256_set1_epi32(1);
    let odd = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(k, one), one));
    let (res, flip) = if COS {
        (_mm256_blendv_ps(cp, sp, odd), _mm256_add_epi32(k, one))
    } else {
        (_mm256_blendv_ps(sp, cp, odd), k)
    };
    let neg = _mm256_slli_epi32::<30>(_mm256_and_si256(flip, _mm256_set1_epi32(2)));
    let res = _mm256_xor_ps(res, _mm256_castsi256_ps(neg));
    if COS {
        res
    } else {
        // sin(-0.0) is -0.0 (the reduction produced +0.0)
        _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_EQ_OQ))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sincos_f32_avx2_impl<const COS: bool>(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let lim = _mm256_set1_ps(8192.0);
    let scalar = |v: f32| if COS { v.cos() } else { v.sin() };
    let mut i = 0usize;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        // ordered `<=`: false for NaN as well as for a large or infinite magnitude
        let ok = _mm256_cmp_ps(_mm256_and_ps(x, abs_mask), lim, _CMP_LE_OQ);
        if _mm256_movemask_ps(ok) == 0xFF {
            unsafe { _mm256_storeu_ps(dp.add(i), sincos_ps_avx2::<COS>(x)) };
        } else {
            for j in i..i + 8 {
                unsafe { *dp.add(j) = scalar(*sp.add(j)) };
            }
        }
        i += 8;
    }
    while i < n {
        unsafe { *dp.add(i) = scalar(*sp.add(i)) };
        i += 1;
    }
}

/// Logarithm of every element, base e (`base` 0), 2 (1) or 10 (2): the Cephes `logf` polynomial (about 1 ulp), eight lanes at
/// a time. Zero gives -inf, negatives and NaN give NaN, +inf stays +inf, subnormals are scaled up first. The binary
/// exponent enters the base-2 and base-10 results exactly (exact for powers of two, and of ten up to 10^10).
pub fn ln_f32_slice(src: &[f32], dst: &mut [f32], base: u8) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            match base {
                0 => ln_f32_avx2_impl::<0>(src, dst),
                1 => ln_f32_avx2_impl::<1>(src, dst),
                _ => ln_f32_avx2_impl::<2>(src, dst),
            }
        }
        return true;
    }
    let _ = (src, dst, base);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ln_ps_avx2<const B: u8>(x: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    // a positive subnormal is scaled by 2^24 and the exponent corrected
    let sub = _mm256_and_ps(_mm256_cmp_ps(x, _mm256_set1_ps(f32::MIN_POSITIVE), _CMP_LT_OQ), _mm256_cmp_ps(x, zero, _CMP_GT_OQ));
    let xs = _mm256_blendv_ps(x, _mm256_mul_ps(x, _mm256_set1_ps(16_777_216.0)), sub);
    let bits = _mm256_castps_si256(xs);
    let ei = _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32::<23>(bits), _mm256_set1_epi32(0xff)), _mm256_set1_epi32(126));
    let m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi32(0x807F_FFFFu32 as i32)), _mm256_set1_epi32(0x3F00_0000)));
    let mut e = _mm256_sub_ps(_mm256_cvtepi32_ps(ei), _mm256_and_ps(sub, _mm256_set1_ps(24.0)));
    let lt = _mm256_cmp_ps(m, _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2), _CMP_LT_OQ);
    e = _mm256_sub_ps(e, _mm256_and_ps(lt, one));
    let t = _mm256_sub_ps(_mm256_add_ps(m, _mm256_and_ps(lt, m)), one); // m - 1, or 2m - 1 below sqrt(1/2)
    let z = _mm256_mul_ps(t, t);
    let mut y = _mm256_set1_ps(7.037_683_6e-2);
    for c in [-1.151_461_03e-1, 1.167_699_87e-1, -1.242_014_08e-1, 1.424_932_28e-1, -1.666_805_77e-1, 2.000_071_5e-1, -2.499_999_4e-1, 3.333_333_1e-1] {
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(c));
    }
    y = _mm256_mul_ps(_mm256_mul_ps(y, t), z);
    // ln(m) = s + v with s = t - z/2 rounded, its residual c recovered exactly and v = c + t^3 Q(t) the small remainder; the answer is
    // then summed as (large part) + (small parts) so that it is rounded once, as in a correctly rounded `logf`
    let hz = _mm256_mul_ps(_mm256_set1_ps(0.5), z);
    let s = _mm256_sub_ps(t, hz);
    let c = _mm256_sub_ps(_mm256_sub_ps(t, s), hz);
    let v = _mm256_add_ps(y, c);
    // x + y exactly as a rounded sum and its error (two-sum)
    let two_sum = |a: __m256, b: __m256| {
        let sum = _mm256_add_ps(a, b);
        let bb = _mm256_sub_ps(sum, a);
        (sum, _mm256_add_ps(_mm256_sub_ps(a, _mm256_sub_ps(sum, bb)), _mm256_sub_ps(b, bb)))
    };
    let mut r;
    if B == 0 {
        // e ln2 = e * 0.693359375 (exact) + e * ln2_lo
        let (sum, err) = two_sum(_mm256_mul_ps(e, _mm256_set1_ps(0.693_359_375)), s);
        let small = _mm256_add_ps(err, _mm256_fmadd_ps(e, _mm256_set1_ps(-2.121_944_4e-4), v));
        r = _mm256_add_ps(sum, small);
    } else {
        // log2 = e + ln(m) log2(e); log10 = e log10(2) + ln(m) log10(e), each constant as hi + lo (log10(2) head: 12 bits, so
        // that e times it is exact)
        let (l_hi, l_lo, eterm, e_lo) = if B == 1 {
            (_mm256_set1_ps(std::f32::consts::LOG2_E), _mm256_set1_ps(1.925_963e-8), e, _mm256_setzero_ps())
        } else {
            (
                _mm256_set1_ps(std::f32::consts::LOG10_E),
                _mm256_set1_ps(-1.010_305e-8),
                _mm256_mul_ps(e, _mm256_set1_ps(0.301_025_390_625)),
                _mm256_mul_ps(e, _mm256_set1_ps(4.605_039e-6)),
            )
        };
        let prod = _mm256_mul_ps(s, l_hi);
        let perr = _mm256_fmsub_ps(s, l_hi, prod);
        let (sum, err) = two_sum(prod, eterm);
        let small = _mm256_add_ps(_mm256_add_ps(perr, err), _mm256_fmadd_ps(s, l_lo, _mm256_fmadd_ps(v, l_hi, e_lo)));
        r = _mm256_add_ps(sum, small);
    }
    r = _mm256_blendv_ps(r, x, _mm256_cmp_ps(x, _mm256_set1_ps(f32::INFINITY), _CMP_EQ_OQ));
    r = _mm256_blendv_ps(r, _mm256_set1_ps(f32::NEG_INFINITY), _mm256_cmp_ps(x, zero, _CMP_EQ_OQ));
    // negative or NaN
    let bad = _mm256_or_ps(_mm256_cmp_ps(x, zero, _CMP_LT_OQ), _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
    _mm256_blendv_ps(r, _mm256_set1_ps(f32::NAN), bad)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ln_f32_avx2_impl<const B: u8>(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe { _mm256_storeu_ps(dp.add(i), ln_ps_avx2::<B>(_mm256_loadu_ps(sp.add(i)))) };
        i += 8;
    }
    if i < n {
        let mut buf = [1.0f32; 8];
        buf[..n - i].copy_from_slice(&src[i..]);
        let r = unsafe { ln_ps_avx2::<B>(_mm256_loadu_ps(buf.as_ptr())) };
        unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), r) };
        dst[i..].copy_from_slice(&buf[..n - i]);
    }
}

/// `floor` (0), `ceil` (1), `round` to nearest even (2) or `trunc` (3) of every element in one `vroundps` per 8 lanes (the baseline
/// x86-64 target has no round instruction, so the scalar `f32::floor` is a libm call per element). NaN, inf and -0 pass through.
pub fn round_f32_slice(src: &[f32], dst: &mut [f32], mode: u8) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            match mode {
                0 => round_f32_avx2_impl::<0x09>(src, dst),
                1 => round_f32_avx2_impl::<0x0A>(src, dst),
                3 => round_f32_avx2_impl::<0x0B>(src, dst),
                _ => round_f32_avx2_impl::<0x08>(src, dst),
            }
        }
        return true;
    }
    let _ = (src, dst, mode);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn round_f32_avx2_impl<const IMM: i32>(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_round_ps::<IMM>(_mm256_loadu_ps(sp.add(i)))) };
        i += 8;
    }
    if i < n {  // the tail through a zero-padded register
        let mut buf = [0.0f32; 8];
        buf[..n - i].copy_from_slice(&src[i..]);
        let r = _mm256_round_ps::<IMM>(unsafe { _mm256_loadu_ps(buf.as_ptr()) });
        unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), r) };
        dst[i..].copy_from_slice(&buf[..n - i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn relu_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let m = _mm256_max_ps(x, zero);
        let isnan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_blendv_ps(m, x, isnan)) };
        i += 8;
    }
    while i < n {
        let x = unsafe { *sp.add(i) };
        unsafe { *dp.add(i) = if x < 0.0 { 0.0 } else { x } };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_ps_avx2(x: __m256) -> __m256 {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let ax = _mm256_and_ps(x, abs_mask);
    let sign = _mm256_andnot_ps(abs_mask, x);
    // |x| < 1/4: x + x^3 * Q(x^2), Q a degree-4 fit of (tanh(x)/x - 1)/x^2 on x^2 in [0, 1/16] (relative error 0.011 float32 half-ulps)
    let x2 = _mm256_mul_ps(x, x);
    let mut p = _mm256_set1_ps(-8.324_3e-3);
    for c in [2.184_04e-2, -5.396_761e-2, 1.333_333_3e-1, -3.333_333_4e-1] {
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(c));
    }
    let small = _mm256_fmadd_ps(x, _mm256_mul_ps(x2, p), x);
    // |x| >= 1/4: (E - 1) / (E + 1) with E = e^(2|x|) carried as a hi/lo pair. Numerator and denominator are formed with TwoSum so
    // neither loses bits, and the quotient is corrected by its residual, so the result is rounded once. The clamp makes E finite
    // and the result exactly 1 where tanh rounds to 1.
    let z = _mm256_min_ps(ax, _mm256_set1_ps(9.1));
    let (eh, el) = unsafe { exp_hilo_tab_ps_avx2(_mm256_add_ps(z, z)) };
    let one = _mm256_set1_ps(1.0);
    let neg_one = _mm256_set1_ps(-1.0);
    let two_sum = |a: __m256, b: __m256| {
        let s = _mm256_add_ps(a, b);
        let bb = _mm256_sub_ps(s, a);
        (s, _mm256_add_ps(_mm256_sub_ps(a, _mm256_sub_ps(s, bb)), _mm256_sub_ps(b, bb)))
    };
    let (n_hi, n_e) = two_sum(eh, neg_one);
    let (d_hi, d_e) = two_sum(eh, one);
    let n_lo = _mm256_add_ps(n_e, el);
    let d_lo = _mm256_add_ps(d_e, el);
    let inv = _mm256_div_ps(one, d_hi);
    let q0 = _mm256_mul_ps(n_hi, inv);
    let resid = _mm256_fnmadd_ps(q0, d_lo, _mm256_add_ps(_mm256_fnmadd_ps(q0, d_hi, n_hi), n_lo));
    let large = _mm256_or_ps(_mm256_fmadd_ps(resid, inv, q0), sign);
    let is_small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.25), _CMP_LT_OQ);
    let isnan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    _mm256_blendv_ps(_mm256_blendv_ps(large, small, is_small), x, isnan)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_f32_avx2_impl(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), tanh_ps_avx2(x)) };
        i += 8;
    }
    while i < n {
        unsafe { *dp.add(i) = (*sp.add(i)).tanh() };
        i += 1;
    }
}

pub fn tanh_f32_slice(src: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { tanh_f32_avx2_impl(src, dst) };
        return true;
    }
    #[cfg(target_arch = "aarch64")]
    {
        return super::simd_arm::tanh_f32_slice(src, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

pub fn sigmoid_f32_slice(src: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { sigmoid_f32_avx2_impl(src, dst) };
        return true;
    }
    false
}

pub fn silu_f32_slice(src: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { silu_f32_avx2_impl(src, dst) };
        return true;
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn clamp_f32_avx2_impl(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let lov = _mm256_set1_ps(lo);
    let hiv = _mm256_set1_ps(hi);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = unsafe { _mm256_loadu_ps(sp.add(i)) };
        // max/min return their SECOND operand when either is NaN, so x goes second and NaN propagates like `f32::clamp`
        let r = _mm256_min_ps(hiv, _mm256_max_ps(lov, x));
        unsafe { _mm256_storeu_ps(dp.add(i), r) };
        i += 8;
    }
    while i < n {
        let x = unsafe { *sp.add(i) };
        unsafe { *dp.add(i) = x.clamp(lo, hi) };
        i += 1;
    }
}

pub fn clamp_f32_slice(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { clamp_f32_avx2_impl(src, dst, lo, hi) };
        return true;
    }
    false
}

pub fn relu_f32_slice(src: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { relu_f32_avx2_impl(src, dst) };
        return true;
    }
    #[cfg(target_arch = "aarch64")]
    {
        return super::simd_arm::relu_f32_slice(src, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_bias_row_f32_avx2_impl(row: &mut [f32], bias: &[f32]) {
    let n = row.len();
    let rp = row.as_mut_ptr();
    let bp = bias.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let r0 = unsafe { _mm256_loadu_ps(rp.add(i)) };
        let b0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        let r1 = unsafe { _mm256_loadu_ps(rp.add(i + 8)) };
        let b1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        unsafe {
            _mm256_storeu_ps(rp.add(i), _mm256_add_ps(r0, b0));
            _mm256_storeu_ps(rp.add(i + 8), _mm256_add_ps(r1, b1));
        }
        i += 16;
    }
    while i + 8 <= n {
        let r0 = unsafe { _mm256_loadu_ps(rp.add(i)) };
        let b0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        unsafe { _mm256_storeu_ps(rp.add(i), _mm256_add_ps(r0, b0)) };
        i += 8;
    }
    while i < n {
        unsafe { *rp.add(i) += *bp.add(i) };
        i += 1;
    }
}

pub fn add_bias_row_f32(row: &mut [f32], bias: &[f32]) -> bool {
    debug_assert_eq!(row.len(), bias.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { add_bias_row_f32_avx2_impl(row, bias) };
        return true;
    }
    false
}

/// Single-pass fused Adam / AdamW parameter update in AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn adam_step_f32_avx2_impl(
    p: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled: bool,
    inv_bc1: f32,
    inv_bc2: f32,
) {
    let n = p.len();
    let pp = p.as_mut_ptr();
    let gp = g.as_ptr();
    let mp = m.as_mut_ptr();
    let vp = v.as_mut_ptr();

    let vb1 = _mm256_set1_ps(beta1);
    let v1mb1 = _mm256_set1_ps(1.0 - beta1);
    let vb2 = _mm256_set1_ps(beta2);
    let v1mb2 = _mm256_set1_ps(1.0 - beta2);
    let v_inv_bc1 = _mm256_set1_ps(inv_bc1);
    let v_inv_bc2 = _mm256_set1_ps(inv_bc2);
    let v_lr = _mm256_set1_ps(lr);
    let v_eps = _mm256_set1_ps(eps);
    let v_wd = _mm256_set1_ps(weight_decay);
    let v_decay = _mm256_set1_ps(1.0 - lr * weight_decay);

    let mut i = 0usize;
    while i + 8 <= n {
        let mut pv = unsafe { _mm256_loadu_ps(pp.add(i)) };
        let mut gv = unsafe { _mm256_loadu_ps(gp.add(i)) };
        if weight_decay != 0.0 {
            if decoupled {
                pv = _mm256_mul_ps(pv, v_decay);
            } else {
                gv = _mm256_fmadd_ps(pv, v_wd, gv);
            }
        }
        let mv = unsafe { _mm256_loadu_ps(mp.add(i)) };
        let vv = unsafe { _mm256_loadu_ps(vp.add(i)) };
        let m_new = _mm256_fmadd_ps(vb1, mv, _mm256_mul_ps(v1mb1, gv));
        let g2 = _mm256_mul_ps(gv, gv);
        let v_new = _mm256_fmadd_ps(vb2, vv, _mm256_mul_ps(v1mb2, g2));
        unsafe {
            _mm256_storeu_ps(mp.add(i), m_new);
            _mm256_storeu_ps(vp.add(i), v_new);
        }
        let m_hat = _mm256_mul_ps(m_new, v_inv_bc1);
        let v_hat = _mm256_mul_ps(v_new, v_inv_bc2);
        let denom = _mm256_add_ps(_mm256_sqrt_ps(v_hat), v_eps);
        let step = _mm256_mul_ps(_mm256_div_ps(m_hat, denom), v_lr);
        unsafe { _mm256_storeu_ps(pp.add(i), _mm256_sub_ps(pv, step)) };
        i += 8;
    }
    while i < n {
        let mut pv = unsafe { *pp.add(i) };
        let mut gv = unsafe { *gp.add(i) };
        if weight_decay != 0.0 {
            if decoupled {
                pv *= 1.0 - lr * weight_decay;
            } else {
                gv += pv * weight_decay;
            }
        }
        let m_new = beta1 * unsafe { *mp.add(i) } + (1.0 - beta1) * gv;
        let v_new = beta2 * unsafe { *vp.add(i) } + (1.0 - beta2) * gv * gv;
        unsafe {
            *mp.add(i) = m_new;
            *vp.add(i) = v_new;
            *pp.add(i) = pv - lr * (m_new * inv_bc1) / ((v_new * inv_bc2).sqrt() + eps);
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adam_step_f32_slice(
    p: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled: bool,
    inv_bc1: f32,
    inv_bc2: f32,
) -> bool {
    debug_assert_eq!(p.len(), g.len());
    debug_assert_eq!(p.len(), m.len());
    debug_assert_eq!(p.len(), v.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            adam_step_f32_avx2_impl(p, g, m, v, lr, beta1, beta2, eps, weight_decay, decoupled, inv_bc1, inv_bc2);
        }
        return true;
    }
    false
}

/// Fused single-row LayerNorm backward (`dx`, accumulating `dw` & `db` into thread-local buffers).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_row_bwd_f32_avx2_impl(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
    eps: f32,
) {
    let n = x.len();
    let xp = x.as_ptr();
    let gp = g.as_ptr();
    let wp = w.as_ptr();
    let dxp = dx.as_mut_ptr();
    let dwp = dw.as_mut_ptr();
    let dbp = db.as_mut_ptr();

    let (hi, lo) = super::cpu::center_split(x);
    let (vhi, vlo) = (_mm256_set1_ps(hi), _mm256_set1_ps(lo));

    let mut vvar = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(xp.add(i)) }, vhi), vlo);
        vvar = _mm256_fmadd_ps(d, d, vvar);
        i += 8;
    }
    let mut var_sum = unsafe { hsum256_ps(vvar) };
    while i < n {
        let d = (unsafe { *xp.add(i) } - hi) - lo;
        var_sum += d * d;
        i += 1;
    }
    let inv_std = 1.0f32 / (var_sum / (n as f32) + eps).sqrt();
    let vinv = _mm256_set1_ps(inv_std);

    // Pass 2: compute sum1 = sum(g * w) and sum2 = sum(g * w * x_hat), plus accumulate dw & db
    let mut vs1 = _mm256_setzero_ps();
    let mut vs2 = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let xv = unsafe { _mm256_loadu_ps(xp.add(i)) };
        let gv = unsafe { _mm256_loadu_ps(gp.add(i)) };
        let wv = unsafe { _mm256_loadu_ps(wp.add(i)) };
        let xhat = _mm256_mul_ps(_mm256_sub_ps(_mm256_sub_ps(xv, vhi), vlo), vinv);
        let gxhat = _mm256_mul_ps(gv, wv);
        vs1 = _mm256_add_ps(vs1, gxhat);
        vs2 = _mm256_fmadd_ps(gxhat, xhat, vs2);
        let cur_dw = unsafe { _mm256_loadu_ps(dwp.add(i)) };
        let cur_db = unsafe { _mm256_loadu_ps(dbp.add(i)) };
        unsafe {
            _mm256_storeu_ps(dwp.add(i), _mm256_fmadd_ps(gv, xhat, cur_dw));
            _mm256_storeu_ps(dbp.add(i), _mm256_add_ps(cur_db, gv));
        }
        i += 8;
    }
    let mut s1 = unsafe { hsum256_ps(vs1) };
    let mut s2 = unsafe { hsum256_ps(vs2) };
    while i < n {
        let xhat = ((unsafe { *xp.add(i) } - hi) - lo) * inv_std;
        let gv = unsafe { *gp.add(i) };
        let gxhat = gv * unsafe { *wp.add(i) };
        s1 += gxhat;
        s2 += gxhat * xhat;
        unsafe {
            *dwp.add(i) += gv * xhat;
            *dbp.add(i) += gv;
        }
        i += 1;
    }

    // Pass 3: dx = inv_std * (g * w - (s1 + x_hat * s2) / n)
    let inv_n = 1.0f32 / (n as f32);
    let vm1 = _mm256_set1_ps(s1 * inv_n);
    let vm2 = _mm256_set1_ps(s2 * inv_n);
    i = 0;
    while i + 8 <= n {
        let xv = unsafe { _mm256_loadu_ps(xp.add(i)) };
        let gv = unsafe { _mm256_loadu_ps(gp.add(i)) };
        let wv = unsafe { _mm256_loadu_ps(wp.add(i)) };
        let xhat = _mm256_mul_ps(_mm256_sub_ps(_mm256_sub_ps(xv, vhi), vlo), vinv);
        let gxhat = _mm256_mul_ps(gv, wv);
        let sub = _mm256_fmadd_ps(xhat, vm2, vm1);
        let dxv = _mm256_mul_ps(_mm256_sub_ps(gxhat, sub), vinv);
        unsafe { _mm256_storeu_ps(dxp.add(i), dxv) };
        i += 8;
    }
    while i < n {
        let xhat = ((unsafe { *xp.add(i) } - hi) - lo) * inv_std;
        let gxhat = unsafe { *gp.add(i) * *wp.add(i) };
        unsafe { *dxp.add(i) = (gxhat - s1 * inv_n - xhat * (s2 * inv_n)) * inv_std };
        i += 1;
    }
}

pub fn layer_norm_row_bwd_f32(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
    eps: f32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { layer_norm_row_bwd_f32_avx2_impl(x, g, w, dx, dw, db, eps) };
        return true;
    }
    false
}

/// `atan` (`kind` 0), `asin` (1) or `acos` (2) of every element, evaluated in `f64` four lanes at a time and rounded once: the
/// result is correctly rounded except where the exact value lies within ~1e-11 (relative) of a rounding tie. `false` without AVX2.
pub fn atan_family_f32_slice(src: &[f32], dst: &mut [f32], kind: u8) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            match kind {
                0 => atan_family_impl::<0>(src, dst),
                1 => atan_family_impl::<1>(src, dst),
                _ => atan_family_impl::<2>(src, dst),
            }
        }
        return true;
    }
    let _ = (src, dst, kind);
    false
}

/// `atan(n / d)` for `n, d >= 0` (not both zero), with one division: the ratio is folded into `[-tan(pi/8), tan(pi/8)]` by
/// `atan(t) = pi/2 + atan(-1/t)` (t > tan(3 pi/8)) or `pi/4 + atan((t - 1) / (t + 1))` (t > tan(pi/8)), chosen by comparing `n`
/// with `d` times the thresholds so the fold needs no earlier division; then a degree-6 minimax polynomial in `z^2` (3e-12 relative).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn atan_ratio_pd(n: __m256d, d: __m256d) -> __m256d {
    let a = _mm256_cmp_pd::<_CMP_GT_OQ>(n, _mm256_mul_pd(d, _mm256_set1_pd(2.414_213_562_373_095)));
    let b = _mm256_cmp_pd::<_CMP_GT_OQ>(n, _mm256_mul_pd(d, _mm256_set1_pd(0.414_213_562_373_095_05)));
    let num = _mm256_blendv_pd(_mm256_blendv_pd(n, _mm256_sub_pd(n, d), b), _mm256_sub_pd(_mm256_setzero_pd(), d), a);
    let den = _mm256_blendv_pd(_mm256_blendv_pd(d, _mm256_add_pd(n, d), b), n, a);
    let off = _mm256_blendv_pd(_mm256_blendv_pd(_mm256_setzero_pd(), _mm256_set1_pd(std::f64::consts::FRAC_PI_4), b), _mm256_set1_pd(std::f64::consts::FRAC_PI_2), a);
    let z = _mm256_div_pd(num, den);
    let u = _mm256_mul_pd(z, z);
    let mut p = _mm256_set1_pd(-0.040_502_789_406_262_334);
    for c in [0.071_390_510_982_636_03, -0.090_297_288_763_058_9, 0.111_075_650_572_600_5, -0.142_856_155_802_776_47, 0.199_999_989_710_885_15, -0.333_333_333_316_703_3] {
        p = _mm256_fmadd_pd(p, u, _mm256_set1_pd(c));
    }
    _mm256_add_pd(off, _mm256_fmadd_pd(_mm256_mul_pd(z, u), p, z))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn atan_family_pd<const K: u8>(x: __m256d) -> __m256d {
    let sign = _mm256_set1_pd(-0.0);
    let ax = _mm256_andnot_pd(sign, x);
    let one = _mm256_set1_pd(1.0);
    // SAFETY: AVX2 and FMA are enabled for this function, which is only reached after the runtime check.
    unsafe { match K {
        0 => _mm256_or_pd(atan_ratio_pd(ax, one), _mm256_and_pd(x, sign)),
        1 => {
            // 1 - x^2 is exact in f64 (x has 24 bits); |x| > 1 makes it negative, so the root and the result are NaN
            let d = _mm256_sqrt_pd(_mm256_fnmadd_pd(ax, ax, one));
            _mm256_or_pd(atan_ratio_pd(ax, d), _mm256_and_pd(x, sign))
        }
        _ => {
            let y = _mm256_sqrt_pd(_mm256_fnmadd_pd(ax, ax, one));
            let r = atan_ratio_pd(y, ax);
            let neg = _mm256_cmp_pd::<_CMP_LT_OQ>(x, _mm256_setzero_pd());
            _mm256_blendv_pd(r, _mm256_sub_pd(_mm256_set1_pd(std::f64::consts::PI), r), neg)
        }
    } }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn atan_family_impl<const K: u8>(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0;
    // SAFETY: AVX2 is enabled; every load and store stays inside `src` / `dst` (`i + 4 <= n`, and the tail goes through a buffer).
    unsafe {
        while i + 4 <= n {
            let r = atan_family_pd::<K>(_mm256_cvtps_pd(_mm_loadu_ps(src.as_ptr().add(i))));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtpd_ps(r));
            i += 4;
        }
        if i < n {
            let mut buf = [0f32; 4];
            buf[..n - i].copy_from_slice(&src[i..]);
            let r = atan_family_pd::<K>(_mm256_cvtps_pd(_mm_loadu_ps(buf.as_ptr())));
            _mm_storeu_ps(buf.as_mut_ptr(), _mm256_cvtpd_ps(r));
            dst[i..].copy_from_slice(&buf[..n - i]);
        }
    }
}

/// `atan2(y, x)` of every pair, evaluated in `f64` four lanes at a time and rounded once, with the full special-value table (signed
/// zeros, infinities, NaN). `false` without AVX2. All three slices have one length.
pub fn atan2_f32_slice(y: &[f32], x: &[f32], dst: &mut [f32]) -> bool {
    debug_assert!(y.len() == x.len() && x.len() == dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { atan2_impl(y, x, dst) };
        return true;
    }
    let _ = (y, x, dst);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn atan2_pd(y: __m256d, x: __m256d) -> __m256d {
    // SAFETY: AVX2 and FMA are enabled for this function, which is only reached after the runtime check.
    unsafe {
        let sign = _mm256_set1_pd(-0.0);
        let (ay, ax) = (_mm256_andnot_pd(sign, y), _mm256_andnot_pd(sign, x));
        let zero = _mm256_setzero_pd();
        let inf = _mm256_set1_pd(f64::INFINITY);
        let mut r = atan_ratio_pd(ay, ax);
        // 0 / 0 for a pair of zeros, inf / inf for a pair of infinities: pi/4 there
        let both0 = _mm256_and_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(ay, zero), _mm256_cmp_pd::<_CMP_EQ_OQ>(ax, zero));
        let both_inf = _mm256_and_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(ay, inf), _mm256_cmp_pd::<_CMP_EQ_OQ>(ax, inf));
        r = _mm256_blendv_pd(r, zero, both0);
        r = _mm256_blendv_pd(r, _mm256_set1_pd(std::f64::consts::FRAC_PI_4), both_inf);
        // the sign bit of x (-0.0 included) puts the angle in the left half-plane
        let x_neg = _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_setzero_si256(), _mm256_castpd_si256(x)));
        r = _mm256_blendv_pd(r, _mm256_sub_pd(_mm256_set1_pd(std::f64::consts::PI), r), x_neg);
        _mm256_or_pd(r, _mm256_and_pd(y, sign))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn atan2_impl(y: &[f32], x: &[f32], dst: &mut [f32]) {
    let n = y.len();
    let mut i = 0;
    // SAFETY: AVX2 is enabled; every load and store stays inside the slices (`i + 4 <= n`, the tail goes through buffers).
    unsafe {
        while i + 4 <= n {
            let r = atan2_pd(_mm256_cvtps_pd(_mm_loadu_ps(y.as_ptr().add(i))), _mm256_cvtps_pd(_mm_loadu_ps(x.as_ptr().add(i))));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtpd_ps(r));
            i += 4;
        }
        if i < n {
            let (mut by, mut bx) = ([0f32; 4], [1f32; 4]);
            by[..n - i].copy_from_slice(&y[i..]);
            bx[..n - i].copy_from_slice(&x[i..]);
            let r = atan2_pd(_mm256_cvtps_pd(_mm_loadu_ps(by.as_ptr())), _mm256_cvtps_pd(_mm_loadu_ps(bx.as_ptr())));
            _mm_storeu_ps(by.as_mut_ptr(), _mm256_cvtpd_ps(r));
            dst[i..].copy_from_slice(&by[..n - i]);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod atan_family_tests {
    use super::*;

    #[test]
    fn atan2_matches_the_rounded_f64_function() {
        if !has_avx2_fma() {
            return;
        }
        let special = [0.0f32, -0.0, 1.0, -1.0, 2.0, -3.5, 1e-30, -1e30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-45];
        let (mut ys, mut xs) = (Vec::new(), Vec::new());
        for &a in &special {
            for &b in &special {
                ys.push(a);
                xs.push(b);
            }
        }
        let mut s = 0x1234_5679u32;
        for _ in 0..200_000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let (a, b) = (f32::from_bits(s), f32::from_bits(s.wrapping_mul(2_891_336_453).rotate_left(7)));
            ys.push(a);
            xs.push(b);
            ys.push(((s >> 8) as f32 / (1 << 24) as f32) - 0.5);
            xs.push(((s.rotate_left(13) >> 8) as f32 / (1 << 24) as f32) - 0.5);
        }
        let mut out = vec![0f32; ys.len()];
        assert!(atan2_f32_slice(&ys, &xs, &mut out));
        let mut off = 0;
        for ((&y, &x), &g) in ys.iter().zip(&xs).zip(&out) {
            let want = (y as f64).atan2(x as f64) as f32;
            if want.is_nan() {
                assert!(g.is_nan(), "atan2({y:?}, {x:?}) = {g:?}, want NaN");
            } else if g != want {
                off += 1;
                assert!((g.to_bits() as i64 - want.to_bits() as i64).abs() <= 1 && g.is_sign_negative() == want.is_sign_negative(), "atan2({y:?}, {x:?}) = {g:?}, want {want:?}");
            } else {
                assert_eq!(g.is_sign_negative(), want.is_sign_negative(), "sign of atan2({y:?}, {x:?})");
            }
        }
        assert!(off * 10_000 < ys.len(), "{off} of {} differ", ys.len());
    }

    /// Against the f64 library function rounded to f32: identical except in rare near-ties, never more than one ulp apart.
    #[test]
    fn matches_the_rounded_f64_functions() {
        if !has_avx2_fma() {
            return;
        }
        let mut xs: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e-30, 1e30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0000001, -1.5, 0.9999999];
        let mut s = 0x9E37_79B9u32;
        for _ in 0..200_000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            xs.push(f32::from_bits(s));
            xs.push(((s >> 8) as f32 / (1 << 24) as f32) * 2.0 - 1.0);
        }
        for (kind, f) in [(0u8, f64::atan as fn(f64) -> f64), (1, f64::asin), (2, f64::acos)] {
            let mut out = vec![0f32; xs.len()];
            assert!(atan_family_f32_slice(&xs, &mut out, kind));
            let mut off = 0;
            for (&x, &y) in xs.iter().zip(&out) {
                let want = f(x as f64) as f32;
                if want.is_nan() {
                    assert!(y.is_nan(), "kind {kind} x {x}: want NaN, got {y}");
                } else if y != want {
                    off += 1;
                    let (a, b) = (y.to_bits() as i64, want.to_bits() as i64);
                    assert!((a - b).abs() <= 1 && y.is_sign_negative() == want.is_sign_negative(), "kind {kind} x {x}: got {y}, want {want}");
                }
            }
            assert!(off * 10_000 < xs.len(), "kind {kind}: {off} of {} differ", xs.len());
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
/// The `(hi, lo)` exponential feeds sigmoid/silu/tanh: `hi + lo` must be within a few hundredths of an ulp of the true value.
mod exp_hilo_tests {
    use super::*;
    #[test]
    fn exp_hilo_pair_is_accurate() {
        if !has_avx2_fma() {
            return;
        }
        for (lo, hi) in [(0.5f32, 1.0f32), (1.0, 2.0), (2.0, 4.0), (4.0, 9.0)] {
            let mut worst = 0f64;
            let mut mean = 0f64;
            let n = 20000;
            for i in 0..n {
                let x = lo + (hi - lo) * (i as f32) / (n as f32);
                let (h, l) = unsafe {
                    let (h, l) = exp_hilo_ps_avx2(_mm256_set1_ps(x));
                    let mut a = [0f32; 8];
                    let mut b = [0f32; 8];
                    _mm256_storeu_ps(a.as_mut_ptr(), h);
                    _mm256_storeu_ps(b.as_mut_ptr(), l);
                    (a[0], b[0])
                };
                let r = (x as f64).exp();
                let ulp = (h.to_bits() as i64 - 1) as u32;
                let ulp = (h - f32::from_bits(ulp)) as f64;
                let e = ((h as f64 + l as f64) - r).abs() / ulp;
                worst = worst.max(e);
                mean += e / n as f64;
            }
            assert!(worst < 0.06, "exp_hilo [{lo},{hi}): worst {worst:.4} ulp(hi), mean {mean:.4}");
        }
    }

    #[test]
    fn table_exp_hilo_pair_is_accurate() {
        if !has_avx2_fma() {
            return;
        }
        // the ranges tanh (2|x| up to 18.2) and sigmoid (-|x| down to -87) feed it; below about -80 the low half is subnormal and
        // the pair degrades towards a plain float32 (as for the two-scale kernel)
        for (lo, hi) in [(-80.0f32, -20.0f32), (-20.0, -4.0), (-4.0, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 2.0), (2.0, 9.0), (9.0, 18.5)] {
            let (mut worst, mut wx) = (0f64, 0f32);
            let n = 200_000;
            for i in 0..n {
                let x = lo + (hi - lo) * (i as f32) / (n as f32);
                let (h, l) = unsafe {
                    let (h, l) = exp_hilo_tab_ps_avx2(_mm256_set1_ps(x));
                    let mut a = [0f32; 8];
                    let mut b = [0f32; 8];
                    _mm256_storeu_ps(a.as_mut_ptr(), h);
                    _mm256_storeu_ps(b.as_mut_ptr(), l);
                    (a[0], b[0])
                };
                let r = (x as f64).exp();
                let ulp = (h - f32::from_bits(h.to_bits() - 1)) as f64;
                let e = ((h as f64 + l as f64) - r).abs() / ulp;
                if e > worst {
                    (worst, wx) = (e, x);
                }
            }
            assert!(worst < 0.005, "table exp_hilo [{lo},{hi}): worst {worst:.4} ulp(hi) at {wx}");
        }
    }
}
