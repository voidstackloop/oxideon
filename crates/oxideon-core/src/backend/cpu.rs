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
/// Parallel thresholds of the AVX2 transcendental kernels. Waking the pool costs ~20 us here, so `exp` (~0.6 ns per
/// element on one core) stays on one thread up to ~96K elements (16K took 28.6 us in parallel against 8 us alone);
/// tanh / sigmoid / gelu / silu (~1.3 ns per element) cross over near 16K, the previous threshold. With the table-driven
/// exponential pair tanh (~0.93 ns) and sigmoid (~0.72 ns) are cheaper and cross over near 40K (16K: 26 us in parallel against
/// 15 us alone).
const SIMD_EXP_PAR_MIN: usize = 96 * 1024;
const SIMD_TRANSCENDENTAL_PAR_MIN: usize = 16384;
const SIMD_TANH_SIGMOID_PAR_MIN: usize = 40 * 1024;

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
    if a.len() >= par_min {
        out.par_chunks_mut(chunk).zip(a.par_chunks(chunk)).for_each(kernel);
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
        out.par_chunks_mut(EW_CHUNK).zip(a.par_chunks(EW_CHUNK)).zip(b.par_chunks(EW_CHUNK)).for_each(kernel);
        return out;
    }
    kernel(((&mut out, a), b));
    out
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
    match op {
        UnaryOp::Neg => cheap!(UnaryOp::Neg),
        UnaryOp::Abs => cheap!(UnaryOp::Abs),
        UnaryOp::Sign => cheap!(UnaryOp::Sign),
        UnaryOp::Exp => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_EXP_PAR_MIN {
                    out.par_chunks_mut(8192).zip(a.par_chunks(8192)).for_each(|(o, s)| {
                        super::simd_x86::exp_f32_slice(s, o);
                    });
                    return out;
                }
                super::simd_x86::exp_f32_slice(a, &mut out);
                return out;
            }
            arm!(UnaryOp::Exp)
        }
        UnaryOp::Ln => arm!(UnaryOp::Ln),
        UnaryOp::Sqrt => cheap!(UnaryOp::Sqrt),
        UnaryOp::Rsqrt => arm!(UnaryOp::Rsqrt),
        UnaryOp::Sin => arm!(UnaryOp::Sin),
        UnaryOp::Cos => arm!(UnaryOp::Cos),
        UnaryOp::Tanh => {
            if super::simd_x86::has_avx2_fma() {
                let mut out = crate::pool::take::<f32>(a.len()).unwrap_or_else(|| vec![0.0; a.len()]);
                #[cfg(feature = "rayon")]
                if a.len() >= SIMD_TANH_SIGMOID_PAR_MIN {
                    out.par_chunks_mut(8192).zip(a.par_chunks(8192)).for_each(|(o, s)| {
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
                    out.par_chunks_mut(8192).zip(a.par_chunks(8192)).for_each(|(o, s)| {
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
                if a.len() >= CHEAP_PAR_MIN {
                    out.par_chunks_mut(CHEAP_CHUNK).zip(a.par_chunks(CHEAP_CHUNK)).for_each(|(o, s)| {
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
                    out.par_chunks_mut(8192).zip(a.par_chunks(8192)).for_each(|(o, s)| {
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
                    out.par_chunks_mut(8192).zip(a.par_chunks(8192)).for_each(|(o, s)| {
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
        UnaryOp::Softplus => arm!(UnaryOp::Softplus),
        UnaryOp::Square => cheap!(UnaryOp::Square),
        UnaryOp::Recip => cheap!(UnaryOp::Recip),
        UnaryOp::Floor => cheap!(UnaryOp::Floor),
        UnaryOp::Ceil => cheap!(UnaryOp::Ceil),
        UnaryOp::Round => cheap!(UnaryOp::Round),
        UnaryOp::Erf => arm!(UnaryOp::Erf),
        // the common integer powers as multiplications (they vectorize; `powf` is a libm call per element)
        UnaryOp::Powf(p) if p == 2.0 => cheap!(UnaryOp::Square),
        UnaryOp::Powf(p) if p == -1.0 => cheap!(UnaryOp::Recip),
        UnaryOp::Powf(p) => arm!(UnaryOp::Powf(p)),
        UnaryOp::AddScalar(v) => cheap!(UnaryOp::AddScalar(v)),
        UnaryOp::MulScalar(v) => cheap!(UnaryOp::MulScalar(v)),
        UnaryOp::Clamp(lo, hi) => cheap!(UnaryOp::Clamp(lo, hi)),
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
        out.par_chunks_mut(post).enumerate().for_each(|(p, d)| body(p, d));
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

/// [`add_f32_into_f64`] over a whole matrix, in parallel when it is large.
pub(crate) fn add_f32_into_f64_par(acc: &mut [f64], row: &[f32]) {
    #[cfg(feature = "rayon")]
    if acc.len() >= 1 << 16 {
        acc.par_chunks_mut(1 << 14).zip(row.par_chunks(1 << 14)).for_each(|(a, r)| add_f32_into_f64(a, r));
        return;
    }
    add_f32_into_f64(acc, row);
}

/// `acc[j] += row[j]` with the `f32` row converted to `f64`: a sum over many rows accumulates without the rounding of a long `f32` run.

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
    if src.len() >= HALF_CONVERT_PAR {
        dst.par_chunks_mut(HALF_CONVERT_PAR / 4).zip(src.par_chunks(HALF_CONVERT_PAR / 4)).for_each(|(d, s)| run(s, d));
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
    if src.len() >= HALF_CONVERT_PAR {
        dst.par_chunks_mut(HALF_CONVERT_PAR / 4).zip(src.par_chunks(HALF_CONVERT_PAR / 4)).for_each(|(d, s)| run(s, d));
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
    if src.len() >= HALF_CONVERT_PAR {
        dst.par_chunks_mut(HALF_CONVERT_PAR / 4).zip(src.par_chunks(HALF_CONVERT_PAR / 4)).for_each(|(d, s)| {
            for (o, &x) in d.iter_mut().zip(s) {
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
        return a.par_chunks(16384).zip(b.par_chunks(16384)).map(|(x, y)| dot_f64_chunk(x, y)).sum::<f64>();
    }
    dot_f64_chunk(a, b)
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
    if total >= 16384 {
        out.par_chunks_mut(cols).zip(full.par_chunks(cols)).with_min_len((16384 / cols).max(1)).for_each(kernel);
        return (!declined.load(std::sync::atomic::Ordering::Relaxed)).then_some(out);
    }
    out.chunks_mut(cols).zip(full.chunks(cols)).for_each(kernel);
    (!declined.load(std::sync::atomic::Ordering::Relaxed)).then_some(out)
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
            if a.len() >= CHEAP_PAR_MIN {
                out.par_chunks_mut(CHEAP_CHUNK)
                    .zip(a.par_chunks(CHEAP_CHUNK))
                    .zip(b.par_chunks(CHEAP_CHUNK))
                    .for_each(|((o, sa), sb)| {
                        $simd_fn(sa, sb, o);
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
        BinaryOp::Pow => arm!(BinaryOp::Pow),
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
        for j0 in (0..cols).step_by(TILE) {
            let j1 = (j0 + TILE).min(cols);
            for j in j0..j1 {
                let col = (base + j as isize * sc) as usize + i0;
                for (ii, &x) in v[col..col + h].iter().enumerate() {
                    out[ii * cols + j] = x;
                }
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
    let shape = la.shape();
    let nd = shape.len();
    if nd == 0 {
        return None;
    }
    let total: usize = shape.iter().product();
    let cols = shape[nd - 1];
    if total == 0 || cols == 0 {
        return Some(Vec::new());
    }
    let (lo, hi) = layout_extent(la)?;
    if lo < 0 || hi as usize >= a.len() {
        return None;
    }
    let s = la.strides()[nd - 1];
    let lead = &shape[..nd - 1];
    let ls = &la.strides()[..nd - 1];
    let o = la.offset() as isize;
    let row = |r: usize, out: &mut [U]| {
        let (mut p, mut rem) = (o, r);
        for d in (0..lead.len()).rev() {
            let c = (rem % lead[d]) as isize;
            rem /= lead[d];
            p += c * ls[d];
        }
        let p = p as usize;
        match s {
            1 => out.iter_mut().zip(&a[p..p + cols]).for_each(|(dst, &x)| *dst = f(x)),
            0 => {
                let y = f(a[p]);
                out.iter_mut().for_each(|dst| *dst = y);
            }
            s if s > 1 => out.iter_mut().zip(a[p..].iter().step_by(s as usize)).for_each(|(dst, &x)| *dst = f(x)),
            // a reversed row (flip): read the row's span backwards as a slice
            -1 => out.iter_mut().zip(a[p + 1 - cols..=p].iter().rev()).for_each(|(dst, &x)| *dst = f(x)),
            _ => {
                for (j, dst) in out.iter_mut().enumerate() {
                    *dst = f(a[(p as isize + j as isize * s) as usize]);
                }
            }
        }
    };
    // every element is written below, so a pooled buffer's old contents never show
    let mut out = crate::pool::take::<U>(total).unwrap_or_else(|| vec![U::default(); total]);
    #[cfg(feature = "rayon")]
    if total >= 16384 {
        out.par_chunks_mut(cols).enumerate().for_each(|(r, chunk)| row(r, chunk));
        return Some(out);
    }
    out.chunks_mut(cols).enumerate().for_each(|(r, chunk)| row(r, chunk));
    Some(out)
}

/// Binary kernel for two arbitrary layouts of one shape (broadcast dims have stride 0, views any stride): the leading
/// dimensions are walked row by row (in parallel for large outputs) and the last dimension runs as a tight loop, with
/// slice-based fast paths for the stride pairs that occur in practice. `None` if a layout does not fit its storage.
fn strided_binary<T, F>(a: &[T], la: &Layout, b: &[T], lb: &Layout, f: F) -> Option<Vec<T>>
where
    T: Copy + Default + Send + Sync + 'static,
    F: Fn(T, T) -> T + Sync,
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
        let mut out = crate::pool::take::<T>(total).unwrap_or_else(|| vec![T::default(); total]);
        #[cfg(feature = "rayon")]
        if total >= 16384 {
            out.par_chunks_mut(8192)
                .zip(sa.par_chunks(8192))
                .zip(sb.par_chunks(8192))
                .for_each(|((o, x), y)| {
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
    let row = |r: usize, out: &mut [T]| {
        // storage offsets of the first element of row `r`
        let (mut pa, mut pb, mut rem) = (oa, ob, r);
        for d in (0..lead.len()).rev() {
            let c = (rem % lead[d]) as isize;
            rem /= lead[d];
            pa += c * lsa[d];
            pb += c * lsb[d];
        }
        let (pa, pb) = (pa as usize, pb as usize);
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
    let mut out = crate::pool::take::<T>(total).unwrap_or_else(|| vec![T::default(); total]);
    #[cfg(feature = "rayon")]
    if total >= 16384 {
        let group = (EW_CHUNK / cols).max(1);
        out.par_chunks_mut(cols * group).enumerate().for_each(|(gi, block)| block.chunks_mut(cols).enumerate().for_each(|(k, o)| row(gi * group + k, o)));
        return Some(out);
    }
    out.chunks_mut(cols).enumerate().for_each(|(r, o)| row(r, o));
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
    SquareFromInput,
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
    if x.len() >= CHEAP_PAR_MIN {
        out.par_chunks_mut(CHEAP_CHUNK).zip(x.par_chunks(CHEAP_CHUNK)).for_each(|(d, c)| apply(d, c, s, op, scalar_left));
        return Some(out);
    }
    apply(&mut out, x, s, op, scalar_left);
    Some(out)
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
    #[cfg(feature = "rayon")]
    if dst.len() >= PAR_MEM_MIN {
        dst.par_chunks_mut(PAR_MEM_CHUNK).for_each(|c| c.fill(value.clone()));
        return;
    }
    dst.fill(value);
}

/// `dst.copy_from_slice(src)`, across threads for large buffers (public for the Python bindings' host transfers).
#[doc(hidden)]
pub fn par_copy<T: Copy + Send + Sync>(dst: &mut [T], src: &[T]) {
    #[cfg(feature = "rayon")]
    if dst.len() >= PAR_MEM_MIN {
        dst.par_chunks_mut(PAR_MEM_CHUNK).zip(src.par_chunks(PAR_MEM_CHUNK)).for_each(|(d, s)| d.copy_from_slice(s));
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
            _ => None,
        }
    };
    ($x:expr, $op:expr, unsigned) => {
        match $op {
            UnaryOp::Neg => Some($x.wrapping_neg()),
            UnaryOp::Abs => Some($x),
            UnaryOp::Square => Some($x.wrapping_mul($x)),
            UnaryOp::Sign => Some(($x != 0) as _),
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
            (Self::Bool(d), Self::Bool(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::U8(d), Self::U8(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::I8(d), Self::I8(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::I16(d), Self::I16(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::U16(d), Self::U16(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::U32(d), Self::U32(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::U64(d), Self::U64(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::I32(d), Self::I32(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::I64(d), Self::I64(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::F16(d), Self::F16(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::BF16(d), Self::BF16(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::F8E4M3(d), Self::F8E4M3(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::F8E5M2(d), Self::F8E5M2(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::F32(d), Self::F32(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::F64(d), Self::F64(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::C64(d), Self::C64(s)) if d.len() == s.len() => d.copy_from_slice(s),
            (Self::C128(d), Self::C128(s)) if d.len() == s.len() => d.copy_from_slice(s),
            _ => return false,
        }
        true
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
                    if n_out >= CHEAP_PAR_MIN {
                        buf.par_chunks_mut(CHEAP_CHUNK).for_each(|c| c.fill(x));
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
                            out.par_chunks_mut(cols).enumerate().for_each(|(r, row_out)| {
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
        let non_finite = |c: &[f32]| c.iter().fold(false, |bad, x| bad | (x.to_bits() & 0x7f80_0000 == 0x7f80_0000));
        #[cfg(feature = "rayon")]
        let bad = if total >= 16384 { src.par_chunks(EW_CHUNK).any(non_finite) } else { non_finite(src) };
        #[cfg(not(feature = "rayon"))]
        let bad = non_finite(src);
        if bad {
            return None;
        }
        let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
        let row_fn = |(src_row, dst_row): (&[f32], &mut [f32])| {
            // (the row is finite, so a compare-select max vectorizes)
            let m = src_row.iter().fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m });
            // ln(sum exp(x - m)) with the elements equal to the maximum counted separately: their terms are exactly 1, so the
            // rest (`tail`) is summed on its own in f64 and a dominant element gives ln(1 + tail) = ln_1p(tail) instead of the
            // ln of a rounded 1.00001, which has lost most of its digits. The exponentials go through the SIMD kernel a block
            // at a time (a branch per element kept the scalar loop from vectorizing).
            let (mut tail, mut at_max) = (0.0f64, 0usize);
            let mut shifted = [0.0f32; 64];
            let mut e = [0.0f32; 64];
            for (s_blk, d_blk) in src_row.chunks(64).zip(dst_row.chunks_mut(64)) {
                let n = s_blk.len();
                for ((t, d), &x) in shifted[..n].iter_mut().zip(d_blk.iter_mut()).zip(s_blk) {
                    *t = x - m;
                    *d = x;
                }
                if !super::simd_x86::exp_f32_slice(&shifted[..n], &mut e[..n]) {
                    e[..n].iter_mut().zip(&shifted[..n]).for_each(|(e, &t)| *e = fast_exp_f32(t));
                }
                for (&t, &ev) in shifted[..n].iter().zip(&e[..n]) {
                    if t < 0.0 {
                        tail += ev as f64;
                    } else {
                        at_max += 1;
                    }
                }
            }
            let ln_sum = if at_max == 1 { tail.ln_1p() } else { (at_max as f64 + tail).ln() };
            // (x - m) is exact in f64, so the output is rounded once
            for d in dst_row.iter_mut() {
                *d = ((*d as f64 - m as f64) - ln_sum) as f32;
            }
        };
        #[cfg(feature = "rayon")]
        if total >= 16384 {
            let block = cols * (EW_CHUNK / cols).max(1);
            src.par_chunks(block)
                .zip(out.par_chunks_mut(block))
                .for_each(|(s, d)| s.chunks(cols).zip(d.chunks_mut(cols)).for_each(row_fn));
            return Some(Self::F32(out));
        }
        src.chunks(cols).zip(out.chunks_mut(cols)).for_each(row_fn);
        Some(Self::F32(out))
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
                let bad = src.par_chunks(EW_CHUNK).any(non_finite);
                #[cfg(not(feature = "rayon"))]
                let bad = non_finite(src);
                if bad {
                    return None;
                }
                let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
                let row_fn = |(src_row, dst_row): (&[f32], &mut [f32])| {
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
                };
                #[cfg(feature = "rayon")]
                if total >= 16384 {
                    // several rows per task (about EW_CHUNK elements), not one task per row
                    let block = cols * (EW_CHUNK / cols).max(1);
                    src.par_chunks(block)
                        .zip(out.par_chunks_mut(block))
                        .for_each(|(s, d)| s.chunks(cols).zip(d.chunks_mut(cols)).for_each(row_fn));
                    return Some(Self::F32(out));
                }
                src.chunks(cols).zip(out.chunks_mut(cols)).for_each(row_fn);
                Some(Self::F32(out))
            }
            Self::F64(v) => {
                let range = layout.contiguous_range_in(v.len())?;
                let src = &v[range];
                if src.iter().any(|&x| !x.is_finite()) {
                    return None;
                }
                let mut out = vec![0.0f64; total];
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
                #[cfg(feature = "rayon")]
                if total >= 16384 {
                    src.par_chunks(cols)
                        .zip(out.par_chunks_mut(cols))
                        .for_each(row_fn);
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
                    src.par_chunks(block).zip(out.par_chunks_mut(block)).for_each(|(s, o)| s.chunks(d).zip(o.chunks_mut(d)).for_each(row_fn));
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
                let gr = g_layout.contiguous_range_in(gv.len())?;
                let xr = x_layout.contiguous_range_in(xv.len())?;
                let gs = &gv[gr];
                let xs = &xv[xr];
                let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
                const INV_SQRT2PI: f32 = 0.398_942_3;
                let chunk_fn = |((dst, g_c), x_c): ((&mut [f32], &[f32]), &[f32])| {
                    if super::simd_x86::gelu_backward_f32_slice(g_c, x_c, dst) {
                        return;
                    }
                    for ((o, &g), &xv) in dst.iter_mut().zip(g_c).zip(x_c) {
                        let cdf = fast_norm_cdf_f32(xv);
                        let pdf = fast_exp_f32(-0.5 * xv * xv) * INV_SQRT2PI;
                        *o = g * (cdf + xv * pdf);
                    }
                };
                #[cfg(feature = "rayon")]
                if total >= 16384 {
                    out.par_chunks_mut(8192)
                        .zip(gs.par_chunks(8192))
                        .zip(xs.par_chunks(8192))
                        .for_each(chunk_fn);
                    return Some(Self::F32(out));
                }
                chunk_fn(((&mut out, gs), xs));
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
            if out.len() >= CHEAP_PAR_MIN {
                out.par_chunks_mut(CHUNK).enumerate().for_each(body);
                return;
            }
            out.chunks_mut(CHUNK).enumerate().for_each(body);
        }
        match kind {
            UnaryBwd::TanhFromOutput => pass(&mut out, g_s, scalar_g, a_s, |y| 1.0 - y * y),
            UnaryBwd::SigmoidFromOutput => pass(&mut out, g_s, scalar_g, a_s, |y| y * (1.0 - y)),
            UnaryBwd::ExpFromOutput => pass(&mut out, g_s, scalar_g, a_s, |y| y),
            UnaryBwd::ReluFromInput => pass(&mut out, g_s, scalar_g, a_s, |x| if x > 0.0 { 1.0 } else { 0.0 }),
            UnaryBwd::SquareFromInput => pass(&mut out, g_s, scalar_g, a_s, |x| 2.0 * x),
        }
        Some(Self::F32(out))
    }

    pub fn unary_op(&self, layout: &Layout, op: UnaryOp) -> Result<Self> {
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
                            out.par_chunks_mut(8192).zip(src.par_chunks(8192)).for_each(|(o, s)| {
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
                        out.par_chunks_mut(8192).zip(src.par_chunks(8192)).for_each(|(o, s)| {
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
                            out.par_chunks_mut(cols).enumerate().for_each(|(r, row_out)| {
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
            Self::F64(v) => run_unary!(F64, v, |x: f64| eval_unary_f64(x, op)),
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
            Self::I32(v) => run_unary!(I32, v, |x: i32| int_unary_exact!(x, op, signed).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64 as i32)),
            Self::I64(v) => run_unary!(I64, v, |x: i64| int_unary_exact!(x, op, signed).unwrap_or_else(|| eval_unary_f64(x as f64, op) as i64)),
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
            let bases = self.to_vec::<i64>(lhs_l);
            let exps = rhs.to_vec::<i64>(rhs_l);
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
                            #[cfg(feature = "rayon")]
                            out.par_iter_mut().zip(sa.par_iter().zip(sb.par_iter())).for_each(|(o, (&x, &y))| *o = ($f)(x, y));
                            #[cfg(not(feature = "rayon"))]
                            out.iter_mut().zip(sa.iter().zip(sb.iter())).for_each(|(o, (&x, &y))| *o = ($f)(x, y));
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
                                #[cfg(feature = "rayon")]
                                out.par_iter_mut().zip(sa.par_iter()).for_each(|(o, &x)| *o = ($f)(x, b_val));
                                #[cfg(not(feature = "rayon"))]
                                out.iter_mut().zip(sa.iter()).for_each(|(o, &x)| *o = ($f)(x, b_val));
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
                                #[cfg(feature = "rayon")]
                                out.par_iter_mut().zip(sb.par_iter()).for_each(|(o, &y)| *o = ($f)(a_val, y));
                                #[cfg(not(feature = "rayon"))]
                                out.iter_mut().zip(sb.iter()).for_each(|(o, &y)| *o = ($f)(a_val, y));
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                run_bin!(F32, a, b, |x: f32, y: f32| eval_bin_f32(x, y, op))
            }
            (Self::F64(a), Self::F64(b)) => {
                run_bin!(F64, a, b, |x: f64, y: f64| eval_bin_f64(x, y, op))
            }
            (Self::C64(a), Self::C64(b)) => {
                run_bin!(C64, a, b, |x: [f32; 2], y: [f32; 2]| eval_bin_c64(x, y, op))
            }
            (Self::C128(a), Self::C128(b)) => {
                run_bin!(C128, a, b, |x: [f64; 2], y: [f64; 2]| eval_bin_c128(x, y, op))
            }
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
                        let sa = &$a[ra];
                        let sb = &$b[rb];
                        #[cfg(feature = "rayon")]
                        if sa.len() >= 16384 {
                            return Ok(Self::Bool(
                                sa.par_iter()
                                    .zip(sb.par_iter())
                                    .map(|(&x, &y)| ($cmp_fn)(x, y))
                                    .collect(),
                            ));
                        }
                        Ok(Self::Bool(
                            sa.iter()
                                .zip(sb.iter())
                                .map(|(&x, &y)| ($cmp_fn)(x, y))
                                .collect(),
                        ))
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
                            #[cfg(feature = "rayon")]
                            if sa.len() >= 16384 {
                                return Ok(Self::Bool(
                                    sa.par_iter().map(|&x| ($cmp_fn)(x, b_val)).collect(),
                                ));
                            }
                            return Ok(Self::Bool(
                                sa.iter().map(|&x| ($cmp_fn)(x, b_val)).collect(),
                            ));
                        }
                        // 2. Scalar broadcast LHS
                        if lhs_l.strides().iter().all(|&s| s == 0)
                            && rhs_l.contiguous_range_in($b.len()).is_some()
                        {
                            let rb = rhs_l.contiguous_range_in($b.len()).unwrap();
                            let a_val = $a[lhs_l.offset()];
                            let sb = &$b[rb];
                            #[cfg(feature = "rayon")]
                            if sb.len() >= 16384 {
                                return Ok(Self::Bool(
                                    sb.par_iter().map(|&y| ($cmp_fn)(a_val, y)).collect(),
                                ));
                            }
                            return Ok(Self::Bool(
                                sb.iter().map(|&y| ($cmp_fn)(a_val, y)).collect(),
                            ));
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                                    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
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
                        // General fallback
                        Ok(Self::Bool(
                            lhs_l
                                .storage_offsets()
                                .zip(rhs_l.storage_offsets())
                                .map(|(ia, ib)| ($cmp_fn)($a[ia], $b[ib]))
                                .collect(),
                        ))
                    }
                }
            }};
        }

        match (self, rhs) {
            (Self::F32(a), Self::F32(b)) => {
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
                    let mut out = vec![Default::default(); sa.len()];
                    #[cfg(feature = "rayon")]
                    if sa.len() >= CHEAP_PAR_MIN {
                        out.par_chunks_mut(CHEAP_CHUNK).zip(sa.par_chunks(CHEAP_CHUNK).zip(sb.par_chunks(CHEAP_CHUNK))).for_each(
                            |(o, (a, b))| o.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (&x, &y))| *o = f(x, y)),
                        );
                        return Ok(Self::$variant(out));
                    }
                    out.iter_mut().zip(sa.iter().zip(sb)).for_each(|(o, (&x, &y))| *o = f(x, y));
                    return Ok(Self::$variant(out));
                }
                let out = lhs_l
                    .storage_offsets()
                    .zip(rhs_l.storage_offsets())
                    .map(|(i, j)| {
                        let x = $av[i];
                        let y = $bv[j];
                        match op {
                            BitOp::And => x & y,
                            BitOp::Or => x | y,
                            BitOp::Xor => x ^ y,
                        }
                    })
                    .collect();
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
        let out: Vec<bool> = a
            .into_iter()
            .zip(b)
            .map(|(x, y)| match op {
                LogicOp::And => x && y,
                LogicOp::Or => x || y,
                LogicOp::Xor => x ^ y,
            })
            .collect();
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
            if n >= CHEAP_PAR_MIN {
                out.par_chunks_mut(CHEAP_CHUNK).enumerate().for_each(|(i, o)| run(i * CHEAP_CHUNK, o));
                return out;
            }
            run(0, &mut out);
            out
        }
        macro_rules! typed_flags {
            ($v:expr, $conv:expr) => {
                if let Some(r) = layout.contiguous_range_in($v.len()) {
                    let conv = $conv;
                    return Ok(Self::Bool(match op {
                        PredOp::IsNan => flags(&$v[r], |x| conv(x).is_nan()),
                        PredOp::IsInf => flags(&$v[r], |x| conv(x).is_infinite()),
                        PredOp::IsFinite => flags(&$v[r], |x| conv(x).is_finite()),
                    }));
                }
            };
        }
        match self {
            Self::F32(v) => typed_flags!(v, |x: f32| x),
            Self::F64(v) => typed_flags!(v, |x: f64| x),
            Self::F16(v) => typed_flags!(v, |x: f16| x.to_f32()),
            Self::BF16(v) => typed_flags!(v, |x: bf16| x.to_f32()),
            _ => {}
        }
        // strided views: f16/f32 widen to f64 losslessly, preserving NaN/inf exactly.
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
                Ok(Self::$variant(
                    layout.storage_offsets().map(|i| !$v[i]).collect(),
                ))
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
                        let group = (8 * EW_CHUNK / inner).max(1);
                        out.par_chunks_mut(inner * group).enumerate().for_each(|(gi, block)| block.chunks_mut(inner).enumerate().for_each(|(j, d)| copy((gi * group + j, d))));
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
        self.index_add_impl(layout, other, other_layout, ax, idx, false)
    }

    /// `index_add` into a zero tensor of `dst_layout`'s (contiguous) shape without building and copying that zero
    /// tensor first: the gradient of `index_select` / `embedding` (a large table with a few rows touched paid a full
    /// memset plus a full copy). `src` carries the dtype; complex dtypes are not supported here.
    pub fn index_add_into_zeros(src: &Self, dst_layout: &Layout, src_layout: &Layout, ax: usize, idx: &[i64]) -> Result<Self> {
        if matches!(src, Self::C64(_) | Self::C128(_)) {
            return Err(Error::Msg("index_add_into_zeros: complex dtypes are not supported".into()));
        }
        src.index_add_impl(dst_layout, src, src_layout, ax, idx, true)
    }

    fn index_add_impl(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        ax: usize,
        idx: &[i64],
        zero_base: bool,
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
        let norm: Vec<usize> = idx
            .iter()
            .map(|&r| Self::check_index(OP, r, dim))
            .collect::<Result<_>>()?;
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
                let src: &[$t] = match other {
                    Self::$variant(sv) if other_layout.contiguous_range_in(sv.len()).is_some() => {
                        &sv[other_layout.contiguous_range_in(sv.len()).unwrap_or(0..0)]
                    }
                    _ => {
                        owned = other.to_vec::<$t>(other_layout);
                        &owned
                    }
                };
                let add: fn(&mut $t, $t) = $add;
                let k_len = norm.len();
                // columns [j0, j1) of every slice of one outer block: disjoint for different column ranges and for
                // different outer blocks, so repeated indices never race (one thread walked everything: 26x the reference)
                let block = |o: usize, d: &mut [$t], j0: usize, j1: usize| {
                    for (k, &i) in norm.iter().enumerate() {
                        let src_start = (o * k_len + k) * inner;
                        let (dr, sr) = (&mut d[i * inner + j0..i * inner + j1], &src[src_start + j0..src_start + j1]);
                        for (a, &b) in dr.iter_mut().zip(sr) {
                            add(a, b);
                        }
                    }
                };
                let work = outer * k_len * inner;
                #[cfg(feature = "rayon")]
                if work >= 1 << 15 && dim * inner > 0 {
                    if outer >= 8 {
                        dst.par_chunks_mut(dim * inner).enumerate().for_each(|(o, d)| block(o, d, 0, inner));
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
                            d.par_chunks_mut(inner).enumerate().for_each(|(i, row)| {
                                for &k in &by_row[start[i]..start[i + 1]] {
                                    let s0 = (o * k_len + k) * inner;
                                    for (a, &b) in row.iter_mut().zip(&src[s0..s0 + inner]) {
                                        add(a, b);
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
                            dst[dst_start + j][0] += src[src_start + j][0];
                            dst[dst_start + j][1] += src[src_start + j][1];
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
                            dst[dst_start + j][0] += src[src_start + j][0];
                            dst[dst_start + j][1] += src[src_start + j][1];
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
            use rayon::prelude::*;
            let d = dim as i64;
            idx.par_chunks(1 << 14).all(|c| c.iter().all(|&r| r >= -d && r < d))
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
                    #[cfg(feature = "rayon")]
                    if idx.len() >= 16384 && inner == 1 && k > 0 {
                        // gathering along the last axis (top-k / sampling / cross-entropy rows): one source row per output
                        // row, no per-element division
                        use rayon::prelude::*;
                        out.par_chunks_mut(k).zip(idx.par_chunks(k)).enumerate().with_min_len((4096 / k).max(1)).for_each(|(o, (orow, irow))| {
                            let srow = &src[o * dim..(o + 1) * dim];
                            for (v, &r) in orow.iter_mut().zip(irow) {
                                *v = srow[wrap(r)];
                            }
                        });
                        return Ok(Self::$variant(out));
                    }
                    #[cfg(feature = "rayon")]
                    if idx.len() >= 16384 {
                        use rayon::prelude::*;
                        out.par_chunks_mut(4096).enumerate().for_each(|(c, o)| {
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

    /// Typed same-rank `scatter_add` core (same add rules as `index_add_vals`).
    pub fn scatter_add_vals(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        idx_shape: &[usize],
        ax: usize,
        idx: &[i64],
    ) -> Result<Self> {
        const OP: &str = "scatter_add";
        if self.dtype() != other.dtype() {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: self.dtype(),
                got: other.dtype(),
            });
        }
        let dim = layout.shape()[ax];
        // validated first, then normalized on the fly (no normalized copy of the index)
        for &r in idx {
            Self::check_index(OP, r, dim)?;
        }
        let wrap = |r: i64| (if r < 0 { r + dim as i64 } else { r }) as usize;
        let shp = layout.shape();
        // the index has the destination's shape except along `ax` (the backward pass of a gather: max-pool, cross-entropy):
        // element (o, p, j) of the source lands in destination row o, so rows are independent and run in parallel, and each
        // offset is computed directly instead of by a per-element coordinate walk
        let row_aligned = idx_shape.len() == shp.len() && (0..shp.len()).all(|d| d == ax || idx_shape[d] == shp[d]);
        macro_rules! scatter_typed {
            ($variant:ident, $t:ty, $add:expr) => {{
                let mut dst: Vec<$t> = pooled_copy!(self, $variant, $t, layout);
                let owned: Vec<$t>;
                let src: &[$t] = match other {
                    Self::$variant(sv) if other_layout.contiguous_range_in(sv.len()).is_some() => {
                        &sv[other_layout.contiguous_range_in(sv.len()).unwrap_or(0..0)]
                    }
                    _ => {
                        owned = other.to_vec::<$t>(other_layout);
                        &owned
                    }
                };
                let add: fn(&mut $t, $t) = $add;
                if row_aligned {
                    let inner: usize = shp[ax + 1..].iter().product();
                    let k = idx_shape[ax];
                    let row_out = dim * inner;
                    if row_out > 0 && k * inner > 0 {
                        let body = |o: usize, drow: &mut [$t]| {
                            let base = o * k * inner;
                            for p in 0..k {
                                for jj in 0..inner {
                                    let n = base + p * inner + jj;
                                    add(&mut drow[wrap(idx[n]) * inner + jj], src[n]);
                                }
                            }
                        };
                        #[cfg(feature = "rayon")]
                        if dst.len() >= 16384 {
                            dst.par_chunks_mut(row_out).enumerate().for_each(|(o, d)| body(o, d));
                            return Ok(Self::$variant(dst));
                        }
                        dst.chunks_mut(row_out).enumerate().for_each(|(o, d)| body(o, d));
                    }
                    return Ok(Self::$variant(dst));
                }
                let strides = Layout::contiguous(layout.shape().to_vec())
                    .strides()
                    .to_vec();
                let mut coord = vec![0usize; layout.shape().len()];
                for (i, &v) in idx.iter().map(|&r| wrap(r)).zip(src.iter()) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    add(&mut dst[off as usize], v);
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                Ok(Self::$variant(dst))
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
            (Self::C64(_), Self::C64(_)) => {
                let Ok(Self::C64(mut dst)) = self.to_contiguous(layout) else { unreachable!() };
                let Ok(Self::C64(src)) = other.to_contiguous(other_layout) else { unreachable!() };
                let strides = Layout::contiguous(layout.shape().to_vec()).strides().to_vec();
                let mut coord = vec![0usize; layout.shape().len()];
                for (i, &v) in idx.iter().map(|&r| wrap(r)).zip(src.iter()) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    dst[off as usize][0] += v[0];
                    dst[off as usize][1] += v[1];
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                Ok(Self::C64(dst))
            }
            (Self::C128(_), Self::C128(_)) => {
                let Ok(Self::C128(mut dst)) = self.to_contiguous(layout) else { unreachable!() };
                let Ok(Self::C128(src)) = other.to_contiguous(other_layout) else { unreachable!() };
                let strides = Layout::contiguous(layout.shape().to_vec()).strides().to_vec();
                let mut coord = vec![0usize; layout.shape().len()];
                for (i, &v) in idx.iter().map(|&r| wrap(r)).zip(src.iter()) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    dst[off as usize][0] += v[0];
                    dst[off as usize][1] += v[1];
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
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

    /// Typed same-rank `scatter` core: plain writes, sequential order, so
    /// duplicate indices resolve last-write-wins deterministically.
    pub fn scatter_vals(
        &self,
        layout: &Layout,
        other: &Self,
        other_layout: &Layout,
        idx_shape: &[usize],
        ax: usize,
        idx: &[i64],
    ) -> Result<Self> {
        const OP: &str = "scatter";
        if self.dtype() != other.dtype() {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: self.dtype(),
                got: other.dtype(),
            });
        }
        let dim = layout.shape()[ax];
        let norm: Vec<usize> = idx
            .iter()
            .map(|&r| Self::check_index(OP, r, dim))
            .collect::<Result<_>>()?;
        macro_rules! scatter_write {
            ($variant:ident, $t:ty) => {{
                let mut dst: Vec<$t> = pooled_copy!(self, $variant, $t, layout);
                let src = other.to_vec::<$t>(other_layout);
                let strides = Layout::contiguous(layout.shape().to_vec())
                    .strides()
                    .to_vec();
                let mut coord = vec![0usize; layout.shape().len()];
                for (&i, &v) in norm.iter().zip(src.iter()) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    dst[off as usize] = v;
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                Ok(Self::$variant(dst))
            }};
        }
        match (self, other) {
            (Self::Bool(_), Self::Bool(_)) => scatter_write!(Bool, bool),
            (Self::U8(_), Self::U8(_)) => scatter_write!(U8, u8),
            (Self::I8(_), Self::I8(_)) => scatter_write!(I8, i8),
            (Self::I16(_), Self::I16(_)) => scatter_write!(I16, i16),
            (Self::U16(_), Self::U16(_)) => scatter_write!(U16, u16),
            (Self::U32(_), Self::U32(_)) => scatter_write!(U32, u32),
            (Self::U64(_), Self::U64(_)) => scatter_write!(U64, u64),
            (Self::I32(_), Self::I32(_)) => scatter_write!(I32, i32),
            (Self::I64(_), Self::I64(_)) => scatter_write!(I64, i64),
            (Self::F16(_), Self::F16(_)) => scatter_write!(F16, f16),
            (Self::BF16(_), Self::BF16(_)) => scatter_write!(BF16, bf16),
            (Self::F8E4M3(_), Self::F8E4M3(_)) => scatter_write!(F8E4M3, f8e4m3),
            (Self::F8E5M2(_), Self::F8E5M2(_)) => scatter_write!(F8E5M2, f8e5m2),
            (Self::F32(_), Self::F32(_)) => scatter_write!(F32, f32),
            (Self::F64(_), Self::F64(_)) => scatter_write!(F64, f64),
            (Self::C64(_), Self::C64(_)) => {
                let Ok(Self::C64(mut dst)) = self.to_contiguous(layout) else { unreachable!() };
                let Ok(Self::C64(src)) = other.to_contiguous(other_layout) else { unreachable!() };
                let strides = Layout::contiguous(layout.shape().to_vec()).strides().to_vec();
                let mut coord = vec![0usize; layout.shape().len()];
                for (&i, &v) in norm.iter().zip(src.iter()) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    dst[off as usize] = v;
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                Ok(Self::C64(dst))
            }
            (Self::C128(_), Self::C128(_)) => {
                let Ok(Self::C128(mut dst)) = self.to_contiguous(layout) else { unreachable!() };
                let Ok(Self::C128(src)) = other.to_contiguous(other_layout) else { unreachable!() };
                let strides = Layout::contiguous(layout.shape().to_vec()).strides().to_vec();
                let mut coord = vec![0usize; layout.shape().len()];
                for (&i, &v) in norm.iter().zip(src.iter()) {
                    let mut off = 0isize;
                    for d in 0..layout.shape().len() {
                        let c = if d == ax { i } else { coord[d] };
                        off += (c as isize) * strides[d];
                    }
                    dst[off as usize] = v;
                    for d in (0..idx_shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < idx_shape[d] {
                            break;
                        }
                        coord[d] = 0;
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
        // `where(mask, x, y)` / `where(mask, x, 0.0)`), a straight slice loop instead of per-element offset walking
        let cond_slice: Option<&[bool]> = match cond {
            Self::Bool(cv) => cond_l.contiguous_range_in(cv.len()).map(|r| &cv[r]),
            _ => None,
        };
        macro_rules! select_fast {
            ($variant:ident, $tv:expr, $fv:expr) => {{
                if let Some(cs) = cond_slice {
                    let src = |v: &[_], l: &Layout| {
                        if let Some(r) = l.contiguous_range_in(v.len()) {
                            Some((Some(r), None))
                        } else if l.strides().iter().all(|&s| s == 0) && l.offset() < v.len() {
                            Some((None, Some(l.offset())))
                        } else {
                            None
                        }
                    };
                    if let (Some((tr, ti)), Some((fr, fi))) = (src(&$tv[..], t_l), src(&$fv[..], f_l)) {
                        // one branch-free loop per slice / scalar combination into a pooled buffer, chunked across
                        // threads only for large tensors (the per-element closure match and the fresh collected Vec were 8x
                        // the reference)
                        return Ok(Self::$variant(select_into(cs, sel_src(&$tv[..], &tr, ti), sel_src(&$fv[..], &fr, fi))));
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
                        let mut out = vec![0.0f32; outer];
                        let run_o = |o: usize| {
                            let slice = &v[range.start + o * inner..range.start + (o + 1) * inner];
                            reduce_slice_f32(slice, op)
                        };
                        #[cfg(feature = "rayon")]
                        if outer >= 64 {
                            out.par_iter_mut().enumerate().for_each(|(o, dst)| *dst = run_o(o));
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
                                out.par_chunks_mut(block_size).enumerate().for_each(|(b_idx, chunk)| run_chunk(b_idx, chunk));
                                return Ok(Self::I64(out));
                            }
                            for (b_idx, chunk) in out.chunks_mut(block_size).enumerate() {
                                run_chunk(b_idx, chunk);
                            }
                            return Ok(Self::I64(out));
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
                            out.par_chunks_mut(block_size).enumerate().for_each(|(b_idx, chunk)| run_chunk(b_idx, chunk));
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
                                out.par_chunks_mut(block_size).enumerate().for_each(|(b_idx, chunk)| run_chunk(b_idx, chunk));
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
                            out.par_chunks_mut(block_size).enumerate().for_each(|(b_idx, chunk)| run_chunk(b_idx, chunk));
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
                    ReduceOp::Prod => slice.iter().product(),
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
            (Self::C64(a), Self::C64(b)) => {
                let mut out = vec![[0.0f32; 2]; batch_offsets.len() * m * n];
                for (bi, &(off_a, off_b)) in batch_offsets.iter().enumerate() {
                    let out_base = bi * m * n;
                    for i in 0..m {
                        for j in 0..n {
                            let (mut sr, mut si) = (0.0f64, 0.0f64);
                            for p in 0..k {
                                let va = a[(off_a as isize + i as isize * rs_a + p as isize * cs_a) as usize];
                                let vb = b[(off_b as isize + p as isize * rs_b + j as isize * cs_b) as usize];
                                sr += va[0] as f64 * vb[0] as f64 - va[1] as f64 * vb[1] as f64;
                                si += va[0] as f64 * vb[1] as f64 + va[1] as f64 * vb[0] as f64;
                            }
                            out[out_base + i * n + j] = [sr as f32, si as f32];
                        }
                    }
                }
                Ok((Self::C64(out), out_shape))
            }
            (Self::C128(a), Self::C128(b)) => {
                let mut out = vec![[0.0f64; 2]; batch_offsets.len() * m * n];
                for (bi, &(off_a, off_b)) in batch_offsets.iter().enumerate() {
                    let out_base = bi * m * n;
                    for i in 0..m {
                        for j in 0..n {
                            let (mut sr, mut si) = (0.0f64, 0.0f64);
                            for p in 0..k {
                                let va = a[(off_a as isize + i as isize * rs_a + p as isize * cs_a) as usize];
                                let vb = b[(off_b as isize + p as isize * rs_b + j as isize * cs_b) as usize];
                                sr += va[0] * vb[0] - va[1] * vb[1];
                                si += va[0] * vb[1] + va[1] * vb[0];
                            }
                            out[out_base + i * n + j] = [sr, si];
                        }
                    }
                }
                Ok((Self::C128(out), out_shape))
            }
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
    let e = fast_exp_f32(-x.abs());
    let s = 1.0 / (1.0 + e);
    if x >= 0.0 { s } else { e * s }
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
    let erfc_abs = t * fast_exp_f32(-z * z + poly); // erfc(|u|)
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
        UnaryOp::Softplus => {
            if x > 20.0 {
                x
            } else {
                // f64 inside: a rounded f32 exp(x) puts up to a full ulp of error into ln(1 + exp(x))
                ((x as f64).exp().ln_1p()) as f32
            }
        }
        UnaryOp::Square => x * x,
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Floor => x.floor(),
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Round => x.round_ties_even(), // half to even, like round / numpy.round / WGSL round
        UnaryOp::Erf => libm::erf(x as f64) as f32 /* double precision, then one rounding: erff alone is ~1.3 half-ulps */,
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

#[cfg(feature = "rayon")]
fn reduce_slice_f32(slice: &[f32], op: ReduceOp) -> f32 {
    // sums and means accumulate in f64 (the final rounding to f32 is then the only rounding of the result)
    // one core sums ~16 elements per ns here and waking the pool costs ~20 us: a parallel sum only pays off from ~384K
    // elements (65K elements took 22.9 us in parallel against 3.9 us on one thread); max / min cross over near 160K
    let sum_f64 = || -> f64 {
        if slice.len() >= 384 * 1024 {
            slice.par_chunks(16384).map(sum_f64_of_f32).sum::<f64>()
        } else {
            sum_f64_of_f32(slice)
        }
    };
    match op {
        ReduceOp::Sum => sum_f64() as f32,
        ReduceOp::Mean => (sum_f64() / slice.len() as f64) as f32,
        ReduceOp::Max => {
            if slice.len() >= 160 * 1024 {
                slice.par_chunks(16384).map(|c| lanes_fold(c, f32::NEG_INFINITY, NanProp::nmax)).reduce(|| f32::NEG_INFINITY, NanProp::nmax)
            } else {
                lanes_fold(slice, f32::NEG_INFINITY, NanProp::nmax)
            }
        }
        ReduceOp::Min => {
            if slice.len() >= 160 * 1024 {
                slice.par_chunks(16384).map(|c| lanes_fold(c, f32::INFINITY, NanProp::nmin)).reduce(|| f32::INFINITY, NanProp::nmin)
            } else {
                lanes_fold(slice, f32::INFINITY, NanProp::nmin)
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
                slice.par_iter().sum::<f64>()
            } else {
                slice.iter().sum::<f64>()
            }
        }
        ReduceOp::Mean => {
            let sum: f64 = if slice.len() >= 16384 {
                slice.par_iter().sum::<f64>()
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
        BinaryOp::Fmod => x % y,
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
    if total >= CHEAP_PAR_MIN {
        out.par_chunks_mut(run).enumerate().with_min_len((CHEAP_CHUNK / run).max(1)).for_each(|(r, o)| block(r, o));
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
            out.par_chunks_mut(block).enumerate().for_each(|(b, acc)| fold(b * block, acc));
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
        match (a, b) {
            (SelSrc::Slice(x), SelSrc::Slice(y)) => {
                let (x, y) = (&x[start..start + len], &y[start..start + len]);
                for j in 0..len {
                    o[j] = if c[j] { x[j] } else { y[j] };
                }
            }
            (SelSrc::Slice(x), SelSrc::Scalar(y)) => {
                let x = &x[start..start + len];
                for j in 0..len {
                    o[j] = if c[j] { x[j] } else { y };
                }
            }
            (SelSrc::Scalar(x), SelSrc::Slice(y)) => {
                let y = &y[start..start + len];
                for j in 0..len {
                    o[j] = if c[j] { x } else { y[j] };
                }
            }
            (SelSrc::Scalar(x), SelSrc::Scalar(y)) => {
                for j in 0..len {
                    o[j] = if c[j] { x } else { y };
                }
            }
        }
    };
    #[cfg(feature = "rayon")]
    if n >= CHEAP_PAR_MIN {
        out.par_chunks_mut(CHEAP_CHUNK).enumerate().for_each(|(i, o)| run(i * CHEAP_CHUNK, o));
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
    ($t:ty, $remainder:ident, $floor_div:ident) => {
        #[inline]
        fn $remainder(x: $t, y: $t) -> $t {
            let m = x % y;
            if m != 0.0 && ((m < 0.0) != (y < 0.0)) { m + y } else { m }
        }

        #[inline]
        fn $floor_div(x: $t, y: $t) -> $t {
            if y == 0.0 {
                return x / y;
            }
            let m = x % y;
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
float_division_kernels!(f32, remainder_f32, floor_div_f32);
float_division_kernels!(f64, remainder_f64, floor_div_f64);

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
