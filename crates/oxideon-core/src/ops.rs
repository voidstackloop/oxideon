//! Differentiable tensor operations, zero-copy view transforms, reductions,
//! linear algebra, `einsum`, indexing/scatter/gather, and convolution/pooling.
//!
//! Because backward rules are written using [`Tensor`] methods, running
//! `backward_with_grad(..., true)` or `grad(..., true)` constructs a differentiable
//! backward graph for arbitrary higher-order derivatives.

use std::collections::HashMap;
use std::ops::{Add, Div, Mul, Sub};

use crate::backend::{
    BinaryOp, BitOp, CmpOp, CpuStorage, Device, LogicOp, PredOp, ReduceOp, Storage, UnaryOp,
};
use crate::dtype::{DType, bf16, f16, f8e4m3, f8e5m2};
use crate::error::{Error, Result};
use crate::indexing::SliceElem;
use crate::layout::{
    DimMap, Layout, ViewSpec, broadcast_shapes, normalize_axis, normalize_insert_axis,
};
use crate::tensor::{Tensor, no_grad};

/// A zero tensor of `shape` that depends on `src` with a zero derivative when grad mode is on (a `where` that never picks
/// `src`). A gradient formula that adds it stays connected to `src`, as the reference library's piecewise-linear backward
/// formulas do, so a second-order backward through them gives zeros instead of "does not require grad".
fn zero_link(src: &Tensor, shape: &[usize]) -> Result<Tensor> {
    let z = Tensor::zeros(shape, src.dtype(), &src.device())?;
    if !crate::tensor::is_grad_enabled() || !src.requires_grad() {
        return Ok(z);
    }
    let never = Tensor::zeros(shape, DType::Bool, &src.device())?;
    Tensor::where_cond(&never, &src.broadcast_to(shape)?, &z)
}

/// Order-preserving integer keys of floats, in parallel into a pooled buffer: every NaN (either sign bit) maps to the
/// largest key, -0 to the key of 0, and the rest keep their numeric order, so ties keep their index order like the
/// reference's stable sort. Comparing the keys as integers is as cheap as `total_cmp`, which instead put a negative-sign
/// NaN (what x86 arithmetic produces for 0/0) ahead of every number and -0 ahead of 0.
fn float_sort_keys<F: Copy + Send + Sync, K: Copy + Default + Send + Sync + 'static>(src: &[F], key: impl Fn(F) -> K + Sync) -> Vec<K> {
    let n = src.len();
    let mut out: Vec<K> = crate::pool::take::<K>(n).unwrap_or_default();
    if out.len() != n {
        out = vec![K::default(); n];
    }
    let run = |start: usize, o: &mut [K]| {
        let len = o.len();
        for (d, &x) in o.iter_mut().zip(&src[start..start + len]) {
            *d = key(x);
        }
    };
    #[cfg(feature = "rayon")]
    if n >= 1 << 16 {
        use rayon::prelude::*;
        out.par_chunks_mut(1 << 14).enumerate().for_each(|(i, o)| run(i << 14, o));
        return out;
    }
    run(0, &mut out);
    out
}

#[inline]
fn f32_sort_key(x: f32) -> u32 {
    if x.is_nan() {
        return u32::MAX;
    }
    let b = (x + 0.0).to_bits(); // -0 + 0 = +0
    if b >> 31 == 1 { !b } else { b | 0x8000_0000 }
}

#[inline]
fn f64_sort_key(x: f64) -> u64 {
    if x.is_nan() {
        return u64::MAX;
    }
    let b = (x + 0.0).to_bits();
    if b >> 63 == 1 { !b } else { b | 0x8000_0000_0000_0000 }
}

/// Runs `$body` over a tensor's elements as host sort keys `$d` with their total order `$cmp` and NaN test `$nan`:
/// i64 data compares natively (borrowed in place when contiguous on the CPU; f64 rounds past 2^53), floats as
/// [`f32_sort_key`] / [`f64_sort_key`] integers built in one parallel pass (the widened f64 copy the selections used to
/// read was a fresh 4 MB buffer for 512K f32 elements, ~700 us of page faults); every other dtype widens to f64 first.
macro_rules! with_host_keys {
    ($t:expr, |$d:ident, $cmp:ident, $nan:ident| $body:expr) => {{
        let t: &Tensor = $t;
        let kind = {
            let g = t.storage().cpu_ref()?;
            match &*g {
                CpuStorage::F32(v) if t.layout().contiguous_range_in(v.len()).is_some() => 1u8,
                CpuStorage::F64(v) if t.layout().contiguous_range_in(v.len()).is_some() => 2,
                CpuStorage::I64(v) if t.layout().contiguous_range_in(v.len()).is_some() => 3,
                _ => 0,
            }
        };
        if kind == 3 {
            let g = t.storage().cpu_ref()?;
            let CpuStorage::I64(v) = &*g else { unreachable!("with_host_keys: checked above") };
            let $d: &[i64] = &v[t.layout().contiguous_range_in(v.len()).unwrap()];
            let $cmp = |a: &i64, b: &i64| a.cmp(b);
            let $nan = |_: &i64| false;
            $body
        } else if kind == 1 {
            let keys = {
                let g = t.storage().cpu_ref()?;
                let CpuStorage::F32(v) = &*g else { unreachable!("with_host_keys: checked above") };
                float_sort_keys(&v[t.layout().contiguous_range_in(v.len()).unwrap()], f32_sort_key)
            };
            let r = {
                let $d: &[u32] = &keys;
                let $cmp = |a: &u32, b: &u32| a.cmp(b);
                let $nan = |a: &u32| *a == u32::MAX;
                $body
            };
            crate::pool::give_typed(keys); // warm for the next selection (a fresh buffer faults in page by page)
            r
        } else if kind == 2 {
            let keys = {
                let g = t.storage().cpu_ref()?;
                let CpuStorage::F64(v) = &*g else { unreachable!("with_host_keys: checked above") };
                float_sort_keys(&v[t.layout().contiguous_range_in(v.len()).unwrap()], f64_sort_key)
            };
            let r = {
                let $d: &[u64] = &keys;
                let $cmp = |a: &u64, b: &u64| a.cmp(b);
                let $nan = |a: &u64| *a == u64::MAX;
                $body
            };
            crate::pool::give_typed(keys); // warm for the next selection (a fresh buffer faults in page by page)
            r
        } else if t.dtype() == DType::I64 {
            let owned = t.to_vec::<i64>()?;
            let $d: &[i64] = &owned;
            let $cmp = |a: &i64, b: &i64| a.cmp(b);
            let $nan = |_: &i64| false;
            $body
        } else {
            let keys = float_sort_keys(&t.to_vec::<f64>()?, f64_sort_key);
            let r = {
                let $d: &[u64] = &keys;
                let $cmp = |a: &u64, b: &u64| a.cmp(b);
                let $nan = |a: &u64| *a == u64::MAX;
                $body
            };
            crate::pool::give_typed(keys); // warm for the next selection (a fresh buffer faults in page by page)
            r
        }
    }};
}

/// Interpolation method for `quantile`/`nanquantile` (the reference library's five spellings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantileMethod {
    Linear,
    Lower,
    Higher,
    Nearest,
    Midpoint,
}

impl QuantileMethod {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "linear" => Ok(Self::Linear),
            "lower" => Ok(Self::Lower),
            "higher" => Ok(Self::Higher),
            "nearest" => Ok(Self::Nearest),
            "midpoint" => Ok(Self::Midpoint),
            _ => Err(Error::Msg(format!(
                "quantile() interpolation must be one of linear, lower, higher, nearest, midpoint (got {name:?})"
            ))),
        }
    }
}

/// Which member of the `fmod` / `remainder` / `floor_divide` family to evaluate.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DivKind {
    Fmod,
    Remainder,
    FloorDivide,
}

// Inherent `add`/`sub`/`mul`/`div`/`neg` mirror the reference library's method API; std::ops traits
// are also implemented below (returning `Result<Tensor>`).
#[allow(clippy::should_implement_trait)]
/// Direct max pooling of a contiguous `f32` image batch `[planes, h, w]` into `[planes, out_h, out_w]`. Padding never
/// wins; a NaN in a window wins (it propagates, like the reduction this replaces); among equal values the first in
/// row-major window order is taken. `arg`, when not empty, receives the winner's position `ih * w + iw` in its plane.
fn max_pool_fill(src: &[f32], out: &mut [f32], arg: &mut [i64], g: &UnfoldGeom) {
    let (l, plane_len) = (g.out_h * g.out_w, g.h * g.w);
    if l == 0 || plane_len == 0 {
        return;
    }
    let body = |pi: usize, o: &mut [f32], a: &mut [i64]| {
        let plane = &src[pi * plane_len..(pi + 1) * plane_len];
        for oh in 0..g.out_h {
            let h0 = (oh * g.sh).saturating_sub(g.ph);
            let h1 = (oh * g.sh + g.kh).saturating_sub(g.ph).min(g.h);
            for ow in 0..g.out_w {
                let w0 = (ow * g.sw).saturating_sub(g.pw);
                let w1 = (ow * g.sw + g.kw).saturating_sub(g.pw).min(g.w);
                let (mut best, mut at) = (f32::NEG_INFINITY, h0 * g.w + w0);
                for ih in h0..h1 {
                    let row = &plane[ih * g.w + w0..ih * g.w + w1];
                    for (j, &v) in row.iter().enumerate() {
                        if v > best || (v.is_nan() && !best.is_nan()) {
                            best = v;
                            at = ih * g.w + w0 + j;
                        }
                    }
                }
                o[oh * g.out_w + ow] = best;
                if let Some(slot) = a.get_mut(oh * g.out_w + ow) {
                    *slot = at as i64;
                }
            }
        }
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        if arg.is_empty() {
            out.par_chunks_mut(l).enumerate().for_each(|(pi, o)| body(pi, o, &mut []));
        } else {
            out.par_chunks_mut(l).zip(arg.par_chunks_mut(l)).enumerate().for_each(|(pi, (o, a))| body(pi, o, a));
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut args = arg.chunks_mut(l);
        for (pi, o) in out.chunks_mut(l).enumerate() {
            body(pi, o, args.next().unwrap_or(&mut []));
        }
    }
}

/// Borrows the contiguous `f32` host data of `t`, or `None` when it is another dtype, a view, or on a device.
pub(crate) fn with_f32_host<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> R) -> Result<Option<R>> {
    if t.dtype() != DType::F32 || !t.device().is_cpu() {
        return Ok(None);
    }
    let guard = t.storage().cpu_ref()?;
    let CpuStorage::F32(v) = &*guard else { return Ok(None) };
    Ok(t.layout().contiguous_range_in(v.len()).map(|r| f(&v[r])))
}

/// Runs `f` on the f32 elements of a host tensor in logical order: the storage itself when contiguous, otherwise a copy in a
/// pooled scratch buffer (returned to the pool afterwards; `to_vec` allocated and page-faulted a fresh buffer on every call,
/// which cost more than the pass over a broadcast gradient). `None` for any other dtype or device.
pub(crate) fn with_f32_any<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> R) -> Result<Option<R>> {
    if t.dtype() != DType::F32 || !t.device().is_cpu() {
        return Ok(None);
    }
    let guard = t.storage().cpu_ref()?;
    let CpuStorage::F32(v) = &*guard else { return Ok(None) };
    if let Some(r) = t.layout().contiguous_range_in(v.len()) {
        return Ok(Some(f(&v[r])));
    }
    let n = t.numel();
    let mut buf = crate::pool::take_f32(n).unwrap_or_default();
    if buf.len() != n {
        buf = vec![0.0f32; n];
    }
    if !crate::backend::cpu::strided_map_into(v, t.layout(), |x| x, &mut buf) {
        return Ok(None);
    }
    drop(guard);
    let r = f(&buf);
    crate::pool::give(buf);
    Ok(Some(r))
}

/// `t`'s values for a backward that must see them as they are now (an input may be written in place before it runs): a copy
/// without a graph when `needed`, else `t` itself.
fn kept_values(t: &Tensor, needed: bool) -> Result<Tensor> {
    if !(needed && crate::tensor::is_grad_enabled()) {
        return Ok(t.clone());
    }
    Ok(Tensor::from_storage(t.storage().to_contiguous(t.layout())?, Layout::contiguous(t.shape().to_vec())))
}

/// Elements a math-function task handles (transcendentals cost tens of nanoseconds each).
const MATH_CHUNK: usize = 4096;

/// `f` applied in f64 to every element of a host f32 / f64 tensor on the warm workers, rounded once to the input's dtype (the
/// same value per element as a serial f64 map, without the f64 copy of the input and the copy back). `None` for other tensors.
pub(crate) fn host_map_f64(x: &Tensor, f: &(dyn Fn(f64) -> f64 + Sync)) -> Result<Option<Storage>> {
    if !x.device().is_cpu() {
        return Ok(None);
    }
    let n = x.numel();
    match x.dtype() {
        DType::F32 => {
            let mut out: Vec<f32> = crate::pool::take::<f32>(n).unwrap_or_default();
            if out.len() != n {
                out = vec![0.0f32; n];
            }
            let ran = with_f32_any(x, |src| {
                crate::hot::for_chunks_mut(&mut out, MATH_CHUNK, |ci, o| {
                    for (d, &v) in o.iter_mut().zip(&src[ci * MATH_CHUNK..]) {
                        *d = f(f64::from(v)) as f32;
                    }
                });
            })?;
            Ok(ran.map(|()| Storage::new_cpu(CpuStorage::F32(out))))
        }
        DType::F64 => {
            let mut out = x.to_vec::<f64>()?;
            crate::hot::for_chunks_mut(&mut out, MATH_CHUNK, |_, o| o.iter_mut().for_each(|v| *v = f(*v)));
            Ok(Some(Storage::new_cpu(CpuStorage::F64(out))))
        }
        _ => Ok(None),
    }
}

/// [`host_map_f64`] for two host f32 tensors of one shape: `f` in f64 per pair, rounded once. `None` for other tensors.
pub(crate) fn host_zip_f64(a: &Tensor, b: &Tensor, f: &(dyn Fn(f64, f64) -> f64 + Sync)) -> Result<Option<Storage>> {
    if !a.device().is_cpu() || !b.device().is_cpu() || a.dtype() != DType::F32 || b.dtype() != DType::F32 || a.shape() != b.shape() {
        return Ok(None);
    }
    let n = a.numel();
    let mut out: Vec<f32> = crate::pool::take::<f32>(n).unwrap_or_default();
    if out.len() != n {
        out = vec![0.0f32; n];
    }
    let ran = with_f32_any(a, |sa| {
        with_f32_any(b, |sb| {
            crate::hot::for_chunks_mut(&mut out, MATH_CHUNK, |ci, o| {
                let st = ci * MATH_CHUNK;
                for ((d, &x), &y) in o.iter_mut().zip(&sa[st..]).zip(&sb[st..]) {
                    *d = f(f64::from(x), f64::from(y)) as f32;
                }
            });
        })
    })?;
    match ran {
        Some(inner) => Ok(inner?.map(|()| Storage::new_cpu(CpuStorage::F32(out)))),
        None => Ok(None),
    }
}

/// A host f32 pair map by a slice kernel (`None` when a tensor is not host f32 of the pair's shape, or the kernel is unavailable),
/// on the warm workers chunk by chunk.
pub(crate) fn host_zip_f32_kernel(a: &Tensor, b: &Tensor, kernel: fn(&[f32], &[f32], &mut [f32]) -> bool) -> Result<Option<Storage>> {
    if !a.device().is_cpu() || !b.device().is_cpu() || a.dtype() != DType::F32 || b.dtype() != DType::F32 || a.shape() != b.shape() || !crate::backend::simd_x86::has_avx2_fma() {
        return Ok(None);
    }
    let n = a.numel();
    let mut out: Vec<f32> = crate::pool::take::<f32>(n).unwrap_or_default();
    if out.len() != n {
        out = vec![0.0f32; n];
    }
    let ran = with_f32_any(a, |sa| {
        with_f32_any(b, |sb| {
            crate::hot::for_chunks_mut(&mut out, MATH_CHUNK * 4, |ci, o| {
                let st = ci * MATH_CHUNK * 4;
                kernel(&sa[st..st + o.len()], &sb[st..st + o.len()], o);
            });
        })
    })?;
    match ran {
        Some(inner) => Ok(inner?.map(|()| Storage::new_cpu(CpuStorage::F32(out)))),
        None => Ok(None),
    }
}

/// Records `y`, the tanh-approximated GELU of `x` computed without a graph, as one op with a one-pass backward (the
/// composed forward's eight ops were each differentiated in turn, 2x the reference).
pub fn gelu_tanh_graph(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    if x.shape() != y.shape() {
        return Err(Error::Msg("gelu_tanh_graph: the value must have the input's shape".into()));
    }
    let input = x.clone();
    Ok(Tensor::from_op(y.storage().clone(), y.layout().clone(), "gelu_tanh", vec![x.clone()], move |g| {
        if let Some(r) = Tensor::fused_unary_backward(g, &input, crate::backend::cpu::UnaryBwd::GeluTanhFromInput) {
            return Ok(vec![Some(r)]);
        }
        // a recorded backward (or a strided input): the same derivative from differentiable ops
        let c = std::f64::consts::FRAC_2_PI.sqrt();
        // `Tensor::op(&a, &b)`: on an owned tensor `a.mul(&b)` would pick the by-value operator trait
        let square = Tensor::mul(&input, &input)?;
        let cube = Tensor::mul(&square, &input)?;
        let t = Tensor::add(&input, &cube.mul_scalar(0.044715)?)?.mul_scalar(c)?.tanh()?;
        let slope = square.mul_scalar(3.0 * 0.044715)?.add_scalar(1.0)?.mul_scalar(c)?;
        let falling = Tensor::mul(&t, &t)?.neg()?.add_scalar(1.0)?;
        let product = Tensor::mul(&Tensor::mul(&input, &falling)?, &slope)?;
        let d = Tensor::add(&t.add_scalar(1.0)?, &product)?.mul_scalar(0.5)?;
        Ok(vec![Some(g.mul(&d)?)])
    }))
}

/// ELU, CELU or SELU (`pos * x` above zero, else `neg * expm1(inner * x)`) of a host f32 tensor in one parallel AVX2 pass,
/// with the gradient taken from the output. `None` for other tensors, CPUs without AVX2, or `celu` with alpha 0.
fn expm1_activation_f32(x: &Tensor, kind: &str, alpha: f64) -> Result<Option<Tensor>> {
    if x.dtype() != DType::F32 || !x.device().is_cpu() || !crate::backend::simd_x86::has_avx2_fma() {
        return Ok(None);
    }
    const SELU_ALPHA: f64 = 1.673_263_242_354_377_2;
    const SELU_SCALE: f64 = 1.050_700_987_355_480_5;
    let (name, pos, neg, inner): (&'static str, f32, f32, f32) = match kind {
        "elu" => ("elu", 1.0, alpha as f32, 1.0),
        "celu" if alpha != 0.0 && !alpha.is_nan() => ("celu", 1.0, alpha as f32, (1.0 / alpha) as f32),
        "selu" => ("selu", SELU_SCALE as f32, (SELU_SCALE * SELU_ALPHA) as f32, 1.0),
        _ => return Ok(None),
    };
    let n = x.numel();
    let mut out: Vec<f32> = crate::pool::take::<f32>(n).unwrap_or_default();
    if out.len() != n {
        out = vec![0.0f32; n];
    }
    let ran = with_f32_any(x, |src| {
        crate::hot::for_chunks_mut(&mut out, MATH_CHUNK, |i, o| {
            crate::backend::simd_x86::elu_f32_slice(&src[i * MATH_CHUNK..][..o.len()], o, pos, neg, inner);
        });
    })?;
    if ran.is_none() {
        return Ok(None);
    }
    let value = Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(x.shape().to_vec()));
    if !(crate::tensor::is_grad_enabled() && x.requires_grad()) {
        return Ok(Some(value));
    }
    let (input, y) = (x.clone(), value.clone());
    Ok(Some(Tensor::from_op(value.storage().clone(), value.layout().clone(), name, vec![x.clone()], move |g| {
        // above zero the slope is `pos`; below it d/dx neg expm1(inner x) = inner (y + neg)
        if !crate::tensor::is_grad_enabled()
            && g.dtype() == DType::F32
            && g.device().is_cpu()
        {
            let n = input.numel();
            let mut d: Vec<f32> = crate::pool::take::<f32>(n).unwrap_or_default();
            if d.len() != n {
                d = vec![0.0f32; n];
            }
            let ran = with_f32_any(g, |g| {
                with_f32_any(&input, |x| {
                    with_f32_any(&y, |y| {
                        crate::hot::for_chunks_mut(&mut d, MATH_CHUNK, |i, o| {
                            let s = i * MATH_CHUNK;
                            for (((o, &g), &x), &y) in o.iter_mut().zip(&g[s..]).zip(&x[s..]).zip(&y[s..]) {
                                *o = g * if x > 0.0 { pos } else { inner * (y + neg) };
                            }
                        });
                    })
                })
            })?;
            let filled = match ran {
                Some(r) => match r? {
                    Some(r) => r?.is_some(),
                    None => false,
                },
                None => false,
            };
            if filled {
                return Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(d)), Layout::contiguous(input.shape().to_vec())))]);
            }
        }
        // a recorded backward: the same derivative from differentiable ops
        let mask = input.gt(&input.zeros_like()?)?;
        let low = input.mul_scalar(inner as f64)?.exp()?.mul_scalar((neg * inner) as f64)?;
        let d = Tensor::where_cond(&mask, &input.full_like(pos as f64)?, &low)?;
        Ok(vec![Some(g.mul(&d)?)])
    })))
}

/// Hardswish, hardsigmoid or softshrink of a host f32 tensor in one parallel pass with the per-element formulas of the composed
/// forms (`x * (x + 3) / 6` between the kinks, ...; NaN stays NaN). Hardswish and hardsigmoid record a gradient when one is
/// needed; softshrink does not (the caller keeps its composed form then). `None` for other tensors or names.
pub fn fused_activation_f32(x: &Tensor, kind: &str, lambd: f64) -> Result<Option<Tensor>> {
    if x.dtype() != DType::F32 || !x.device().is_cpu() {
        return Ok(None);
    }
    if matches!(kind, "elu" | "celu" | "selu") {
        return expm1_activation_f32(x, kind, lambd);
    }
    let l = lambd as f32;
    // each formula gets its own loop (a call through a function pointer per element did not vectorize)
    let out = match kind {
        "hardswish" => map_f32_host(x, |v| if v <= -3.0 { v * 0.0 } else if v >= 3.0 { v } else { v * (v + 3.0) / 6.0 }),
        "hardsigmoid" => map_f32_host(x, |v| if v <= -3.0 { 0.0 } else if v >= 3.0 { 1.0 } else { v / 6.0 + 0.5 }),
        "softshrink" => map_f32_host(x, move |v| if v > l { v - l } else if v < -l { v + l } else { v * 0.0 }),
        "hardshrink" => map_f32_host(x, move |v| if v.abs() > l || v.is_nan() { v } else { 0.0 }),
        _ => Ok(None),
    }?;
    let Some(out) = out else { return Ok(None) };
    if !(crate::tensor::is_grad_enabled() && x.requires_grad()) {
        return Ok(Some(out));
    }
    let swish = match kind {
        "hardswish" => true,
        "hardsigmoid" => false,
        _ => return Ok(None),
    };
    let input = x.clone();
    Ok(Some(Tensor::from_op(
        out.storage().clone(),
        out.layout().clone(),
        if swish { "hardswish" } else { "hardsigmoid" },
        vec![x.clone()],
        move |g| {
            use crate::backend::cpu::UnaryBwd;
            let bwd = if swish { UnaryBwd::HardswishFromInput } else { UnaryBwd::HardsigmoidFromInput };
            if let Some(r) = Tensor::fused_unary_backward(g, &input, bwd) {
                return Ok(vec![Some(r)]);
            }
            // a recorded backward (or a strided input): the same derivative from differentiable ops
            let (lo, hi) = (input.full_like(-3.0)?, input.full_like(3.0)?);
            let d = if swish {
                input.div_scalar(3.0)?.add_scalar(0.5)?.masked_fill(&input.ge(&hi)?, 1.0)?.masked_fill(&input.le(&lo)?, 0.0)?
            } else {
                // "not inside" rather than "outside", so NaN gets 0 as in the kernel
                let flat = zero_link(&input, input.shape())?.add_scalar(1.0 / 6.0)?;
                flat.masked_fill(&input.gt(&lo)?.logical_not()?, 0.0)?.masked_fill(&input.lt(&hi)?.logical_not()?, 0.0)?
            };
            Ok(vec![Some(g.mul(&d)?)])
        },
    )))
}

/// `f` of every element of a host f32 tensor, in parallel chunks into a pooled contiguous output (no graph).
fn map_f32_host(x: &Tensor, f: impl Fn(f32) -> f32 + Sync) -> Result<Option<Tensor>> {
    let n = x.numel();
    let mut out: Vec<f32> = crate::pool::take::<f32>(n).unwrap_or_default();
    if out.len() != n {
        out = vec![0.0f32; n];
    }
    #[inline(always)]
    fn run(src: &[f32], dst: &mut [f32], f: &impl Fn(f32) -> f32) {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = f(v);
        }
    }
    // the same loop compiled for AVX2 (no FMA, so the same values): the piecewise formulas ran 2-3x slower on SSE2
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn wide(src: &[f32], dst: &mut [f32], f: &impl Fn(f32) -> f32) {
        run(src, dst, f)
    }
    let ran = with_f32_any(x, |src| {
        crate::hot::for_chunks_mut(&mut out, 1 << 14, |ci, o| {
            let s = &src[ci << 14..];
            #[cfg(target_arch = "x86_64")]
            if crate::backend::simd_x86::has_avx2_fma() {
                // SAFETY: AVX2 was just detected
                return unsafe { wide(s, o, &f) };
            }
            run(s, o, &f)
        });
    })?;
    Ok(ran.map(|()| Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(x.shape().to_vec()))))
}

/// Elements of one conv2d im2col tile (512 KB of f32: a tile and its slice of the output stay in a core's L2).
#[cfg(feature = "rayon")]
const CONV_TILE_ELEMS: usize = 1 << 17;

/// Tasks the conv2d weight gradient aims for (three per thread on the 16-thread machine it was tuned on). A constant so its
/// image grouping, and with it the rounding of the gradient, is the same on any number of threads.
#[cfg(feature = "rayon")]
const CONV_BWD_TASKS: usize = 48;

/// Resolution of a dropout draw: an element is kept when the top 24 bits of its hash are below `keep * 2^24`.
const DROPOUT_UNIT: u64 = 1 << 24;

/// SplitMix64 of `key + i * golden ratio`: the dropout draw of element `i` (counter-based, so any element's draw can be
/// recomputed in any order, on any thread).
#[inline]
fn dropout_bits(key: u64, i: u64) -> u64 {
    let mut z = key.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `dst[i] = src[i] * (scale if element i is kept, else 0)` for the mask of `key` and `threshold` (see [`DROPOUT_UNIT`]),
/// chunks in parallel when large.
fn dropout_fill<T>(src: &[T], dst: &mut [T], key: u64, threshold: u64, scale: T)
where
    T: Copy + Default + Send + Sync + Mul<Output = T>,
{
    const CHUNK: usize = 1 << 14;
    let body = |c: usize, d: &mut [T]| {
        let base = (c * CHUNK) as u64;
        for (j, (o, &x)) in d.iter_mut().zip(&src[c * CHUNK..]).enumerate() {
            let kept = dropout_bits(key, base + j as u64) >> 40 < threshold;
            *o = x * if kept { scale } else { T::default() };
        }
    };
    #[cfg(feature = "rayon")]
    if dst.len() >= 4 * CHUNK {
        use rayon::prelude::*;
        dst.par_chunks_mut(CHUNK).enumerate().for_each(|(c, d)| body(c, d));
        return;
    }
    dst.chunks_mut(CHUNK).enumerate().for_each(|(c, d)| body(c, d));
}

/// Window geometry of [`Tensor::unfold2d`].
struct UnfoldGeom {
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    out_h: usize,
    out_w: usize,
}

/// im2col: `cols` is `[N * C, kh * kw, out_h * out_w]` (zero-initialised, so padding stays zero) and `src` is
/// `[N * C, h, w]`. For each kernel tap the valid span of every output row is one slice copy (strided when `sw > 1`).
/// `dst[j] = src[j * step]`, a row of a convolution's column matrix: stride 1 as a memcpy, stride 2 as pairs whose first
/// element is kept (a loop the compiler vectorizes with shuffles; the `step_by` iterator copied one element at a time and
/// made the stride-2 unfold about 40% of a stride-2 convolution)
#[inline]
fn copy_strided<T: Copy>(dst: &mut [T], src: &[T], step: usize) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    match step {
        1 => dst.copy_from_slice(&src[..n]),
        2 => {
            for (d, p) in dst[..n - 1].iter_mut().zip(src[..2 * (n - 1)].chunks_exact(2)) {
                *d = p[0];
            }
            dst[n - 1] = src[2 * (n - 1)];
        }
        _ => {
            for (d, x) in dst.iter_mut().zip(src.iter().step_by(step)) {
                *d = *x;
            }
        }
    }
}

/// The zero-padded column-phase planes of one image for the stride-2 direct convolution
/// ([`crate::backend::simd_x86::conv2d_oc_block4_s2_phase_f32`]): `dst` is `[c, hp, 2, wh]`, padded row `R` / column `C` holding
/// input `(R - ph, C - pw)` (zero outside the input) at parity `C % 2`, index `C / 2`.
#[cfg(feature = "rayon")]
fn conv_s2_phase_fill(img: &[f32], dst: &mut [f32], g: &UnfoldGeom, c: usize, hp: usize, wh: usize) {
    dst.fill(0.0);
    for ch in 0..c {
        let plane = &img[ch * g.h * g.w..(ch + 1) * g.h * g.w];
        for rr in 0..hp {
            let Some(ih) = rr.checked_sub(g.ph).filter(|&i| i < g.h) else { continue };
            let src = &plane[ih * g.w..(ih + 1) * g.w];
            let (even, odd) = dst[(ch * hp + rr) * 2 * wh..(ch * hp + rr + 1) * 2 * wh].split_at_mut(wh);
            for (par, half) in [(0usize, even), (1, odd)] {
                // padded columns C = 2 j + par inside the input: pw <= C < w + pw
                let j0 = g.pw.saturating_sub(par).div_ceil(2);
                let j1 = (g.w + g.pw).saturating_sub(par).div_ceil(2).min(wh);
                if j0 < j1 {
                    copy_strided(&mut half[j0..j1], &src[2 * j0 + par - g.pw..], 2);
                }
            }
        }
    }
}

fn unfold_fill<T: Copy + Send + Sync>(src: &[T], cols: &mut [T], g: &UnfoldGeom) {
    let l = g.out_h * g.out_w;
    let per_ch = g.kh * g.kw * l;
    let plane_len = g.h * g.w;
    if per_ch == 0 || plane_len == 0 {
        return;
    }
    let body = |(bc, block): (usize, &mut [T])| {
        let plane = &src[bc * plane_len..(bc + 1) * plane_len];
        for r in 0..g.kh {
            for s in 0..g.kw {
                let dst = &mut block[(r * g.kw + s) * l..(r * g.kw + s + 1) * l];
                // output columns whose input column `ow * sw + s * dw - pw` lies inside the image
                let off = s * g.dw;
                let ow_lo = if off >= g.pw { 0 } else { (g.pw - off).div_ceil(g.sw) };
                let ow_hi = if g.w + g.pw > off { ((g.w - 1 + g.pw - off) / g.sw + 1).min(g.out_w) } else { 0 };
                if ow_lo >= ow_hi {
                    continue;
                }
                let first = ow_lo * g.sw + off - g.pw;
                for oh in 0..g.out_h {
                    let ih = (oh * g.sh + r * g.dh) as isize - g.ph as isize;
                    if ih < 0 || ih as usize >= g.h {
                        continue;
                    }
                    let srow = &plane[ih as usize * g.w..(ih as usize + 1) * g.w];
                    let drow = &mut dst[oh * g.out_w + ow_lo..oh * g.out_w + ow_hi];
                    copy_strided(drow, &srow[first..], g.sw);
                }
            }
        }
    };
    #[cfg(feature = "rayon")]
    if cols.len() >= 16384 {
        // channels on the warm workers (a rayon task per channel woke the pool for a few microseconds of copying)
        crate::hot::for_chunks_mut(cols, per_ch, |bc, block| body((bc, block)));
        return;
    }
    cols.chunks_mut(per_ch).enumerate().for_each(body);
}

/// Single-threaded `unfold_fill` for use inside an outer `rayon` loop (avoids nested thread oversubscription).
fn unfold_fill_seq<T: Copy>(src: &[T], cols: &mut [T], g: &UnfoldGeom) {
    let l = g.out_h * g.out_w;
    let per_ch = g.kh * g.kw * l;
    let plane_len = g.h * g.w;
    if per_ch == 0 || plane_len == 0 {
        return;
    }
    for (bc, block) in cols.chunks_mut(per_ch).enumerate() {
        let plane = &src[bc * plane_len..(bc + 1) * plane_len];
        for r in 0..g.kh {
            for s in 0..g.kw {
                let dst = &mut block[(r * g.kw + s) * l..(r * g.kw + s + 1) * l];
                let off = s * g.dw;
                let ow_lo = if off >= g.pw { 0 } else { (g.pw - off).div_ceil(g.sw) };
                let ow_hi = if g.w + g.pw > off { ((g.w - 1 + g.pw - off) / g.sw + 1).min(g.out_w) } else { 0 };
                if ow_lo >= ow_hi {
                    continue;
                }
                let first = ow_lo * g.sw + off - g.pw;
                for oh in 0..g.out_h {
                    let ih = (oh * g.sh + r * g.dh) as isize - g.ph as isize;
                    if ih < 0 || ih as usize >= g.h {
                        continue;
                    }
                    let srow = &plane[ih as usize * g.w..(ih as usize + 1) * g.w];
                    let drow = &mut dst[oh * g.out_w + ow_lo..oh * g.out_w + ow_hi];
                    copy_strided(drow, &srow[first..], g.sw);
                }
            }
        }
    }
}

/// conv2d forward as one product for the whole batch: the columns of every image in one `[kdim, n * l]` buffer (kernel taps in
/// parallel), one parallel GEMM `[c_out, kdim] x [kdim, n * l]`, then each image's `[c_out, l]` block moved into place with the
/// bias. For layers whose weights are too large for every tile of the tiled path to stream them again.
#[cfg(feature = "rayon")]
#[allow(clippy::too_many_arguments)]
fn conv2d_im2col_batched_f32(src: &[f32], wv: &[f32], bias: Option<&[f32]>, out: &mut [f32], n: usize, c_in: usize, c_out: usize, g: &UnfoldGeom) {
    use rayon::prelude::*;
    let (khw, l) = (g.kh * g.kw, g.out_h * g.out_w);
    let (kdim, nl) = (c_in * khw, n * l);
    if kdim == 0 || nl == 0 || c_out == 0 {
        return;
    }
    let cols = im2col_batched_f32(src, n, c_in, g);
    let mut prod = crate::pool::take_f32(c_out * nl).unwrap_or_else(|| vec![0.0; c_out * nl]);
    crate::gemm::gemm_f32_strided(wv, 0, kdim as isize, 1, &cols, 0, nl as isize, 1, &mut prod, c_out, kdim, nl);
    crate::pool::give(cols);
    // [c_out, n, l] -> [n, c_out, l], adding the bias
    out.par_chunks_mut(c_out * l).enumerate().for_each(|(b, ob)| {
        for (oc, dst) in ob.chunks_mut(l).enumerate() {
            let src_row = &prod[oc * nl + b * l..oc * nl + (b + 1) * l];
            match bias {
                Some(bv) => dst.iter_mut().zip(src_row).for_each(|(d, &s)| *d = s + bv[oc]),
                None => dst.copy_from_slice(src_row),
            }
        }
    });
    crate::pool::give(prod);
}

/// The columns of every image of the batch in one `[c_in * kh * kw, n * l]` buffer: row k holds kernel tap (channel, r, s)
/// for every image, image b at `[b * l, (b + 1) * l)` (kernel taps in parallel).
#[cfg(feature = "rayon")]
fn im2col_batched_f32(src: &[f32], n: usize, c_in: usize, g: &UnfoldGeom) -> Vec<f32> {
    use rayon::prelude::*;
    let (khw, l, plane) = (g.kh * g.kw, g.out_h * g.out_w, g.h * g.w);
    let (kdim, nl) = (c_in * khw, n * l);
    let mut cols = crate::pool::take_f32(kdim * nl).unwrap_or_else(|| vec![0.0; kdim * nl]);
    if g.ph > 0 || g.pw > 0 {
        cols.par_chunks_mut(65536).for_each(|c| c.fill(0.0));
    }
    // row k holds kernel tap (channel, r, s) for every image, image b at [b * l, (b + 1) * l)
    cols.par_chunks_mut(nl).enumerate().for_each(|(k, row)| {
        let (c, r, s) = (k / khw, k % khw / g.kw, k % g.kw);
        let off = s * g.dw;
        let ow_lo = if off >= g.pw { 0 } else { (g.pw - off).div_ceil(g.sw) };
        let ow_hi = if g.w + g.pw > off { ((g.w - 1 + g.pw - off) / g.sw + 1).min(g.out_w) } else { 0 };
        if ow_lo >= ow_hi {
            return;
        }
        let first = ow_lo * g.sw + off - g.pw;
        for b in 0..n {
            let src_plane = &src[(b * c_in + c) * plane..(b * c_in + c + 1) * plane];
            let dst = &mut row[b * l..(b + 1) * l];
            for oh in 0..g.out_h {
                let ih = (oh * g.sh + r * g.dh) as isize - g.ph as isize;
                if ih < 0 || ih as usize >= g.h {
                    continue;
                }
                let srow = &src_plane[ih as usize * g.w..(ih as usize + 1) * g.w];
                let drow = &mut dst[oh * g.out_w + ow_lo..oh * g.out_w + ow_hi];
                copy_strided(drow, &srow[first..], g.sw);
            }
        }
    });
    cols
}

/// [`unfold_fill_seq`] for one image restricted to the output positions `[l0, l0 + lc)`: `cols` is `[C * kh * kw, lc]` and
/// must be zero where padding is read (the caller clears it when there is padding).
#[cfg(feature = "rayon")]
fn unfold_fill_block(src: &[f32], cols: &mut [f32], g: &UnfoldGeom, c: usize, l0: usize, lc: usize) {
    let plane_len = g.h * g.w;
    if lc == 0 || plane_len == 0 || g.out_w == 0 {
        return;
    }
    let (oh0, oh1) = (l0 / g.out_w, (l0 + lc - 1) / g.out_w);
    for ch in 0..c {
        let plane = &src[ch * plane_len..(ch + 1) * plane_len];
        for r in 0..g.kh {
            for s in 0..g.kw {
                let dst = &mut cols[((ch * g.kh + r) * g.kw + s) * lc..((ch * g.kh + r) * g.kw + s + 1) * lc];
                let off = s * g.dw;
                let ow_lo = if off >= g.pw { 0 } else { (g.pw - off).div_ceil(g.sw) };
                let ow_hi = if g.w + g.pw > off { ((g.w - 1 + g.pw - off) / g.sw + 1).min(g.out_w) } else { 0 };
                if ow_lo >= ow_hi {
                    continue;
                }
                for oh in oh0..=oh1 {
                    let ih = (oh * g.sh + r * g.dh) as isize - g.ph as isize;
                    if ih < 0 || ih as usize >= g.h {
                        continue;
                    }
                    // the columns of output row `oh` inside both the block and the valid range
                    let row0 = oh * g.out_w;
                    let (a, b) = (ow_lo.max(l0.saturating_sub(row0)), ow_hi.min(l0 + lc - row0));
                    if a >= b {
                        continue;
                    }
                    let srow = &plane[ih as usize * g.w..(ih as usize + 1) * g.w];
                    let first = a * g.sw + off - g.pw;
                    let drow = &mut dst[row0 + a - l0..row0 + b - l0];
                    copy_strided(drow, &srow[first..], g.sw);
                }
            }
        }
    }
}

/// col2im, the adjoint of [`unfold_fill_seq`]: adds `cols` (`[C, kh * kw, out_h * out_w]`) into `img` (`[C, h, w]`), the
/// valid span of every output row as one slice add (strided when `sw > 1`) instead of a bounds test per element. Same order of
/// additions as the element loop it replaced, so the same result.
fn fold_add_seq(cols: &[f32], img: &mut [f32], g: &UnfoldGeom) {
    let l = g.out_h * g.out_w;
    let per_ch = g.kh * g.kw * l;
    let plane_len = g.h * g.w;
    if per_ch == 0 || plane_len == 0 {
        return;
    }
    for (block, plane) in cols.chunks(per_ch).zip(img.chunks_mut(plane_len)) {
        for r in 0..g.kh {
            for s in 0..g.kw {
                let src = &block[(r * g.kw + s) * l..(r * g.kw + s + 1) * l];
                let off = s * g.dw;
                let ow_lo = if off >= g.pw { 0 } else { (g.pw - off).div_ceil(g.sw) };
                let ow_hi = if g.w + g.pw > off { ((g.w - 1 + g.pw - off) / g.sw + 1).min(g.out_w) } else { 0 };
                if ow_lo >= ow_hi {
                    continue;
                }
                let first = ow_lo * g.sw + off - g.pw;
                for oh in 0..g.out_h {
                    let ih = (oh * g.sh + r * g.dh) as isize - g.ph as isize;
                    if ih < 0 || ih as usize >= g.h {
                        continue;
                    }
                    let srow = &src[oh * g.out_w + ow_lo..oh * g.out_w + ow_hi];
                    let drow = &mut plane[ih as usize * g.w..(ih as usize + 1) * g.w];
                    if g.sw == 1 {
                        drow[first..first + srow.len()].iter_mut().zip(srow).for_each(|(d, &v)| *d += v);
                    } else {
                        drow[first..].iter_mut().step_by(g.sw).zip(srow).for_each(|(d, &v)| *d += v);
                    }
                }
            }
        }
    }
}

/// `c[m, n] += a[m, k] @ b[k, n]`, all row-major and `n` a multiple of 8: a convolution's weight gradient, transposed (`a` the
/// im2col columns of one image, `b` its output gradient with the channels last). Output blocks of 6 rows by 16 columns stay in
/// 12 accumulators while `k` streams by, each step one broadcast of `a` per row and two loads of `b`, so the FMAs, not the loads,
/// set the pace (about 140 GF/s on one core, where the general GEMM's packing held these shapes to 90). `k` runs in stretches of
/// 64, each summed from zero and then added to `c`, so no chain is longer than 64 products (the GEMM's `Balanced` uses 48);
/// each stretch's 64 x 16 slice of `b` stays in L1 while all the row blocks pass it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nn_acc_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::x86_64::*;
    const MR: usize = 6;
    const KC: usize = 64;
    assert!(n % 8 == 0 && a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let (ap, bp, cp) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    for k0 in (0..k).step_by(KC) {
        let k1 = (k0 + KC).min(k);
        for j0 in (0..n).step_by(16) {
            let wide = n - j0 >= 16;
            for i0 in (0..m).step_by(MR) {
                let mr = (m - i0).min(MR);
                // rows past the edge re-read the last row; their sums are dropped
                // SAFETY: every row index is below m, so each pointer stays inside `a` (checked by the assert above).
                let ar: [*const f32; MR] = std::array::from_fn(|r| unsafe { ap.add((i0 + r.min(mr - 1)) * k) });
                let mut acc = [[_mm256_setzero_ps(); 2]; MR];
                // SAFETY: kk < k and j0 + 16 <= n (j0 + 8 <= n when not `wide`), so the reads stay inside `a` and `b`.
                unsafe {
                    if wide {
                        for kk in k0..k1 {
                            let b0 = _mm256_loadu_ps(bp.add(kk * n + j0));
                            let b1 = _mm256_loadu_ps(bp.add(kk * n + j0 + 8));
                            for r in 0..MR {
                                let av = _mm256_broadcast_ss(&*ar[r].add(kk));
                                acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
                                acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
                            }
                        }
                    } else {
                        for kk in k0..k1 {
                            let b0 = _mm256_loadu_ps(bp.add(kk * n + j0));
                            for r in 0..MR {
                                acc[r][0] = _mm256_fmadd_ps(_mm256_broadcast_ss(&*ar[r].add(kk)), b0, acc[r][0]);
                            }
                        }
                    }
                }
                for (r, acc) in acc.iter().enumerate().take(mr) {
                    // SAFETY: i0 + r < m and j0 + 16 <= n (8 when not `wide`): inside `c`.
                    unsafe {
                        let cr = cp.add((i0 + r) * n + j0);
                        _mm256_storeu_ps(cr, _mm256_add_ps(_mm256_loadu_ps(cr), acc[0]));
                        if wide {
                            _mm256_storeu_ps(cr.add(8), _mm256_add_ps(_mm256_loadu_ps(cr.add(8)), acc[1]));
                        }
                    }
                }
            }
        }
    }
}

/// `m[c_out, tt] = u[c_out, c_in] @ v[c_in, tt]` for the small channel counts of the Winograd batched products (`tt` is a
/// multiple of 16): 4 output rows by 16 tiles of accumulators stay in AVX2 registers while `c_in` streams through, which beats
/// a general GEMM at these sizes (its packing and dispatch cost more than the 100 kFLOP product). With `precise` the channels are
/// summed in short chains instead of one long one, see [`wino_small_gemm_precise`].
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn wino_small_gemm(u: &[f32], v: &[f32], m: &mut [f32], c_out: usize, c_in: usize, tt: usize, precise: bool) {
    use std::arch::x86_64::*;
    assert!(tt % 16 == 0 && u.len() >= c_out * c_in && v.len() >= c_in * tt && m.len() >= c_out * tt);
    if precise {
        // 64 and more channels have error to spare (4.6x / 2.7x better than the reference library with chains of 8, measured), so the chain totals are
        // combined half as often; below 32 the margin is thin and the shorter chains stay
        unsafe {
            if c_in >= 32 {
                wino_small_gemm_precise::<8>(u, v, m, c_out, c_in, tt)
            } else {
                wino_small_gemm_precise::<4>(u, v, m, c_out, c_in, tt)
            }
        };
        return;
    }
    let (up, vp, mp) = (u.as_ptr(), v.as_ptr(), m.as_mut_ptr());
    for oc0 in (0..c_out).step_by(4) {
        let nr = (c_out - oc0).min(4);
        // rows past `nr` repeat the last real row; their results are never stored
        let urow: [*const f32; 4] = std::array::from_fn(|r| unsafe { up.add((oc0 + r.min(nr - 1)) * c_in) });
        for t0 in (0..tt).step_by(16) {
            // one unbroken FMA chain over the channels (the fastest form)
            let mut acc = [[_mm256_setzero_ps(); 2]; 4];
            for ic in 0..c_in {
                // SAFETY: ic < c_in and t0 + 16 <= tt, so every read is inside `u` and `v` (checked by the assert above).
                unsafe {
                    let v0 = _mm256_loadu_ps(vp.add(ic * tt + t0));
                    let v1 = _mm256_loadu_ps(vp.add(ic * tt + t0 + 8));
                    for r in 0..4 {
                        let uu = _mm256_broadcast_ss(&*urow[r].add(ic));
                        acc[r][0] = _mm256_fmadd_ps(uu, v0, acc[r][0]);
                        acc[r][1] = _mm256_fmadd_ps(uu, v1, acc[r][1]);
                    }
                }
            }
            for r in 0..nr {
                // SAFETY: oc0 + r < c_out and t0 + 16 <= tt.
                unsafe {
                    _mm256_storeu_ps(mp.add((oc0 + r) * tt + t0), acc[r][0]);
                    _mm256_storeu_ps(mp.add((oc0 + r) * tt + t0 + 8), acc[r][1]);
                }
            }
        }
    }
}

/// [`wino_small_gemm`] for the accurate modes. The channels are accumulated in chains of `CHAIN` FMAs whose totals are added
/// with TwoSum, so the sum over `c_in` loses only the rounding of the chains themselves and of one final addition. The rounding error
/// of each TwoSum is not kept in a register set of its own: it becomes the starting value of the next chain, where it is absorbed at
/// a relative rounding of 2^-24 of a quantity that is itself 2^-24 of the total. That leaves 3 rows x 16 columns of `tot` and `acc`
/// (12 registers) plus the operands, instead of the 24 vectors that spilled to the stack at every chain boundary.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn wino_small_gemm_precise<const CHAIN: usize>(u: &[f32], v: &[f32], m: &mut [f32], c_out: usize, c_in: usize, tt: usize) {
    use std::arch::x86_64::*;
    const R: usize = 4;
    let (up, vp, mp) = (u.as_ptr(), v.as_ptr(), m.as_mut_ptr());
    for oc0 in (0..c_out).step_by(R) {
        let nr = (c_out - oc0).min(R);
        // rows past `nr` repeat the last real row; their results are never stored
        let urow: [*const f32; R] = std::array::from_fn(|r| unsafe { up.add((oc0 + r.min(nr - 1)) * c_in) });
        for t0 in (0..tt).step_by(16) {
            let mut tot = [[_mm256_setzero_ps(); 2]; R];
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            let mut ic0 = 0usize;
            while ic0 < c_in {
                for ic in ic0..(ic0 + CHAIN).min(c_in) {
                    // SAFETY: ic < c_in and t0 + 16 <= tt, so every read is inside `u` and `v` (checked by the caller's assert).
                    unsafe {
                        let v0 = _mm256_loadu_ps(vp.add(ic * tt + t0));
                        let v1 = _mm256_loadu_ps(vp.add(ic * tt + t0 + 8));
                        for r in 0..R {
                            let uu = _mm256_broadcast_ss(&*urow[r].add(ic));
                            acc[r][0] = _mm256_fmadd_ps(uu, v0, acc[r][0]);
                            acc[r][1] = _mm256_fmadd_ps(uu, v1, acc[r][1]);
                        }
                    }
                }
                if ic0 == 0 {
                    // the first chain is the running total as it is (adding it to zero would be exact)
                    tot = acc;
                    acc = [[_mm256_setzero_ps(); 2]; R];
                } else {
                    for r in 0..R {
                        for j in 0..2 {
                            let (a, b) = (tot[r][j], acc[r][j]);
                            let s = _mm256_add_ps(a, b);
                            let bb = _mm256_sub_ps(s, a);
                            tot[r][j] = s;
                            // the error of the sum starts the next chain
                            acc[r][j] = _mm256_add_ps(_mm256_sub_ps(a, _mm256_sub_ps(s, bb)), _mm256_sub_ps(b, bb));
                        }
                    }
                }
                ic0 += CHAIN;
            }
            for r in 0..nr {
                // SAFETY: oc0 + r < c_out and t0 + 16 <= tt.
                unsafe {
                    _mm256_storeu_ps(mp.add((oc0 + r) * tt + t0), _mm256_add_ps(tot[r][0], acc[r][0]));
                    _mm256_storeu_ps(mp.add((oc0 + r) * tt + t0 + 8), _mm256_add_ps(tot[r][1], acc[r][1]));
                }
            }
        }
    }
}

/// Everything one Winograd block task needs (all fields are shared, read-only data or plain sizes).
#[cfg(feature = "rayon")]
#[derive(Clone, Copy)]
struct WinoCtx<'a> {
    src: &'a [f32],
    bias: Option<&'a [f32]>,
    /// The address of U (`16 * u_stride` floats), read only after the pass that writes it.
    u_ptr: usize,
    out_ptr: usize,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    ph: usize,
    pw: usize,
    out_h: usize,
    out_w: usize,
    th: usize,
    tw: usize,
    l: usize,
    rows_per_block: usize,
    blocks_per_img: usize,
    /// The output channels are split into `oc_blocks` pieces of `ocb` (the last one shorter), one task each.
    oc_blocks: usize,
    ocb: usize,
    u_stride: usize,
    hw: usize,
    img_elems: usize,
    /// With the output channels split: the address of V for every block, computed beforehand (`v_stride` floats per block,
    /// blocks in image order); 0 when each task transforms its own block.
    v_all: usize,
    v_stride: usize,
    /// Sum the channels in short chains combined with TwoSum (every mode but `Fastest`).
    precise: bool,
}

/// The distance between the 16 planes of U, V or M (`rows * cols` floats each), one cache line more than the plane: the
/// transforms touch the same position of all 16 planes at once, and with plane sizes that are multiples of 4 KB (64 channels x
/// 16 tiles) those 16 lines all fell into one set of the 12-way L1 cache, which evicted them over and over.
#[cfg(feature = "rayon")]
#[inline(always)]
fn wino_pstride(rows: usize, cols: usize) -> usize {
    rows * cols + 16
}

#[cfg(feature = "rayon")]
thread_local! {
    static WINO_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The thread's Winograd scratch, at least `len` long (contents unspecified), taken out of its slot so that the kernels run in
/// their own function bodies, which carry the AVX2 target features, rather than in a closure; give it back with
/// [`wino_scratch_put`].
#[cfg(feature = "rayon")]
fn wino_scratch_take(len: usize) -> Vec<f32> {
    let mut v = WINO_SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if v.len() < len {
        v.resize(len, 0.0);
    }
    v
}

#[cfg(feature = "rayon")]
fn wino_scratch_put(v: Vec<f32>) {
    WINO_SCRATCH.with(|c| *c.borrow_mut() = v);
}

/// The input transform V = B^T d B of the channels `ics` of one block (tile rows `ty0..ty0 + rows` of image `b`) into `v`:
/// V[p][ic][r * tw + tx] at `p * wino_pstride(c_in, ttp) + ic * ttp + r * tw + tx`, the columns from `rows * tw` to `ttp` zeroed (the
/// products read them). The horizontal half runs once per input row, which serves two tile rows, on its even and odd columns;
/// the vertical half writes V directly. `hbuf` holds `(2 * rows + 2) * 4 * tw` floats, `eo` `2 * (tw + 1)`.
///
/// # Safety
/// `v` must point to a block's V (16 planes of `wino_pstride(c_in, ttp)` floats) whose rows for the channels `ics` no other
/// thread reads or writes during the call.
#[cfg(feature = "rayon")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn wino_input(ctx: &WinoCtx, b: usize, ty0: usize, rows: usize, ttp: usize, ics: std::ops::Range<usize>, v: *mut f32, hbuf: &mut [f32], eo: &mut [f32]) {
    let WinoCtx { src, c_in, h, w, ph, pw, tw, hw, img_elems, .. } = *ctx;
    let src_img = &src[b * img_elems..(b + 1) * img_elems];
    let tt = rows * tw;
    let vps = wino_pstride(c_in, ttp);
    let hbuf = &mut hbuf[..(2 * rows + 2) * 4 * tw];
    let (e, o) = eo[..2 * (tw + 1)].split_at_mut(tw + 1);
    for ic in ics {
        let plane = &src_img[ic * hw..(ic + 1) * hw];
        for (k, hk) in hbuf.chunks_exact_mut(4 * tw).enumerate() {
            let iy = (2 * ty0 + k) as isize - ph as isize;
            if iy < 0 || iy as usize >= h {
                hk.fill(0.0);
                continue;
            }
            let row = &plane[iy as usize * w..(iy as usize + 1) * w];
            // the even and odd columns of the row, zero padded by `pw` on the left and up to 2 * tw + 2 on the right
            for t in 0..=tw {
                let j = 2 * t;
                e[t] = if j >= pw && j - pw < w { row[j - pw] } else { 0.0 };
                o[t] = if j + 1 >= pw && j + 1 - pw < w { row[j + 1 - pw] } else { 0.0 };
            }
            let (h0, rest) = hk.split_at_mut(tw);
            let (h1, rest) = rest.split_at_mut(tw);
            let (h2, h3) = rest.split_at_mut(tw);
            for t in 0..tw {
                h0[t] = e[t] - e[t + 1];
                h1[t] = o[t] + e[t + 1];
                h2[t] = e[t + 1] - o[t];
                h3[t] = o[t] - o[t + 1];
            }
        }
        let hbuf = &*hbuf;
        for c in 0..4 {
            // SAFETY: the caller owns rows (p, ic) of V for the channels `ics`, `ttp` floats each, and no other call writes them.
            let dst = |p: usize| unsafe { std::slice::from_raw_parts_mut(v.add(p * vps + ic * ttp), ttp) };
            let (d0, d1, d2, d3) = (dst(c), dst(4 + c), dst(8 + c), dst(12 + c));
            for r in 0..rows {
                let hr = |k: usize| &hbuf[((2 * r + k) * 4 + c) * tw..((2 * r + k) * 4 + c + 1) * tw];
                let (a0, a1, a2, a3) = (hr(0), hr(1), hr(2), hr(3));
                let at = r * tw;
                let (s0, s1, s2, s3) = (&mut d0[at..at + tw], &mut d1[at..at + tw], &mut d2[at..at + tw], &mut d3[at..at + tw]);
                for t in 0..tw {
                    s0[t] = a0[t] - a2[t];
                    s1[t] = a1[t] + a2[t];
                    s2[t] = a2[t] - a1[t];
                    s3[t] = a1[t] - a3[t];
                }
            }
            d0[tt..].fill(0.0);
            d1[tt..].fill(0.0);
            d2[tt..].fill(0.0);
            d3[tt..].fill(0.0);
        }
    }
}

/// [`wino_input`] with explicit AVX2: the even and odd columns of each zero-padded input row split by shuffles, 8 tiles per step
/// (then 4, then one), and the vertical half 8 tiles per step. Same operations in the same order, so V is the same to the bit.
/// `prow` holds at least `2 * tw + 2` floats.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn wino_input_avx2(ctx: &WinoCtx, b: usize, ty0: usize, rows: usize, ttp: usize, ics: std::ops::Range<usize>, v: *mut f32, hbuf: &mut [f32], prow: &mut [f32]) {
    use std::arch::x86_64::*;
    let WinoCtx { src, c_in, h, w, ph, pw, tw, hw, img_elems, .. } = *ctx;
    let (tt, nrow, pad, vps) = (rows * tw, 2 * rows + 2, 2 * tw + 2, wino_pstride(c_in, ttp));
    assert!(hbuf.len() >= nrow * 4 * tw && prow.len() >= pad && src.len() >= (b + 1) * img_elems && ics.end <= c_in && tt <= ttp);
    // the row buffer's padding (left of `pw`, right of `pw + n_copy`) stays zero; only the data in between changes per row
    let n_copy = if pw < pad { w.min(pad - pw) } else { 0 };
    prow[..pad].fill(0.0);
    let (hp, pp) = (hbuf.as_mut_ptr(), prow.as_mut_ptr());
    // SAFETY (whole body): every pointer below stays inside `hbuf` (nrow rows of 4 * tw), `prow` (pad floats: the widest read,
    // 2 * t + 18 with t + 8 <= tw, ends at pad), the source plane (rows iy < h of w floats) and the caller's rows of V.
    unsafe {
        let deint = |a: __m256, b: __m256| {
            let e = _mm256_shuffle_ps::<0b10_00_10_00>(a, b);
            let o = _mm256_shuffle_ps::<0b11_01_11_01>(a, b);
            (_mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(e))), _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(o))))
        };
        for ic in ics {
            let plane = src.as_ptr().add(b * img_elems + ic * hw);
            for k in 0..nrow {
                let hk = hp.add(k * 4 * tw);
                let iy = (2 * ty0 + k) as isize - ph as isize;
                if iy < 0 || iy as usize >= h {
                    std::ptr::write_bytes(hk, 0, 4 * tw);
                    continue;
                }
                // (a loop, not `copy_nonoverlapping`: a library call per row cost more than the row's whole transform)
                let (srow, drow) = (plane.add(iy as usize * w), pp.add(pw.min(pad)));
                let mut j = 0;
                while j + 8 <= n_copy {
                    _mm256_storeu_ps(drow.add(j), _mm256_loadu_ps(srow.add(j)));
                    j += 8;
                }
                while j < n_copy {
                    *drow.add(j) = *srow.add(j);
                    j += 1;
                }
                let mut t = 0;
                while t + 8 <= tw {
                    let (e, o) = deint(_mm256_loadu_ps(pp.add(2 * t)), _mm256_loadu_ps(pp.add(2 * t + 8)));
                    let (e1, o1) = deint(_mm256_loadu_ps(pp.add(2 * t + 2)), _mm256_loadu_ps(pp.add(2 * t + 10)));
                    _mm256_storeu_ps(hk.add(t), _mm256_sub_ps(e, e1));
                    _mm256_storeu_ps(hk.add(tw + t), _mm256_add_ps(o, e1));
                    _mm256_storeu_ps(hk.add(2 * tw + t), _mm256_sub_ps(e1, o));
                    _mm256_storeu_ps(hk.add(3 * tw + t), _mm256_sub_ps(o, o1));
                    t += 8;
                }
                while t + 4 <= tw {
                    let (a, bq) = (_mm_loadu_ps(pp.add(2 * t)), _mm_loadu_ps(pp.add(2 * t + 4)));
                    let (a1, b1) = (_mm_loadu_ps(pp.add(2 * t + 2)), _mm_loadu_ps(pp.add(2 * t + 6)));
                    let (e, o) = (_mm_shuffle_ps::<0b10_00_10_00>(a, bq), _mm_shuffle_ps::<0b11_01_11_01>(a, bq));
                    let (e1, o1) = (_mm_shuffle_ps::<0b10_00_10_00>(a1, b1), _mm_shuffle_ps::<0b11_01_11_01>(a1, b1));
                    _mm_storeu_ps(hk.add(t), _mm_sub_ps(e, e1));
                    _mm_storeu_ps(hk.add(tw + t), _mm_add_ps(o, e1));
                    _mm_storeu_ps(hk.add(2 * tw + t), _mm_sub_ps(e1, o));
                    _mm_storeu_ps(hk.add(3 * tw + t), _mm_sub_ps(o, o1));
                    t += 4;
                }
                while t < tw {
                    let (e, o, e1, o1) = (*pp.add(2 * t), *pp.add(2 * t + 1), *pp.add(2 * t + 2), *pp.add(2 * t + 3));
                    *hk.add(t) = e - e1;
                    *hk.add(tw + t) = o + e1;
                    *hk.add(2 * tw + t) = e1 - o;
                    *hk.add(3 * tw + t) = o - o1;
                    t += 1;
                }
            }
            for c in 0..4 {
                let d = [v.add(c * vps + ic * ttp), v.add((4 + c) * vps + ic * ttp), v.add((8 + c) * vps + ic * ttp), v.add((12 + c) * vps + ic * ttp)];
                for r in 0..rows {
                    let a = |k: usize| hp.add(((2 * r + k) * 4 + c) * tw) as *const f32;
                    let (a0, a1, a2, a3) = (a(0), a(1), a(2), a(3));
                    let at = r * tw;
                    let mut t = 0;
                    while t + 8 <= tw {
                        let (x0, x1, x2, x3) = (_mm256_loadu_ps(a0.add(t)), _mm256_loadu_ps(a1.add(t)), _mm256_loadu_ps(a2.add(t)), _mm256_loadu_ps(a3.add(t)));
                        _mm256_storeu_ps(d[0].add(at + t), _mm256_sub_ps(x0, x2));
                        _mm256_storeu_ps(d[1].add(at + t), _mm256_add_ps(x1, x2));
                        _mm256_storeu_ps(d[2].add(at + t), _mm256_sub_ps(x2, x1));
                        _mm256_storeu_ps(d[3].add(at + t), _mm256_sub_ps(x1, x3));
                        t += 8;
                    }
                    while t + 4 <= tw {
                        let (x0, x1, x2, x3) = (_mm_loadu_ps(a0.add(t)), _mm_loadu_ps(a1.add(t)), _mm_loadu_ps(a2.add(t)), _mm_loadu_ps(a3.add(t)));
                        _mm_storeu_ps(d[0].add(at + t), _mm_sub_ps(x0, x2));
                        _mm_storeu_ps(d[1].add(at + t), _mm_add_ps(x1, x2));
                        _mm_storeu_ps(d[2].add(at + t), _mm_sub_ps(x2, x1));
                        _mm_storeu_ps(d[3].add(at + t), _mm_sub_ps(x1, x3));
                        t += 4;
                    }
                    while t < tw {
                        let (x0, x1, x2, x3) = (*a0.add(t), *a1.add(t), *a2.add(t), *a3.add(t));
                        *d[0].add(at + t) = x0 - x2;
                        *d[1].add(at + t) = x1 + x2;
                        *d[2].add(at + t) = x2 - x1;
                        *d[3].add(at + t) = x1 - x3;
                        t += 1;
                    }
                }
                if ttp > tt {
                    for dp in d {
                        std::ptr::write_bytes(dp.add(tt), 0, ttp - tt);
                    }
                }
            }
        }
    }
}

/// The output transform Y = A^T M A + bias of one block and piece of output channels with explicit AVX2, 8 tiles (16 output
/// columns) per step written straight into the output rows, the rest one tile at a time (an odd last column left out). Same
/// operations in the same order as the scalar loop in [`wino_block`].
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn wino_output_avx2(ctx: &WinoCtx, mbuf: &[f32], b: usize, ty0: usize, rows: usize, oc0: usize, ocw: usize, ttp: usize) {
    use std::arch::x86_64::*;
    let WinoCtx { bias, out_ptr, c_out, out_h, out_w, tw, l, .. } = *ctx;
    let mps = wino_pstride(ocw, ttp);
    assert!(mbuf.len() >= 16 * mps && rows * tw <= ttp);
    let out_base = out_ptr as *mut f32;
    // SAFETY (whole body): M is read inside `mbuf` (checked above); the output rows y0, y0 + 1 < out_h of planes (b, oc) belong
    // to this task, and a vector store is used only where its 16 columns are inside the row.
    unsafe {
        let mp = mbuf.as_ptr();
        for oc in oc0..oc0 + ocw {
            let bs = bias.map_or(0.0, |bv| bv[oc]);
            let bb = _mm256_set1_ps(bs);
            let plane = out_base.add((b * c_out + oc) * l);
            for r in 0..rows {
                let y0 = (ty0 + r) * 2;
                let col = (oc - oc0) * ttp + r * tw;
                let m = |p: usize| mp.add(p * mps + col);
                let row_a = plane.add(y0 * out_w);
                let row_b = (y0 + 1 < out_h).then(|| plane.add((y0 + 1) * out_w));
                let mut t = 0;
                while t + 8 <= tw && 2 * t + 16 <= out_w {
                    let ld = |p: usize| _mm256_loadu_ps(m(p).add(t));
                    let t00 = _mm256_add_ps(_mm256_add_ps(ld(0), ld(4)), ld(8));
                    let t01 = _mm256_add_ps(_mm256_add_ps(ld(1), ld(5)), ld(9));
                    let t02 = _mm256_add_ps(_mm256_add_ps(ld(2), ld(6)), ld(10));
                    let t03 = _mm256_add_ps(_mm256_add_ps(ld(3), ld(7)), ld(11));
                    let y00 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(t00, t01), t02), bb);
                    let y01 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(t01, t02), t03), bb);
                    let (lo, hi) = (_mm256_unpacklo_ps(y00, y01), _mm256_unpackhi_ps(y00, y01));
                    _mm256_storeu_ps(row_a.add(2 * t), _mm256_permute2f128_ps::<0x20>(lo, hi));
                    _mm256_storeu_ps(row_a.add(2 * t + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
                    if let Some(rb) = row_b {
                        let t10 = _mm256_sub_ps(_mm256_sub_ps(ld(4), ld(8)), ld(12));
                        let t11 = _mm256_sub_ps(_mm256_sub_ps(ld(5), ld(9)), ld(13));
                        let t12 = _mm256_sub_ps(_mm256_sub_ps(ld(6), ld(10)), ld(14));
                        let t13 = _mm256_sub_ps(_mm256_sub_ps(ld(7), ld(11)), ld(15));
                        let y10 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(t10, t11), t12), bb);
                        let y11 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(t11, t12), t13), bb);
                        let (lo, hi) = (_mm256_unpacklo_ps(y10, y11), _mm256_unpackhi_ps(y10, y11));
                        _mm256_storeu_ps(rb.add(2 * t), _mm256_permute2f128_ps::<0x20>(lo, hi));
                        _mm256_storeu_ps(rb.add(2 * t + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
                    }
                    t += 8;
                }
                while t + 4 <= tw && 2 * t + 8 <= out_w {
                    let ld = |p: usize| _mm_loadu_ps(m(p).add(t));
                    let b4 = _mm256_castps256_ps128(bb);
                    let t00 = _mm_add_ps(_mm_add_ps(ld(0), ld(4)), ld(8));
                    let t01 = _mm_add_ps(_mm_add_ps(ld(1), ld(5)), ld(9));
                    let t02 = _mm_add_ps(_mm_add_ps(ld(2), ld(6)), ld(10));
                    let t03 = _mm_add_ps(_mm_add_ps(ld(3), ld(7)), ld(11));
                    let y00 = _mm_add_ps(_mm_add_ps(_mm_add_ps(t00, t01), t02), b4);
                    let y01 = _mm_add_ps(_mm_sub_ps(_mm_sub_ps(t01, t02), t03), b4);
                    _mm_storeu_ps(row_a.add(2 * t), _mm_unpacklo_ps(y00, y01));
                    _mm_storeu_ps(row_a.add(2 * t + 4), _mm_unpackhi_ps(y00, y01));
                    if let Some(rb) = row_b {
                        let t10 = _mm_sub_ps(_mm_sub_ps(ld(4), ld(8)), ld(12));
                        let t11 = _mm_sub_ps(_mm_sub_ps(ld(5), ld(9)), ld(13));
                        let t12 = _mm_sub_ps(_mm_sub_ps(ld(6), ld(10)), ld(14));
                        let t13 = _mm_sub_ps(_mm_sub_ps(ld(7), ld(11)), ld(15));
                        let y10 = _mm_add_ps(_mm_add_ps(_mm_add_ps(t10, t11), t12), b4);
                        let y11 = _mm_add_ps(_mm_sub_ps(_mm_sub_ps(t11, t12), t13), b4);
                        _mm_storeu_ps(rb.add(2 * t), _mm_unpacklo_ps(y10, y11));
                        _mm_storeu_ps(rb.add(2 * t + 4), _mm_unpackhi_ps(y10, y11));
                    }
                    t += 4;
                }
                while t < tw {
                    let g = |p: usize| *m(p).add(t);
                    let (t00, t01, t02, t03) = (g(0) + g(4) + g(8), g(1) + g(5) + g(9), g(2) + g(6) + g(10), g(3) + g(7) + g(11));
                    *row_a.add(2 * t) = t00 + t01 + t02 + bs;
                    if 2 * t + 1 < out_w {
                        *row_a.add(2 * t + 1) = t01 - t02 - t03 + bs;
                    }
                    if let Some(rb) = row_b {
                        let (t10, t11, t12, t13) = (g(4) - g(8) - g(12), g(5) - g(9) - g(13), g(6) - g(10) - g(14), g(7) - g(11) - g(15));
                        *rb.add(2 * t) = t10 + t11 + t12 + bs;
                        if 2 * t + 1 < out_w {
                            *rb.add(2 * t + 1) = t11 - t12 - t13 + bs;
                        }
                    }
                    t += 1;
                }
            }
        }
    }
}

/// The filter transform of output channel `oc` into its rows of U (see [`conv2d_winograd_3x3_f32`]) with AVX2: the taps of 8
/// input channels gathered at a time, the arithmetic in f64 4 channels per vector, rounded once to f32. Same operations in the
/// same order as the scalar version, so U is the same to the bit.
#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn wino_filter_oc_avx2(wv: &[f32], flip: bool, c_in: usize, c_out: usize, oc: usize, u: *mut f32, u_stride: usize) {
    use std::arch::x86_64::*;
    assert!(wv.len() >= c_out * c_in * 9 && oc < c_out && c_out * 9 * 8 <= i32::MAX as usize);
    // tap 0 of input channel ic is at base + ic * step (with flip, tap t is at offset 8 - t)
    let (base, step) = if flip { (oc * 9, c_out * 9) } else { (oc * c_in * 9, 9) };
    let s = step as i32;
    // SAFETY (whole body): the gathers read channels ic..ic + 8 < c_in of `wv` (checked above); row `oc` of every U[p] belongs to
    // the caller's task.
    unsafe {
        let vidx = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let half = _mm256_set1_pd(0.5);
        let mut ic = 0;
        while ic + 8 <= c_in {
            let p = wv.as_ptr().add(base + ic * step);
            let g: [__m256; 9] = std::array::from_fn(|t| _mm256_i32gather_ps::<4>(p.add(if flip { 8 - t } else { t }), vidx));
            for hf in 0..2 {
                let gd: [__m256d; 9] = std::array::from_fn(|t| _mm256_cvtps_pd(if hf == 0 { _mm256_castps256_ps128(g[t]) } else { _mm256_extractf128_ps::<1>(g[t]) }));
                let tr: [[__m256d; 4]; 3] = std::array::from_fn(|r| {
                    let (g0, g1, g2) = (gd[r * 3], gd[r * 3 + 1], gd[r * 3 + 2]);
                    [g0, _mm256_mul_pd(half, _mm256_add_pd(_mm256_add_pd(g0, g1), g2)), _mm256_mul_pd(half, _mm256_add_pd(_mm256_sub_pd(g0, g1), g2)), g2]
                });
                for c in 0..4 {
                    let (a, bq, d) = (tr[0][c], tr[1][c], tr[2][c]);
                    let vals = [a, _mm256_mul_pd(half, _mm256_add_pd(_mm256_add_pd(a, bq), d)), _mm256_mul_pd(half, _mm256_add_pd(_mm256_sub_pd(a, bq), d)), d];
                    for (q, val) in vals.into_iter().enumerate() {
                        _mm_storeu_ps(u.add((q * 4 + c) * u_stride + oc * c_in + ic + 4 * hf), _mm256_cvtpd_ps(val));
                    }
                }
            }
            ic += 8;
        }
        for ic in ic..c_in {
            let k = &wv[base + ic * step..base + ic * step + 9];
            let g: [f64; 9] = std::array::from_fn(|t| k[if flip { 8 - t } else { t }] as f64);
            let tr: [[f64; 4]; 3] = std::array::from_fn(|r| {
                let (g0, g1, g2) = (g[r * 3], g[r * 3 + 1], g[r * 3 + 2]);
                [g0, 0.5 * (g0 + g1 + g2), 0.5 * (g0 - g1 + g2), g2]
            });
            for c in 0..4 {
                let (a, bq, d) = (tr[0][c], tr[1][c], tr[2][c]);
                for (q, val) in [a, 0.5 * (a + bq + d), 0.5 * (a - bq + d), d].into_iter().enumerate() {
                    *u.add((q * 4 + c) * u_stride + oc * c_in + ic) = val as f32;
                }
            }
        }
    }
}

/// First pass with the output channels split: task `t` transforms channel chunk `t % chunks` (of `icb` channels) of block
/// `t / chunks` (blocks in image order) into the shared V.
#[cfg(feature = "rayon")]
#[inline(always)]
fn wino_input_task<const FMA: bool>(ctx: &WinoCtx, t: usize, chunks: usize, icb: usize) {
    let (gb, ch) = (t / chunks, t % chunks);
    let (b, blk) = (gb / ctx.blocks_per_img, gb % ctx.blocks_per_img);
    let ty0 = blk * ctx.rows_per_block;
    let rows = ctx.rows_per_block.min(ctx.th - ty0);
    let ttp = (rows * ctx.tw).next_multiple_of(16);
    let tw = ctx.tw;
    let mut s = wino_scratch_take((2 * rows + 2) * 4 * tw + 2 * (tw + 1));
    let (hbuf, eo) = s.split_at_mut((2 * rows + 2) * 4 * tw);
    let ics = ch * icb..((ch + 1) * icb).min(ctx.c_in);
    // SAFETY: block `gb` of V starts at `gb * v_stride` inside the buffer `v_all` points to; this task writes only its channels.
    let v = unsafe { (ctx.v_all as *mut f32).add(gb * ctx.v_stride) };
    #[cfg(target_arch = "x86_64")]
    if FMA {
        // SAFETY: `FMA` is only true inside `wino_input_task_avx2`, i.e. after the CPU features were checked.
        unsafe { wino_input_avx2(ctx, b, ty0, rows, ttp, ics, v, hbuf, eo) };
        wino_scratch_put(s);
        return;
    }
    // SAFETY: as above.
    unsafe { wino_input(ctx, b, ty0, rows, ttp, ics, v, hbuf, eo) };
    wino_scratch_put(s);
}

#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn wino_input_task_avx2(ctx: &WinoCtx, t: usize, chunks: usize, icb: usize) {
    wino_input_task::<true>(ctx, t, chunks, icb)
}

/// One block of tile rows (and one piece of the output channels) through the products and the output transform, after the
/// input transform of its own (or with V computed beforehand). `inline(always)` so the AVX2 wrapper below compiles it with
/// 8-wide vectors.
#[cfg(feature = "rayon")]
#[inline(always)]
fn wino_block<const FMA: bool>(ctx: &WinoCtx, task: usize) {
    let WinoCtx { bias, u_ptr, out_ptr, c_in, c_out, out_h, out_w, th, tw, l, rows_per_block, blocks_per_img, oc_blocks, ocb, u_stride, v_all, v_stride, precise, .. } = *ctx;
    // SAFETY: U was written completely by the pass before this one and nothing writes it now.
    let u = unsafe { std::slice::from_raw_parts(u_ptr as *const f32, 16 * u_stride) };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = precise;
    let per_img = blocks_per_img * oc_blocks;
    let b = task / per_img;
    let blk = task % per_img / oc_blocks;
    let ty0 = blk * rows_per_block;
    // this task's output channels
    let oc0 = (task % oc_blocks) * ocb;
    let ocw = ocb.min(c_out - oc0);
    let rows = rows_per_block.min(th - ty0);
    let tt = rows * tw; // tiles in this block
    let ttp = tt.next_multiple_of(16); // V and M rows are padded to whole 16-tile vectors; the extra columns are never read back
    // SAFETY: tasks write disjoint output rows (distinct (b, oc0..oc0+ocw, ty0..ty0+rows)); nothing reads `out` meanwhile.
    let out_base = out_ptr as *mut f32;

    let (vps, mps) = (wino_pstride(c_in, ttp), wino_pstride(ocw, ttp));
    let own_v = if v_all == 0 { 16 * vps } else { 0 };
    let mut scratch = wino_scratch_take(own_v + 16 * mps + (2 * rows + 2) * 4 * tw + 2 * (tw + 1) + 8 * tw);
    {
        let (vown, rest) = scratch.split_at_mut(own_v);
        let (mbuf, rest) = rest.split_at_mut(16 * mps);
        let (hbuf, rest) = rest.split_at_mut((2 * rows + 2) * 4 * tw);
        let (eo, rest) = rest.split_at_mut(2 * (tw + 1));
        let ybuf = &mut rest[..8 * tw];

        // 2. Input transform V[p][ic][tile] = B^T d B (or the block's V from the first pass)
        let vbuf: &[f32] = if v_all == 0 {
            #[cfg(target_arch = "x86_64")]
            if FMA {
                // SAFETY: `FMA` is only true inside `wino_block_avx2`, i.e. after the CPU features were checked.
                unsafe { wino_input_avx2(ctx, b, ty0, rows, ttp, 0..c_in, vown.as_mut_ptr(), hbuf, eo) };
            } else {
                // SAFETY: `vown` is this task's own scratch, sized for the block's V.
                unsafe { wino_input(ctx, b, ty0, rows, ttp, 0..c_in, vown.as_mut_ptr(), hbuf, eo) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            // SAFETY: `vown` is this task's own scratch, sized for the block's V.
            unsafe {
                wino_input(ctx, b, ty0, rows, ttp, 0..c_in, vown.as_mut_ptr(), hbuf, eo)
            };
            vown
        } else {
            // SAFETY: the first pass wrote this block's V completely before this pass started, and nothing writes it now.
            unsafe { std::slice::from_raw_parts((v_all as *const f32).add((b * blocks_per_img + blk) * v_stride), 16 * vps) }
        };

        // 3. 16 products M[p, ocw, tt] = U[p, oc0.., c_in] @ V[p, c_in, tt]
        for p in 0..16 {
            let up = &u[p * u_stride + oc0 * c_in..p * u_stride + (oc0 + ocw) * c_in];
            let (vp, mp) = (&vbuf[p * vps..p * vps + c_in * ttp], &mut mbuf[p * mps..p * mps + ocw * ttp]);
            // the general GEMM packs U[p] on every call, which a block of few tiles (8 x 8 outputs: 16) cannot repay
            #[cfg(target_arch = "x86_64")]
            if FMA && (c_in * ocw <= 4096 || ttp <= 32) {
                // SAFETY: `FMA` is only true inside `wino_block_avx2`, i.e. after the CPU features were checked.
                unsafe { wino_small_gemm(up, vp, mp, ocw, c_in, ttp, precise) };
                continue;
            }
            {
                crate::gemm::gemm_f32_strided_seq(up, 0, c_in as isize, 1, vp, 0, ttp as isize, 1, mp, ocw, c_in, ttp);
            }
        }

        // 4. Inverse transform Y = A^T M A + bias, written straight into the output rows of this block
        let mbuf = &*mbuf;
        #[cfg(target_arch = "x86_64")]
        if FMA {
            // SAFETY: `FMA` is only true inside `wino_block_avx2`, i.e. after the CPU features were checked.
            unsafe { wino_output_avx2(ctx, mbuf, b, ty0, rows, oc0, ocw, ttp) };
            wino_scratch_put(scratch);
            return;
        }
        for oc in oc0..oc0 + ocw {
            let bb = bias.map_or(0.0, |bv| bv[oc]);
            let plane = (b * c_out + oc) * l;
            for r in 0..rows {
                let y0 = (ty0 + r) * 2;
                let col = (oc - oc0) * ttp + r * tw;
                let mr: [&[f32]; 16] = std::array::from_fn(|p| &mbuf[p * mps + col..p * mps + col + tw]);
                let (y00, rest) = ybuf.split_at_mut(tw);
                let (y01, rest) = rest.split_at_mut(tw);
                let (y10, rest) = rest.split_at_mut(tw);
                let (y11, rest) = rest.split_at_mut(tw);
                let (row_a, row_b) = rest.split_at_mut(2 * tw);
                for tx in 0..tw {
                    let (t00, t01, t02, t03) = (mr[0][tx] + mr[4][tx] + mr[8][tx], mr[1][tx] + mr[5][tx] + mr[9][tx], mr[2][tx] + mr[6][tx] + mr[10][tx], mr[3][tx] + mr[7][tx] + mr[11][tx]);
                    let (t10, t11, t12, t13) = (mr[4][tx] - mr[8][tx] - mr[12][tx], mr[5][tx] - mr[9][tx] - mr[13][tx], mr[6][tx] - mr[10][tx] - mr[14][tx], mr[7][tx] - mr[11][tx] - mr[15][tx]);
                    y00[tx] = t00 + t01 + t02 + bb;
                    y01[tx] = t01 - t02 - t03 + bb;
                    y10[tx] = t10 + t11 + t12 + bb;
                    y11[tx] = t11 - t12 - t13 + bb;
                }
                for tx in 0..tw {
                    row_a[2 * tx] = y00[tx];
                    row_a[2 * tx + 1] = y01[tx];
                    row_b[2 * tx] = y10[tx];
                    row_b[2 * tx + 1] = y11[tx];
                }
                let dst_a = unsafe { std::slice::from_raw_parts_mut(out_base.add(plane + y0 * out_w), out_w) };
                dst_a.copy_from_slice(&row_a[..out_w]);
                if y0 + 1 < out_h {
                    let dst_b = unsafe { std::slice::from_raw_parts_mut(out_base.add(plane + (y0 + 1) * out_w), out_w) };
                    dst_b.copy_from_slice(&row_b[..out_w]);
                }
            }
        }
    }
    wino_scratch_put(scratch);
}

#[cfg(all(feature = "rayon", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn wino_block_avx2(ctx: &WinoCtx, task: usize) {
    wino_block::<true>(ctx, task)
}

/// Winograd F(2x2, 3x3) convolution for `F32` `[N, C_in, H, W]` * `[C_out, C_in, 3, 3]`,
/// reducing multiplications per output pixel by 2.25x.
///
/// The output is cut into blocks of whole tile rows. A rayon task takes one block through the complete pipeline
/// (input transform, 16 small GEMMs, output transform) in thread-local scratch that stays in L2, so there is no
/// barrier between the phases. All transforms run along `tw` consecutive tiles (unit stride, vectorisable). Images too
/// small to give every thread a few blocks split the output channels too, after a first pass that transforms the input once.
///
/// With `flip` the kernels are read from `wv` as `[C_in, C_out, 3, 3]`, each turned by 180 degrees: the convolution that is the
/// input gradient of a stride-1 layer with weights `wv`, without materialising the turned copy.
#[cfg(feature = "rayon")]
#[allow(clippy::too_many_arguments)]
fn conv2d_winograd_3x3_f32(
    src: &[f32],
    wv: &[f32],
    flip: bool,
    bias: Option<&[f32]>,
    out: &mut [f32],
    n: usize,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    ph: usize,
    pw: usize,
    out_h: usize,
    out_w: usize,
) {
    use rayon::prelude::*;

    let th = out_h.div_ceil(2);
    let tw = out_w.div_ceil(2);
    let l = out_h * out_w;

    // 1. Filter transform U[16, c_out, c_in] = G g G^T (computed once), one output channel per task, written straight into the
    // rows of U it owns. The taps of up to 64 input channels are gathered first so that every step runs along the channels
    // (unit stride, vectorised); the arithmetic is the scalar version's, so U is the same to the bit. (Per channel pair with
    // scattered stores and a regrouping copy it cost 105 us at 128 x 128 channels, a quarter of the whole convolution.)
    let u_stride = wino_pstride(c_out, c_in);
    let mut u = crate::pool::take_f32(16 * u_stride).unwrap_or_else(|| vec![0.0f32; 16 * u_stride]);
    let u_ptr = u.as_mut_ptr() as usize;
    let transform = |oc: usize| {
        const CH: usize = 64;
        let mut g = [[0.0f64; CH]; 9];
        let mut t = [[[0.0f64; CH]; 4]; 3];
        for ic0 in (0..c_in).step_by(CH) {
            let len = CH.min(c_in - ic0);
            for j in 0..len {
                let ic = ic0 + j;
                if flip {
                    let k = &wv[(ic * c_out + oc) * 9..(ic * c_out + oc) * 9 + 9];
                    for (tap, gt) in g.iter_mut().enumerate() {
                        gt[j] = k[8 - tap] as f64;
                    }
                } else {
                    let k = &wv[(oc * c_in + ic) * 9..(oc * c_in + ic) * 9 + 9];
                    for (tap, gt) in g.iter_mut().enumerate() {
                        gt[j] = k[tap] as f64;
                    }
                }
            }
            // g G^T row by row of the kernel, then G (g G^T) column by column; carried out in f64 and rounded once: every
            // output of the layer reuses these values, so their rounding errors do not average out
            for (r, tr) in t.iter_mut().enumerate() {
                let (g0, g1, g2) = (&g[r * 3], &g[r * 3 + 1], &g[r * 3 + 2]);
                let [t0, t1, t2, t3] = tr;
                for j in 0..len {
                    t0[j] = g0[j];
                    t1[j] = 0.5 * (g0[j] + g1[j] + g2[j]);
                    t2[j] = 0.5 * (g0[j] - g1[j] + g2[j]);
                    t3[j] = g2[j];
                }
            }
            for c in 0..4 {
                // SAFETY: row `oc` of every U[p] belongs to this task alone; `u` outlives the parallel loop.
                let row = |p: usize| unsafe { std::slice::from_raw_parts_mut((u_ptr as *mut f32).add(p * u_stride + oc * c_in + ic0), len) };
                let (r0, r1, r2, r3) = (row(c), row(4 + c), row(8 + c), row(12 + c));
                let (a, b, d) = (&t[0][c], &t[1][c], &t[2][c]);
                for j in 0..len {
                    r0[j] = a[j] as f32;
                    r1[j] = (0.5 * (a[j] + b[j] + d[j])) as f32;
                    r2[j] = (0.5 * (a[j] - b[j] + d[j])) as f32;
                    r3[j] = d[j] as f32;
                }
            }
        }
    };
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let transform = |oc: usize| {
        if avx2 {
            // SAFETY: the CPU features were checked; row `oc` of every U[p] belongs to this task.
            unsafe { wino_filter_oc_avx2(wv, flip, c_in, c_out, oc, u_ptr as *mut f32, u_stride) }
        } else {
            transform(oc)
        }
    };

    // Block size: V and M (16 * (c_in + c_out) * tiles floats) should stay around 512 KB, but a block needs enough
    // tiles for the GEMMs to be efficient and there should be about three blocks per thread, so that the faster cores take
    // more of them (with one each, the blocks on the E-cores were the critical path, at 2.5x the time of the others). Rows
    // are rounded to fill whole 16-tile vectors of the products where that leaves a block of at least 16 tiles.
    let threads = rayon::current_num_threads();
    let want = 3 * threads;
    let tile_target = (16384 / (c_in + c_out)).clamp(32, 192);
    let min_rows = 16usize.div_ceil(tw).min(th);
    let unit = (1..=16).find(|r| r * tw % 16 == 0).unwrap_or(16);
    let mut rows_per_block = (tile_target / tw).max(1).min(th).min(th.div_ceil(want.div_ceil(n.max(1))));
    if rows_per_block >= unit {
        rows_per_block -= rows_per_block % unit;
    }
    let rows_per_block = rows_per_block.max(min_rows).max(1);
    let blocks_per_img = th.div_ceil(rows_per_block);
    // small images still leave too few blocks (8 x 8 outputs: one per image): then the output channels are split as well, in
    // pieces of at least 8, and V of every block is computed in a first pass so that the pieces do not each repeat it (when they
    // did, pieces of 16 made a 64 -> 32 channel layer 40% slower)
    let blocks = n * blocks_per_img;
    let (oc_blocks, ocb) = if blocks >= want || c_out < 16 {
        (1, c_out)
    } else {
        let ocb = c_out.div_ceil(want.div_ceil(blocks.max(1))).next_multiple_of(4).max(8);
        (c_out.div_ceil(ocb), ocb)
    };

    let hw = h * w;
    let img_elems = c_in * hw;
    let out_ptr = out.as_mut_ptr() as usize;
    let v_stride = 16 * wino_pstride(c_in, (rows_per_block * tw).next_multiple_of(16));
    let mut v_all = if oc_blocks > 1 { crate::pool::take_f32(blocks * v_stride).unwrap_or_else(|| vec![0.0f32; blocks * v_stride]) } else { Vec::new() };

    let ctx = WinoCtx {
        src,
        bias,
        u_ptr,
        out_ptr,
        c_in,
        h,
        w,
        c_out,
        ph,
        pw,
        out_h,
        out_w,
        th,
        tw,
        l,
        rows_per_block,
        blocks_per_img,
        oc_blocks,
        ocb,
        u_stride,
        hw,
        img_elems,
        v_all: if oc_blocks > 1 { v_all.as_mut_ptr() as usize } else { 0 },
        v_stride,
        precise: crate::gemm::precision_mode() != crate::gemm::PrecisionMode::Fastest,
    };
    // The first pass: the filter transform (one task per output channel, in parallel from 2048 channel pairs) and, with the
    // output channels split, V of every block (tasks over blocks x channel chunks), in one parallel region: each region costs
    // about 12 us of scheduling, as much as either piece of work.
    let nf = if c_out * c_in >= 2048 { c_out } else { 0 };
    if nf == 0 {
        (0..c_out).for_each(transform);
    }
    let chunks = if oc_blocks > 1 { want.div_ceil(blocks).clamp(1, c_in) } else { 0 };
    let icb = c_in.div_ceil(chunks.max(1));
    let chunks = if oc_blocks > 1 { c_in.div_ceil(icb) } else { 0 };
    if nf + blocks * chunks > 0 {
        (0..nf + blocks * chunks).into_par_iter().for_each(|t| {
            if t < nf {
                return transform(t);
            }
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: the CPU features were checked above.
                return unsafe { wino_input_task_avx2(&ctx, t - nf, chunks, icb) };
            }
            wino_input_task::<false>(&ctx, t - nf, chunks, icb)
        });
    }
    (0..blocks * oc_blocks).into_par_iter().for_each(|task| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: the CPU features were checked above.
            return unsafe { wino_block_avx2(&ctx, task) };
        }
        wino_block::<false>(&ctx, task)
    });
    crate::pool::give(u);
    if oc_blocks > 1 {
        crate::pool::give(std::mem::take(&mut v_all));
    }
}

/// `f` over 64K-element parts of a long row on the threads, the partial results added in order; a short row is one part.
fn sum_row_in_parts(x: &[f32], f: impl Fn(&[f32]) -> f64 + Sync + Send) -> f64 {
    const PART: usize = 1 << 16;
    if x.len() < 4 * PART {
        return f(x);
    }
    let mut parts = vec![0.0f64; x.len().div_ceil(PART)];
    crate::hot::for_each_mut(&mut parts, |i, out| *out = f(&x[i * PART..x.len().min((i + 1) * PART)]));
    parts.iter().sum()
}

impl Tensor {
    // =========================================================================
    // 1. Zero-Copy Views, Strides, DType & Device Conversions
    // =========================================================================

    /// Applies an invertible [`ViewSpec`] as a zero-copy strided view.
    /// Its backward pass is [`Tensor::view_scatter`], whose own backward pass is `apply_view`!
    pub fn apply_view(&self, spec: ViewSpec) -> Result<Tensor> {
        let new_layout = spec.apply_layout(self.layout())?;
        // `ViewSpec` fields are pub: a hand-built spec can carry strides that
        // stay in-bounds at the offset but read past storage on first use
        // (panic) instead of erroring here.
        new_layout.check_storage_bounds(self.storage().len(), "view")?;
        // an identity view (the `:` of `h[:, :64]`, a full-length narrow) passes its gradient through instead of
        // scattering a copy of it
        let identity = spec == ViewSpec::identity(&spec.src_shape);
        let view = (!identity).then(|| spec.clone());
        Ok(Tensor::from_view_op(
            self.storage().clone(),
            new_layout,
            "view",
            vec![self.clone()],
            move |g| Ok(vec![Some(if identity { g.clone() } else { g.view_scatter(spec.clone())? })]),
            view,
        ))
    }

    /// Adjoint of [`Tensor::apply_view`]: scatters `self` (of shape `spec.dst_shape`)
    /// into a zero tensor of `spec.src_shape`. Its backward pass is `apply_view(spec)`!
    pub fn view_scatter(&self, spec: ViewSpec) -> Result<Tensor> {
        let out_storage = self.storage().view_scatter(self.layout(), &spec)?;
        let out_layout = Layout::contiguous(spec.src_shape.clone());
        Ok(Tensor::from_op(
            out_storage,
            out_layout,
            "view_scatter",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.apply_view(spec.clone())?)]),
        ))
    }

    /// Returns a contiguous tensor (no-op clone if already contiguous with offset 0).
    pub fn contiguous(&self) -> Result<Tensor> {
        if self.is_contiguous() && self.storage_offset() == 0 {
            return Ok(self.clone());
        }
        let s = self.storage().to_contiguous(self.layout())?;
        let l = Layout::contiguous(self.shape().to_vec());
        Ok(Tensor::from_op(
            s,
            l,
            "contiguous",
            vec![self.clone()],
            |g| Ok(vec![Some(g.clone())]),
        ))
    }

    /// True if this 4D tensor is laid out in `channels_last` (`NHWC`) memory format.
    pub fn is_channels_last(&self) -> bool {
        self.layout().is_channels_last()
    }

    /// Converts a 4D `[N, C, H, W]` tensor to physical `channels_last` (`NHWC`) memory format
    /// while preserving logical `[N, C, H, W]` shape (differentiable).
    pub fn to_channels_last(&self) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg(format!(
                "to_channels_last expects 4D [N, C, H, W] tensor, got {:?}",
                self.shape()
            )));
        }
        if self.is_channels_last() && self.storage_offset() == 0 {
            return Ok(self.clone());
        }
        let nhwc = self.permute(&[0, 2, 3, 1])?.contiguous()?;
        let cl_layout = Layout::channels_last(self.shape().to_vec())?;
        Ok(Tensor::from_op(
            nhwc.storage().clone(),
            cl_layout,
            "channels_last",
            vec![self.clone()],
            |g| Ok(vec![Some(g.clone())]),
        ))
    }

    /// Converts a tensor to the requested [`crate::layout::MemoryFormat`].
    pub fn to_memory_format(&self, fmt: crate::layout::MemoryFormat) -> Result<Tensor> {
        match fmt {
            crate::layout::MemoryFormat::Contiguous => self.contiguous(),
            crate::layout::MemoryFormat::ChannelsLast => self.to_channels_last(),
        }
    }

    /// Casts tensor elements to `dst` dtype. Differentiable between floating-point dtypes!
    pub fn to_dtype(&self, dst: DType) -> Result<Tensor> {
        if self.dtype() == dst {
            return Ok(self.clone());
        }
        let src_dtype = self.dtype();
        let s = self.storage().to_dtype(self.layout(), dst)?;
        let l = Layout::contiguous(self.shape().to_vec());
        Ok(Tensor::from_op(
            s,
            l,
            "to_dtype",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.to_dtype(src_dtype)?)]),
        ))
    }

    /// Transfers tensor to `device`. Differentiable across devices!
    pub fn to_device(&self, device: &Device) -> Result<Tensor> {
        if &self.device() == device {
            return Ok(self.clone());
        }
        let src_dev = self.device();
        let s = self.storage().to_device(self.layout(), device)?;
        let l = Layout::contiguous(self.shape().to_vec());
        Ok(Tensor::from_op(
            s,
            l,
            "to_device",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.to_device(&src_dev)?)]),
        ))
    }

    /// conventional `.to(...)`: accepts a device (`&Device`, `Device`, `"cuda:0"`), a dtype, a `(device, dtype)` pair,
    /// or another tensor (takes its device and dtype). Differentiable; a no-op clone when nothing changes.
    pub fn to<T: ToTarget>(&self, target: T) -> Result<Tensor> {
        let (dev, dt) = target.resolve(self)?;
        let mut t = self.clone();
        if let Some(d) = dev {
            t = t.to_device(&d)?;
        }
        if let Some(d) = dt {
            t = t.to_dtype(d)?;
        }
        Ok(t)
    }

    /// Transfers this tensor to Host CPU.
    #[inline]
    pub fn cpu(&self) -> Result<Tensor> {
        self.to_device(&Device::Cpu)
    }

    /// Moves this tensor to the simulated CUDA device at `index`. No CUDA runtime is used: the data stays in
    /// host memory and kernels run on the CPU.
    #[inline]
    pub fn cuda(&self, index: usize) -> Result<Tensor> {
        self.to_device(&Device::Cuda(index))
    }

    /// Moves this tensor to a GPU. With the `wgpu` feature and a real adapter the data moves to that adapter;
    /// otherwise it is placed on a simulated CUDA device (host memory, CPU kernels).
    pub fn gpu(&self, index: usize) -> Result<Tensor> {
        #[cfg(feature = "wgpu")]
        {
            if let Ok(dev) = Device::wgpu() {
                return self.to_device(&dev);
            }
        }
        self.to_device(&Device::Cuda(index))
    }

    /// Moves this tensor to a simulated Google TPU chip and core (host memory, CPU kernels).
    #[inline]
    pub fn tpu(&self, chip: usize, core: usize) -> Result<Tensor> {
        self.to_device(&Device::Tpu { chip, core })
    }

    #[inline]
    pub fn is_cpu(&self) -> bool {
        self.device().is_cpu()
    }

    #[inline]
    pub fn is_cuda(&self) -> bool {
        self.device().is_cuda()
    }

    #[inline]
    pub fn is_gpu(&self) -> bool {
        self.device().is_gpu()
    }

    #[inline]
    pub fn is_tpu(&self) -> bool {
        self.device().is_tpu()
    }

    /// Returns `true` if all elements are finite (not NaN, +inf, or -inf).
    pub fn all_finite(&self) -> Result<bool> {
        if self.is_cpu() || self.device().is_simulated() {
            Ok(self.storage().all_finite(self.layout()))
        } else {
            let v = self.to_vec::<f64>()?;
            Ok(v.iter().all(|x| x.is_finite()))
        }
    }

    /// Reshapes the tensor, returning a **zero-copy** view whenever current strides permit,
    /// or materializing a contiguous copy otherwise.
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor> {
        let n = crate::layout::checked_numel(shape)?;
        if n != self.numel() {
            return Err(Error::ShapeMismatch {
                op: "reshape",
                expected: shape.to_vec(),
                got: self.shape().to_vec(),
            });
        }
        let orig_shape = self.shape().to_vec();
        if let Some(new_strides) = self.layout().reshape_strides(shape) {
            let new_layout = Layout::new(shape.to_vec(), new_strides, self.storage_offset());
            Ok(Tensor::from_op(
                self.storage().clone(),
                new_layout,
                "reshape_view",
                vec![self.clone()],
                move |g| Ok(vec![Some(g.reshape(&orig_shape)?)]),
            ))
        } else {
            let contig = no_grad(|| self.contiguous())?;
            let new_layout = Layout::contiguous(shape.to_vec());
            Ok(Tensor::from_op(
                contig.storage().clone(),
                new_layout,
                "reshape",
                vec![self.clone()],
                move |g| Ok(vec![Some(g.reshape(&orig_shape)?)]),
            ))
        }
    }

    /// Strict zero-copy view reshape; fails with `Error::NotContiguous` if strides are incompatible.
    pub fn view(&self, shape: &[usize]) -> Result<Tensor> {
        let Some(new_strides) = self.layout().reshape_strides(shape) else {
            return Err(Error::NotContiguous { op: "view" });
        };
        let orig_shape = self.shape().to_vec();
        let new_layout = Layout::new(shape.to_vec(), new_strides, self.storage_offset());
        Ok(Tensor::from_op(
            self.storage().clone(),
            new_layout,
            "view_reshape",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.reshape(&orig_shape)?)]),
        ))
    }

    /// Zero-copy dimension permutation.
    pub fn permute(&self, axes: &[usize]) -> Result<Tensor> {
        let new_layout = self.layout().permute(axes)?;
        let mut inv = vec![0usize; axes.len()];
        for (i, &a) in axes.iter().enumerate() {
            inv[a] = i;
        }
        Ok(Tensor::from_op(
            self.storage().clone(),
            new_layout,
            "permute",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.permute(&inv)?)]),
        ))
    }

    /// Zero-copy swap of two dimensions `d0` and `d1` (supports negative axes).
    pub fn transpose(&self, d0: isize, d1: isize) -> Result<Tensor> {
        let a0 = normalize_axis("transpose", d0, self.ndim())?;
        let a1 = normalize_axis("transpose", d1, self.ndim())?;
        let new_layout = self.layout().transpose(a0 as isize, a1 as isize)?;
        Ok(Tensor::from_op(
            self.storage().clone(),
            new_layout,
            "transpose",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.transpose(a0 as isize, a1 as isize)?)]),
        ))
    }

    /// Zero-copy transpose of the last two dimensions.
    pub fn t(&self) -> Result<Tensor> {
        if self.ndim() < 2 {
            return Err(Error::Msg(format!(
                "t() requires rank >= 2, got {:?}",
                self.shape()
            )));
        }
        self.transpose(-2, -1)
    }

    /// Zero-copy move of dimension `src` to `dst`.
    pub fn movedim(&self, src: isize, dst: isize) -> Result<Tensor> {
        let s = normalize_axis("movedim", src, self.ndim())?;
        let d = normalize_axis("movedim", dst, self.ndim())?;
        let mut axes: Vec<usize> = (0..self.ndim()).filter(|&i| i != s).collect();
        axes.insert(d, s);
        self.permute(&axes)
    }

    /// Zero-copy broadcast expansion (sets stride = 0 on expanded dimensions).
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Tensor> {
        if self.shape() == target {
            return Ok(self.clone());
        }
        // a view past the element limit costs nothing here, but any op that materializes it aborted the process
        crate::limits::check_elements("expand", target)?;
        let new_layout = self.layout().broadcast_to(target)?;
        let orig_shape = self.shape().to_vec();
        Ok(Tensor::from_op(
            self.storage().clone(),
            new_layout,
            "broadcast_to",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.sum_to_shape(&orig_shape)?)]),
        ))
    }

    /// Alias for [`Tensor::broadcast_to`].
    pub fn expand(&self, target: &[usize]) -> Result<Tensor> {
        self.broadcast_to(target)
    }

    /// Reduces `self` by summing over broadcast dimensions so the output has `target` shape.
    pub fn sum_to_shape(&self, target: &[usize]) -> Result<Tensor> {
        if self.shape() == target {
            return Ok(self.clone());
        }
        if target.len() > self.ndim() {
            return Err(Error::ShapeMismatch {
                op: "sum_to_shape",
                expected: target.to_vec(),
                got: self.shape().to_vec(),
            });
        }
        let pad = self.ndim() - target.len();
        let mut reduce_axes = Vec::new();
        for i in 0..self.ndim() {
            if i < pad || (target[i - pad] == 1 && self.shape()[i] != 1) {
                reduce_axes.push(i as isize);
            }
        }
        let mut out = if reduce_axes.is_empty() {
            self.clone()
        } else {
            self.sum_axes(&reduce_axes, true)?
        };
        if out.shape() != target {
            out = out.reshape(target)?;
        }
        Ok(out)
    }

    /// Zero-copy narrow along `axis`: `[start .. start + len]`.
    pub fn narrow(&self, axis: isize, start: usize, len: usize) -> Result<Tensor> {
        let ax = normalize_axis("narrow", axis, self.ndim())?;
        let dim = self.shape()[ax];
        if len > dim || start > dim - len {
            return Err(Error::IndexOutOfBounds {
                op: "narrow",
                index: start.saturating_add(len) as isize,
                dim_size: dim,
            });
        }
        let mut spec = ViewSpec::identity(self.shape());
        spec.dst_shape[ax] = len;
        spec.dim_maps[ax] = DimMap::Sliced {
            out_dim: ax,
            start: start as isize,
            step: 1,
        };
        self.apply_view(spec)
    }

    /// Zero-copy stepped slice along `axis`.
    pub fn slice(
        &self,
        axis: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
    ) -> Result<Tensor> {
        let ax = normalize_axis("slice", axis, self.ndim())?;
        let mut elems = vec![SliceElem::FULL; self.ndim()];
        elems[ax] = SliceElem::Slice { start, end, step };
        self.i(elems)
    }

    /// Zero-copy reversal along `axes` using negative strides.
    pub fn flip(&self, axes: &[isize]) -> Result<Tensor> {
        let mut spec = ViewSpec::identity(self.shape());
        let mut seen = vec![false; self.ndim()];
        for &a in axes {
            let ax = normalize_axis("flip", a, self.ndim())?;
            if seen[ax] {
                return Err(Error::Msg(format!("flip: duplicate axis {a}")));
            }
            seen[ax] = true;
            let d = self.shape()[ax];
            spec.dim_maps[ax] = DimMap::Sliced {
                out_dim: ax,
                start: (d as isize).saturating_sub(1),
                step: -1,
            };
        }
        self.apply_view(spec)
    }

    /// Zero-copy selection of a single index along `axis`, removing that dimension.
    pub fn select(&self, axis: isize, index: isize) -> Result<Tensor> {
        let ax = normalize_axis("select", axis, self.ndim())?;
        let mut elems = vec![SliceElem::FULL; self.ndim()];
        elems[ax] = SliceElem::Index(index);
        self.i(elems)
    }

    /// Zero-copy insertion of a size-1 dimension at `axis`.
    pub fn unsqueeze(&self, axis: isize) -> Result<Tensor> {
        let ax = normalize_insert_axis("unsqueeze", axis, self.ndim())?;
        let mut new_shape = self.shape().to_vec();
        new_shape.insert(ax, 1);
        self.reshape(&new_shape)
    }

    /// Zero-copy removal of a size-1 dimension at `axis`. Errors when the
    /// dimension is not 1 (a silent no-op would hide shape bugs).
    pub fn squeeze_axis(&self, axis: isize) -> Result<Tensor> {
        let ax = normalize_axis("squeeze_axis", axis, self.ndim())?;
        if self.shape()[ax] != 1 {
            return Err(Error::Msg(format!(
                "squeeze_axis: expected dimension {ax} to have size 1, got shape {:?}",
                self.shape()
            )));
        }
        let mut new_shape = self.shape().to_vec();
        new_shape.remove(ax);
        self.reshape(&new_shape)
    }

    /// Zero-copy removal of all size-1 dimensions.
    pub fn squeeze(&self) -> Result<Tensor> {
        let new_shape: Vec<usize> = self.shape().iter().copied().filter(|&d| d != 1).collect();
        self.reshape(&new_shape)
    }

    /// Flattens dimensions `[start_dim ..= end_dim]` into a single dimension.
    pub fn flatten_range(&self, start_dim: isize, end_dim: isize) -> Result<Tensor> {
        if self.ndim() == 0 {
            return self.reshape(&[1]);
        }
        let s = normalize_axis("flatten", start_dim, self.ndim())?;
        let e = normalize_axis("flatten", end_dim, self.ndim())?;
        if s > e {
            return Err(Error::Msg(format!("flatten: start_dim {s} > end_dim {e}")));
        }
        let mut new_shape = Vec::new();
        new_shape.extend_from_slice(&self.shape()[..s]);
        new_shape.push(self.shape()[s..=e].iter().product());
        new_shape.extend_from_slice(&self.shape()[e + 1..]);
        self.reshape(&new_shape)
    }

    /// Flattens all dimensions after dimension 0 (`[b, ...] -> [b, prod]`).
    pub fn flatten(&self) -> Result<Tensor> {
        if self.ndim() <= 1 {
            return self.reshape(&[self.numel()]);
        }
        self.flatten_range(1, -1)
    }

    /// Zero-copy diagonal view across `dim1` and `dim2` with offset `diag_offset`.
    pub fn diagonal(&self, diag_offset: isize, dim1: isize, dim2: isize) -> Result<Tensor> {
        let d1 = normalize_axis("diagonal", dim1, self.ndim())?;
        let d2 = normalize_axis("diagonal", dim2, self.ndim())?;
        let new_layout = self
            .layout()
            .diagonal(diag_offset, d1 as isize, d2 as isize)?;
        let src_shape = self.shape().to_vec();
        Ok(Tensor::from_op(
            self.storage().clone(),
            new_layout,
            "diagonal",
            vec![self.clone()],
            move |g| {
                // the gradient scattered onto the diagonal of zeros, with differentiable ops (a host f64 copy dropped the
                // graph, so second derivatives through `diagonal` were lost)
                let n: usize = src_shape.iter().product();
                let diag_layout = Layout::contiguous(src_shape.clone()).diagonal(diag_offset, d1 as isize, d2 as isize)?;
                let idx: Vec<i64> = diag_layout.storage_offsets().map(|o| o as i64).collect();
                let idx = Tensor::from_slice_on(&idx, &[idx.len()], &g.device())?;
                let z = Tensor::zeros(&[n], g.dtype(), &g.device())?;
                Ok(vec![Some(z.index_add(0, &idx, &g.reshape(&[g.numel()])?)?.reshape(&src_shape)?)])
            },
        ))
    }

    /// Low-level zero-copy view with arbitrary `shape`, `strides`, and `offset`.
    pub fn as_strided(&self, shape: &[usize], strides: &[isize], offset: usize) -> Result<Tensor> {
        let new_layout = Layout::try_new(shape.to_vec(), strides.to_vec(), offset)
            .map_err(|e| Error::Msg(format!("as_strided: {e}")))?;
        new_layout.check_storage_bounds(self.storage().len(), "as_strided")?;
        let src_layout = self.layout().clone();
        let src_shape = self.shape().to_vec();
        let view_layout = new_layout.clone();
        Ok(Tensor::from_op(
            self.storage().clone(),
            new_layout,
            "as_strided",
            vec![self.clone()],
            move |g| {
                // Adjoint of arbitrary strided view (including overlapping windows!):
                // view offsets are absolute storage positions, so map them back to
                // the source tensor's logical indices through the source layout
                // (the source itself may be a nonzero-offset/strided view).
                let mut off_to_logical: HashMap<usize, Vec<usize>> =
                    HashMap::with_capacity(src_layout.numel());
                for (logical, off) in src_layout.storage_offsets().enumerate() {
                    off_to_logical.entry(off).or_default().push(logical);
                }
                let g_vec = g.to_vec::<f64>()?;
                let mut dst = vec![0.0f64; src_shape.iter().product()];
                for (off, val) in view_layout.storage_offsets().zip(g_vec) {
                    let Some(logicals) = off_to_logical.get(&off) else {
                        return Err(Error::Autograd(
                            "as_strided backward: view reads storage outside the source tensor"
                                .into(),
                        ));
                    };
                    for &logical in logicals {
                        dst[logical] += val;
                    }
                }
                let s = CpuStorage::F64(dst)
                    .to_dtype(&Layout::contiguous(src_shape.clone()), g.dtype())?;
                let out = Tensor::from_storage(
                    Storage::new_cpu(s),
                    Layout::contiguous(src_shape.clone()),
                )
                .to_device(&g.device())?;
                Ok(vec![Some(out)])
            },
        ))
    }

    // =========================================================================
    // 2. Unary & Activation Operations (with higher-order Tensor backward!)
    // =========================================================================

    fn run_unary(
        &self,
        op_name: &'static str,
        op: UnaryOp,
        backward: impl Fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Result<Tensor> {
        let s = self.storage().unary_op(self.layout(), op)?;
        let l = Layout::contiguous(self.shape().to_vec());
        let inp = self.clone();
        let out_for_bwd = Tensor::from_storage(s.clone(), l.clone());
        Ok(Tensor::from_op(
            s,
            l,
            op_name,
            vec![self.clone()],
            move |g| Ok(vec![Some(backward(g, &inp, &out_for_bwd)?)]),
        ))
    }

    /// Backward of a unary op as one fused pass when no higher-order graph is being recorded; `None` means "use the composed path".
    pub(crate) fn fused_unary_backward(g: &Tensor, a: &Tensor, kind: crate::backend::cpu::UnaryBwd) -> Option<Tensor> {
        if crate::tensor::is_grad_enabled() {
            return None;
        }
        let s = g.storage().try_unary_backward(g.layout(), a.storage(), a.layout(), kind)?;
        Some(Tensor::from_parts(s, Layout::contiguous(g.shape()), false, None))
    }

    pub fn neg(&self) -> Result<Tensor> {
        self.run_unary("neg", UnaryOp::Neg, |g, _, _| g.neg())
    }

    pub fn abs(&self) -> Result<Tensor> {
        self.run_unary("abs", UnaryOp::Abs, |g, x, _| g.mul(&x.sign()?))
    }

    pub fn sign(&self) -> Result<Tensor> {
        self.run_unary("sign", UnaryOp::Sign, |g, _, _| g.zeros_like())
    }

    pub fn exp(&self) -> Result<Tensor> {
        if let Some(x) = crate::amp::fp32_input(self)? {
            return x.exp();
        }
        // d/dx exp(x) = exp(x); using `x.exp()` keeps higher-order graph connected!
        self.run_unary("exp", UnaryOp::Exp, |g, x, y| {
            if let Some(r) = Self::fused_unary_backward(g, y, crate::backend::cpu::UnaryBwd::ExpFromOutput) {
                return Ok(r);
            }
            g.mul(&x.exp()?)
        })
    }

    pub fn ln(&self) -> Result<Tensor> {
        if let Some(x) = crate::amp::fp32_input(self)? {
            return x.ln();
        }
        self.run_unary("ln", UnaryOp::Ln, |g, x, _| g.div(x))
    }

    pub fn sqrt(&self) -> Result<Tensor> {
        // from the output like the reference, so an in-place edit of the input after the forward pass is harmless; the
        // higher-order graph (create_graph) is built from the input
        self.run_unary("sqrt", UnaryOp::Sqrt, |g, x, y| {
            if !crate::tensor::is_grad_enabled() {
                return g.div(&y.mul_scalar(2.0)?);
            }
            g.div(&x.sqrt()?.mul_scalar(2.0)?)
        })
    }

    pub fn rsqrt(&self) -> Result<Tensor> {
        self.run_unary("rsqrt", UnaryOp::Rsqrt, |g, x, y| {
            if !crate::tensor::is_grad_enabled() {
                return g.mul(&y.mul(y)?.mul(y)?.mul_scalar(-0.5)?);
            }
            g.mul(&x.powf(-1.5)?.mul_scalar(-0.5)?)
        })
    }

    pub fn sin(&self) -> Result<Tensor> {
        self.run_unary("sin", UnaryOp::Sin, |g, x, _| g.mul(&x.cos()?))
    }

    pub fn cos(&self) -> Result<Tensor> {
        self.run_unary("cos", UnaryOp::Cos, |g, x, _| g.mul(&x.sin()?.neg()?))
    }

    pub fn tanh(&self) -> Result<Tensor> {
        self.run_unary("tanh", UnaryOp::Tanh, |g, x, y| {
            if let Some(r) = Self::fused_unary_backward(g, y, crate::backend::cpu::UnaryBwd::TanhFromOutput) {
                return Ok(r);
            }
            let y = x.tanh()?;
            let one_minus_y2 = y.square()?.neg()?.add_scalar(1.0)?;
            g.mul(&one_minus_y2)
        })
    }

    pub fn sigmoid(&self) -> Result<Tensor> {
        self.run_unary("sigmoid", UnaryOp::Sigmoid, |g, x, y| {
            if let Some(r) = Self::fused_unary_backward(g, y, crate::backend::cpu::UnaryBwd::SigmoidFromOutput) {
                return Ok(r);
            }
            let y = x.sigmoid()?;
            let one_minus_y = y.neg()?.add_scalar(1.0)?;
            g.mul(&y.mul(&one_minus_y)?)
        })
    }

    pub fn relu(&self) -> Result<Tensor> {
        self.run_unary("relu", UnaryOp::Relu, |g, x, y| {
            if crate::tensor::is_grad_enabled() && x.requires_grad() {
                // create_graph: keep the (zero-derivative) dependence on x
                let mask = x.gt(&x.zeros_like()?)?.to_dtype(g.dtype())?.add(&zero_link(x, x.shape())?)?;
                return g.mul(&mask);
            }
            // the mask from the output (`y > 0` exactly where `x > 0`), as the reference: editing the input afterwards is fine
            if let Some(r) = Self::fused_unary_backward(g, y, crate::backend::cpu::UnaryBwd::ReluFromInput) {
                return Ok(r);
            }
            let zero = y.zeros_like()?;
            let mask = y.gt(&zero)?.to_dtype(g.dtype())?;
            g.mul(&mask)
        })
    }

    pub fn leaky_relu(&self, slope: f64) -> Result<Tensor> {
        self.run_unary("leaky_relu", UnaryOp::LeakyRelu(slope), move |g, x, _| {
            // one pass instead of zeros + compare + scale + select (3x the reference's time for 1M elements)
            if let Some(r) = Self::fused_unary_backward(g, x, crate::backend::cpu::UnaryBwd::LeakyReluFromInput(slope as f32)) {
                return Ok(r);
            }
            let zero = x.zeros_like()?;
            let cond = x.gt(&zero)?;
            let pos = g.clone();
            let neg = g.mul_scalar(slope)?;
            Tensor::where_cond(&cond, &pos, &neg)
        })
    }

    pub fn gelu(&self) -> Result<Tensor> {
        self.run_unary("gelu", UnaryOp::Gelu, |g, x, _| {
            if !crate::tensor::is_grad_enabled()
                && let Some(out_storage) = g.storage().try_gelu_backward(g.layout(), x.storage(), x.layout())
            {
                return Ok(Tensor::from_parts(
                    out_storage,
                    Layout::contiguous(g.shape()),
                    false,
                    None,
                ));
            }
            // d/dx [0.5 * x * (1 + erf(x / sqrt(2)))]
            // = 0.5 * (1 + erf(x / sqrt(2))) + x * (1 / sqrt(2*pi)) * exp(-0.5 * x^2)
            let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
            let inv_sqrt2pi = 0.398_942_280_401_432_7_f64;
            let cdf = x
                .mul_scalar(inv_sqrt2)?
                .erf()?
                .add_scalar(1.0)?
                .mul_scalar(0.5)?;
            let pdf = x
                .square()?
                .mul_scalar(-0.5)?
                .exp()?
                .mul_scalar(inv_sqrt2pi)?;
            let deriv = cdf.add(&x.mul(&pdf)?)?;
            g.mul(&deriv)
        })
    }

    pub fn silu(&self) -> Result<Tensor> {
        self.run_unary("silu", UnaryOp::Silu, |g, x, _| {
            if let Some(r) = Self::fused_unary_backward(g, x, crate::backend::cpu::UnaryBwd::SiluFromInput) {
                return Ok(r);
            }
            // d/dx (x * sig(x)) = sig(x) * (1 + x * (1 - sig(x)))
            let sig = x.sigmoid()?;
            let one_minus_sig = sig.neg()?.add_scalar(1.0)?;
            let factor = x.mul(&one_minus_sig)?.add_scalar(1.0)?;
            g.mul(&sig.mul(&factor)?)
        })
    }

    pub fn elu(&self, alpha: f64) -> Result<Tensor> {
        if let Some(r) = fused_activation_f32(self, "elu", alpha)? {
            return Ok(r);
        }
        self.run_unary("elu", UnaryOp::Elu(alpha), move |g, x, _| {
            let zero = x.zeros_like()?;
            let cond = x.gt(&zero)?;
            let neg_branch = x.exp()?.mul_scalar(alpha)?.mul(g)?;
            Tensor::where_cond(&cond, g, &neg_branch)
        })
    }

    pub fn softplus(&self) -> Result<Tensor> {
        // d/dx ln(1 + exp(x)) = sigmoid(x)
        self.run_unary("softplus", UnaryOp::Softplus, |g, x, _| {
            g.mul(&x.sigmoid()?)
        })
    }

    pub fn square(&self) -> Result<Tensor> {
        self.run_unary("square", UnaryOp::Square, |g, x, _| {
            if let Some(r) = Self::fused_unary_backward(g, x, crate::backend::cpu::UnaryBwd::SquareFromInput) {
                return Ok(r);
            }
            g.mul(&x.mul_scalar(2.0)?)
        })
    }

    pub fn recip(&self) -> Result<Tensor> {
        self.run_unary("recip", UnaryOp::Recip, |g, x, y| {
            if !crate::tensor::is_grad_enabled() {
                return g.mul(&y.square()?)?.neg(); // -g / x^2 = -g y^2, from the output like the reference
            }
            g.div(&x.square()?)?.neg()
        })
    }

    pub fn erf(&self) -> Result<Tensor> {
        self.run_unary("erf", UnaryOp::Erf, |g, x, _| {
            // d/dx erf(x) = (2 / sqrt(pi)) * exp(-x^2)
            let two_over_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI;
            let deriv = x.square()?.neg()?.exp()?.mul_scalar(two_over_sqrt_pi)?;
            g.mul(&deriv)
        })
    }

    pub fn floor(&self) -> Result<Tensor> {
        self.run_unary("floor", UnaryOp::Floor, |g, _, _| g.zeros_like())
    }

    pub fn ceil(&self) -> Result<Tensor> {
        self.run_unary("ceil", UnaryOp::Ceil, |g, _, _| g.zeros_like())
    }

    pub fn round(&self) -> Result<Tensor> {
        self.run_unary("round", UnaryOp::Round, |g, _, _| g.zeros_like())
    }

    pub fn powf(&self, p: f64) -> Result<Tensor> {
        // an integer base with a whole exponent uses the exact kernel: through f64 an overflow saturated (`3 ** 300`
        // became -1 in int32) and large int64 results lost bits. Past 64 only the parity matters (-1, 0, 1).
        if self.dtype().is_int() && p.fract() == 0.0 {
            if p < 0.0 {
                return Err(Error::Msg("integer pow with a negative exponent is not supported".into()));
            }
            return self.pow(&self.full_like(if p > 64.0 { 64.0 + p % 2.0 } else { p })?);
        }
        self.run_unary("powf", UnaryOp::Powf(p), move |g, x, _| {
            let raw = g.mul(&x.powf(p - 1.0)?.mul_scalar(p)?)?;
            if p == 0.0 {
                // reference behaviour: d(x^0)/dx = 0 everywhere including x = 0,
                // where the raw form gives 0 * inf = NaN.
                let x_zero = x.eq_tensor(&x.zeros_like()?)?;
                Tensor::where_cond(&x_zero, &g.zeros_like()?, &raw)
            } else {
                Ok(raw)
            }
        })
    }

    pub fn add_scalar(&self, s: f64) -> Result<Tensor> {
        self.run_unary("add_scalar", UnaryOp::AddScalar(s), |g, _, _| Ok(g.clone()))
    }

    pub fn sub_scalar(&self, s: f64) -> Result<Tensor> {
        self.add_scalar(-s)
    }

    pub fn mul_scalar(&self, s: f64) -> Result<Tensor> {
        self.run_unary("mul_scalar", UnaryOp::MulScalar(s), move |g, _, _| {
            g.mul_scalar(s)
        })
    }

    pub fn div_scalar(&self, s: f64) -> Result<Tensor> {
        // True division (x/s), not x*(1/s): the reciprocal overflows to inf
        // for tiny s, corrupting finite quotients like 1e-300/1e-300.
        self.div(&self.full_like(s)?)
    }

    /// The gradient passes only strictly inside the bounds (the reference's rule): zero at the bounds themselves.
    pub fn clamp(&self, min: f64, max: f64) -> Result<Tensor> {
        if min.is_nan() || max.is_nan() {
            return Err(Error::Msg(format!("clamp requires no NaN bound, got min = {min}, max = {max}")));
        }
        if min > max {
            // as the reference: every element becomes `max` (NaN stays NaN), with no gradient (`f32::clamp` panics here)
            return self.clamp(max, max);
        }
        self.run_unary("clamp", UnaryOp::Clamp(min, max), move |g, x, _| {
            // one pass, not seven (4x the reference)
            let kind = crate::backend::cpu::UnaryBwd::ClampFromInput(min as f32, max as f32);
            if let Some(r) = Self::fused_unary_backward(g, x, kind) {
                return Ok(r);
            }
            let lo = x.full_like(min)?;
            let hi = x.full_like(max)?;
            // (x > min) & (x < max): false for NaN, so NaN inputs get zero gradient
            let gt_lo = x.gt(&lo)?.to_dtype(g.dtype())?;
            let lt_hi = x.lt(&hi)?.to_dtype(g.dtype())?;
            Tensor::mul(&g.mul(&gt_lo)?, &lt_hi)
        })
    }

    pub fn logical_not(&self) -> Result<Tensor> {
        let s = self
            .storage()
            .unary_op(self.layout(), UnaryOp::LogicalNot)?;
        Ok(Tensor::from_storage(
            s,
            Layout::contiguous(self.shape().to_vec()),
        ))
    }

    // =========================================================================
    // 3. Binary & Comparison Operations (with NumPy Broadcasting)
    // =========================================================================

    fn broadcast_pair(
        &self,
        other: &Tensor,
        op: &'static str,
    ) -> Result<(Layout, Layout, Vec<usize>)> {
        let out_shape = broadcast_shapes(op, self.shape(), other.shape())?;
        let la = self.layout().broadcast_to(&out_shape)?;
        let lb = other.layout().broadcast_to(&out_shape)?;
        Ok((la, lb, out_shape))
    }

    pub fn add(&self, other: &Tensor) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "add")?;
        let s = self
            .storage()
            .binary_op(&la, other.storage(), &lb, BinaryOp::Add)?;
        let sa = self.shape().to_vec();
        let sb = other.shape().to_vec();
        let (ra, rb) = (self.requires_grad(), other.requires_grad());
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "add",
            vec![self.clone(), other.clone()],
            move |g| {
                let ga = if ra { Some(g.sum_to_shape(&sa)?) } else { None };
                let gb = if rb { Some(g.sum_to_shape(&sb)?) } else { None };
                Ok(vec![ga, gb])
            },
        ))
    }

    pub fn sub(&self, other: &Tensor) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "sub")?;
        let s = self
            .storage()
            .binary_op(&la, other.storage(), &lb, BinaryOp::Sub)?;
        let sa = self.shape().to_vec();
        let sb = other.shape().to_vec();
        let (ra, rb) = (self.requires_grad(), other.requires_grad());
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "sub",
            vec![self.clone(), other.clone()],
            move |g| {
                let ga = if ra { Some(g.sum_to_shape(&sa)?) } else { None };
                let gb = if rb {
                    Some(g.neg()?.sum_to_shape(&sb)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    pub fn mul(&self, other: &Tensor) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "mul")?;
        let s = self
            .storage()
            .binary_op(&la, other.storage(), &lb, BinaryOp::Mul)?;
        let a = self.clone();
        let b = other.clone();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "mul",
            vec![self.clone(), other.clone()],
            move |g| {
                let ga = if a.requires_grad() {
                    Some(g.mul(&b)?.sum_to_shape(a.shape())?)
                } else {
                    None
                };
                let gb = if b.requires_grad() {
                    Some(g.mul(&a)?.sum_to_shape(b.shape())?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    pub fn div(&self, other: &Tensor) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "div")?;
        let s = self
            .storage()
            .binary_op(&la, other.storage(), &lb, BinaryOp::Div)?;
        let a = self.clone();
        let b = other.clone();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "div",
            vec![self.clone(), other.clone()],
            move |g| {
                let ga = if a.requires_grad() {
                    Some(g.div(&b)?.sum_to_shape(a.shape())?)
                } else {
                    None
                };
                let gb = if b.requires_grad() {
                    Some(
                        g.mul(&a)?
                            .div(&b)? // twice: `b^2` over- or underflowed in f32
                            .div(&b)?
                            .neg()?
                            .sum_to_shape(b.shape())?,
                    )
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    pub fn maximum(&self, other: &Tensor) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "maximum")?;
        let s = self
            .storage()
            .binary_op(&la, other.storage(), &lb, BinaryOp::Maximum)?;
        let a = self.clone();
        let b = other.clone();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "maximum",
            vec![self.clone(), other.clone()],
            move |g| {
                // reference behaviour: ties split the gradient 0.5 / 0.5, and NaN
                // inputs (all three comparisons false) route full gradient
                // to both sides.
                let gt = a.gt(&b)?.to_dtype(g.dtype())?;
                let lt = a.lt(&b)?.to_dtype(g.dtype())?;
                let eq = a.eq_tensor(&b)?.to_dtype(g.dtype())?;
                let half_eq = eq.mul_scalar(0.5)?;
                let neither =
                    Tensor::neg(&Tensor::add(&Tensor::add(&gt, &lt)?, &eq)?)?.add_scalar(1.0)?;
                let ga_mask = Tensor::add(&Tensor::add(&gt, &half_eq)?, &neither)?;
                let gb_mask = Tensor::add(&Tensor::add(&lt, &half_eq)?, &neither)?;
                let ga = if a.requires_grad() {
                    Some(g.mul(&ga_mask)?.sum_to_shape(a.shape())?)
                } else {
                    None
                };
                let gb = if b.requires_grad() {
                    Some(g.mul(&gb_mask)?.sum_to_shape(b.shape())?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    pub fn minimum(&self, other: &Tensor) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "minimum")?;
        let s = self
            .storage()
            .binary_op(&la, other.storage(), &lb, BinaryOp::Minimum)?;
        let a = self.clone();
        let b = other.clone();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "minimum",
            vec![self.clone(), other.clone()],
            move |g| {
                // reference behaviour: ties split the gradient 0.5 / 0.5, and NaN
                // inputs (all three comparisons false) route full gradient
                // to both sides.
                let gt = a.gt(&b)?.to_dtype(g.dtype())?;
                let lt = a.lt(&b)?.to_dtype(g.dtype())?;
                let eq = a.eq_tensor(&b)?.to_dtype(g.dtype())?;
                let half_eq = eq.mul_scalar(0.5)?;
                let neither =
                    Tensor::neg(&Tensor::add(&Tensor::add(&gt, &lt)?, &eq)?)?.add_scalar(1.0)?;
                let ga_mask = Tensor::add(&Tensor::add(&lt, &half_eq)?, &neither)?;
                let gb_mask = Tensor::add(&Tensor::add(&gt, &half_eq)?, &neither)?;
                let ga = if a.requires_grad() {
                    Some(g.mul(&ga_mask)?.sum_to_shape(a.shape())?)
                } else {
                    None
                };
                let gb = if b.requires_grad() {
                    Some(g.mul(&gb_mask)?.sum_to_shape(b.shape())?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    pub fn pow(&self, exponent: &Tensor) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(exponent, "pow")?;
        let s = self
            .storage()
            .binary_op(&la, exponent.storage(), &lb, BinaryOp::Pow)?;
        let a = self.clone();
        let b = exponent.clone();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "pow",
            vec![self.clone(), exponent.clone()],
            move |g| {
                let ga = if a.requires_grad() {
                    let b_minus_1 = b.sub_scalar(1.0)?;
                    let raw = Tensor::mul(&g.mul(&b)?, &a.pow(&b_minus_1)?)?;
                    // reference behaviour: 0^0 has base-gradient 0 (raw form gives
                    // 0 * inf = NaN); every other point keeps the raw form.
                    let a_zero = a.eq_tensor(&a.zeros_like()?)?;
                    let b_zero = b.eq_tensor(&b.zeros_like()?)?;
                    let both_zero = Tensor::mul(&a_zero, &b_zero)?;
                    Some(
                        Tensor::where_cond(&both_zero, &g.zeros_like()?, &raw)?
                            .sum_to_shape(a.shape())?,
                    )
                } else {
                    None
                };
                let gb = if b.requires_grad() {
                    let raw = Tensor::mul(&g.mul(&a.pow(&b)?)?, &a.ln()?)?;
                    // reference behaviour: 0^e has exp-gradient 0 for e >= 0; the
                    // raw result * log(0) form only survives for e < 0.
                    let a_zero = a.eq_tensor(&a.zeros_like()?)?;
                    let b_nonneg = b.ge(&b.zeros_like()?)?;
                    let corner = Tensor::mul(&a_zero, &b_nonneg)?;
                    Some(
                        Tensor::where_cond(&corner, &g.zeros_like()?, &raw)?
                            .sum_to_shape(b.shape())?,
                    )
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    fn cmp(&self, other: &Tensor, op: CmpOp) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "cmp")?;
        let s = self.storage().cmp_op(&la, other.storage(), &lb, op)?;
        Ok(Tensor::from_storage(s, Layout::contiguous(out_shape)))
    }

    pub fn eq_tensor(&self, other: &Tensor) -> Result<Tensor> {
        self.cmp(other, CmpOp::Eq)
    }

    pub fn ne_tensor(&self, other: &Tensor) -> Result<Tensor> {
        self.cmp(other, CmpOp::Ne)
    }

    pub fn lt(&self, other: &Tensor) -> Result<Tensor> {
        self.cmp(other, CmpOp::Lt)
    }

    pub fn le(&self, other: &Tensor) -> Result<Tensor> {
        self.cmp(other, CmpOp::Le)
    }

    pub fn gt(&self, other: &Tensor) -> Result<Tensor> {
        self.cmp(other, CmpOp::Gt)
    }

    pub fn ge(&self, other: &Tensor) -> Result<Tensor> {
        self.cmp(other, CmpOp::Ge)
    }

    fn bit(&self, other: &Tensor, op: BitOp) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "bitwise_op")?;
        let s = self.storage().bitwise_op(&la, other.storage(), &lb, op)?;
        Ok(Tensor::from_storage(s, Layout::contiguous(out_shape)))
    }

    /// Element-wise `&` on integer/bool tensors (same dtype).
    pub fn bitwise_and(&self, other: &Tensor) -> Result<Tensor> {
        self.bit(other, BitOp::And)
    }

    /// Element-wise `|` on integer/bool tensors (same dtype).
    pub fn bitwise_or(&self, other: &Tensor) -> Result<Tensor> {
        self.bit(other, BitOp::Or)
    }

    /// Element-wise `^` on integer/bool tensors (same dtype).
    pub fn bitwise_xor(&self, other: &Tensor) -> Result<Tensor> {
        self.bit(other, BitOp::Xor)
    }

    /// Element-wise `!` on integer/bool tensors.
    pub fn bitwise_not(&self) -> Result<Tensor> {
        let s = self.storage().bitwise_not(self.layout())?;
        Ok(Tensor::from_storage(
            s,
            Layout::contiguous(self.shape().to_vec()),
        ))
    }

    fn logic(&self, other: &Tensor, op: LogicOp) -> Result<Tensor> {
        let (la, lb, out_shape) = self.broadcast_pair(other, "logical_op")?;
        let s = self.storage().logical_op(&la, other.storage(), &lb, op)?;
        Ok(Tensor::from_storage(s, Layout::contiguous(out_shape)))
    }

    /// Element-wise logical `and` with `!= 0` truthiness on any dtype.
    pub fn logical_and(&self, other: &Tensor) -> Result<Tensor> {
        self.logic(other, LogicOp::And)
    }

    /// Element-wise logical `or` with `!= 0` truthiness on any dtype.
    pub fn logical_or(&self, other: &Tensor) -> Result<Tensor> {
        self.logic(other, LogicOp::Or)
    }

    /// Element-wise logical `xor` with `!= 0` truthiness on any dtype.
    pub fn logical_xor(&self, other: &Tensor) -> Result<Tensor> {
        self.logic(other, LogicOp::Xor)
    }

    fn pred(&self, op: PredOp) -> Result<Tensor> {
        // on a CUDA device the predicates are built from comparisons so no data leaves the GPU:
        // x != x is NaN, x - x == 0 is finite (inf - inf and nan - nan are NaN), inf is neither
        if self.is_cuda() && self.dtype().is_floating_point() {
            return no_grad(|| {
                let finite = || self.sub(self)?.eq_tensor(&self.zeros_like()?);
                match op {
                    PredOp::IsNan => self.ne_tensor(self),
                    PredOp::IsFinite => finite(),
                    PredOp::IsInf => finite()?.logical_not()?.logical_and(&self.eq_tensor(self)?),
                }
            });
        }
        let s = self.storage().pred_op(self.layout(), op)?;
        Ok(Tensor::from_storage(
            s,
            Layout::contiguous(self.shape().to_vec()),
        ))
    }

    /// Element-wise NaN check (integers/bools are never NaN).
    pub fn isnan(&self) -> Result<Tensor> {
        self.pred(PredOp::IsNan)
    }

    /// Element-wise infinity check (integers/bools never are).
    pub fn isinf(&self) -> Result<Tensor> {
        self.pred(PredOp::IsInf)
    }

    /// Element-wise finiteness check (integers/bools always are).
    pub fn isfinite(&self) -> Result<Tensor> {
        self.pred(PredOp::IsFinite)
    }

    /// Ternary conditional selection `where(cond, on_true, on_false)` with full 3-way broadcasting.
    pub fn where_cond(cond: &Tensor, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
        let s1 = broadcast_shapes("where_cond", cond.shape(), on_true.shape())?;
        let out_shape = broadcast_shapes("where_cond", &s1, on_false.shape())?;
        let lc = cond.layout().broadcast_to(&out_shape)?;
        let lt = on_true.layout().broadcast_to(&out_shape)?;
        let lf = on_false.layout().broadcast_to(&out_shape)?;

        let s = Storage::where_cond(
            cond.storage(),
            &lc,
            on_true.storage(),
            &lt,
            on_false.storage(),
            &lf,
        )?;
        let c = cond.clone();
        let t = on_true.clone();
        let f = on_false.clone();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "where_cond",
            vec![on_true.clone(), on_false.clone()],
            move |g| {
                let z = g.zeros_like()?;
                let gt = if t.requires_grad() {
                    Some(Tensor::where_cond(&c, g, &z)?.sum_to_shape(t.shape())?)
                } else {
                    None
                };
                let gf = if f.requires_grad() {
                    Some(Tensor::where_cond(&c, &z, g)?.sum_to_shape(f.shape())?)
                } else {
                    None
                };
                Ok(vec![gt, gf])
            },
        ))
    }

    /// Replaces elements where `mask` is true (`1` / `true`) with `value`.
    pub fn masked_fill(&self, mask: &Tensor, value: f64) -> Result<Tensor> {
        // a 0-d fill broadcast by `where` (the scalar-operand fast path), not a full-size constant tensor
        let fill = Tensor::full(&[], value, self.dtype(), &self.device())?;
        Tensor::where_cond(mask, &fill, self)
    }

    /// Number of `true` entries of a contiguous host bool tensor (parallel above 64K elements), or `None`.
    pub(crate) fn bool_count_host(&self) -> Result<Option<i64>> {
        if self.dtype() != DType::Bool || !self.device().is_cpu() {
            return Ok(None);
        }
        let g = self.storage().cpu_ref()?;
        let CpuStorage::Bool(v) = &*g else { return Ok(None) };
        let Some(r) = self.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let b = &v[r];
        // bool is one byte holding 0 or 1, so the count is a byte sum the compiler vectorizes
        // u8 accumulators over blocks of 128 (no overflow) vectorize to 32 bytes per add; a usize sum widened every byte
        let count = |c: &[bool]| c.chunks(128).map(|k| k.iter().fold(0u8, |a, &x| a.wrapping_add(x as u8)) as usize).sum::<usize>();
        // serial below 256K bytes (a pool wake costs more than counting them); above, warm workers add up per-chunk counts
        let n = if b.len() >= 1 << 18 {
            let total = std::sync::atomic::AtomicUsize::new(0);
            crate::hot::for_each(b.len().div_ceil(1 << 15), |i| {
                total.fetch_add(count(&b[i << 15..((i + 1) << 15).min(b.len())]), std::sync::atomic::Ordering::Relaxed);
            });
            total.into_inner()
        } else {
            count(b)
        };
        Ok(Some(n as i64))
    }

    /// A 1-D int64 tensor that takes ownership of `v` on the host (no copy), or a copy on another device.
    pub(crate) fn i64_vec_on(v: Vec<i64>, dev: &Device) -> Result<Tensor> {
        let n = v.len();
        if dev.is_cpu() {
            return Ok(Tensor::from_storage(Storage::new_cpu(CpuStorage::I64(v)), Layout::contiguous(vec![n])));
        }
        Tensor::from_slice_on(&v, &[n], dev)
    }

    /// Flat positions of the true entries of `mask` (broadcast to `self`'s shape).
    /// Coordinates of the `true` entries of a same-shape contiguous host bool mask ([`nonzero_coords`]), else `None`.
    pub(crate) fn nonzero_coords_host(mask: &Tensor) -> Result<Option<(Vec<i64>, usize)>> {
        if mask.dtype() != DType::Bool || !mask.device().is_cpu() || mask.ndim() == 0 {
            return Ok(None);
        }
        let g = mask.storage().cpu_ref()?;
        let CpuStorage::Bool(v) = &*g else { return Ok(None) };
        Ok(mask.layout().contiguous_range_in(v.len()).map(|r| nonzero_coords(&v[r], mask.shape())))
    }

    pub(crate) fn mask_true_positions_pub(&self, mask: &Tensor) -> Result<Vec<i64>> {
        self.mask_true_positions("nonzero", mask)
    }

    /// Sorted flat positions where `mask` (broadcast against `self`) is true.
    /// Masks must be boolean on the input's device.
    fn mask_true_positions(&self, op: &'static str, mask: &Tensor) -> Result<Vec<i64>> {
        if mask.dtype() != DType::Bool {
            return Err(Error::UnsupportedDType {
                op,
                dtype: mask.dtype(),
            });
        }
        if mask.device() != self.device() {
            return Err(Error::DeviceMismatch {
                op,
                lhs: self.device().to_string(),
                rhs: mask.device().to_string(),
            });
        }
        // a same-shape contiguous host mask is read in place (the broadcast and the copy cost more than the scan)
        if mask.shape() == self.shape() && mask.device().is_cpu() {
            let g = mask.storage().cpu_ref()?;
            if let CpuStorage::Bool(v) = &*g
                && let Some(r) = mask.layout().contiguous_range_in(v.len())
            {
                return Ok(true_positions(&v[r]));
            }
        }
        let bits = mask.broadcast_to(self.shape())?.to_vec::<bool>()?;
        Ok(true_positions(&bits))
    }

    /// Flat positions of the true entries of a CUDA bool `mask` broadcast to `shape`, as a sorted device int64 tensor: a
    /// device cumsum numbers the true entries and a compaction kernel writes their positions, so only the count
    /// (8 bytes) reaches the host (the mask itself was downloaded and the positions uploaded). `None` off CUDA.
    pub(crate) fn mask_positions_cuda(mask: &Tensor, shape: &[usize]) -> Result<Option<Tensor>> {
        if !mask.device().is_cuda() || mask.dtype() != DType::Bool {
            return Ok(None);
        }
        let n: usize = shape.iter().product();
        if n == 0 {
            return Ok(None);
        }
        let m = no_grad(|| mask.broadcast_to(shape)?.reshape(&[n])?.contiguous())?;
        let cs = no_grad(|| m.to_dtype(DType::I64)?.cumsum(0))?;
        let count = cs.narrow(0, n - 1, 1)?.to_vec::<i64>()?[0] as usize;
        Ok(m.storage()
            .cuda_mask_compact(m.layout(), cs.storage(), cs.layout(), count)?
            .map(|s| Tensor::from_storage(s, Layout::contiguous(vec![count]))))
    }

    /// Elements where `mask` is true, as a 1-D tensor (masked_select
    /// parity). The mask broadcasts against the input; gradients scatter
    /// back to the selected positions (via `index_select`).
    pub fn masked_select(&self, mask: &Tensor) -> Result<Tensor> {
        // CUDA: positions found and gathered on the device (gather's backward scatters onto them there)
        if mask.dtype() == DType::Bool
            && mask.device() == self.device()
            && let Some(idx) = Tensor::mask_positions_cuda(mask, self.shape())?
        {
            return self.reshape(&[self.numel()])?.gather(0, &idx);
        }
        let pos = self.mask_true_positions("masked_select", mask)?;
        let flat = self.reshape(&[self.numel()])?;
        let index = Tensor::i64_vec_on(pos, &self.device())?;
        flat.index_select(0, &index)
    }

    /// Copy of `self` with `source` (flattened) written at true mask positions
    /// (masked_scatter parity). Extra source elements are ignored; too
    /// few fail closed. Differentiable in both operands (via `scatter`).
    pub fn masked_scatter(&self, mask: &Tensor, source: &Tensor) -> Result<Tensor> {
        // CUDA: the positions stay on the device (only their count is read back)
        if mask.dtype() == DType::Bool
            && mask.device() == self.device()
            && source.dtype() == self.dtype()
            && let Some(index) = Tensor::mask_positions_cuda(mask, self.shape())?
        {
            let count = index.numel();
            if source.numel() < count {
                return Err(Error::Msg(format!(
                    "masked_scatter: number of elements of source ({}) < number of ones in mask ({count})",
                    source.numel()
                )));
            }
            let src = source.reshape(&[source.numel()])?.narrow(0, 0, count)?;
            return self.reshape(&[self.numel()])?.scatter(0, &index, &src)?.reshape(self.shape());
        }
        let pos = self.mask_true_positions("masked_scatter", mask)?;
        if source.dtype() != self.dtype() {
            return Err(Error::DTypeMismatch {
                op: "masked_scatter",
                expected: self.dtype(),
                got: source.dtype(),
            });
        }
        if source.numel() < pos.len() {
            return Err(Error::Msg(format!(
                "masked_scatter: number of elements of source ({}) < number of ones in mask ({})",
                source.numel(),
                pos.len()
            )));
        }
        let flat = self.reshape(&[self.numel()])?;
        let index = Tensor::from_slice_on(&pos, &[pos.len()], &self.device())?;
        let src = source.reshape(&[source.numel()])?.narrow(0, 0, pos.len())?;
        flat.scatter(0, &index, &src)?.reshape(self.shape())
    }

    /// Fills slices along `dim` selected by int64 `index` with `value`
    /// (index_fill parity). Negative indices wrap; out-of-range
    /// indices fail closed. Gradients flow around the filled slices
    /// (via `where_cond`).
    pub fn index_fill(&self, dim: isize, index: &Tensor, value: f64) -> Result<Tensor> {
        let (ax, n) = if self.ndim() == 0 {
            if dim != 0 && dim != -1 {
                return Err(Error::InvalidAxis {
                    op: "index_fill",
                    axis: dim,
                    ndim: 0,
                });
            }
            (0usize, 1usize)
        } else {
            let ax = normalize_axis("index_fill", dim, self.ndim())?;
            (ax, self.shape()[ax])
        };
        if index.dtype() != DType::I64 {
            return Err(Error::UnsupportedDType {
                op: "index_fill",
                dtype: index.dtype(),
            });
        }
        if index.ndim() > 1 {
            return Err(Error::Msg(format!(
                "index_fill: index has to be a vector/scalar (got rank {})",
                index.ndim()
            )));
        }
        if index.device() != self.device() {
            return Err(Error::DeviceMismatch {
                op: "index_fill",
                lhs: self.device().to_string(),
                rhs: index.device().to_string(),
            });
        }
        let mut bits = vec![false; n];
        for &i in index.to_vec::<i64>()?.iter() {
            if i < -(n as i64) || i >= n as i64 {
                return Err(Error::IndexOutOfBounds {
                    op: "index_fill",
                    index: i as isize,
                    dim_size: n,
                });
            }
            bits[(((i % n as i64) + n as i64) % n as i64) as usize] = true;
        }
        // Axis-marked mask shape (0-d stays scalar: [1] does not broadcast to []).
        let mut mshape = self.shape().to_vec();
        if !mshape.is_empty() {
            mshape.iter_mut().for_each(|d| *d = 1);
            mshape[ax] = n;
        }
        let m = Tensor::from_slice_on(&bits, &mshape, &self.device())?
            .broadcast_to(self.shape())?;
        Tensor::where_cond(&m, &self.full_like(value)?, self)
    }

    // =========================================================================
    // 4. Reductions & Softmax Family
    // =========================================================================

    /// Sums all elements into a 0-D scalar tensor.
    pub fn sum(&self) -> Result<Tensor> {
        if self.ndim() == 0 {
            // a 0-d bool / narrow-int sum is int64 like every other sum of those dtypes (it returned the input dtype)
            if (self.dtype().is_int() || self.dtype() == DType::Bool) && self.dtype() != DType::I64 {
                return self.to_dtype(DType::I64);
            }
            return Ok(self.clone());
        }
        let axes: Vec<isize> = (0..self.ndim() as isize).collect();
        self.sum_axes(&axes, false)
    }

    /// Mean of all elements into a 0-D scalar tensor.
    pub fn mean(&self) -> Result<Tensor> {
        if self.ndim() > 0 {
            let axes: Vec<isize> = (0..self.ndim() as isize).collect();
            return self.mean_axes(&axes, false);
        }
        let n = self.numel() as f64;
        self.sum()?.div_scalar(n)
    }

    /// Sums along one or more axes.
    pub fn sum_axes(&self, axes: &[isize], keepdim: bool) -> Result<Tensor> {
        if axes.is_empty() {
            return Ok(self.clone());
        }
        // a full sum of a host bool mask is a parallel count (the int64 copy of the mask cost 3x a float sum)
        if self.dtype() == DType::Bool && !keepdim {
            let mut covered = vec![false; self.ndim()];
            for &a in axes {
                covered[normalize_axis("sum_axes", a, self.ndim())?] = true;
            }
            if covered.iter().all(|c| *c)
                && let Some(c) = self.bool_count_host()?
            {
                return Tensor::from_slice_on(&[c], &[], &self.device());
            }
        }
        // reference behaviour: sums of bool and of integers narrower than 64 bits accumulate in int64
        if (self.dtype().is_int() || self.dtype() == DType::Bool) && self.dtype() != DType::I64 {
            return self.to_dtype(DType::I64)?.sum_axes(axes, keepdim);
        }
        let ndim = self.ndim();
        let mut norm_axes = Vec::with_capacity(axes.len());
        for &a in axes {
            let na = normalize_axis("sum_axes", a, ndim)?;
            if !norm_axes.contains(&na) {
                norm_axes.push(na);
            }
        }
        norm_axes.sort_unstable();

        let s = self
            .storage()
            .reduce_op(self.layout(), &norm_axes, ReduceOp::Sum)?;
        let mut kept_shape = self.shape().to_vec();
        for &a in &norm_axes {
            kept_shape[a] = 1;
        }
        let out_shape: Vec<usize> = if keepdim {
            kept_shape.clone()
        } else {
            self.shape()
                .iter()
                .enumerate()
                .filter(|(i, _)| !norm_axes.contains(i))
                .map(|(_, &d)| d)
                .collect()
        };

        let src_shape = self.shape().to_vec();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "sum_axes",
            vec![self.clone()],
            move |g| {
                let g_kept = g.reshape(&kept_shape)?;
                Ok(vec![Some(g_kept.broadcast_to(&src_shape)?)])
            },
        ))
    }

    pub fn sum_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        self.sum_axes(&[axis], keepdim)
    }

    pub fn mean_axes(&self, axes: &[isize], keepdim: bool) -> Result<Tensor> {
        // Deduplicate like sum_axes does: duplicate axes must not inflate the count.
        let mut seen = Vec::with_capacity(axes.len());
        let mut count = 1usize;
        for &a in axes {
            let na = normalize_axis("mean_axes", a, self.ndim())?;
            if !seen.contains(&na) {
                seen.push(na);
                count *= self.shape()[na];
            }
        }
        if axes.is_empty() {
            return self.sum_axes(axes, keepdim)?.div_scalar(count as f64);
        }
        // float32/float64 on the host: the kernel divides its f64 accumulator once, so the mean is rounded a single time (rounding the
        // sum first and dividing afterwards costs up to a second half-ulp)
        if matches!(self.dtype(), DType::F32 | DType::F64) && self.device().is_cpu() {
            seen.sort_unstable();
            let s = self.storage().reduce_op(self.layout(), &seen, ReduceOp::Mean)?;
            let mut kept_shape = self.shape().to_vec();
            for &a in &seen {
                kept_shape[a] = 1;
            }
            let out_shape: Vec<usize> = if keepdim {
                kept_shape.clone()
            } else {
                self.shape().iter().enumerate().filter(|(i, _)| !seen.contains(i)).map(|(_, &d)| d).collect()
            };
            let src_shape = self.shape().to_vec();
            let inv = count as f64;
            return Ok(Tensor::from_op(s, Layout::contiguous(out_shape), "mean_axes", vec![self.clone()], move |g| {
                let g_kept = g.reshape(&kept_shape)?;
                Ok(vec![Some(g_kept.div_scalar(inv)?.broadcast_to(&src_shape)?)])
            }));
        }
        self.sum_axes(axes, keepdim)?.div_scalar(count as f64)
    }

    pub fn mean_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        self.mean_axes(&[axis], keepdim)
    }

    /// Count of non-NaN elements along `axes` (shared helper for nan-reductions).
    /// Casts to i64 BEFORE summing: `sum_axes` casts the result back to the
    /// input dtype, so a bool sum would collapse to true/false instead of a count.
    fn count_non_nan(&self, axes: &[isize], keepdim: bool) -> Result<Tensor> {
        self.isnan()?
            .logical_not()?
            .to_dtype(DType::I64)?
            .sum_axes(axes, keepdim)
    }

    /// Sum of non-NaN elements along `axes` (nansum parity: NaN reads as zero).
    /// Empty `axes` is a no-op clone, matching `sum_axes` (and the reference library's `dim=`).
    pub fn nansum_axes(&self, axes: &[isize], keepdim: bool) -> Result<Tensor> {
        if axes.is_empty() {
            return Ok(self.clone());
        }
        self.nan_zeroed()?.sum_axes(axes, keepdim)
    }

    /// Sum of all non-NaN elements (0 when every element is NaN).
    pub fn nansum(&self) -> Result<Tensor> {
        self.nan_zeroed()?.sum()
    }

    /// `s - self`.
    pub fn rsub_scalar(&self, s: f64) -> Result<Tensor> {
        // f32 host data without gradients: one pass (`neg` then `add_scalar` is two, and `1 - x` is everywhere)
        if !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
            let c = s as f32;
            let fused = fused_rows_f32(&[self], move |_, rows, out| {
                for (o, &x) in out.iter_mut().zip(rows[0]) {
                    *o = c - x;
                }
            })?;
            if let Some(out) = fused {
                return Ok(out);
            }
        }
        self.neg()?.add_scalar(s)
    }

    /// `s / self`, correctly rounded for `f32` host data (`s * (1 / x)` rounds twice).
    pub fn rdiv_scalar(&self, s: f64) -> Result<Tensor> {
        if !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
            let c = s as f32;
            let fused = fused_rows_f32(&[self], move |_, rows, out| {
                for (o, &x) in out.iter_mut().zip(rows[0]) {
                    *o = c / x;
                }
            })?;
            if let Some(out) = fused {
                return Ok(out);
            }
        }
        self.recip()?.mul_scalar(s)
    }

    /// `self` with every NaN replaced by 0 (integer tensors as they are).
    fn nan_zeroed(&self) -> Result<Tensor> {
        if !self.dtype().is_floating_point() {
            return Ok(self.clone());
        }
        // f32 host data without gradients: one pass (the mask and the fill below are two)
        if !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
            let fused = fused_rows_f32(&[self], |_, rows, out| {
                for (o, &x) in out.iter_mut().zip(rows[0]) {
                    *o = if x.is_nan() { 0.0 } else { x };
                }
            })?;
            if let Some(out) = fused {
                return Ok(out);
            }
        }
        self.masked_fill(&self.isnan()?, 0.0)
    }

    /// Mean of non-NaN elements along `axes` (nanmean parity; all-NaN reads NaN).
    /// Float dtypes only: the reference library raises on integer input, so this fails closed too.
    pub fn nanmean_axes(&self, axes: &[isize], keepdim: bool) -> Result<Tensor> {
        if !self.dtype().is_floating_point() {
            return Err(Error::UnsupportedDType {
                op: "nanmean",
                dtype: self.dtype(),
            });
        }
        if axes.is_empty() {
            return Ok(self.clone());
        }
        let total = self.masked_fill(&self.isnan()?, 0.0)?.sum_axes(axes, keepdim)?;
        let count = self.count_non_nan(axes, keepdim)?.to_dtype(self.dtype())?;
        total.div(&count)
    }

    /// Mean of all non-NaN elements (NaN when every element is NaN).
    pub fn nanmean(&self) -> Result<Tensor> {
        if !self.dtype().is_floating_point() {
            return Err(Error::UnsupportedDType {
                op: "nanmean",
                dtype: self.dtype(),
            });
        }
        if self.ndim() == 0 {
            return Ok(self.clone());
        }
        let axes: Vec<isize> = (0..self.ndim() as isize).collect();
        self.nanmean_axes(&axes, false)
    }

    /// Median of non-NaN elements along `axis` (nanmedian parity).
    /// Even valid counts take the LOWER middle (the reference library does not average); `indices`
    /// point into the original tensor along `axis`. Differentiable wrt values
    /// (gradient flows to the chosen element only).
    pub fn nanmedian_axis(&self, axis: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
        let ax = normalize_axis("nanmedian", axis, self.ndim())?;
        self.require_nonempty("nanmedian", ax)?;
        let n = self.shape()[ax];
        if self.device().is_cpu() {
            // per row, the lower middle of its non-NaN values by selection (the index a stable sort puts at (count - 1) / 2,
            // an all-NaN row its first element): the full sort plus the int64 count took 4x the reference
            let outer: usize = self.shape()[..ax].iter().product();
            let inner: usize = self.shape()[ax + 1..].iter().product();
            let idx_vec = with_host_keys!(self, |data, cmp, nan| {
                let counts: Vec<usize> = (0..outer * inner)
                    .map(|oi| {
                        let (o, i) = (oi / inner.max(1), oi % inner.max(1));
                        (0..n).filter(|&d| !nan(&data[(o * n + d) * inner + i])).count()
                    })
                    .collect();
                select_rows_ranked(data, outer, n, inner, |oi| counts[oi].saturating_sub(1) / 2, cmp)
            });
            let mut kd_shape = self.shape().to_vec();
            kd_shape[ax] = 1;
            let idx = Tensor::from_slice_on(&idx_vec, &kd_shape, &self.device())?;
            let values = self.gather(axis, &idx)?;
            if keepdim {
                return Ok((values, idx));
            }
            let mut out_shape = self.shape().to_vec();
            out_shape.remove(ax);
            return Ok((values.reshape(&out_shape)?, idx.reshape(&out_shape)?));
        }
        let (sorted, order) = self.sort(axis, false)?;
        // Lower-middle position (count-1)/2 in f64 (exact to 2^53); all-NaN
        // slices clamp to 0, which reads NaN since NaN sorts last.
        let count = self.count_non_nan(&[axis], keepdim)?.to_dtype(DType::F64)?;
        let mid = count
            .sub_scalar(1.0)?
            .div_scalar(2.0)?
            .floor()?
            .clamp(0.0, (n - 1) as f64)?
            .to_dtype(DType::I64)?;
        let mid_full = if keepdim {
            mid
        } else {
            mid.unsqueeze(ax as isize)?
        };
        let values = sorted.gather(axis, &mid_full)?;
        let indices = order.gather(axis, &mid_full)?;
        if keepdim {
            return Ok((values, indices));
        }
        let mut out_shape = self.shape().to_vec();
        out_shape.remove(ax);
        Ok((values.reshape(&out_shape)?, indices.reshape(&out_shape)?))
    }

    /// Median of all non-NaN elements, values only (like nanmedian(x)).
    pub fn nanmedian(&self) -> Result<Tensor> {
        // Full flatten (`flatten()` keeps dim 0, so reshape explicitly).
        let flat = self.reshape(&[self.numel()])?;
        Ok(flat.nanmedian_axis(0, false)?.0)
    }

    /// Median along `axis` (median parity): the LOWER middle for odd
    /// AND even counts (the reference library never averages, unlike numpy). NaN propagates:
    /// any NaN along the dim wins, with values/indices/gradients addressing
    /// the FIRST NaN. Returns `(values, indices)`; indices point into the
    /// original tensor along `axis`.
    pub fn median_axis(&self, axis: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
        let ax = normalize_axis("median", axis, self.ndim())?;
        self.require_nonempty("median", ax)?;
        let n = self.shape()[ax];
        // the lower middle by selection, O(n) per row (a full sort was O(n log n)); the index is the one a stable
        // ascending sort puts at position (n - 1) / 2, so ties report the same element as before
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        let m = (n - 1) / 2;
        let mut kd_shape = self.shape().to_vec();
        kd_shape[ax] = 1;
        // CUDA: the device top-k orders ties by original index, i.e. like a stable ascending sort, so position m of the
        // m + 1 smallest is the lower middle (the selection below downloaded the whole tensor); rows holding NaN are
        // corrected by the NaN branch further down
        let device_idx = if self.device().is_cuda() && self.dtype() != DType::Bool {
            // a radix select finds that index without sorting the row (the top-k sort of m + 1 candidates was slower than the host
            // selection, and a flat median of millions of elements sorted them all through global memory)
            self.storage().cuda_kth_index(self.layout(), ax, m)?.map(|s| Tensor::from_storage(s, Layout::contiguous(kd_shape.clone())))
        } else {
            None
        };
        let lower_idx = match device_idx {
            Some(i) => i,
            None => {
        let idx_vec = with_host_keys!(self, |data, cmp, nan| {
            let mut idx = select_rows(data, outer, n, inner, m, cmp);
            if self.dtype().is_floating_point() {
                // a row holding NaN reports its first NaN (value and index): read off the same data, where the mask,
                // count, argmax and two `where`s over int64 tensors cost 4x the selection
                for (d, f) in idx.iter_mut().zip(first_nan_rows(data, outer, n, inner, nan)) {
                    if f >= 0 {
                        *d = f;
                    }
                }
            }
            idx
        });
        Tensor::from_slice_on(&idx_vec, &kd_shape, &self.device())?
            }
        };
        let lower_vals = self.gather(axis, &lower_idx)?;
        let done = |v: Tensor, i: Tensor| -> Result<(Tensor, Tensor)> {
            if keepdim {
                return Ok((v, i));
            }
            let mut out_shape = self.shape().to_vec();
            out_shape.remove(ax);
            Ok((v.reshape(&out_shape)?, i.reshape(&out_shape)?))
        };
        if !self.dtype().is_floating_point() || self.device().is_cpu() {
            // Integers/bools hold no NaN: the lower middle is the answer (and on the host the selected index already
            // points at a row's first NaN)
            // (bool sorts although the reference library rejects it: engine superset).
            return done(lower_vals, lower_idx);
        }
        // NaN branch: argmax keeps the FIRST maximum, i.e. the first NaN;
        // `where_cond` routes values AND gradients there (i64 cond reads
        // nonzero-truthy, matching `masked_fill` int masks).
        let is_nan = self.isnan()?.to_dtype(DType::I64)?;
        let nan_count = is_nan.sum_axes(&[axis], keepdim)?;
        let nan_full = if keepdim {
            nan_count
        } else {
            nan_count.unsqueeze(ax as isize)?
        };
        let first_nan = is_nan.argmax_axis(axis, keepdim)?;
        let first_full = if keepdim {
            first_nan
        } else {
            first_nan.unsqueeze(ax as isize)?
        };
        let nan_vals = self.gather(axis, &first_full)?;
        let values = Tensor::where_cond(&nan_full, &nan_vals, &lower_vals)?;
        let indices = Tensor::where_cond(&nan_full, &first_full, &lower_idx)?;
        done(values, indices)
    }

    /// Median of all elements, values only (like median(x)); tied middle elements share the gradient evenly.
    pub fn median(&self) -> Result<Tensor> {
        let flat = self.reshape(&[self.numel()])?;
        let v = no_grad(|| flat.median_axis(0, false))?.0;
        flat.evenly_distributed(v)
    }

    /// Scalar rank position for one q over `n` elements: `(lo, hi, frac)`.
    /// q in the input width (the reference library casts scalar q to the input dtype), the
    /// position in f64 (reference-verified: near-integral f32 hits like
    /// 0.9*140 land just below the integer and bracket downwards).
    fn quantile_pos(q: f64, n: usize, f32: bool, m: QuantileMethod) -> (usize, usize, f64) {
        let qw = if f32 { (q as f32) as f64 } else { q };
        let pos = qw * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        match m {
            QuantileMethod::Linear | QuantileMethod::Midpoint => (lo, hi, frac),
            QuantileMethod::Lower => (lo, lo, 0.0),
            QuantileMethod::Higher => (hi, hi, 0.0),
            QuantileMethod::Nearest => {
                let nr = ((pos + 0.5).floor() as usize).min(n - 1);
                (nr, nr, 0.0)
            }
        }
    }

    /// Gathers one position per slice from a sorted tensor, returned at the
    /// reduced (`out_shape`) or kept shape.
    fn gather_sorted_at(
        sorted: &Tensor,
        axis: isize,
        ax: usize,
        idx: &Tensor,
        keepdim: bool,
        out_shape: &[usize],
    ) -> Result<Tensor> {
        let full_idx = if keepdim {
            idx.clone()
        } else {
            idx.unsqueeze(ax as isize)?
        };
        let g = sorted.gather(axis, &full_idx)?;
        if keepdim {
            Ok(g)
        } else {
            g.reshape(out_shape)
        }
    }

    /// Shared validation for the quantile family: f32/f64 input (the reference library
    /// rejects everything else, including f16) and q in [0, 1].
    fn check_quantile(&self, op: &'static str, qs: &[f64]) -> Result<()> {
        if !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDType {
                op,
                dtype: self.dtype(),
            });
        }
        for &q in qs {
            if !(0.0..=1.0).contains(&q) {
                return Err(Error::Msg(format!(
                    "quantile() q must be in the range [0, 1] but got {q}"
                )));
            }
        }
        Ok(())
    }

    /// Quantiles along `axis` (quantile parity): one output per q with
    /// the q dim prepended (`[qs.len(), *reduced]`). NaN propagates (any NaN
    /// wins; gradients address the first NaN). Differentiable: linear splits
    /// `(1-frac)/frac` across the bracketing values, midpoint splits evenly.
    pub fn quantile_axis(
        &self,
        axis: isize,
        qs: &[f64],
        keepdim: bool,
        method: &str,
    ) -> Result<Tensor> {
        self.check_quantile("quantile", qs)?;
        let ax = normalize_axis("quantile", axis, self.ndim())?;
        self.require_nonempty("quantile", ax)?;
        let m = QuantileMethod::parse(method)?;
        let n = self.shape()[ax];
        let f32 = self.dtype() == DType::F32;
        let mut out_shape = self.shape().to_vec();
        if keepdim {
            out_shape[ax] = 1;
        } else {
            out_shape.remove(ax);
        }
        if qs.is_empty() {
            let mut es = vec![0usize];
            es.extend_from_slice(&out_shape);
            return Tensor::zeros(&es, self.dtype(), &self.device());
        }
        if self.device().is_cpu() {
            return self.quantile_by_selection(ax, qs, keepdim, m, &out_shape);
        }
        let (sorted, _) = self.sort(axis, false)?;
        let is_nan = self.isnan()?.to_dtype(DType::I64)?;
        let nan_count = is_nan.sum_axes(&[axis], keepdim)?;
        let first_nan = is_nan.argmax_axis(axis, keepdim)?;
        let nan_v = Self::gather_sorted_at(self, axis, ax, &first_nan, keepdim, &out_shape)?;
        let mut parts = Vec::with_capacity(qs.len());
        for &q in qs {
            let (lo, hi, frac) = Self::quantile_pos(q, n, f32, m);
            let lo_t = Tensor::full(&out_shape, lo as f64, DType::I64, &self.device())?;
            let lo_v = Self::gather_sorted_at(&sorted, axis, ax, &lo_t, keepdim, &out_shape)?;
            let combined = match m {
                QuantileMethod::Lower | QuantileMethod::Nearest => lo_v,
                QuantileMethod::Higher => {
                    let hi_t = Tensor::full(&out_shape, hi as f64, DType::I64, &self.device())?;
                    Self::gather_sorted_at(&sorted, axis, ax, &hi_t, keepdim, &out_shape)?
                }
                QuantileMethod::Linear => {
                    let hi_t = Tensor::full(&out_shape, hi as f64, DType::I64, &self.device())?;
                    let hi_v =
                        Self::gather_sorted_at(&sorted, axis, ax, &hi_t, keepdim, &out_shape)?;
                    // UFCS: method-syntax add/sub resolve to the by-value
                    // std::ops traits, which would move `lo_v`.
                    Tensor::add(&lo_v, &Tensor::sub(&hi_v, &lo_v)?.mul_scalar(frac)?)?
                }
                QuantileMethod::Midpoint => {
                    let hi_t = Tensor::full(&out_shape, hi as f64, DType::I64, &self.device())?;
                    let hi_v =
                        Self::gather_sorted_at(&sorted, axis, ax, &hi_t, keepdim, &out_shape)?;
                    // Overflow-safe average (lo+hi overflows near f32::MAX).
                    Tensor::add(&lo_v, &Tensor::sub(&hi_v, &lo_v)?.mul_scalar(0.5)?)?
                }
            };
            parts.push(Tensor::where_cond(&nan_count, &nan_v, &combined)?);
        }
        Tensor::stack(&parts, 0)
    }

    /// Host `quantile_axis`: the needed ranks of each row by selection (O(n) per rank, a full sort was O(n log n)), the
    /// index a stable ascending sort puts there, so values, tie routing and gradients are as before; a row holding NaN
    /// takes its first NaN at both ranks (NaN result, gradient to that element), read off the same data.
    fn quantile_by_selection(&self, ax: usize, qs: &[f64], keepdim: bool, m: QuantileMethod, out_shape: &[usize]) -> Result<Tensor> {
        let n = self.shape()[ax];
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        let f32 = self.dtype() == DType::F32;
        let mut ranks: Vec<usize> = qs.iter().flat_map(|&q| {
            let (lo, hi, _) = Self::quantile_pos(q, n, f32, m);
            [lo, hi]
        }).collect();
        ranks.sort_unstable();
        ranks.dedup();
        let selected: HashMap<usize, Vec<i64>> = with_host_keys!(self, |data, cmp, nan| {
            let nan_first = first_nan_rows(data, outer, n, inner, nan);
            ranks.iter().map(|&rank| {
                let mut idx = select_rows(data, outer, n, inner, rank, cmp);
                for (d, &f) in idx.iter_mut().zip(&nan_first) {
                    if f >= 0 {
                        *d = f;
                    }
                }
                (rank, idx)
            }).collect()
        });
        let mut kd_shape = self.shape().to_vec();
        kd_shape[ax] = 1;
        let pick = |rank: usize| -> Result<Tensor> {
            let it = Tensor::from_slice_on(&selected[&rank], &kd_shape, &self.device())?;
            let v = self.gather(ax as isize, &it)?;
            if keepdim { Ok(v) } else { v.reshape(out_shape) }
        };
        let mut parts = Vec::with_capacity(qs.len());
        for &q in qs {
            let (lo, hi, frac) = Self::quantile_pos(q, n, f32, m);
            let lo_v = pick(lo)?;
            let v = match m {
                QuantileMethod::Lower | QuantileMethod::Nearest => lo_v,
                QuantileMethod::Higher => pick(hi)?,
                QuantileMethod::Linear => {
                    let hi_v = if hi == lo { lo_v.clone() } else { pick(hi)? };
                    Tensor::add(&lo_v, &Tensor::sub(&hi_v, &lo_v)?.mul_scalar(frac)?)?
                }
                QuantileMethod::Midpoint => {
                    let hi_v = if hi == lo { lo_v.clone() } else { pick(hi)? };
                    Tensor::add(&lo_v, &Tensor::sub(&hi_v, &lo_v)?.mul_scalar(0.5)?)?
                }
            };
            parts.push(v);
        }
        Tensor::stack(&parts, 0)
    }

    /// Quantiles of all elements (like quantile(x, q)).
    pub fn quantile(&self, qs: &[f64], method: &str) -> Result<Tensor> {
        let flat = self.reshape(&[self.numel()])?;
        flat.quantile_axis(0, qs, false, method)
    }

    /// NaN-skipping quantiles along `axis` (nanquantile parity): the
    /// rank position uses each slice's own valid count; all-NaN reads NaN.
    pub fn nanquantile_axis(
        &self,
        axis: isize,
        qs: &[f64],
        keepdim: bool,
        method: &str,
    ) -> Result<Tensor> {
        self.check_quantile("nanquantile", qs)?;
        let ax = normalize_axis("nanquantile", axis, self.ndim())?;
        self.require_nonempty("nanquantile", ax)?;
        let m = QuantileMethod::parse(method)?;
        let n = self.shape()[ax];
        let mut out_shape = self.shape().to_vec();
        if keepdim {
            out_shape[ax] = 1;
        } else {
            out_shape.remove(ax);
        }
        if qs.is_empty() {
            let mut es = vec![0usize];
            es.extend_from_slice(&out_shape);
            return Tensor::zeros(&es, self.dtype(), &self.device());
        }
        let (sorted, _) = self.sort(axis, false)?;
        // Positions in f64 with q in the input width (see `quantile_pos`).
        let f32 = self.dtype() == DType::F32;
        let span = self
            .count_non_nan(&[axis], keepdim)?
            .to_dtype(DType::F64)?
            .sub_scalar(1.0)?;
        let mut parts = Vec::with_capacity(qs.len());
        for &q in qs {
            let qw = if f32 { (q as f32) as f64 } else { q };
            let pos = span.mul_scalar(qw)?;
            let lo_f = pos.floor()?;
            let frac = Tensor::sub(&pos, &lo_f)?.to_dtype(self.dtype())?;
            let lo_idx = lo_f.clamp(0.0, (n - 1) as f64)?.to_dtype(DType::I64)?;
            let lo_v = Self::gather_sorted_at(&sorted, axis, ax, &lo_idx, keepdim, &out_shape)?;
            let combined = match m {
                QuantileMethod::Lower => lo_v,
                QuantileMethod::Higher => {
                    let hi_idx = pos.ceil()?.clamp(0.0, (n - 1) as f64)?.to_dtype(DType::I64)?;
                    Self::gather_sorted_at(&sorted, axis, ax, &hi_idx, keepdim, &out_shape)?
                }
                QuantileMethod::Nearest => {
                    let nr_idx = pos
                        .add_scalar(0.5)?
                        .floor()?
                        .clamp(0.0, (n - 1) as f64)?
                        .to_dtype(DType::I64)?;
                    Self::gather_sorted_at(&sorted, axis, ax, &nr_idx, keepdim, &out_shape)?
                }
                QuantileMethod::Linear => {
                    let hi_idx = pos.ceil()?.clamp(0.0, (n - 1) as f64)?.to_dtype(DType::I64)?;
                    let hi_v =
                        Self::gather_sorted_at(&sorted, axis, ax, &hi_idx, keepdim, &out_shape)?;
                    Tensor::add(&lo_v, &Tensor::mul(&Tensor::sub(&hi_v, &lo_v)?, &frac)?)?
                }
                QuantileMethod::Midpoint => {
                    let hi_idx = pos.ceil()?.clamp(0.0, (n - 1) as f64)?.to_dtype(DType::I64)?;
                    let hi_v =
                        Self::gather_sorted_at(&sorted, axis, ax, &hi_idx, keepdim, &out_shape)?;
                    Tensor::add(&lo_v, &Tensor::sub(&hi_v, &lo_v)?.mul_scalar(0.5)?)?
                }
            };
            parts.push(combined);
        }
        Tensor::stack(&parts, 0)
    }

    /// NaN-skipping quantiles of all elements (like nanquantile(x, q)).
    pub fn nanquantile(&self, qs: &[f64], method: &str) -> Result<Tensor> {
        let flat = self.reshape(&[self.numel()])?;
        flat.nanquantile_axis(0, qs, false, method)
    }

    /// max / min / argmax / argmin have no value over an empty axis (it used to index out of bounds and panic).
    fn require_nonempty(&self, op: &str, ax: usize) -> Result<()> {
        if self.shape()[ax] == 0 {
            return Err(Error::Msg(format!(
                "{op}: cannot reduce over an empty dimension (axis {ax} has size 0)"
            )));
        }
        Ok(())
    }

    pub fn max_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        self.extrema_axis(axis, keepdim, ReduceOp::Max)
    }

    pub fn min_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        self.extrema_axis(axis, keepdim, ReduceOp::Min)
    }

    fn extrema_axis(&self, axis: isize, keepdim: bool, op: ReduceOp) -> Result<Tensor> {
        let ax = normalize_axis("extrema_axis", axis, self.ndim())?;
        self.require_nonempty("max/min", ax)?;
        let s = self.storage().reduce_op(self.layout(), &[ax], op)?;
        let mut kept_shape = self.shape().to_vec();
        kept_shape[ax] = 1;
        let mut out_shape = self.shape().to_vec();
        if keepdim {
            out_shape[ax] = 1;
        } else {
            out_shape.remove(ax);
        }
        let inp = self.clone();
        let out_for_bwd = Tensor::from_storage(s.clone(), Layout::contiguous(kept_shape.clone()));
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "extrema_axis",
            vec![self.clone()],
            move |g| {
                let g_kept = g.reshape(&kept_shape)?;
                // first-order gradient on the host: the first extremal position (argmax / argmin) takes the gradient (a NaN
                // extremum takes none, as with the mask form below), as one scatter into zeros instead of about ten
                // full-size temporaries
                if !crate::tensor::is_grad_enabled() && inp.device().is_cpu() && g.dtype().is_floating_point() {
                    let idx = if op == ReduceOp::Max { inp.argmax_axis(ax as isize, true)? } else { inp.argmin_axis(ax as isize, true)? };
                    let not_nan = out_for_bwd.eq_tensor(&out_for_bwd)?;
                    let gz = Tensor::where_cond(&not_nan, &g_kept, &g_kept.zeros_like()?)?;
                    let dx = Tensor::zeros(inp.shape(), g.dtype(), &inp.device())?.scatter(ax as isize, &idx, &gz)?;
                    return Ok(vec![Some(dx)]);
                }
                // max(dim) / min(dim) send the whole gradient to the first extremal element
                // (amax / amin / global max split it evenly)
                let mask = inp.eq_tensor(&out_for_bwd)?.to_dtype(g.dtype())?;
                // first tied position, with elementwise / reduce ops only (stays on the tensor's device):
                // candidates carry their index along the axis, non-extremal elements carry `dim`
                let dim = inp.shape()[ax];
                let mut pos_shape = vec![1usize; inp.ndim()];
                pos_shape[ax] = dim;
                let pos = Tensor::from_slice_on(&(0..dim).map(|i| i as f64).collect::<Vec<_>>(), &pos_shape, &inp.device())?.to_dtype(g.dtype())?;
                let cand = pos.mul(&mask)?.add(&mask.neg()?.add_scalar(1.0)?.mul_scalar(dim as f64)?)?;
                let first_idx = cand.min_axis(ax as isize, true)?;
                let first = cand.eq_tensor(&first_idx)?.to_dtype(g.dtype())?.mul(&mask)?;
                Ok(vec![Some(g_kept.mul(&first)?)])
            },
        ))
    }

    pub fn argmax_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        let ax = normalize_axis("argmax_axis", axis, self.ndim())?;
        self.require_nonempty("argmax", ax)?;
        let s = self
            .storage()
            .reduce_op(self.layout(), &[ax], ReduceOp::ArgMax)?;
        let mut out_shape = self.shape().to_vec();
        if keepdim {
            out_shape[ax] = 1;
        } else {
            out_shape.remove(ax);
        }
        Ok(Tensor::from_storage(s, Layout::contiguous(out_shape)))
    }

    pub fn argmin_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        let ax = normalize_axis("argmin_axis", axis, self.ndim())?;
        self.require_nonempty("argmin", ax)?;
        let s = self
            .storage()
            .reduce_op(self.layout(), &[ax], ReduceOp::ArgMin)?;
        let mut out_shape = self.shape().to_vec();
        if keepdim {
            out_shape[ax] = 1;
        } else {
            out_shape.remove(ax);
        }
        Ok(Tensor::from_storage(s, Layout::contiguous(out_shape)))
    }

    /// `(self - mean, mean)` over `axes` (the mean keeps its reduced dimensions), with the centring done accurately.
    ///
    /// A float32 mean is rounded, so `x - mean` carries an error of up to half an ulp of the mean in *every* element, which dwarfs
    /// the signal when the data sits on a large offset (offset 1000, spread 1: hundreds of half-ulps). The residual
    /// `mean(x - mean)` recovers what the rounding lost (accumulated in f64 by the mean kernels) and is subtracted as a second,
    /// constant term, so gradients are unchanged. [`PrecisionMode::Fastest`] skips the correction; non-f32 tensors never need it.
    pub fn centered_by_mean(&self, axes: &[isize]) -> Result<(Tensor, Tensor)> {
        let mean = self.mean_axes(axes, true)?;
        let centered = self.sub(&mean)?;
        if self.dtype() != DType::F32 || crate::gemm::precision_mode() == crate::gemm::PrecisionMode::Fastest {
            return Ok((centered, mean));
        }
        let residual = no_grad(|| centered.mean_axes(axes, true))?.detach();
        Ok((centered.sub(&residual)?, mean))
    }

    /// Variance (or, with `root`, its square root) along `ax` of a contiguous host `f32` tensor when no gradient is recorded:
    /// mean, squared deviations and the root in `f64`, one rounding at the end (a float32 square overflowed for |x| > 1.8e19,
    /// so std of a column holding +-3e38 read inf where the reference gives ~3e38). `None` when the tensor does not qualify.
    fn var_axis_host(&self, ax: usize, denom: f64, keepdim: bool, root: bool) -> Result<Option<Tensor>> {
        let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
        let d = self.shape()[ax];
        if needs_grad || d == 0 || self.dtype() != DType::F32 || !self.device().is_cpu() {
            return Ok(None);
        }
        let guard = self.storage().cpu_ref()?;
        let crate::backend::CpuStorage::F32(v) = &*guard else { return Ok(None) };
        let Some(range) = self.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let src = &v[range];
        let inner: usize = self.shape()[ax + 1..].iter().product();
        if inner == 0 || src.is_empty() {
            return Ok(None);
        }
        let fin = move |ss: f64| -> f32 {
            let var = ss / denom;
            (if root { var.sqrt() } else { var }) as f32
        };
        // one [d, inner] block -> `inner` results (inner == 1 is a plain row)
        let block = |x: &[f32], o: &mut [f32]| {
            if inner == 1 {
                // both passes in lanes, a long row (`var()` of a whole tensor) in parts on the threads: the single running
                // sums took 7 ms for 8M elements, 4x the reference
                let mean = sum_row_in_parts(x, crate::backend::cpu::sum_f64_of_f32) / x.len() as f64;
                o[0] = fin(sum_row_in_parts(x, |part| {
                    let mut acc = [0.0f64; 8];
                    let mut eights = part.chunks_exact(8);
                    for c in &mut eights {
                        for (s, &a) in acc.iter_mut().zip(c) {
                            *s += (a as f64 - mean) * (a as f64 - mean);
                        }
                    }
                    acc.iter().sum::<f64>() + eights.remainder().iter().map(|&a| (a as f64 - mean) * (a as f64 - mean)).sum::<f64>()
                }));
                return;
            }
            let mut mean = vec![0.0f64; inner];
            for r in x.chunks(inner) {
                mean.iter_mut().zip(r).for_each(|(m, &a)| *m += a as f64);
            }
            mean.iter_mut().for_each(|m| *m /= d as f64);
            let mut ss = vec![0.0f64; inner];
            for r in x.chunks(inner) {
                ss.iter_mut().zip(r).zip(&mean).for_each(|((s, &a), &m)| *s += (a as f64 - m) * (a as f64 - m));
            }
            o.iter_mut().zip(&ss).for_each(|(o, &s)| *o = fin(s));
        };
        let outer = src.len() / (d * inner);
        let mut out = vec![0.0f32; outer * inner];
        #[cfg(feature = "rayon")]
        if src.len() >= 1 << 16 && outer > 1 {
            use rayon::prelude::*;
            out.par_chunks_mut(inner).zip(src.par_chunks(d * inner)).for_each(|(o, x)| block(x, o));
        } else {
            out.chunks_mut(inner).zip(src.chunks(d * inner)).for_each(|(o, x)| block(x, o));
        }
        #[cfg(not(feature = "rayon"))]
        out.chunks_mut(inner).zip(src.chunks(d * inner)).for_each(|(o, x)| block(x, o));
        let mut shape = self.shape().to_vec();
        if keepdim {
            shape[ax] = 1;
        } else {
            shape.remove(ax);
        }
        Ok(Some(Tensor::from_slice(&out, &shape)?))
    }

    /// Variance along `axis` (with Bessel's correction if `unbiased` is `true`).
    /// An unbiased estimate over 1 element is undefined and yields NaN
    /// (the biased fallback it used to take silently claimed zero variance).
    pub fn var_axis(&self, axis: isize, unbiased: bool, keepdim: bool) -> Result<Tensor> {
        let ax = normalize_axis("var_axis", axis, self.ndim())?;
        let n = self.shape()[ax];
        let denom = if unbiased {
            n.saturating_sub(1) as f64
        } else {
            n as f64
        };
        if let Some(v) = self.var_axis_host(ax, denom, keepdim, false)? {
            return Ok(v);
        }
        // CUDA: one fused kernel in double (the mean, difference, square, sum and division were six launches); the
        // gradient is 2 (x - mean) / denom times the upstream gradient
        if self.device().is_cuda()
            && n > 0
            && let Some(s) = self.storage().cuda_var(self.layout(), ax, denom)?
        {
            let mut shape = self.shape().to_vec();
            shape.remove(ax);
            let mut keep = self.shape().to_vec();
            keep[ax] = 1;
            let x = self.clone();
            let out = Tensor::from_op(s, Layout::contiguous(shape), "var_axis", vec![self.clone()], move |g| {
                let (diff, _) = x.centered_by_mean(&[ax as isize])?;
                Ok(vec![Some(diff.mul(&g.reshape(&keep)?)?.mul_scalar(2.0 / denom)?)])
            });
            return if keepdim { out.unsqueeze(ax as isize) } else { Ok(out) };
        }
        let (diff, _) = self.centered_by_mean(&[ax as isize])?;
        diff.square()?
            .sum_axis(ax as isize, keepdim)?
            .div_scalar(denom)
    }

    /// Standard deviation along `axis`: `sqrt(var)`, exactly 0 for a constant slice with a zero gradient there (the
    /// reference value and subgradient; a `sqrt(var + 1e-12)` floor used to report 1e-6 for constant data).
    pub fn std_axis(&self, axis: isize, unbiased: bool, keepdim: bool) -> Result<Tensor> {
        let ax = normalize_axis("std_axis", axis, self.ndim())?;
        let n = self.shape()[ax];
        let denom = if unbiased { n.saturating_sub(1) as f64 } else { n as f64 };
        if let Some(v) = self.var_axis_host(ax, denom, keepdim, true)? {
            return Ok(v);
        }
        if crate::tensor::is_grad_enabled() && self.requires_grad() && self.dtype() == DType::F32 && self.device().is_cpu() && n > 0 {
            // the f64 value of the no-gradient path, and `g (x - mean) / (std denom)`: through `var` the float32 squares
            // overflowed above 1.8e19 and underflowed below 1e-19 (std `inf` or 0, gradient 0)
            let value = no_grad(|| self.contiguous()?.std_axis(axis, unbiased, keepdim))?;
            let x = self.clone();
            let mut keep = self.shape().to_vec();
            keep[ax] = 1;
            return Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "std_axis", vec![self.clone()], move |g| {
                let s = x.contiguous()?.std_axis(ax as isize, unbiased, true)?;
                let s = Tensor::where_cond(&s.eq_tensor(&s.zeros_like()?)?, &s.full_like(1.0)?, &s)?;
                let (diff, _) = x.centered_by_mean(&[ax as isize])?;
                Ok(vec![Some(diff.div(&s)?.mul(&g.reshape(&keep)?.div_scalar(denom)?)?)])
            }));
        }
        Tensor::root_where_nonzero(&self.var_axis(axis, unbiased, keepdim)?, 0.5)
    }

    /// Numerically stable `log(sum(exp(x), axis))`. Slices whose max is `+inf`
    /// return `+inf` and all-`-inf` slices return `-inf` (the reference library agrees on
    /// both values); the gradient there is zero instead of the reference library's NaN,
    /// and NaN still propagates.
    pub fn logsumexp(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        if self.ndim() > 0 {
            let ax = crate::layout::normalize_axis("logsumexp", axis, self.ndim())?;
            if self.shape()[ax] == 0 {
                // the log of an empty sum is -inf (the max-shift raised "cannot reduce over an empty dimension");
                // written as `sum + -inf` so it keeps a (zero) gradient
                let x = if self.dtype().is_floating_point() { self.clone() } else { self.to_dtype(DType::F32)? };
                return x.sum_axes(&[axis], keepdim)?.add_scalar(f64::NEG_INFINITY);
            }
            if ax == self.ndim() - 1
                && let Some(t) = self.logsumexp_last_host(keepdim)?
            {
                return Ok(t);
            }
        }
        self.logsumexp_composite(axis, keepdim)
    }

    /// `logsumexp` over the last axis of a contiguous host `f32` / `f64` tensor in one fused pass per row (max, then the
    /// shifted exp-sum with the vectorized exp), the same values as the composite form: NaN propagates, a `+inf` / all-`-inf`
    /// row gives `+inf` / `-inf` with a zero gradient. The backward is `g * exp(x - lse)`; under a recorded graph it
    /// differentiates the composite form so higher-order gradients stay exact. `None` when not applicable.
    fn logsumexp_last_host(&self, keepdim: bool) -> Result<Option<Tensor>> {
        if !self.device().is_cpu() || !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Ok(None);
        }
        let n = self.shape()[self.ndim() - 1];
        let rows = self.numel() / n.max(1);
        fn row_lse_f32(r: &[f32], tmp: &mut [f32], ex: &mut [f32]) -> f32 {
            // the vectorized max (a NaN anywhere gives NaN)
            let m = crate::backend::cpu::extremum_f32(r, true);
            if m.is_nan() {
                return f32::NAN;
            }
            if m.is_infinite() {
                return m;
            }
            let mut sum = 0.0f64;
            for c in r.chunks(tmp.len()) {
                let (t, e) = (&mut tmp[..c.len()], &mut ex[..c.len()]);
                for (d, &v) in t.iter_mut().zip(c) {
                    *d = v - m;
                }
                if !crate::backend::simd_x86::exp_f32_slice(t, e) {
                    for (d, &v) in e.iter_mut().zip(t.iter()) {
                        *d = v.exp();
                    }
                }
                sum += crate::backend::cpu::sum_f64_of_f32(e);
            }
            (m as f64 + sum.ln()) as f32
        }
        fn row_lse_f64(r: &[f64]) -> f64 {
            let mut m = f64::NEG_INFINITY;
            for &v in r {
                if v.is_nan() {
                    return f64::NAN;
                }
                if v > m {
                    m = v;
                }
            }
            if m.is_infinite() {
                return m;
            }
            m + r.iter().map(|&v| (v - m).exp()).sum::<f64>().ln()
        }
        use crate::rayon::prelude::*;
        let par = rows >= 16 && rows * n >= 1 << 15;
        let g = self.storage().cpu_ref()?;
        let cpu = match &*g {
            CpuStorage::F32(v) => {
                let Some(r) = self.layout().contiguous_range_in(v.len()) else { return Ok(None) };
                let src = &v[r];
                let mut out = vec![0.0f32; rows];
                let block = |ci: usize, os: &mut [f32], rows_per: usize| {
                    let (mut tmp, mut ex) = ([0.0f32; 512], [0.0f32; 512]);
                    for (j, o) in os.iter_mut().enumerate() {
                        let i = ci * rows_per + j;
                        *o = row_lse_f32(&src[i * n..(i + 1) * n], &mut tmp, &mut ex);
                    }
                };
                if rows >= 2 && rows * n >= 1 << 16 {
                    // row blocks of ~8K elements on the warm workers (a rayon task per row cost more than the row; 32K blocks
                    // left 256x512 on 4 of 16 threads at 2x the reference)
                    let rows_per = (8192 / n.max(1)).max(1);
                    crate::hot::for_chunks_mut(&mut out, rows_per, |ci, os| block(ci, os, rows_per));
                } else {
                    block(0, &mut out, rows.max(1));
                }
                CpuStorage::F32(out)
            }
            CpuStorage::F64(v) => {
                let Some(r) = self.layout().contiguous_range_in(v.len()) else { return Ok(None) };
                let src = &v[r];
                let mut out = vec![0.0f64; rows];
                let one = |(i, o): (usize, &mut f64)| *o = row_lse_f64(&src[i * n..(i + 1) * n]);
                if par {
                    out.par_iter_mut().enumerate().for_each(one);
                } else {
                    out.iter_mut().enumerate().for_each(one);
                }
                CpuStorage::F64(out)
            }
            _ => return Ok(None),
        };
        drop(g);
        let mut shape = self.shape().to_vec();
        let last = shape.len() - 1;
        if keepdim {
            shape[last] = 1;
        } else {
            shape.pop();
        }
        let value = Tensor::from_storage(Storage::new_cpu(cpu), Layout::contiguous(shape));
        if !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
            return Ok(Some(value));
        }
        let (xs, lse) = (self.clone(), value.clone());
        Ok(Some(Tensor::from_op(value.storage().clone(), value.layout().clone(), "logsumexp", vec![self.clone()], move |g| {
            let axis = xs.ndim() as isize - 1;
            if crate::tensor::is_grad_enabled() {
                let y = xs.logsumexp_composite(axis, keepdim)?;
                return crate::tensor::grad(&[y], std::slice::from_ref(&xs), Some(std::slice::from_ref(g)), true);
            }
            if let Some(dx) = logsumexp_backward_f32(&xs, &lse, g)? {
                return Ok(vec![Some(dx)]);
            }
            let (gk, lk) = if keepdim { (g.clone(), lse.clone()) } else { (g.unsqueeze(-1)?, lse.unsqueeze(-1)?) };
            // a +-inf result has a zero gradient (NaN rows still propagate NaN)
            let inf_row = lk.abs()?.eq_tensor(&lk.full_like(f64::INFINITY)?)?;
            let safe = Tensor::where_cond(&inf_row, &lk.zeros_like()?, &lk)?;
            let dx = gk.mul(&xs.detach().sub(&safe)?.exp()?)?;
            Ok(vec![Some(Tensor::where_cond(&inf_row, &dx.zeros_like()?, &dx)?)])
        })))
    }

    /// The composite `logsumexp` (max shift, exp, sum, log), differentiable to any order.
    fn logsumexp_composite(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        let m = no_grad(|| self.max_axis(axis, true))?;
        let shifted = self.sub(&m)?;
        if !shifted.dtype().is_floating_point() {
            let lse = shifted.exp()?.sum_axis(axis, keepdim)?.ln()?;
            return if keepdim {
                lse.add(&m)
            } else {
                lse.add(&m.squeeze_axis(axis)?)
            };
        }
        // Fast path: a finite max means the plain shift trick is exact, with
        // no masking passes at all (NaN elements still propagate as NaN).
        if m.to_vec::<f64>()?.iter().all(|v| v.is_finite()) {
            let lse = shifted.exp()?.sum_axis(axis, keepdim)?.ln()?;
            return if keepdim {
                lse.add(&m)
            } else {
                lse.add(&m.squeeze_axis(axis)?)
            };
        }
        // A non-finite max makes the `x - max` shift NaN (`inf - inf`): stand
        // those elements down to 0 so `exp/sum/ln` stay finite (`ln(n) + m`
        // is still the right answer, with a zero gradient). NaN elements are
        // left alone so NaN propagates instead of being silenced.
        let nonfinite_max = m.abs()?.eq_tensor(&m.full_like(f64::INFINITY)?)?;
        let x_is_nan = self.ne_tensor(self)?;
        let safe = Tensor::where_cond(&x_is_nan, &shifted, &shifted.full_like(0.0)?)?;
        let safe_shifted = Tensor::where_cond(&nonfinite_max, &safe, &shifted)?;
        let lse = safe_shifted.exp()?.sum_axis(axis, true)?.ln()?.add(&m)?;
        if keepdim {
            Ok(lse)
        } else {
            lse.squeeze_axis(axis)
        }
    }

    /// Numerically stable log-softmax along `axis`. Rows whose max is `+inf`
    /// return `ln(1/k)` at the `k` `+inf` entries and `-inf` elsewhere
    /// (the reference library returns NaN there); all-`-inf` rows stay NaN.
    pub fn log_softmax(&self, axis: isize) -> Result<Tensor> {
        if let Some(x) = crate::amp::fp32_input(self)? {
            return x.log_softmax(axis);
        }
        if self.ndim() == 0 {
            if axis != 0 && axis != -1 {
                return Err(Error::InvalidAxis {
                    op: "log_softmax",
                    axis,
                    ndim: 0,
                });
            }
            let out_val = self.zeros_like()?;
            let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
            if !needs_grad {
                return Ok(out_val);
            }
            return Ok(Tensor::from_op(
                out_val.storage().clone(),
                out_val.layout().clone(),
                "log_softmax",
                vec![self.clone()],
                move |g| Ok(vec![Some(g.zeros_like()?)]),
            ));
        }
        let ax = normalize_axis("log_softmax", axis, self.ndim())?;
        if matches!(self.dtype(), DType::F16 | DType::BF16) && self.device().is_cpu() && self.numel() >= 4096 {
            return self.to_dtype(DType::F32)?.log_softmax(axis)?.to_dtype(self.dtype());
        }
        if self.dtype() == DType::F32 && self.device().is_cpu() && self.numel() >= 4096 && self.layout().contiguous_range_in(self.storage().len()).is_none() {
            return self.contiguous()?.log_softmax(axis);
        }
        if self.numel() == 0 {
            let out_val = self.zeros_like()?;
            let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
            if !needs_grad {
                return Ok(out_val);
            }
            return Ok(Tensor::from_op(
                out_val.storage().clone(),
                out_val.layout().clone(),
                "log_softmax",
                vec![self.clone()],
                move |g| Ok(vec![Some(g.zeros_like()?)]),
            ));
        }
        if !self.dtype().is_floating_point() {
            return self.sub(&self.logsumexp(axis, true)?);
        }
        // CUDA tensors: one fused kernel for the whole row (rows with a non-finite maximum are checked when recording gradients)
        if ax == self.ndim() - 1 {
            let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
            if let Some(out_storage) = self.storage().try_log_softmax_last_axis(self.layout(), needs_grad) {
                let out_layout = Layout::contiguous(self.shape());
                if !needs_grad {
                    return Ok(Tensor::from_storage(out_storage, out_layout));
                }
                let y = Tensor::from_storage(out_storage.clone(), out_layout.clone());
                let x_in = self.clone();
                return Ok(Tensor::from_op(out_storage, out_layout, "log_softmax", vec![self.clone()], move |g| {
                    // first-order backward on f32 host rows: g - exp(y) * sum(g) in one fused pass
                    if !crate::tensor::is_grad_enabled()
                        && let Some(gx) = fused_rows_f32(&[g, &y], |_, r, o| {
                            let (gr, yr) = (r[0], r[1]);
                            let s = crate::backend::cpu::sum_f64_of_f32(gr) as f32; // vectorized (one f64 chain was latency-bound)
                            // exp(y) through the SIMD kernel a block at a time (a libm call per element dominated the pass)
                            let mut e = [0.0f32; 64];
                            for ((o_b, g_b), y_b) in o.chunks_mut(64).zip(gr.chunks(64)).zip(yr.chunks(64)) {
                                let n = y_b.len();
                                if !crate::backend::simd_x86::exp_f32_slice(y_b, &mut e[..n]) {
                                    e[..n].iter_mut().zip(y_b).for_each(|(e, &y)| *e = y.exp());
                                }
                                o_b.iter_mut().zip(g_b).zip(&e[..n]).for_each(|((o, &g), &ey)| *o = g - ey * s);
                            }
                        })?
                    {
                        return Ok(vec![Some(gx)]);
                    }
                    let s = g.sum_axis(-1, true)?;
                    // under create_graph the saved output is a constant: recompute it as a node so the second derivative exists
                    let y_now = if crate::tensor::is_grad_enabled() { x_in.log_softmax(-1)? } else { y.clone() };
                    Ok(vec![Some(g.sub(&y_now.exp()?.mul(&s)?)?)])
                }));
            }
        }
        // a middle axis (the class axis of segmentation logits): one fused pass over column blocks
        if ax != self.ndim() - 1
            && let Some(t) = self.softmax_mid_host(ax, true)?
        {
            return Ok(t);
        }
        // (x - max) - ln(sum(exp(x - max))): subtracting the max first keeps full precision for large magnitudes
        // (`x - (max + ln(sum))` would absorb the ln term into `max`). Only rows with a finite maximum use it; rows
        // with +inf / NaN / all -inf keep the original path below, whose gradient is zero instead of NaN.
        let axis_max = no_grad(|| self.max_axis(axis, true))?;
        let row_ok = axis_max.isfinite()?;
        let fast = |x: &Tensor, m: &Tensor| -> Result<Tensor> {
            let shifted = x.sub(m)?;
            let log_sum = shifted.exp()?.sum_axis(axis, true)?.ln()?;
            Tensor::sub(&shifted, &log_sum)
        };
        if row_ok.all()?.to_vec::<f64>()?[0] != 0.0 {
            return fast(self, &axis_max);
        }
        let lse = self.logsumexp(axis, true)?;
        let out = self.sub(&lse)?;
        if !lse.to_vec::<f64>()?.contains(&f64::INFINITY) {
            // no +inf rows: only NaN / all -inf rows, which the plain subtraction already handles
            let ok_b = row_ok.broadcast_to(self.shape())?;
            let (xs, ms) = (Tensor::where_cond(&ok_b, self, &self.zeros_like()?)?, Tensor::where_cond(&row_ok, &axis_max, &axis_max.zeros_like()?)?);
            return Tensor::where_cond(&ok_b, &fast(&xs, &ms)?, &out);
        }
        let has_pos_inf = lse.eq_tensor(&lse.full_like(f64::INFINITY)?)?;
        // Recompute +inf rows in log space (`ln(e_safe) - ln(denom)` splits
        // `ln(1/k)` over the `+inf` entries); the branch is constant, so the
        // gradient there is zero.
        let x_is_inf = self.eq_tensor(&self.full_like(f64::INFINITY)?)?;
        let x_is_nan = self.ne_tensor(self)?;
        let one = out.full_like(1.0)?;
        let zero = out.full_like(0.0)?;
        let nan = out.full_like(f64::NAN)?;
        let mask = Tensor::where_cond(&x_is_inf, &one, &zero)?;
        let e_safe = Tensor::where_cond(&x_is_nan, &nan, &mask)?;
        let denom = e_safe.sum_axis(axis, true)?;
        let corrected = e_safe.ln()?.sub(&denom.ln()?)?;
        Tensor::where_cond(&has_pos_inf, &corrected, &out)
    }

    /// Numerically stable softmax along `axis`. Rows whose max is `+inf` return
    /// a uniform one-hot over the `+inf` entries with a zero gradient
    /// (the reference library returns NaN here); all-`-inf` rows stay NaN,
    /// and NaN still poisons.
    pub fn softmax(&self, axis: isize) -> Result<Tensor> {
        if let Some(x) = crate::amp::fp32_input(self)? {
            return x.softmax(axis);
        }
        if self.ndim() == 0 {
            if axis != 0 && axis != -1 {
                return Err(Error::InvalidAxis {
                    op: "softmax",
                    axis,
                    ndim: 0,
                });
            }
            let out_val = self.ones_like()?;
            let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
            if !needs_grad {
                return Ok(out_val);
            }
            return Ok(Tensor::from_op(
                out_val.storage().clone(),
                out_val.layout().clone(),
                "softmax",
                vec![self.clone()],
                move |g| Ok(vec![Some(g.zeros_like()?)]),
            ));
        }
        let ax = normalize_axis("softmax", axis, self.ndim())?;
        if matches!(self.dtype(), DType::F16 | DType::BF16) && self.device().is_cpu() && self.numel() >= 4096 {
            return self.to_dtype(DType::F32)?.softmax(axis)?.to_dtype(self.dtype());
        }
        // a strided host f32 tensor is copied out once (the composite form on a view was 3x the reference)
        if self.dtype() == DType::F32 && self.device().is_cpu() && self.numel() >= 4096 && self.layout().contiguous_range_in(self.storage().len()).is_none() {
            return self.contiguous()?.softmax(axis);
        }
        if self.numel() == 0 {
            let out_val = self.zeros_like()?;
            let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
            if !needs_grad {
                return Ok(out_val);
            }
            return Ok(Tensor::from_op(
                out_val.storage().clone(),
                out_val.layout().clone(),
                "softmax",
                vec![self.clone()],
                move |g| Ok(vec![Some(g.zeros_like()?)]),
            ));
        }
        if ax == self.ndim() - 1
            && let Some(out_storage) = self.storage().try_softmax_last_axis(self.layout(), crate::tensor::is_grad_enabled() && self.requires_grad())
        {
            let out_layout = Layout::contiguous(self.shape());
            if !crate::tensor::is_grad_enabled() || !self.requires_grad() {
                return Ok(Tensor::from_parts(out_storage, out_layout, false, None));
            }
            let x_saved = self.clone();
            let x_inp = self.clone();
            let y_val = Tensor::from_parts(out_storage.clone(), out_layout.clone(), false, None);
            let backward: crate::tensor::BackwardFn = Box::new(move |g: &Tensor| {
                // Recompute via differentiable elementary ops only when recording a higher-order graph (`create_graph=True`).
                let y = if crate::tensor::is_grad_enabled() {
                    x_saved.softmax_differentiable(ax as isize)?
                } else {
                    y_val.clone()
                };
                // first-order backward on f32 host rows: y * (g - sum(g * y)) in one fused pass
                if !crate::tensor::is_grad_enabled()
                    && let Some(gx) = fused_rows_f32(&[g, &y], |_, r, o| {
                        let (gr, yr) = (r[0], r[1]);
                        let s = crate::backend::cpu::dot_f64_of_f32(gr, yr) as f32; // vectorized (one f64 chain was latency-bound)
                        o.iter_mut().zip(gr).zip(yr).for_each(|((o, &g), &y)| *o = y * (g - s));
                    })?
                {
                    return Ok(vec![Some(gx)]);
                }
                let gy = g.mul(&y)?;
                let sum_gy = gy.sum_axis(ax as isize, true)?;
                let gx = gy.sub(&Tensor::mul(&y, &sum_gy)?)?;
                Ok(vec![Some(gx)])
            });
            return Ok(Tensor::from_parts(
                out_storage,
                out_layout,
                true,
                Some(crate::tensor::Node {
                    view: None,
                    edits: crate::backend::edit_count(),
                    op: "softmax",
                    inputs: vec![x_inp],
                    backward,
                }),
            ));
        }
        if ax != self.ndim() - 1
            && let Some(t) = self.softmax_mid_host(ax, false)?
        {
            return Ok(t);
        }
        self.softmax_differentiable(axis)
    }

    /// `softmax` / `log_softmax` along a non-last axis of a contiguous host `f32` tensor in fused passes over blocks of columns
    /// (max, shifted exp-sum in f64, normalize; the composite ran five passes over full-size temporaries). A column with a
    /// non-finite maximum or sum gives `None` so the composite form's handling of infinities and NaN applies. The first-order
    /// backward is fused too; under a recorded graph it differentiates the composite form.
    fn softmax_mid_host(&self, ax: usize, log: bool) -> Result<Option<Tensor>> {
        if self.dtype() != DType::F32 || !self.device().is_cpu() || self.ndim() < 2 || ax + 1 >= self.ndim() {
            return Ok(None);
        }
        let dim = self.shape()[ax];
        let inner: usize = self.shape()[ax + 1..].iter().product();
        let outer: usize = self.shape()[..ax].iter().product();
        if dim == 0 || inner < 2 || outer == 0 {
            return Ok(None);
        }
        let Some(Some(out)) = with_f32_host(self, |x| softmax_mid_f32(x, outer, dim, inner, log))? else { return Ok(None) };
        let layout = Layout::contiguous(self.shape().to_vec());
        let storage = Storage::new_cpu(CpuStorage::F32(out));
        if !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
            return Ok(Some(Tensor::from_storage(storage, layout)));
        }
        let (x, y) = (self.clone(), Tensor::from_storage(storage.clone(), layout.clone()));
        Ok(Some(Tensor::from_op(storage, layout, if log { "log_softmax" } else { "softmax" }, vec![self.clone()], move |g| {
            if crate::tensor::is_grad_enabled() {
                let axis = ax as isize;
                if log {
                    let yl = Tensor::sub(&x, &x.logsumexp(axis, true)?)?;
                    let sg = g.sum_axis(axis, true)?;
                    return Ok(vec![Some(g.sub(&yl.exp()?.mul(&sg)?)?)]);
                }
                let ys = x.softmax_differentiable(axis)?;
                let gy = g.mul(&ys)?;
                let sum_gy = gy.sum_axis(axis, true)?;
                return Ok(vec![Some(gy.sub(&ys.mul(&sum_gy)?)?)]);
            }
            let dx = match with_f32_any(g, |gv| with_f32_host(&y, |yd| softmax_mid_backward_f32(gv, yd, outer, dim, inner, log)))? {
                Some(r) => r?,
                None => None,
            };
            match dx {
                Some(d) => Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(d)), Layout::contiguous(y.shape().to_vec())))]),
                None => Err(Error::Msg("softmax backward: the output is not host f32 data".into())),
            }
        })))
    }

    fn softmax_differentiable(&self, axis: isize) -> Result<Tensor> {
        let m = no_grad(|| self.max_axis(axis, true))?;
        let shifted = self.sub(&m)?;
        if !shifted.dtype().is_floating_point() {
            let e = shifted.exp()?;
            let denom = e.sum_axis(axis, true)?;
            return e.div(&denom);
        }
        // Fast path: a finite max means the plain shift trick is exact, with
        // no masking passes at all (NaN elements still propagate as NaN).
        if m.all_finite()? {
            let e = shifted.exp()?;
            let denom = e.sum_axis(axis, true)?;
            return e.div(&denom);
        }
        // `inf - inf` shifts (and their `exp`) are NaN, which would poison
        // even a zeroed-out gradient via 0*NaN: stand +inf-max rows down to
        // a finite shift and a 0/1 mask so normalizing gives the one-hot.
        // NaN entries are left alone so mixed +inf/NaN rows still poison.
        let has_pos_inf = m.eq_tensor(&m.full_like(f64::INFINITY)?)?;
        let x_is_inf = self.eq_tensor(&self.full_like(f64::INFINITY)?)?;
        let x_is_nan = self.ne_tensor(self)?;
        let one = shifted.full_like(1.0)?;
        let zero = shifted.full_like(0.0)?;
        let nan = shifted.full_like(f64::NAN)?;
        let safe = Tensor::where_cond(&x_is_nan, &shifted, &zero)?;
        let safe_shifted = Tensor::where_cond(&has_pos_inf, &safe, &shifted)?;
        let e = safe_shifted.exp()?;
        let mask = Tensor::where_cond(&x_is_inf, &one, &zero)?;
        let onehot = Tensor::where_cond(&x_is_nan, &nan, &mask)?;
        let e_safe = Tensor::where_cond(&has_pos_inf, &onehot, &e)?;
        let denom = e_safe.sum_axis(axis, true)?;
        e_safe.div(&denom)
    }

    // =========================================================================
    // 5. Linear Algebra & Einsum
    // =========================================================================

    /// Batched matrix multiplication `[..., m, k] @ [..., k, n] -> [..., m, n]`.
    /// Consumes strided/transposed layouts directly without copy!
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor> {
        // autocast: matrix products run in the low-precision dtype
        if let Some((a, b)) = crate::amp::lowp_pair(self, other)? {
            return a.matmul(&b);
        }
        // reference behaviour: 1D operands act as row/column vectors (backward flows
        // through the views for free).
        if self.ndim() == 1 && other.ndim() == 1 {
            return self
                .unsqueeze(0)?
                .matmul(&other.unsqueeze(1)?)?
                .squeeze_axis(0)?
                .squeeze_axis(0);
        }
        if self.ndim() == 1 {
            let out = self.unsqueeze(0)?.matmul(other)?;
            return out.squeeze_axis(out.ndim() as isize - 2);
        }
        if other.ndim() == 1 {
            let out = self.matmul(&other.unsqueeze(1)?)?;
            return out.squeeze_axis(out.ndim() as isize - 1);
        }
        // [..., M, K] @ [K, N] (every linear layer on a sequence): the batch dimensions fold into the rows, so the product
        // and both gradients are one GEMM each; batched, the weight gradient was a [batch, K, N] stack summed afterwards
        if self.ndim() > 2 && other.ndim() == 2 && self.shape()[self.ndim() - 1] == other.shape()[0] {
            let k = other.shape()[0];
            let mut out_shape = self.shape()[..self.ndim() - 1].to_vec();
            out_shape.push(other.shape()[1]);
            return self.reshape(&[self.numel() / k.max(1), k])?.matmul(other)?.reshape(&out_shape);
        }
        let (s, out_shape) =
            self.storage()
                .matmul(self.layout(), other.storage(), other.layout())?;
        let a = self.clone();
        let b = other.clone();
        Ok(Tensor::from_op(
            s,
            Layout::contiguous(out_shape),
            "matmul",
            vec![self.clone(), other.clone()],
            move |g| {
                let ga = if a.requires_grad() {
                    Some(g.matmul(&b.t()?)?.sum_to_shape(a.shape())?)
                } else {
                    None
                };
                let gb = if b.requires_grad() {
                    Some(a.t()?.matmul(g)?.sum_to_shape(b.shape())?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    /// 1D dot product of two vectors.
    pub fn dot(&self, other: &Tensor) -> Result<Tensor> {
        if self.ndim() != 1 || other.ndim() != 1 {
            return Err(Error::Msg("dot requires 1D tensors".into()));
        }
        if let Some(v) = self.dot_f64_host(other)? {
            return Ok(v);
        }
        self.mul(other)?.sum()
    }

    /// Dot product of two host `f32` vectors carried out in `f64` (the products are not rounded to `f32` first); `None` when a
    /// gradient has to be recorded, the tensors are not contiguous host `f32`, or the lengths differ.
    fn dot_f64_host(&self, other: &Tensor) -> Result<Option<Tensor>> {
        use crate::backend::CpuStorage;
        let host_f32 = |t: &Tensor| t.dtype() == DType::F32 && t.device().is_cpu();
        let needs_grad = crate::tensor::is_grad_enabled() && (self.requires_grad() || other.requires_grad());
        if needs_grad || !host_f32(self) || !host_f32(other) || self.numel() != other.numel() {
            return Ok(None);
        }
        let (ga, gb) = (self.storage().cpu_ref()?, other.storage().cpu_ref()?);
        let (CpuStorage::F32(a), CpuStorage::F32(b)) = (&*ga, &*gb) else { return Ok(None) };
        let (Some(ra), Some(rb)) = (self.layout().contiguous_range_in(a.len()), other.layout().contiguous_range_in(b.len())) else { return Ok(None) };
        let v = crate::backend::cpu::dot_f64_of_f32(&a[ra], &b[rb]) as f32;
        Ok(Some(Tensor::from_slice(&[v], &[])?))
    }

    /// Outer product of two 1D vectors `[m]` and `[n]` -> `[m, n]`.
    pub fn outer(&self, other: &Tensor) -> Result<Tensor> {
        if self.ndim() != 1 || other.ndim() != 1 {
            return Err(Error::Msg("outer requires 1D tensors".into()));
        }
        self.unsqueeze(1)?.matmul(&other.unsqueeze(0)?)
    }

    /// Lower-triangular part of a matrix (or batch of matrices).
    pub fn tril(&self, diagonal: isize) -> Result<Tensor> {
        self.tri_mask(diagonal, true)
    }

    /// Upper-triangular part of a matrix (or batch of matrices).
    pub fn triu(&self, diagonal: isize) -> Result<Tensor> {
        self.tri_mask(diagonal, false)
    }

    /// `tril` / `triu` of a contiguous host `f32` / `f64` tensor as one pass that copies the kept part of every row and zeroes
    /// the rest (the mask tensor, the zeros and the `where` cost three full-size temporaries), or `None`.
    fn tri_mask_host(&self, diagonal: isize, lower: bool, r: usize, c: usize) -> Result<Option<Tensor>> {
        if !self.device().is_cpu() || r == 0 || c == 0 {
            return Ok(None);
        }
        // the kept column range of row `i`
        let keep = move |i: usize| -> std::ops::Range<usize> {
            if lower {
                0..((i as isize + diagonal + 1).clamp(0, c as isize) as usize)
            } else {
                ((i as isize + diagonal).clamp(0, c as isize) as usize)..c
            }
        };
        fn run<T: Copy + Default + Send + Sync + 'static>(src: &[T], r: usize, c: usize, keep: impl Fn(usize) -> std::ops::Range<usize> + Sync) -> Vec<T> {
            let mut out = crate::pool::take::<T>(src.len()).unwrap_or_else(|| vec![T::default(); src.len()]);
            let row = |k: usize, d: &mut [T]| {
                let s = &src[k * c..(k + 1) * c];
                let kr = keep(k % r);
                d[..kr.start].fill(T::default());
                d[kr.clone()].copy_from_slice(&s[kr.clone()]);
                d[kr.end..].fill(T::default());
            };
            use crate::rayon::prelude::*;
            if src.len() >= 1 << 15 {
                out.par_chunks_mut(c).enumerate().for_each(|(k, d)| row(k, d));
            } else {
                out.chunks_mut(c).enumerate().for_each(|(k, d)| row(k, d));
            }
            out
        }
        // (a view, such as the broadcast gradient of a `sum`, is read through a pooled scratch copy)
        let cpu = match self.dtype() {
            DType::F32 => match with_f32_any(self, |src| run(src, r, c, keep))? {
                Some(v) => CpuStorage::F32(v),
                None => return Ok(None),
            },
            DType::F64 => {
                let src = self.to_vec::<f64>()?;
                CpuStorage::F64(run(&src, r, c, keep))
            }
            _ => return Ok(None),
        };
        let layout = Layout::contiguous(self.shape().to_vec());
        Ok(Some(Tensor::from_op(Storage::new_cpu(cpu), layout, if lower { "tril" } else { "triu" }, vec![self.clone()], move |g| {
            Ok(vec![Some(g.tri_mask(diagonal, lower)?)])
        })))
    }

    fn tri_mask(&self, diagonal: isize, lower: bool) -> Result<Tensor> {
        if self.ndim() < 2 {
            return Err(Error::Msg("tril/triu requires rank >= 2".into()));
        }
        let r = self.shape()[self.ndim() - 2];
        let c = self.shape()[self.ndim() - 1];
        if let Some(t) = self.tri_mask_host(diagonal, lower, r, c)? {
            return Ok(t);
        }
        // CUDA: one kernel keeps the triangle (the host loop built an r x c mask and uploaded it on every call); the
        // gradient is the same triangle of the upstream gradient
        if self.device().is_cuda()
            && let Some(s) = self.storage().cuda_tri(self.layout(), r, c, diagonal, lower)?
        {
            return Ok(Tensor::from_op(
                s,
                Layout::contiguous(self.shape().to_vec()),
                if lower { "tril" } else { "triu" },
                vec![self.clone()],
                move |g| Ok(vec![Some(g.tri_mask(diagonal, lower)?)]),
            ));
        }
        let mut mask = Vec::with_capacity(r * c);
        for i in 0..r {
            for j in 0..c {
                let cond = if lower {
                    (j as isize) <= (i as isize) + diagonal
                } else {
                    (j as isize) >= (i as isize) + diagonal
                };
                mask.push(cond);
            }
        }
        let mask_t = Tensor::from_slice_on(&mask, &[r, c], &self.device())?;
        let zero = self.zeros_like()?;
        Tensor::where_cond(&mask_t, self, &zero)
    }

    /// Trace (sum of main diagonal) of a 2D matrix.
    pub fn trace(&self) -> Result<Tensor> {
        self.diagonal(0, 0, 1)?.sum()
    }

    // =========================================================================
    // 6. Concatenation, Stacking, Splitting, Padding & Repeat
    // =========================================================================

    /// Concatenates a slice of tensors along `axis`.
    /// Backward slices the upstream gradient along `axis` with zero-copy `narrow`!
    pub fn cat(tensors: &[Tensor], axis: isize) -> Result<Tensor> {
        let Some(first) = tensors.first() else {
            return Err(Error::Msg("cat: empty tensor list".into()));
        };
        let ndim = first.ndim();
        let ax = normalize_axis("cat", axis, ndim)?;
        let dtype = first.dtype();
        let device = first.device();

        let mut total_dim = 0usize;
        let mut sizes = Vec::with_capacity(tensors.len());
        for t in tensors {
            if t.dtype() != dtype {
                return Err(Error::Msg(format!(
                    "cat: all tensors must share one dtype, got {:?} and {:?}",
                    dtype,
                    t.dtype()
                )));
            }
            if t.device() != device {
                return Err(Error::DeviceMismatch {
                    op: "cat",
                    lhs: device.to_string(),
                    rhs: t.device().to_string(),
                });
            }
            if t.ndim() != ndim {
                return Err(Error::ShapeMismatch {
                    op: "cat",
                    expected: first.shape().to_vec(),
                    got: t.shape().to_vec(),
                });
            }
            for d in 0..ndim {
                if d != ax && t.shape()[d] != first.shape()[d] {
                    return Err(Error::ShapeMismatch {
                        op: "cat",
                        expected: first.shape().to_vec(),
                        got: t.shape().to_vec(),
                    });
                }
            }
            sizes.push(t.shape()[ax]);
            total_dim = total_dim
                .checked_add(t.shape()[ax])
                .ok_or_else(|| Error::Msg("cat: concatenated dim size overflows".into()))?;
        }

        let mut out_shape = first.shape().to_vec();
        out_shape[ax] = total_dim;
        // Refuse outputs that can never fit BEFORE the stitch macro reserves
        // outer*total_dim*inner below.
        crate::limits::check_elements("cat", &out_shape)?;

        let outer: usize = out_shape[..ax].iter().product();
        let inner: usize = out_shape[ax + 1..].iter().product();
        // Typed stitching: gather each input in the output dtype (exact per-element
        // casts when dtypes differ) and memcpy the chunks. The old code round-tripped
        // everything through f64, silently rounding large i64 values.
        macro_rules! stitch {
            ($variant:ident, $ty:ty) => {{ 'stitch: {
                // contiguous host inputs are read in place, and so are views laid out contiguously from the cat axis inward
                // (a `narrow` along it, as `roll` and slicing produce: each outer slab is one block of the base buffer);
                // other views and device tensors are gathered first
                let guards = tensors.iter().map(|t| t.storage().cpu_ref()).collect::<Result<Vec<_>>>()?;
                // the cat axis outermost and some input a strided view (the chunks of a split along an inner axis): each view
                // is copied straight into its own stretch of the output (gathering it first and then copying again was two passes)
                if outer == 1 && sizes.len() >= 2 && inner * total_dim > 0 {
                    let host = |g: &CpuStorage| -> bool { matches!(g, CpuStorage::$variant(_)) };
                    let strided = |t: &Tensor, g: &CpuStorage| -> bool { matches!(g, CpuStorage::$variant(v) if t.layout().contiguous_range_in(v.len()).is_none()) };
                    if guards.iter().all(|g| host(g)) && tensors.iter().zip(&guards).any(|(t, g)| strided(t, g)) {
                        let n = total_dim * inner;
                        let mut out_data: Vec<$ty> = crate::pool::take(n).unwrap_or_default();
                        if out_data.len() != n {
                            out_data = vec![Default::default(); n];
                        }
                        let mut at = 0;
                        let mut ok = true;
                        for (t, g) in tensors.iter().zip(&guards) {
                            let CpuStorage::$variant(v) = &**g else { unreachable!() };
                            let dst = &mut out_data[at..at + t.numel()];
                            match t.layout().contiguous_range_in(v.len()) {
                                Some(r) => dst.copy_from_slice(&v[r]),
                                None => {
                                    if !crate::backend::cpu::strided_map_into(v, t.layout(), |x| x, dst) {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            at += t.numel();
                        }
                        if ok {
                            drop(guards);
                            break 'stitch CpuStorage::$variant(out_data);
                        }
                    }
                }
                let vecs: Vec<(std::borrow::Cow<'_, [$ty]>, Option<Vec<usize>>)> = tensors
                    .iter()
                    .zip(&guards)
                    .map(|(t, g)| {
                        if let CpuStorage::$variant(v) = &**g {
                            if let Some(r) = t.layout().contiguous_range_in(v.len()) {
                                return Ok((std::borrow::Cow::Borrowed(&v[r]), None));
                            }
                            if let Some(starts) = slab_starts(t.layout(), ax, v.len()) {
                                return Ok((std::borrow::Cow::Borrowed(&v[..]), Some(starts)));
                            }
                        }
                        let t = if t.dtype() == dtype { t.clone() } else { t.to_dtype(dtype)? };
                        Ok((std::borrow::Cow::Owned(t.to_vec::<$ty>()?), None))
                    })
                    .collect::<Result<_>>()?;
                // input `t_idx`'s slab for outer index `o` (`chunk` elements)
                let slab = |t_idx: usize, o: usize, chunk: usize| -> &[$ty] {
                    let (data, starts) = &vecs[t_idx];
                    let s = starts.as_ref().map_or(o * chunk, |st| st[o]);
                    &data[s..s + chunk]
                };
                let n = outer * total_dim * inner;
                let mut out_data: Vec<$ty> = crate::pool::take(n).unwrap_or_default();
                const PIECE: usize = 64 * 1024;
                let row = (total_dim * inner).max(1); // an empty result has no chunks, not chunks of size 0
                // short rows cost a few ns per element, not a memcpy's fraction of one: threads from 32K elements
                #[cfg(feature = "rayon")]
                let parallel = n * std::mem::size_of::<$ty>() >= (1 << 20) || (row < 64 && n >= 1 << 15);
                #[cfg(not(feature = "rayon"))]
                let parallel = false;
                if out_data.len() != n && row <= PIECE {
                    // a fresh buffer, filled with any input value so it can be written by row blocks below (n > 0, so some
                    // input has a non-empty slab)
                    let fill = (0..sizes.len()).find(|&t| sizes[t] * inner > 0).map(|t| slab(t, 0, sizes[t] * inner)[0]);
                    if let Some(fill) = fill {
                        out_data.resize(n, fill);
                    }
                }
                if out_data.len() == n {
                    if row <= PIECE {
                        // short output rows (a `stack` along the last dimension copies one element per input and row):
                        // blocks of whole rows, each a contiguous range of the output filled by the plain loop. One piece
                        // per source chunk, below, made a 64 x 4096 `stack(dim=-1)` 100x the reference's time.
                        let rows_per = (8192 / row.max(1)).max(1);
                        // one input at a time down the block's rows (its column `off..off + chunk` of every row)
                        let fill_rows = |bi: usize, dst: &mut [$ty]| {
                            let (o0, nrows) = (bi * rows_per, dst.len() / row);
                            let mut off = 0;
                            for (t_idx, &sz) in sizes.iter().enumerate() {
                                let chunk = sz * inner;
                                if chunk == 0 {
                                    continue;
                                }
                                let (data, starts) = &vecs[t_idx];
                                match starts {
                                    None if chunk == 1 => {
                                        for (d, &s) in dst[off..].iter_mut().step_by(row).zip(&data[o0..o0 + nrows]) {
                                            *d = s;
                                        }
                                    }
                                    None => {
                                        for (d, s) in dst.chunks_mut(row).zip(data[o0 * chunk..(o0 + nrows) * chunk].chunks(chunk)) {
                                            d[off..off + chunk].copy_from_slice(s);
                                        }
                                    }
                                    Some(st) => {
                                        for (d, &s) in dst.chunks_mut(row).zip(&st[o0..o0 + nrows]) {
                                            d[off..off + chunk].copy_from_slice(&data[s..s + chunk]);
                                        }
                                    }
                                }
                                off += chunk;
                            }
                        };
                        if parallel {
                            crate::hot::for_chunks_mut(&mut out_data[..], rows_per * row, fill_rows);
                        } else {
                            out_data.chunks_mut(rows_per * row).enumerate().for_each(|(bi, dst)| fill_rows(bi, dst));
                        }
                    } else if parallel {
                        // big concatenations copy in parallel: cut the output into disjoint pieces, one per source chunk (large
                        // chunks are split further), and let the pieces fill themselves
                        #[cfg(feature = "rayon")]
                        {
                            let mut pieces: Vec<(&mut [$ty], &[$ty])> = Vec::new();
                            let mut rest: &mut [$ty] = &mut out_data[..];
                            for o in 0..outer {
                                for (t_idx, &sz) in sizes.iter().enumerate() {
                                    let chunk = sz * inner;
                                    let mut src: &[$ty] = slab(t_idx, o, chunk);
                                    while !src.is_empty() {
                                        // 16K-element pieces: 64K ones left a 1 MB `cat(dim=0)` on 4 of 16 threads (1.8x the reference)
                                        let take = src.len().min(PIECE / 4);
                                        let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
                                        pieces.push((head, &src[..take]));
                                        rest = tail;
                                        src = &src[take..];
                                    }
                                }
                            }
                            crate::hot::for_each_mut(&mut pieces, |_, (dst, src)| dst.copy_from_slice(src));
                        }
                    } else {
                        let mut at = 0;
                        for o in 0..outer {
                            for (t_idx, &sz) in sizes.iter().enumerate() {
                                let chunk = sz * inner;
                                out_data[at..at + chunk].copy_from_slice(slab(t_idx, o, chunk));
                                at += chunk;
                            }
                        }
                    }
                } else {
                    out_data.clear();
                    out_data.reserve(n);
                    for o in 0..outer {
                        for (t_idx, &sz) in sizes.iter().enumerate() {
                            let chunk = sz * inner;
                            out_data.extend_from_slice(slab(t_idx, o, chunk));
                        }
                    }
                }
                // gathered copies go back to the pool for the next gather (a fresh 1 MB buffer per call, faulted in page by page,
                // made `cat` of four strided chunks 17x the time of the same `cat` of contiguous ones)
                for (data, _) in vecs {
                    if let std::borrow::Cow::Owned(v) = data {
                        crate::pool::give_typed(v);
                    }
                }
                drop(guards);
                CpuStorage::$variant(out_data)
            } }};
        }
        let gpu_cat = {
            let parts: Vec<(&Storage, &Layout)> = tensors.iter().map(|t| (t.storage(), t.layout())).collect();
            Storage::cuda_cat(&parts, ax, &out_shape)?
        };
        let cpu = if gpu_cat.is_some() {
            CpuStorage::U8(Vec::new()) // unused: the device result below replaces it
        } else {
            match dtype {
            DType::Bool => stitch!(Bool, bool),
            DType::U8 => stitch!(U8, u8),
            DType::I8 => stitch!(I8, i8),
            DType::I16 => stitch!(I16, i16),
            DType::U16 => stitch!(U16, u16),
            DType::U32 => stitch!(U32, u32),
            DType::U64 => stitch!(U64, u64),
            DType::I32 => stitch!(I32, i32),
            DType::I64 => stitch!(I64, i64),
            DType::F16 => stitch!(F16, f16),
            DType::BF16 => stitch!(BF16, bf16),
            DType::F8E4M3 => stitch!(F8E4M3, f8e4m3),
            DType::F8E5M2 => stitch!(F8E5M2, f8e5m2),
            DType::F32 => stitch!(F32, f32),
            DType::F64 => stitch!(F64, f64),
            DType::C64 => {
                let vecs: Vec<Vec<[f32; 2]>> = tensors
                    .iter()
                    .map(|t| t.to_c64_vec())
                    .collect::<Result<_>>()?;
                let n = outer * total_dim * inner;
                let mut out_data = Vec::with_capacity(n);
                for o in 0..outer {
                    for (t_idx, &sz) in sizes.iter().enumerate() {
                        let chunk = sz * inner;
                        out_data.extend_from_slice(&vecs[t_idx][o * chunk..(o + 1) * chunk]);
                    }
                }
                CpuStorage::C64(out_data)
            }
            DType::C128 => {
                let vecs: Vec<Vec<[f64; 2]>> = tensors
                    .iter()
                    .map(|t| t.to_c128_vec())
                    .collect::<Result<_>>()?;
                let n = outer * total_dim * inner;
                let mut out_data = Vec::with_capacity(n);
                for o in 0..outer {
                    for (t_idx, &sz) in sizes.iter().enumerate() {
                        let chunk = sz * inner;
                        out_data.extend_from_slice(&vecs[t_idx][o * chunk..(o + 1) * chunk]);
                    }
                }
                CpuStorage::C128(out_data)
            }
            }
        };
        let storage = match gpu_cat {
            Some(s) => s,
            None => Storage::new_cpu(cpu).to_device(&Layout::contiguous(out_shape.clone()), &device)?,
        };

        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(out_shape),
            "cat",
            tensors.to_vec(),
            move |g| {
                let mut grads = Vec::with_capacity(sizes.len());
                let mut offset = 0usize;
                for &sz in &sizes {
                    grads.push(Some(g.narrow(ax as isize, offset, sz)?));
                    offset += sz;
                }
                Ok(grads)
            },
        ))
    }

    /// Stacks tensors along a new dimension `axis`.
    pub fn stack(tensors: &[Tensor], axis: isize) -> Result<Tensor> {
        let Some(first) = tensors.first() else {
            return Err(Error::Msg("stack: empty tensor list".into()));
        };
        let ax = normalize_insert_axis("stack", axis, first.ndim())?;
        let unsqueezed: Vec<Tensor> = tensors
            .iter()
            .map(|t| t.unsqueeze(ax as isize))
            .collect::<Result<_>>()?;
        Self::cat(&unsqueezed, ax as isize)
    }

    /// Splits tensor into chunks of size `split_size` along `axis` (zero-copy views).
    pub fn split(&self, split_size: usize, axis: isize) -> Result<Vec<Tensor>> {
        if split_size == 0 {
            return Err(Error::Msg("split: split_size must be positive".into()));
        }
        let ax = normalize_axis("split", axis, self.ndim())?;
        let dim = self.shape()[ax];
        if dim == 0 {
            // reference behaviour: splitting an empty dim yields one empty view.
            return Ok(vec![self.narrow(ax as isize, 0, 0)?]);
        }
        // Cap the fan-out up front (same rationale as unbind): a Vec of fat
        // Tensor handles over a huge dim would OOM-abort while growing.
        crate::limits::check_repeats("split", dim.div_ceil(split_size))?;
        let mut out = Vec::new();
        let mut start = 0;
        while start < dim {
            let len = (dim - start).min(split_size);
            out.push(self.narrow(ax as isize, start, len)?);
            start += len;
        }
        Ok(out)
    }

    /// Splits tensor into chunks along `axis` according to `split_sizes`.
    pub fn split_with_sizes(&self, split_sizes: &[usize], axis: isize) -> Result<Vec<Tensor>> {
        let ax = normalize_axis("split_with_sizes", axis, self.ndim())?;
        let dim = self.shape()[ax];
        let total: usize = split_sizes.iter().sum();
        if total != dim {
            return Err(Error::Msg(format!(
                "split_with_sizes: sum of split sizes ({total}) must match dim size ({dim})"
            )));
        }
        let mut out = Vec::with_capacity(split_sizes.len());
        let mut start = 0;
        for &sz in split_sizes {
            out.push(self.narrow(ax as isize, start, sz)?);
            start += sz;
        }
        Ok(out)
    }

    /// Splits tensor into `chunks` parts along `axis` (zero-copy views).
    pub fn chunk(&self, chunks: usize, axis: isize) -> Result<Vec<Tensor>> {
        if chunks == 0 {
            return Err(Error::Msg("chunk: chunks must be positive".into()));
        }
        let ax = normalize_axis("chunk", axis, self.ndim())?;
        let dim = self.shape()[ax];
        if dim == 0 {
            // reference behaviour: chunking an empty dim yields `chunks` empty views.
            crate::limits::check_repeats("chunk", chunks)?;
            let mut out = Vec::with_capacity(chunks);
            for _ in 0..chunks {
                out.push(self.narrow(ax as isize, 0, 0)?);
            }
            return Ok(out);
        }
        let split_size = dim.div_ceil(chunks);
        self.split(split_size, ax as isize)
    }

    /// Repeats tensor along each dimension according to `repeats`.
    /// A zero repeat yields an empty (length-0) dimension like `repeat`
    /// (differentiable: the backward scatters nothing, so the input gets zeros).
    pub fn repeat(&self, repeats: &[usize]) -> Result<Tensor> {
        if repeats.len() != self.ndim() {
            return Err(Error::Msg(
                "repeat: repeats rank must match tensor ndim".into(),
            ));
        }
        // Refuse absurd work up front: cloning `rep` Arcs must not hang/abort.
        let mut out_shape = Vec::with_capacity(self.ndim());
        for (ax, (&d, &rep)) in self.shape().iter().zip(repeats.iter()).enumerate() {
            out_shape.push(d.checked_mul(rep).ok_or_else(|| {
                Error::Msg(format!("repeat: output dim {ax} ({d} x {rep}) overflows"))
            })?);
        }
        crate::limits::check_elements("repeat", &out_shape)?;
        // host data: a direct row copy, and a direct sum for the gradient (the composed form below summed over alternating axes:
        // 4x the reference's time both ways)
        if let Some(out) = host_repeat(self, repeats, &out_shape)? {
            return Ok(out);
        }
        // every count positive and no empty axis: one broadcast copy (`[1, n0, 1, n1] -> [r0, n0, r1, n1] -> out`), whose gradient
        // is the sum over the repeat axes (the doubling concatenations below scattered every slice's gradient into a full-size
        // zero tensor: 7x the reference's backward)
        if repeats.iter().all(|&r| r >= 1) && self.shape().iter().all(|&d| d >= 1) && self.numel() > 0 {
            let (mut mid, mut big) = (Vec::with_capacity(2 * self.ndim()), Vec::with_capacity(2 * self.ndim()));
            for (&d, &r) in self.shape().iter().zip(repeats) {
                mid.extend([1, d]);
                big.extend([r, d]);
            }
            let out = self.reshape(&mid)?.broadcast_to(&big)?.reshape(&out_shape)?;
            // a buffer of its own, as the reference: where only length-1 axes repeat, the reshape is a view of the input, and
            // writing to the result changed the input
            if !out.storage().ptr_eq(self.storage()) {
                return Ok(out);
            }
            let storage = out.storage().to_contiguous(out.layout())?;
            return Ok(Tensor::from_op(storage, Layout::contiguous(out_shape), "repeat", vec![out], |g| Ok(vec![Some(g.clone())])));
        }
        let mut cur = self.clone();
        for (ax, &rep) in repeats.iter().enumerate() {
            if rep == 1 {
                continue;
            }
            if rep == 0 {
                cur = cur.narrow(ax as isize, 0, 0)?;
                continue;
            }
            // An empty axis stays empty under any repeat count: skip this axis
            // (rep can be astronomic while 0*rep still passes the check above).
            if cur.shape()[ax] == 0 {
                continue;
            }
            // Double-and-add: a Vec of `rep` handles would OOM-abort on large
            // but legal repeats (rep handles x ~100 B >> the output itself),
            // and spin forever when another axis is empty. Every intermediate
            // cat is bounded by the already-checked final `out_shape`.
            let mut acc: Option<Tensor> = None;
            let mut base = cur.clone();
            let mut n = rep;
            while n > 0 {
                if (n & 1) == 1 {
                    acc = Some(match acc {
                        None => base.clone(),
                        Some(a) => Tensor::cat(&[a, base.clone()], ax as isize)?,
                    });
                }
                n >>= 1;
                if n > 0 {
                    base = Tensor::cat(&[base.clone(), base], ax as isize)?;
                }
            }
            cur = acc.unwrap_or(cur);
        }
        Ok(cur)
    }

    /// Pads tensor with `constant_value` according to `pads: &[(before_0, after_0), ...]`.
    /// Uses [`Tensor::view_scatter`] so it is automatically differentiable to any order!
    pub fn pad(&self, pads: &[(usize, usize)], constant_value: f64) -> Result<Tensor> {
        if pads.len() != self.ndim() {
            return Err(Error::Msg("pad: pads length must equal tensor ndim".into()));
        }
        let mut padded_shape = Vec::with_capacity(self.ndim());
        let mut dim_maps = Vec::with_capacity(self.ndim());
        for (i, (&d, &(before, after))) in self.shape().iter().zip(pads).enumerate() {
            let total = before
                .checked_add(d)
                .and_then(|s| s.checked_add(after))
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "pad: padded dim {i} ({before} + {d} + {after}) overflows"
                    ))
                })?;
            padded_shape.push(total);
            dim_maps.push(DimMap::Sliced {
                out_dim: i,
                start: isize::try_from(before).map_err(|_| {
                    Error::Msg(format!("pad: pad-before {before} exceeds isize::MAX"))
                })?,
                step: 1,
            });
        }
        let spec = ViewSpec {
            src_shape: padded_shape.clone(),
            dst_shape: self.shape().to_vec(),
            dim_maps,
        };
        let scattered = self.view_scatter(spec.clone())?;
        if constant_value == 0.0 {
            Ok(scattered)
        } else {
            // Fill padded cells via an equality mask (works on every dtype,
            // including bool, where arithmetic negation is unsupported).
            let ones = self.ones_like()?.view_scatter(spec)?;
            let is_pad = ones.eq_tensor(&ones.zeros_like()?)?;
            let fill = scattered.full_like(constant_value)?;
            Tensor::where_cond(&is_pad, &fill, &scattered)
        }
    }

    // =========================================================================
    // 7. Indexing, Gather, Scatter, Cumsum, Sort & TopK
    // =========================================================================

    /// For each bag of consecutive rows of this `[rows, dim]` tensor, bag `b` being rows `bounds[b]..bounds[b + 1]`, the first row
    /// with the largest value (or with a NaN) in every column: `[bags, dim]` int64 for [`Tensor::gather`], 0 for an empty bag.
    pub fn bag_argmax(&self, bounds: &[usize]) -> Result<Tensor> {
        let &[rows, dim] = self.shape() else {
            return Err(Error::Msg("bag_argmax: expected a [rows, dim] tensor".into()));
        };
        if bounds.windows(2).any(|w| w[0] > w[1]) || bounds.last().is_some_and(|&e| e > rows) || rows > i32::MAX as usize {
            return Err(Error::Msg("bag_argmax: bounds must be non-decreasing and stay within the rows".into()));
        }
        fn run<T: Copy + PartialOrd + Send + Sync + Default>(v: &[T], dim: usize, bounds: &[usize]) -> Vec<i64> {
            let mut out = vec![0i64; bounds.len().saturating_sub(1) * dim];
            let bag = |b: usize, out: &mut [i64]| {
                let (from, to) = (bounds[b], bounds[b + 1]);
                if from == to {
                    return;
                }
                let mut best = v[from * dim..(from + 1) * dim].to_vec();
                let mut arg = vec![from as i32; dim];
                for r in from + 1..to {
                    for ((b, a), &x) in best.iter_mut().zip(&mut arg).zip(&v[r * dim..(r + 1) * dim]) {
                        #[allow(clippy::eq_op)]
                        let take = (x > *b) | ((x != x) & (*b == *b));
                        *b = if take { x } else { *b };
                        *a = if take { r as i32 } else { *a };
                    }
                }
                out.iter_mut().zip(arg).for_each(|(o, a)| *o = i64::from(a));
            };
            if v.len() >= 1 << 15 {
                crate::hot::for_chunks_mut(&mut out, dim, bag);
            } else {
                out.chunks_mut(dim).enumerate().for_each(|(b, o)| bag(b, o));
            }
            out
        }
        let shape = [bounds.len().saturating_sub(1), dim];
        if dim == 0 {
            return Tensor::zeros(&shape, DType::I64, &self.device());
        }
        let arg = match with_f32_any(self, |v| run(v, dim, bounds))? {
            Some(arg) => arg,
            None => run(&self.to_vec::<f64>()?, dim, bounds),
        };
        Tensor::from_slice_on(&arg, &shape, &self.device())
    }

    /// Selects slices along `axis` at 1D integer `indices`.
    /// Backward uses [`Tensor::index_add`] so higher-order derivatives work cleanly!
    pub fn index_select(&self, axis: isize, indices: &Tensor) -> Result<Tensor> {
        if indices.ndim() != 1 {
            return Err(Error::Msg("index_select requires a 1D index tensor".into()));
        }
        let ax = normalize_axis("index_select", axis, self.ndim())?;
        // a strided host source read in large part (a transposed matrix): copied out once, then the contiguous row gather
        if self.device().is_cpu()
            && self.numel() >= 65536
            && indices.numel() * 4 >= self.shape()[ax]
            && self.layout().contiguous_range_in(self.storage().len()).is_none()
        {
            return self.contiguous()?.index_select(axis, indices);
        }

        let mut out_shape = self.shape().to_vec();
        out_shape[ax] = indices.numel();
        // Refuse outputs that can never fit BEFORE reserving: outer*idx*inner
        // (each factor from a validated tensor) can exceed isize::MAX bytes.
        crate::limits::check_elements("index_select", &out_shape)?;
        let storage = match self.storage().cuda_index_select_dev(self.layout(), ax, indices.storage(), indices.layout())? {
            Some(s) => s,
            None => {
                // contiguous host int64 indices in another buffer are read in place (the copy cost as much as the gather)
                let borrowed = if indices.device().is_cpu() && !indices.storage().ptr_eq(self.storage()) {
                    let g = indices.storage().cpu_ref()?;
                    match &*g {
                        CpuStorage::I64(v) => match indices.layout().contiguous_range_in(v.len()) {
                            Some(r) => Some(self.storage().index_select_vals(self.layout(), ax, &v[r])?),
                            None => None,
                        },
                        _ => None,
                    }
                } else {
                    None
                };
                match borrowed {
                    Some(s) => s,
                    None => {
                        let idx_vec = indices.to_vec::<i64>()?;
                        self.storage().index_select_vals(self.layout(), ax, &idx_vec)?
                    }
                }
            }
        };

        let src_shape = self.shape().to_vec();
        let idx_clone = indices.clone();
        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(out_shape),
            "index_select",
            vec![self.clone()],
            move |g| {
                // plain backward on the CPU: accumulate straight into a fresh zero buffer (no zero tensor + copy)
                if !crate::tensor::is_grad_enabled() && g.device().is_cpu() && !g.dtype().is_complex() && !g.requires_grad() {
                    let dst_layout = Layout::contiguous(src_shape.clone());
                    let iview = IndexView::new(&idx_clone)?;
                    let out = {
                        let gs = g.storage();
                        let cpu = gs.cpu_ref()?;
                        crate::backend::cpu::CpuStorage::index_add_into_zeros(&cpu, &dst_layout, g.layout(), ax, iview.as_slice())?
                    };
                    return Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(out), dst_layout))]);
                }
                let z = Tensor::zeros(&src_shape, g.dtype(), &g.device())?;
                Ok(vec![Some(z.index_add(ax as isize, &idx_clone, g)?)])
            },
        ))
    }

    /// Out-of-place `index_add`: adds `source` into `self` along `axis` at 1D `indices`.
    /// Negative indices wrap (the reference library rejects them here: deliberate); integer adds wrap.
    pub fn index_add(&self, axis: isize, indices: &Tensor, source: &Tensor) -> Result<Tensor> {
        if indices.ndim() != 1 {
            return Err(Error::Msg("index_add requires a 1D index tensor".into()));
        }
        let ax = normalize_axis("index_add", axis, self.ndim())?;

        // `source` must match `self` on every axis except `axis`, where it
        // must hold one slice per index (the reference library index_add_ semantics).
        let mut expected_src = self.shape().to_vec();
        expected_src[ax] = indices.numel();
        if source.shape() != expected_src.as_slice() {
            return Err(Error::ShapeMismatch {
                op: "index_add",
                expected: expected_src,
                got: source.shape().to_vec(),
            });
        }

        let shape = self.shape().to_vec();
        let storage = match self.storage().cuda_index_add_dev(self.layout(), source.storage(), source.layout(), indices.storage(), indices.layout(), ax)? {
            Some(s) => s,
            None => {
                let idx_vec = indices.to_vec::<i64>()?;
                match self.storage().cuda_index_add(self.layout(), source.storage(), source.layout(), ax, &idx_vec)? {
                    Some(s) => s,
                    None => {
                        let cpu = self.storage().cpu_ref()?.index_add_vals(self.layout(), &*source.storage().cpu_ref()?, source.layout(), ax, &idx_vec)?;
                        Storage::new_cpu(cpu).to_device(&Layout::contiguous(shape.clone()), &self.device())?
                    }
                }
            }
        };

        let (ra, rb) = (self.requires_grad(), source.requires_grad());
        let idx_clone = indices.clone();
        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(shape),
            "index_add",
            vec![self.clone(), source.clone()],
            move |g| {
                let ga = if ra { Some(g.clone()) } else { None };
                let gb = if rb {
                    Some(g.index_select(ax as isize, &idx_clone)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    /// Gathers values along `axis` using an index tensor of the same rank as `self`.
    /// Negative indices wrap (the reference library rejects them here: deliberate).
    pub fn gather(&self, axis: isize, index: &Tensor) -> Result<Tensor> {
        let ax = normalize_axis("gather", axis, self.ndim())?;
        if index.ndim() != self.ndim() {
            return Err(Error::Msg(
                "gather: index rank must equal input rank".into(),
            ));
        }
        for d in 0..self.ndim() {
            if d != ax && index.shape()[d] > self.shape()[d] {
                return Err(Error::ShapeMismatch {
                    op: "gather",
                    expected: self.shape().to_vec(),
                    got: index.shape().to_vec(),
                });
            }
        }
        // a strided host source read in large part (a transposed matrix): copied out once, then the contiguous gather
        if self.device().is_cpu()
            && self.numel() >= 65536
            && index.numel() * 16 >= self.numel()
            && self.layout().contiguous_range_in(self.storage().len()).is_none()
        {
            return self.contiguous()?.gather(axis, index);
        }
        let idx_shape = index.shape().to_vec();
        let storage = match self.storage().cuda_gather_dev(self.layout(), ax, index.storage(), index.layout())? {
            Some(s) => s,
            None => {
                let idx_view = IndexView::new(index)?;
                let idx = idx_view.as_slice();
                match self.storage().cuda_gather(self.layout(), ax, &idx_shape, idx)? {
                    Some(s) => s,
                    None => {
                        let cpu = self.storage().cpu_ref()?.gather_vals(self.layout(), ax, &idx_shape, idx)?;
                        Storage::new_cpu(cpu).to_device(&Layout::contiguous(idx_shape.clone()), &self.device())?
                    }
                }
            }
        };
        let src_shape = self.shape().to_vec();
        let idx_clone = index.clone();
        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(idx_shape),
            "gather",
            vec![self.clone()],
            move |g| {
                // plain backward of a 2-D float32 host gather along the last axis (max pooling's values, row-wise picks):
                // each row adds its gradients at its indices into its own output row, rows in parallel (the zero tensor
                // + general scatter_add took ~6x the reference's max_pool2d backward)
                if ax == 1 && src_shape.len() == 2 && !crate::tensor::is_grad_enabled() && g.device().is_cpu()
                    && g.dtype() == DType::F32 && !g.requires_grad() && idx_clone.shape() == g.shape()
                {
                    let (rows, cols) = (src_shape[0], src_shape[1]);
                    let k = g.shape()[1];
                    let gc = g.contiguous()?;
                    let iview = IndexView::new(&idx_clone)?;
                    let iv = iview.as_slice();
                    let done = with_f32_host(&gc, |gv| -> Option<Tensor> {
                    let in_range = |c: &[i64]| c.iter().all(|&i| i >= 0 && (i as usize) < cols);
                    #[cfg(feature = "rayon")]
                    let ok = {
                        use rayon::prelude::*;
                        if iv.len() >= 1 << 16 { iv.par_chunks(1 << 14).all(in_range) } else { in_range(iv) }
                    };
                    #[cfg(not(feature = "rayon"))]
                    let ok = in_range(iv);
                    if !ok {
                        return None;
                    }
                        let mut out = crate::pool::take_f32(rows * cols).unwrap_or_else(|| vec![0.0; rows * cols]);
                        let row = |(r, dst): (usize, &mut [f32])| {
                            dst.fill(0.0);
                            for (&i, &v) in iv[r * k..(r + 1) * k].iter().zip(&gv[r * k..(r + 1) * k]) {
                                dst[i as usize] += v;
                            }
                        };
                        if cols > 0 {
                            #[cfg(feature = "rayon")]
                            {
                                use rayon::prelude::*;
                                if rows * cols >= 1 << 16 {
                                    // a few rows per task: one task per short row cost more in scheduling than the adds
                                    let min_rows = ((1usize << 14) / cols.max(1)).max(1);
                                    out.par_chunks_mut(cols).enumerate().with_min_len(min_rows).for_each(row);
                                } else {
                                    out.chunks_mut(cols).enumerate().for_each(row);
                                }
                            }
                            #[cfg(not(feature = "rayon"))]
                            out.chunks_mut(cols).enumerate().for_each(row);
                        }
                        Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(src_shape.clone())))
                    })?;
                    if let Some(Some(gx)) = done {
                        return Ok(vec![Some(gx)]);
                    }
                }
                let z = Tensor::zeros(&src_shape, g.dtype(), &g.device())?;
                Ok(vec![Some(z.scatter_add(ax as isize, &idx_clone, g)?)])
            },
        ))
    }

    /// Out-of-place `scatter_add`: adds `src` into `self` along `axis` at `index`.
    /// Negative indices wrap (the reference library rejects them here: deliberate); integer adds wrap.
    pub fn scatter_add(&self, axis: isize, index: &Tensor, src: &Tensor) -> Result<Tensor> {
        let ax = normalize_axis("scatter_add", axis, self.ndim())?;
        if index.ndim() != self.ndim() {
            return Err(Error::Msg(
                "scatter_add: index rank must equal input rank".into(),
            ));
        }
        if src.shape() != index.shape() {
            return Err(Error::ShapeMismatch {
                op: "scatter_add",
                expected: index.shape().to_vec(),
                got: src.shape().to_vec(),
            });
        }
        for d in 0..self.ndim() {
            if d != ax && index.shape()[d] > self.shape()[d] {
                return Err(Error::ShapeMismatch {
                    op: "scatter_add",
                    expected: self.shape().to_vec(),
                    got: index.shape().to_vec(),
                });
            }
        }
        let idx_shape = index.shape().to_vec();
        let shape = self.shape().to_vec();
        let storage = match self.storage().cuda_scatter_dev(self.layout(), src.storage(), src.layout(), index.storage(), index.layout(), ax, true)? {
            Some(s) => s,
            None => {
                let idx_view = IndexView::new(index)?;
                let idx = idx_view.as_slice();
                match self.storage().cuda_scatter(self.layout(), src.storage(), src.layout(), &idx_shape, ax, idx, true)? {
                    Some(s) => s,
                    None => {
                        let cpu = self.storage().cpu_ref()?.scatter_add_vals(self.layout(), &*src.storage().cpu_ref()?, src.layout(), &idx_shape, ax, idx)?;
                        Storage::new_cpu(cpu).to_device(&Layout::contiguous(shape.clone()), &self.device())?
                    }
                }
            }
        };
        let (ra, rb) = (self.requires_grad(), src.requires_grad());
        let idx_clone = index.clone();
        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(shape),
            "scatter_add",
            vec![self.clone(), src.clone()],
            move |g| {
                let ga = if ra { Some(g.clone()) } else { None };
                let gb = if rb {
                    Some(g.gather(ax as isize, &idx_clone)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    /// Out-of-place `scatter` of `src` into `self` along `axis`.
    /// Same-rank `index`/`src`; duplicates resolve last-write-wins; negative
    /// indices wrap (same pinned divergence as `gather`/`scatter_add`).
    /// Differentiable: base grads zero at scattered positions, src gathers grad.
    pub fn scatter(&self, axis: isize, index: &Tensor, src: &Tensor) -> Result<Tensor> {
        let ax = normalize_axis("scatter", axis, self.ndim())?;
        if index.ndim() != self.ndim() {
            return Err(Error::Msg(
                "scatter: index rank must equal input rank".into(),
            ));
        }
        if src.shape() != index.shape() {
            return Err(Error::ShapeMismatch {
                op: "scatter",
                expected: index.shape().to_vec(),
                got: src.shape().to_vec(),
            });
        }
        for d in 0..self.ndim() {
            if d != ax && index.shape()[d] > self.shape()[d] {
                return Err(Error::ShapeMismatch {
                    op: "scatter",
                    expected: self.shape().to_vec(),
                    got: index.shape().to_vec(),
                });
            }
        }
        let idx_shape = index.shape().to_vec();
        let shape = self.shape().to_vec();
        let storage = match self.storage().cuda_scatter_dev(self.layout(), src.storage(), src.layout(), index.storage(), index.layout(), ax, false)? {
            Some(s) => s,
            None => {
                let idx_view = IndexView::new(index)?;
                let idx = idx_view.as_slice();
                match self.storage().cuda_scatter(self.layout(), src.storage(), src.layout(), &idx_shape, ax, idx, false)? {
                    Some(s) => s,
                    None => {
                        let cpu = self.storage().cpu_ref()?.scatter_vals(self.layout(), &*src.storage().cpu_ref()?, src.layout(), &idx_shape, ax, idx)?;
                        Storage::new_cpu(cpu).to_device(&Layout::contiguous(shape.clone()), &self.device())?
                    }
                }
            }
        };
        let (ra, rb) = (self.requires_grad(), src.requires_grad());
        let idx_clone = index.clone();
        let idx_shape_clone = idx_shape.clone();
        let dev = self.device();
        let dt = self.dtype();
        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(shape),
            "scatter",
            vec![self.clone(), src.clone()],
            move |g| {
                let ga = if ra {
                    let zeros = Tensor::zeros(&idx_shape_clone, dt, &dev)?;
                    Some(g.scatter(ax as isize, &idx_clone, &zeros)?)
                } else {
                    None
                };
                let gb = if rb {
                    Some(g.gather(ax as isize, &idx_clone)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    /// Gathers the last `maps.len()` dims of `self` through one index map per dim (outermost first; `-1` reads the
    /// constant `value`), with a scatter-add backward: every `pad` mode (constant, reflect, replicate, circular) is such a
    /// gather. Contiguous host `f32` / `f64` only (`None` otherwise); planes run in parallel.
    pub fn gather_trailing(&self, maps: &[Vec<i64>], value: f64) -> Result<Option<Tensor>> {
        let k = maps.len();
        let nd = self.ndim();
        if k == 0 || k > nd || !self.device().is_cpu() || !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Ok(None);
        }
        let in_dims: Vec<usize> = self.shape()[nd - k..].to_vec();
        for (m, &n) in maps.iter().zip(&in_dims) {
            if m.iter().any(|&i| i < -1 || i >= n as i64) {
                return Err(Error::Msg("gather_trailing: an index map entry is out of range".into()));
            }
        }
        let out_dims: Vec<usize> = maps.iter().map(Vec::len).collect();
        let lead: usize = self.shape()[..nd - k].iter().product();
        let in_plane: usize = in_dims.iter().product();
        let out_plane: usize = out_dims.iter().product();
        let last = out_dims[k - 1];
        let rows = out_plane.checked_div(last).unwrap_or(0);
        // input offset of every output row (None when an outer map reads the constant)
        let mut in_strides = vec![1usize; k];
        for d in (0..k.saturating_sub(1)).rev() {
            in_strides[d] = in_strides[d + 1] * in_dims[d + 1];
        }
        let row_base: Vec<Option<usize>> = (0..rows)
            .map(|r| {
                let (mut rem, mut off) = (r, 0usize);
                for d in (0..k - 1).rev() {
                    let c = rem % out_dims[d];
                    rem /= out_dims[d];
                    let s = maps[d][c];
                    if s < 0 {
                        return None;
                    }
                    off += s as usize * in_strides[d];
                }
                Some(off)
            })
            .collect();
        let lmap = std::sync::Arc::new(maps[k - 1].clone());
        let row_base = std::sync::Arc::new(row_base);
        #[allow(clippy::too_many_arguments)]
        fn fwd<T: Copy + Send + Sync + Default + 'static>(
            src: &[T], lead: usize, in_plane: usize, out_plane: usize, last: usize, rb: &[Option<usize>], lmap: &[i64], v: T,
        ) -> Vec<T> {
            let mut out = crate::pool::take::<T>(lead * out_plane).unwrap_or_else(|| vec![T::default(); lead * out_plane]);
            if out_plane == 0 {
                return out;
            }
            // the longest run of consecutive source positions in the last map (a pad's unpadded middle), copied as one slice
            // per row: element by element, a 4-D pad took 2.5x the reference's time
            let (mut r0, mut r1, mut start) = (0usize, 0usize, 0usize);
            for j in 0..lmap.len() {
                // (a constant slot, -1, never starts a run: -1 + 1 would read as consecutive with source 0)
                if j == 0 || lmap[j] < 0 || lmap[j - 1] < 0 || lmap[j] != lmap[j - 1] + 1 {
                    start = j;
                }
                if lmap[j] >= 0 && j + 1 - start > r1 - r0 {
                    (r0, r1) = (start, j + 1);
                }
            }
            let plane = |p: usize, dst: &mut [T]| {
                let s = &src[p * in_plane..(p + 1) * in_plane];
                for (r, row) in dst.chunks_mut(last).enumerate() {
                    match rb[r] {
                        None => row.fill(v),
                        Some(b) => {
                            let each = |o: &mut [T], m: &[i64]| {
                                for (o, &j) in o.iter_mut().zip(m) {
                                    *o = if j < 0 { v } else { s[b + j as usize] };
                                }
                            };
                            each(&mut row[..r0], &lmap[..r0]);
                            if r1 > r0 {
                                let s0 = b + lmap[r0] as usize;
                                row[r0..r1].copy_from_slice(&s[s0..s0 + (r1 - r0)]);
                            }
                            each(&mut row[r1..], &lmap[r1..]);
                        }
                    }
                }
            };
            // planes on the warm workers (a rayon wake-up cost more than the copy of a 16 x 16K-element pad)
            if lead * out_plane >= 1 << 15 && lead > 1 {
                crate::hot::for_chunks_mut(&mut out, out_plane, |p, d| plane(p, d));
            } else {
                out.chunks_mut(out_plane).enumerate().for_each(|(p, d)| plane(p, d));
            }
            out
        }
        let g = self.storage().cpu_ref()?;
        let cpu = match &*g {
            CpuStorage::F32(v) => match self.layout().contiguous_range_in(v.len()) {
                Some(r) => CpuStorage::F32(fwd(&v[r], lead, in_plane, out_plane, last, &row_base, &lmap, value as f32)),
                None => return Ok(None),
            },
            CpuStorage::F64(v) => match self.layout().contiguous_range_in(v.len()) {
                Some(r) => CpuStorage::F64(fwd(&v[r], lead, in_plane, out_plane, last, &row_base, &lmap, value)),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        drop(g);
        let mut out_shape = self.shape()[..nd - k].to_vec();
        out_shape.extend_from_slice(&out_dims);
        let in_shape = self.shape().to_vec();
        let (dtype, dev) = (self.dtype(), self.device());
        let maps_bw: Vec<Vec<i64>> = maps.to_vec();
        // a constant pad: every map is the whole source dim once, so the gradient is that part of the output's
        let unpad: Option<Vec<usize>> = maps
            .iter()
            .zip(&in_dims)
            .map(|(m, &n)| {
                let at = m.iter().position(|&s| s >= 0)?;
                (m[at..].iter().take_while(|&&s| s >= 0).copied().eq(0..n as i64) && m[at + n..].iter().all(|&s| s < 0)).then_some(at)
            })
            .collect();
        Ok(Some(Tensor::from_op(Storage::new_cpu(cpu), Layout::contiguous(out_shape), "gather_trailing", vec![self.clone()], move |g| {
            if let Some(starts) = &unpad {
                let mut cur = g.clone();
                for (d, &at) in (nd - k..nd).zip(starts) {
                    cur = cur.narrow(d as isize, at, in_shape[d])?;
                }
                return Ok(vec![Some(cur)]);
            }
            if crate::tensor::is_grad_enabled() {
                // a recorded graph (higher-order gradients): one differentiable select + index_add per padded dim
                let mut cur = g.clone();
                for (d, m) in maps_bw.iter().enumerate() {
                    let axis = (nd - k + d) as isize;
                    let (sel, src): (Vec<i64>, Vec<i64>) =
                        m.iter().enumerate().filter(|(_, s)| **s >= 0).map(|(j, s)| (j as i64, *s)).unzip();
                    let picked = cur.index_select(axis, &Tensor::from_slice_on(&sel, &[sel.len()], &dev)?)?;
                    let mut zs = picked.shape().to_vec();
                    zs[nd - k + d] = in_shape[nd - k + d];
                    cur = Tensor::zeros(&zs, picked.dtype(), &dev)?.index_add(axis, &Tensor::from_slice_on(&src, &[src.len()], &dev)?, &picked)?;
                }
                return Ok(vec![Some(cur)]);
            }
            // f32: one input row at a time, summed in f64 and rounded once into a pooled f32 output. A row that a single
            // output row maps onto through one run (a constant pad) is a slice copy: the plane-sized f64 scratch, zeroed
            // and then filled element by element, made this pass 20x the forward one.
            if dtype == DType::F32 && dev.is_cpu() && out_plane > 0 && in_plane > 0 {
                let total = lead * in_plane;
                let mut out: Vec<f32> = crate::pool::take::<f32>(total).unwrap_or_default();
                if out.len() != total {
                    out = vec![0.0f32; total];
                }
                let in_last = in_dims[k - 1];
                let mut feeds: Vec<Vec<usize>> = vec![Vec::new(); in_plane / in_last];
                for (r, b) in row_base.iter().enumerate() {
                    if let Some(b) = b {
                        feeds[b / in_last].push(r);
                    }
                }
                let (mut r0, mut r1, mut start) = (0usize, 0usize, 0usize);
                for j in 0..lmap.len() {
                    if j == 0 || lmap[j] < 0 || lmap[j - 1] < 0 || lmap[j] != lmap[j - 1] + 1 {
                        start = j;
                    }
                    if lmap[j] >= 0 && j + 1 - start > r1 - r0 {
                        (r0, r1) = (start, j + 1);
                    }
                }
                let s0 = if r1 > r0 { lmap[r0] as usize } else { 0 };
                let only_run = lmap.iter().enumerate().all(|(j, &m)| m < 0 || (r0..r1).contains(&j));
                let per_task = (8192 / in_last).max(1);
                // the gradient is read in place (or through a pooled copy when it is a view: a broadcast `sum` gradient)
                let body = |gv: &[f32], out: &mut [f32]| {
                    let task = |c: usize, d: &mut [f32]| {
                        let mut acc = vec![0.0f64; in_last];
                        for (i, o) in d.chunks_mut(in_last).enumerate() {
                            let row = c * per_task + i;
                            let (p, feed) = (row / feeds.len(), &feeds[row % feeds.len()]);
                            let grow = |r: usize| &gv[p * out_plane + r * last..p * out_plane + (r + 1) * last];
                            if only_run && feed.len() == 1 {
                                o.fill(0.0);
                                o[s0..s0 + (r1 - r0)].copy_from_slice(&grow(feed[0])[r0..r1]);
                                continue;
                            }
                            acc.fill(0.0);
                            for &r in feed {
                                let g = grow(r);
                                let each = |acc: &mut [f64], g: &[f32], m: &[i64]| {
                                    for (&gval, &j) in g.iter().zip(m) {
                                        if j >= 0 {
                                            acc[j as usize] += f64::from(gval);
                                        }
                                    }
                                };
                                each(&mut acc, &g[..r0], &lmap[..r0]);
                                for (a, &gval) in acc[s0..s0 + (r1 - r0)].iter_mut().zip(&g[r0..r1]) {
                                    *a += f64::from(gval);
                                }
                                each(&mut acc, &g[r1..], &lmap[r1..]);
                            }
                            for (o, a) in o.iter_mut().zip(&acc) {
                                *o = *a as f32;
                            }
                        }
                    };
                    if total >= 1 << 15 {
                        crate::hot::for_chunks_mut(out, per_task * in_last, task);
                    } else {
                        out.chunks_mut(per_task * in_last).enumerate().for_each(|(c, d)| task(c, d));
                    }
                };
                if with_f32_any(g, |gv| body(gv, &mut out))?.is_none() {
                    body(&g.to_vec::<f32>()?, &mut out);
                }
                return Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(in_shape.clone())))]);
            }
            // scatter-add back along the same maps, one plane per task (planes never overlap)
            let gv = g.to_vec::<f64>()?;
            let mut dx = vec![0.0f64; lead * in_plane];
            if out_plane > 0 && in_plane > 0 {
                let plane = |p: usize, dst: &mut [f64]| {
                    let gp = &gv[p * out_plane..(p + 1) * out_plane];
                    for (r, grow) in gp.chunks(last).enumerate() {
                        if let Some(b) = row_base[r] {
                            for (&gval, &j) in grow.iter().zip(lmap.iter()) {
                                if j >= 0 {
                                    dst[b + j as usize] += gval;
                                }
                            }
                        }
                    }
                };
                use crate::rayon::prelude::*;
                if lead > 1 && lead * out_plane >= 1 << 15 {
                    dx.par_chunks_mut(in_plane).enumerate().for_each(|(p, d)| plane(p, d));
                } else {
                    dx.chunks_mut(in_plane).enumerate().for_each(|(p, d)| plane(p, d));
                }
            }
            Ok(vec![Some(Tensor::from_slice_on(&dx, &in_shape, &dev)?.to_dtype(dtype)?)])
        })))
    }

    /// Cumulative sum along `axis`.
    /// Backward is the reverse cumulative sum: `g.flip(&[axis]).cumsum(axis).flip(&[axis])`!
    pub fn cumsum(&self, axis: isize) -> Result<Tensor> {
        if (self.dtype().is_int() || self.dtype() == DType::Bool) && self.dtype() != DType::I64 {
            return self.to_dtype(DType::I64)?.cumsum(axis);
        }
        let ax = normalize_axis("cumsum", axis, self.ndim())?;
        // half-width floats on the host: scanned as f32 (f64 running sums in the lane kernel) and rounded once
        if matches!(self.dtype(), DType::F16 | DType::BF16) && self.device().is_cpu() && self.numel() >= 4096 {
            return self.to_dtype(DType::F32)?.cumsum(axis)?.to_dtype(self.dtype());
        }
        if matches!(self.dtype(), DType::C64 | DType::C128) {
            return complex_scan(self, ax, false, false, false);
        }
        let dim = self.shape()[ax];
        #[cfg(feature = "rayon")]
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        let shape = self.shape().to_vec();
        let cuda = self.storage().cuda_cumsum(self.layout(), ax, false)?;
        let host = if cuda.is_none() { host_scan(self, ax, false, false)? } else { None };
        let storage = match cuda.or(host) {
            Some(s) => s,
            None if self.dtype() == DType::I64 => {
                // exact wrapping int64 scan (the f64 scan below rounded past 2^53)
                let mut data = self.to_vec::<i64>()?;
                let scan = |chunk: &mut [i64]| {
                    if inner == 1 {
                        // a running total (slicing per element cost more than the add)
                        let mut acc = 0i64;
                        for v in chunk {
                            acc = acc.wrapping_add(*v);
                            *v = acc;
                        }
                        return;
                    }
                    for k in 1..dim {
                        let (head, tail) = chunk.split_at_mut(k * inner);
                        for (c, p) in tail[..inner].iter_mut().zip(&head[(k - 1) * inner..]) {
                            *c = c.wrapping_add(*p);
                        }
                    }
                };
                let block = (dim * inner).max(1);
                #[cfg(feature = "rayon")]
                {
                    use rayon::prelude::*;
                    if data.len() >= 1 << 15 && outer > 1 {
                        data.par_chunks_mut(block).for_each(scan);
                    } else {
                        data.chunks_mut(block).for_each(scan);
                    }
                }
                #[cfg(not(feature = "rayon"))]
                data.chunks_mut(block).for_each(scan);
                Storage::new_cpu(CpuStorage::I64(data)).to_device(&Layout::contiguous(shape.clone()), &self.device())?
            }
            None => {
                let mut data = self.to_vec::<f64>()?;
                // each outer slice [dim * inner] is independent: scan them in parallel
                let scan = |chunk: &mut [f64]| {
                    for k in 1..dim {
                        let (head, tail) = chunk.split_at_mut(k * inner);
                        let prev = &head[(k - 1) * inner..];
                        for (c, p) in tail[..inner].iter_mut().zip(prev) {
                            *c += *p;
                        }
                    }
                };
                let block = (dim * inner).max(1);
                #[cfg(feature = "rayon")]
                {
                    use rayon::prelude::*;
                    if data.len() >= 16384 && outer > 1 {
                        data.par_chunks_mut(block).for_each(scan);
                    } else {
                        data.chunks_mut(block).for_each(scan);
                    }
                }
                #[cfg(not(feature = "rayon"))]
                data.chunks_mut(block).for_each(scan);
                let cpu = CpuStorage::F64(data).to_dtype(&Layout::contiguous(shape.clone()), self.dtype())?;
                Storage::new_cpu(cpu).to_device(&Layout::contiguous(shape.clone()), &self.device())?
            }
        };
        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(shape),
            "cumsum",
            vec![self.clone()],
            move |g| {
                // the reverse cumulative sum, directly when the gradient is a plain host tensor and no graph is recorded
                if !(crate::tensor::is_grad_enabled() && g.requires_grad())
                    && let Some(s) = host_scan(g, ax, false, true)?
                {
                    return Ok(vec![Some(Tensor::from_storage(s, Layout::contiguous(g.shape().to_vec())))]);
                }
                let rev = g
                    .flip(&[ax as isize])?
                    .cumsum(ax as isize)?
                    .flip(&[ax as isize])?;
                Ok(vec![Some(rev)])
            },
        ))
    }

    /// Sorts elements along `axis`, returning `(sorted_values, indices_i64)`.
    /// Differentiable with respect to `values` via `gather`/`scatter_add`!
    pub fn sort(&self, axis: isize, descending: bool) -> Result<(Tensor, Tensor)> {
        let ax = normalize_axis("sort", axis, self.ndim())?;
        let k = self.shape()[ax];
        self.topk(k, ax as isize, descending, true)
    }

    /// Returns indices that sort the tensor along `axis`.
    pub fn argsort(&self, axis: isize, descending: bool) -> Result<Tensor> {
        Ok(self.sort(axis, descending)?.1)
    }

    /// Returns the `k` largest (or smallest if `largest == false`) elements and their
    /// `i64` indices along `axis`. NaN sorts as the largest value (reference behaviour).
    /// If `sorted` is false, the winners arrive in unspecified order via selection
    /// (O(n) average) instead of a full sort. Differentiable wrt values!
    pub fn topk(
        &self,
        k: usize,
        axis: isize,
        largest: bool,
        sorted: bool,
    ) -> Result<(Tensor, Tensor)> {
        let ax = normalize_axis("topk", axis, self.ndim())?;
        let dim = self.shape()[ax];
        if k > dim {
            return Err(Error::IndexOutOfBounds {
                op: "topk",
                index: k as isize,
                dim_size: dim,
            });
        }
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();

        // CUDA tensors: sort the indices on the device (bitonic chunks, same order as below), gather the values there too
        if let Some(idx_storage) = self.storage().cuda_topk_indices(self.layout(), ax, k, largest)? {
            let mut out_shape = self.shape().to_vec();
            out_shape[ax] = k;
            let idx_tensor = Tensor::from_storage(idx_storage, Layout::contiguous(out_shape));
            let values = self.gather(ax as isize, &idx_tensor)?;
            return Ok((values, idx_tensor));
        }

        // I64 keys compare natively: past 2^53 an f64 key rounds (2^53+1
        // reads as 2^53) and misorders. Every other dtype widens to f64
        // exactly (bool/u8/i32/f16/bf16/f32) or IS float (f64).
        // I64 keys compare natively (f64 rounds past 2^53); floats order with every NaN largest (`f32_sort_key`).
        let indices = with_host_keys!(self, |data, cmp, _nan| topk_rows(data, outer, dim, inner, k, largest, sorted, cmp));
        let mut out_shape = self.shape().to_vec();
        out_shape[ax] = k;
        let idx_tensor = Tensor::from_slice_on(&indices, &out_shape, &self.device())?;
        let values = self.gather(ax as isize, &idx_tensor)?;
        Ok((values, idx_tensor))
    }

    /// Returns the `k`-th smallest elements (1-based `k`) and their `i64`
    /// indices along `axis`. O(n) average via quickselect;
    /// NaN sorts largest like [`Tensor::sort`]. Differentiable wrt values!
    pub fn kthvalue(&self, k: usize, axis: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
        let ax = normalize_axis("kthvalue", axis, self.ndim())?;
        let dim = self.shape()[ax];
        if k == 0 || k > dim {
            return Err(Error::IndexOutOfBounds {
                op: "kthvalue",
                index: k as isize,
                dim_size: dim,
            });
        }
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        // I64 keys compare natively (f64 rounds past 2^53); every other
        // dtype widens to f64 exactly or is float already.
        // rows in parallel above 32K elements; each row runs the same selection, so the reported indices are unchanged
        fn per_row<T: Copy + Send + Sync>(data: &[T], outer: usize, dim: usize, inner: usize, k: usize,
                                          cmp: impl Fn(&T, &T) -> std::cmp::Ordering + Sync) -> Vec<i64> {
            let row = |oi: usize| -> i64 {
                let (o, i) = (oi / inner.max(1), oi % inner.max(1));
                let mut pairs: Vec<(usize, T)> = (0..dim).map(|d| (d, data[(o * dim + d) * inner + i])).collect();
                pairs.select_nth_unstable_by(k - 1, |a, b| cmp(&a.1, &b.1));
                pairs[k - 1].0 as i64
            };
            let rows = outer * inner;
            #[cfg(feature = "rayon")]
            {
                use rayon::prelude::*;
                if rows > 1 && rows * dim >= 1 << 15 {
                    return (0..rows).into_par_iter().map(row).collect();
                }
            }
            (0..rows).map(row).collect()
        }
        let mut kd_shape = self.shape().to_vec();
        kd_shape[ax] = 1;
        // CUDA: a radix select finds the index on the device (no download of the whole tensor); among equal values it reports the
        // lowest index, which is one of the indices the host selection may report
        let device_idx = if self.device().is_cuda() && self.dtype() != DType::Bool {
            self.storage().cuda_kth_index(self.layout(), ax, k - 1)?.map(|s| Tensor::from_storage(s, Layout::contiguous(kd_shape.clone())))
        } else {
            None
        };
        let idx = match device_idx {
            Some(i) => i,
            None => {
                let indices = with_host_keys!(self, |data, cmp, _nan| per_row(data, outer, dim, inner, k, cmp));
                Tensor::from_slice_on(&indices, &kd_shape, &self.device())?
            }
        };
        let values = self.gather(ax as isize, &idx)?;
        if keepdim {
            Ok((values, idx))
        } else {
            Ok((values.select(ax as isize, 0)?, idx.select(ax as isize, 0)?))
        }
    }

    /// Mode (most frequent value) and its index along `axis` (mode
    /// parity on values). Ties resolve to the smallest value; NaN groups
    /// (NaN == NaN for counting) and sorts smallest; +-0.0 group. Indices
    /// deterministically address the FIRST occurrence (the reference library follows its
    /// internal unstable sort order instead: content-dependent, usually
    /// last). Differentiable wrt values (gradient flows to the reported
    /// index, like the reference library's self-consistent routing).
    pub fn mode_axis(&self, axis: isize, keepdim: bool) -> Result<(Tensor, Tensor)> {
        if self.ndim() == 0 {
            let idx = Tensor::from_slice_on(&[0i64], &[], &self.device())?;
            return Ok((self.clone(), idx));
        }
        let ax = normalize_axis("mode", axis, self.ndim())?;
        self.require_nonempty("mode", ax)?;
        let dim = self.shape()[ax];
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        // per row: (key, position) pairs sorted, then one scan over the runs; the most frequent key wins, ties go to the
        // smallest key, and the index is the run's first position (the per-row hash map took 6x the reference). Keys
        // are `with_host_keys` keys (int64 native; floats with -0 = 0 and all NaNs one group) paired with a not-NaN
        // flag so the NaN group sorts smallest, as before.
        fn mode_rows<T: Copy + Ord + Send + Sync>(
            data: &[T],
            outer: usize,
            dim: usize,
            inner: usize,
            nan: impl Fn(&T) -> bool + Sync,
        ) -> Vec<i64> {
            let row = |oi: usize| -> i64 {
                let (o, i) = (oi / inner.max(1), oi % inner.max(1));
                let mut pairs: Vec<((bool, T), usize)> = (0..dim)
                    .map(|d| {
                        let v = data[(o * dim + d) * inner + i];
                        ((!nan(&v), v), d)
                    })
                    .collect();
                pairs.sort_unstable();
                let (mut best_c, mut best_f, mut run_c, mut run_f) = (0usize, 0usize, 0usize, 0usize);
                for (j, p) in pairs.iter().enumerate() {
                    if j == 0 || p.0 != pairs[j - 1].0 {
                        run_c = 0;
                        run_f = p.1;
                    }
                    run_c += 1;
                    if run_c > best_c {
                        best_c = run_c;
                        best_f = run_f;
                    }
                }
                best_f as i64
            };
            let rows = outer * inner;
            #[cfg(feature = "rayon")]
            if rows > 1 && rows * dim >= 1 << 14 {
                use rayon::prelude::*;
                return (0..rows).into_par_iter().map(row).collect();
            }
            (0..rows).map(row).collect()
        }
        let indices = with_host_keys!(self, |data, _cmp, nan| mode_rows(data, outer, dim, inner, nan));
        let mut kd_shape = self.shape().to_vec();
        kd_shape[ax] = 1;
        let idx = Tensor::from_slice_on(&indices, &kd_shape, &self.device())?;
        let values = self.gather(ax as isize, &idx)?;
        if keepdim {
            Ok((values, idx))
        } else {
            Ok((values.select(ax as isize, 0)?, idx.select(ax as isize, 0)?))
        }
    }

    // =========================================================================
    // 8. Einstein Summation (`einsum`)
    // =========================================================================

    /// Evaluates an arbitrary Einstein summation expression (e.g. `"ij,jk->ik"`,
    /// `"bhqd,bhkd->bhqk"`, `"ii->i"`, `"ijk->ik"`, `"bij,bjk->bik"`).
    ///
    /// Automatically differentiates through any 1- or 2-operand `einsum`!
    pub fn einsum(equation: &str, operands: &[&Tensor]) -> Result<Tensor> {
        if operands.iter().any(|t| matches!(t.dtype(), DType::C64 | DType::C128)) {
            return einsum_complex(equation, operands);
        }
        let eq: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
        let (in_specs_owned, rhs_str, bcast_ops): (Vec<String>, String, Vec<Tensor>) =
            expand_einsum_specs(&eq, operands)?;
        let op_refs: Vec<&Tensor> = bcast_ops.iter().collect();
        let in_specs: Vec<&str> = in_specs_owned.iter().map(|s| s.as_str()).collect();

        if let Some(t) = einsum_composed(&in_specs, &rhs_str, &op_refs)? {
            return Ok(t);
        }
        let out_val = no_grad(|| eval_einsum_forward(&in_specs, &rhs_str, &op_refs))?;
        let owned_ops = bcast_ops;
        let out_spec = rhs_str;

        Ok(Tensor::from_op(
            out_val.storage().clone(),
            out_val.layout().clone(),
            "einsum",
            owned_ops.clone(),
            move |g| {
                if owned_ops.len() == 1 {
                    let a = &owned_ops[0];
                    if !a.requires_grad() {
                        return Ok(vec![None]);
                    }
                    let ga = einsum_backward_single(&in_specs_owned[0], &out_spec, a.shape(), g)?;
                    Ok(vec![Some(ga)])
                } else if owned_ops.len() == 2 {
                    let (a, b) = (&owned_ops[0], &owned_ops[1]);
                    let ga = if a.requires_grad() {
                        Some(einsum_backward_pair(
                            &in_specs_owned[0],
                            &in_specs_owned[1],
                            &out_spec,
                            a.shape(),
                            g,
                            b,
                        )?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        Some(einsum_backward_pair(
                            &in_specs_owned[1],
                            &in_specs_owned[0],
                            &out_spec,
                            b.shape(),
                            g,
                            a,
                        )?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                } else {
                    Err(Error::Autograd(
                        "einsum backward currently supports 1 or 2 operands".into(),
                    ))
                }
            },
        ))
    }

    // =========================================================================
    // 9. Im2Col (`unfold` / `fold`), Conv1d, Conv2d, Pooling
    // =========================================================================

    /// Extracts sliding local blocks (`im2col`) from a 4D input `[N, C, H, W]`,
    /// returning `[N, C * kH * kW, L]` where `L = out_h * out_w`.
    /// Backward is [`Tensor::fold2d`] (`col2im`)!
    pub fn unfold2d(
        &self,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg("unfold2d expects 4D tensor [N, C, H, W]".into()));
        }
        let (n, c, h, w) = (
            self.shape()[0],
            self.shape()[1],
            self.shape()[2],
            self.shape()[3],
        );
        let (kh, kw) = kernel_size;
        let (sh, sw) = stride;
        let (ph, pw) = padding;
        let (dh, dw) = dilation;
        if kh == 0 || kw == 0 {
            return Err(Error::Msg("unfold2d: kernel_size must be positive".into()));
        }
        if sh == 0 || sw == 0 {
            return Err(Error::Msg("unfold2d: stride must be positive".into()));
        }
        if dh == 0 || dw == 0 {
            return Err(Error::Msg("unfold2d: dilation must be positive".into()));
        }

        let of = || Error::Msg("unfold2d: size arithmetic overflows".into());
        let eff_kh = dh
            .checked_mul(kh - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(of)?;
        let eff_kw = dw
            .checked_mul(kw - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(of)?;
        let pad_h = h
            .checked_add(ph.checked_mul(2).ok_or_else(of)?)
            .ok_or_else(of)?;
        let pad_w = w
            .checked_add(pw.checked_mul(2).ok_or_else(of)?)
            .ok_or_else(of)?;
        if pad_h < eff_kh || pad_w < eff_kw {
            return Err(Error::Msg(
                "unfold2d: kernel size exceeds padded input".into(),
            ));
        }
        let out_h = (pad_h - eff_kh) / sh + 1;
        let out_w = (pad_w - eff_kw) / sw + 1;
        let l = out_h.checked_mul(out_w).ok_or_else(of)?;
        let col_c = c
            .checked_mul(kh)
            .and_then(|v| v.checked_mul(kw))
            .ok_or_else(of)?;
        let cols_n = crate::limits::check_elements("unfold2d", &[n, col_c, l])?;

        let out_shape = vec![n, col_c, l];
        let geom = UnfoldGeom { h, w, kh, kw, sh, sw, ph, pw, dh, dw, out_h, out_w };
        if let Some(g) = crate::backend::cuda_ops::ConvGeo::new(n, c, h, w, kernel_size, stride, padding, dilation, out_h, out_w)
            && let Some(storage) = self.storage().cuda_im2col(self.layout(), &g)?
        {
            return Ok(Tensor::from_op(storage, Layout::contiguous(out_shape), "unfold2d", vec![self.clone()], move |g| {
                Ok(vec![Some(g.fold2d((h, w), kernel_size, stride, padding, dilation)?)])
            }));
        }
        if let Some(storage) = self.storage().wgpu_im2col(self.layout(), n, [c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, out_h, out_w])? {
            return Ok(Tensor::from_op(storage, Layout::contiguous(out_shape), "unfold2d", vec![self.clone()], move |g| {
                Ok(vec![Some(g.fold2d((h, w), kernel_size, stride, padding, dilation)?)])
            }));
        }
        let cpu = if self.dtype() == DType::F32 {
            // native f32: the source is read in place and whole row spans are copied, in parallel over channels
            // (a view, such as the broadcast gradient of a `sum`, is read through a pooled scratch copy, and the recycled output
            // buffer is zeroed on the workers: a fresh `to_vec` buffer page-faulted on every call)
            let mut cols = match crate::pool::take_f32(cols_n) {
                Some(mut v) => {
                    crate::hot::for_chunks_mut(&mut v[..], 1 << 16, |_, c| c.fill(0.0));
                    v
                }
                None => crate::layout::try_filled(cols_n, 0.0f32)?,
            };
            if with_f32_any(self, |src| unfold_fill(src, &mut cols, &geom))?.is_none() {
                let src = self.to_vec::<f32>()?;
                unfold_fill(&src, &mut cols, &geom);
            }
            CpuStorage::F32(cols)
        } else {
            let src = self.to_vec::<f64>()?;
            let mut cols = crate::layout::try_filled(cols_n, 0.0f64)?;
            unfold_fill(&src, &mut cols, &geom);
            CpuStorage::F64(cols).to_dtype(&Layout::contiguous(out_shape.clone()), self.dtype())?
        };
        let storage = Storage::new_cpu(cpu)
            .to_device(&Layout::contiguous(out_shape.clone()), &self.device())?;

        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(out_shape),
            "unfold2d",
            vec![self.clone()],
            move |g| {
                Ok(vec![Some(g.fold2d(
                    (h, w),
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                )?)])
            },
        ))
    }

    /// `col2im` scatter core shared by [`Tensor::fold2d`] and [`Tensor::conv_transpose2d`]:
    /// accumulates `cols` (`[N, col_c, gh * gw]` flattened) into a zero image `[N, C, H, W]`.
    /// Cells no window covers (the `output_padding` fringe in transposed conv) stay zero. One task per output plane (a plane
    /// only receives its own channel's `kh * kw` column rows, added in the same order as before), and per kernel column the
    /// grid columns that land inside the image are found once, so the inner loop is a plain add (contiguous for stride 1):
    /// the single-threaded, per-element-checked f64 loop made a DCGAN decoder layer 5x the reference's forward time.
    fn fold2d_scatter<T>(cols: &[T], n: usize, c: usize, col_c: usize, g: Fold2dGeo) -> Result<Vec<T>>
    where
        T: Copy + Default + Send + Sync + std::ops::AddAssign + 'static,
    {
        Self::fold2d_scatter_pooled(cols, n, c, col_c, g, false)
    }

    /// [`Tensor::fold2d_scatter`]; with `pooled` the image comes from the buffer pool and each plane task zeroes its own
    /// plane (a fresh multi-megabyte allocation page-faults on Windows, serially, which cost more than the scatter itself).
    fn fold2d_scatter_pooled<T>(cols: &[T], n: usize, c: usize, col_c: usize, g: Fold2dGeo, pooled: bool) -> Result<Vec<T>>
    where
        T: Copy + Default + Send + Sync + std::ops::AddAssign + 'static,
    {
        let l =
            g.gh.checked_mul(g.gw)
                .ok_or_else(|| Error::Msg("fold2d: col-grid size overflows".into()))?;
        let total = crate::limits::check_elements("fold2d", &[n, c, g.h, g.w])?;
        let plane = g.h * g.w;
        let reused = if pooled && total >= 1 << 16 && l != 0 { crate::pool::take::<T>(total) } else { None };
        let dirty = reused.is_some();
        let mut img = match reused {
            Some(v) => v,
            None => crate::layout::try_filled(total, T::default())?,
        };
        if total == 0 || l == 0 {
            return Ok(img);
        }
        if cols.len() < n * col_c * l || col_c < c * g.kh * g.kw {
            return Err(Error::Msg("fold2d: column buffer is smaller than its geometry".into()));
        }
        // the grid columns `ow` whose image column `ow * sw + s * dw - pw` lies in [0, w), for kernel column `s`
        let ow_range = |s: usize| -> (usize, usize) {
            let off = s * g.dw;
            let lo = if g.pw > off { (g.pw - off).div_ceil(g.sw) } else { 0 };
            let hi = if g.w + g.pw > off { ((g.w + g.pw - off - 1) / g.sw + 1).min(g.gw) } else { 0 };
            (lo, hi.max(lo))
        };
        let fill = |idx: usize, dst: &mut [T]| {
            if dirty {
                dst.fill(T::default());
            }
            let (b, ch) = (idx / c, idx % c);
            for r in 0..g.kh {
                for s in 0..g.kw {
                    let (ow_lo, ow_hi) = ow_range(s);
                    if ow_lo == ow_hi {
                        continue;
                    }
                    let src_base = (b * col_c + (ch * g.kh + r) * g.kw + s) * l;
                    let iw0 = ow_lo * g.sw + s * g.dw - g.pw;
                    for oh in 0..g.gh {
                        let ih = (oh * g.sh + r * g.dh) as isize - (g.ph as isize);
                        if ih < 0 || ih as usize >= g.h {
                            continue;
                        }
                        let row = &mut dst[ih as usize * g.w..(ih as usize + 1) * g.w];
                        let src = &cols[src_base + oh * g.gw + ow_lo..src_base + oh * g.gw + ow_hi];
                        if g.sw == 1 {
                            row[iw0..iw0 + src.len()].iter_mut().zip(src).for_each(|(d, &v)| *d += v);
                        } else {
                            row[iw0..].iter_mut().step_by(g.sw).zip(src).for_each(|(d, &v)| *d += v);
                        }
                    }
                }
            }
        };
        #[cfg(feature = "rayon")]
        if total >= 16384 && !crate::hot::in_parallel() {
            crate::hot::for_chunks_mut(&mut img, plane, |i, p| fill(i, p));
            return Ok(img);
        }
        img.chunks_mut(plane).enumerate().for_each(|(i, p)| fill(i, p));
        Ok(img)
    }

    /// [`Tensor::fold2d_scatter`] on contiguous host `F32` columns in f32 (as the reference adds them); `None` for other
    /// dtypes, devices and layouts, and under `PrecisionMode::Highest`, which keep the f64 scatter. A transposed
    /// convolution adds `(k / stride)^2` terms per output, typically four.
    fn fold2d_scatter_f32(cols: &Tensor, n: usize, c: usize, col_c: usize, g: Fold2dGeo) -> Result<Option<Vec<f32>>> {
        if crate::gemm::precision_mode() == crate::gemm::PrecisionMode::Highest {
            return Ok(None);
        }
        with_f32_host(cols, |v| Self::fold2d_scatter_pooled(v, n, c, col_c, g, true))?.transpose()
    }

    /// Combines an array of sliding local blocks (`col2im`) of shape `[N, C * kH * kW, L]`
    /// back into a 4D tensor `[N, C, H, W]`. Backward is [`Tensor::unfold2d`]!
    pub fn fold2d(
        &self,
        output_size: (usize, usize),
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<Tensor> {
        if self.ndim() != 3 {
            return Err(Error::Msg(
                "fold2d expects 3D tensor [N, C*kH*kW, L]".into(),
            ));
        }
        let (n, col_c, l) = (self.shape()[0], self.shape()[1], self.shape()[2]);
        let (h, w) = output_size;
        let (kh, kw) = kernel_size;
        let (sh, sw) = stride;
        let (ph, pw) = padding;
        let (dh, dw) = dilation;
        if kh == 0 || kw == 0 {
            return Err(Error::Msg("fold2d: kernel_size must be positive".into()));
        }
        if sh == 0 || sw == 0 {
            return Err(Error::Msg("fold2d: stride must be positive".into()));
        }
        if dh == 0 || dw == 0 {
            return Err(Error::Msg("fold2d: dilation must be positive".into()));
        }
        let karea = kh
            .checked_mul(kw)
            .ok_or_else(|| Error::Msg("fold2d: kernel size arithmetic overflows".into()))?;
        if col_c % karea != 0 {
            return Err(Error::Msg(format!(
                "fold2d: channel dim {col_c} is not divisible by kH*kW {karea}"
            )));
        }
        let c = col_c / karea;

        let of = || Error::Msg("fold2d: size arithmetic overflows".into());
        let eff_kh = dh
            .checked_mul(kh - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(of)?;
        let eff_kw = dw
            .checked_mul(kw - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(of)?;
        let pad_h = h
            .checked_add(ph.checked_mul(2).ok_or_else(of)?)
            .ok_or_else(of)?;
        let pad_w = w
            .checked_add(pw.checked_mul(2).ok_or_else(of)?)
            .ok_or_else(of)?;
        if pad_h < eff_kh || pad_w < eff_kw {
            return Err(Error::Msg(
                "fold2d: kernel size exceeds padded output".into(),
            ));
        }
        let out_h = (pad_h - eff_kh) / sh + 1;
        let out_w = (pad_w - eff_kw) / sw + 1;
        let expect_l = out_h.checked_mul(out_w).ok_or_else(of)?;
        if l != expect_l {
            return Err(Error::ShapeMismatch {
                op: "fold2d",
                expected: vec![n, col_c, expect_l],
                got: vec![n, col_c, l],
            });
        }
        if let Some(g) = crate::backend::cuda_ops::ConvGeo::new(n, c, h, w, kernel_size, stride, padding, dilation, out_h, out_w)
            && let Some(storage) = self.storage().cuda_col2im(self.layout(), &g)?
        {
            return Ok(Tensor::from_op(storage, Layout::contiguous(vec![n, c, h, w]), "fold2d", vec![self.clone()], move |g| {
                Ok(vec![Some(g.unfold2d(kernel_size, stride, padding, dilation)?)])
            }));
        }
        let geo = Fold2dGeo { h, w, gh: out_h, gw: out_w, kh, kw, sh, sw, ph, pw, dh, dw };
        let out_shape = vec![n, c, h, w];
        let storage = match Self::fold2d_scatter_f32(self, n, c, col_c, geo)? {
            Some(img) => Storage::new_cpu(CpuStorage::F32(img)),
            None => {
                let cols = self.to_vec::<f64>()?;
                let img = Self::fold2d_scatter(&cols, n, c, col_c, geo)?;
                let cpu = CpuStorage::F64(img).to_dtype(&Layout::contiguous(out_shape.clone()), self.dtype())?;
                Storage::new_cpu(cpu).to_device(&Layout::contiguous(out_shape.clone()), &self.device())?
            }
        };

        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(out_shape),
            "fold2d",
            vec![self.clone()],
            move |g| {
                Ok(vec![Some(g.unfold2d(
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                )?)])
            },
        ))
    }

    /// 2D convolution `conv2d` on `input: [N, C_in, H, W]` with `weight: [C_out, C_in, kH, kW]`
    /// and optional `bias: [C_out]`, implemented via differentiable `unfold2d` + `matmul`!
    pub fn conv2d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<Tensor> {
        if let Some((x, w)) = crate::amp::lowp_pair(self, weight)? {
            let b = bias.map(crate::amp::autocast_cast).transpose()?;
            return x.conv2d(&w, b.as_ref(), stride, padding, dilation);
        }
        if self.ndim() != 4 || weight.ndim() != 4 {
            return Err(Error::Msg("conv2d requires 4D input and 4D weight".into()));
        }
        let (n, c_in, h, w) = (
            self.shape()[0],
            self.shape()[1],
            self.shape()[2],
            self.shape()[3],
        );
        let (c_out, wc_in, kh, kw) = (
            weight.shape()[0],
            weight.shape()[1],
            weight.shape()[2],
            weight.shape()[3],
        );
        if c_in != wc_in {
            return Err(Error::ShapeMismatch {
                op: "conv2d",
                expected: vec![c_out, c_in, kh, kw],
                got: weight.shape().to_vec(),
            });
        }
        if kh == 0 || kw == 0 {
            return Err(Error::Msg("conv2d: kernel_size must be positive".into()));
        }
        if stride.0 == 0 || stride.1 == 0 {
            return Err(Error::Msg("conv2d: stride must be positive".into()));
        }
        if dilation.0 == 0 || dilation.1 == 0 {
            return Err(Error::Msg("conv2d: dilation must be positive".into()));
        }
        let eff_kh = dilation.0 * (kh - 1) + 1;
        let eff_kw = dilation.1 * (kw - 1) + 1;
        if h + 2 * padding.0 < eff_kh || w + 2 * padding.1 < eff_kw {
            return Err(Error::Msg(
                "conv2d: kernel size exceeds padded input".into(),
            ));
        }
        let out_h = (h + 2 * padding.0 - eff_kh) / stride.0 + 1;
        let out_w = (w + 2 * padding.1 - eff_kw) / stride.1 + 1;

        // inference on contiguous f32 host tensors: im2col and the matrix product run image by image, so the column
        // buffer (kh*kw times one image) stays in cache instead of being built for the whole batch first
        let needs_grad = crate::tensor::is_grad_enabled() && (self.requires_grad() || weight.requires_grad() || bias.is_some_and(Tensor::requires_grad));
        // (host tensors only: reading the bias below must never pull data off a GPU)
        if self.device().is_cpu()
            && weight.device().is_cpu()
            && bias.is_none_or(|b| b.dtype() == DType::F32 && b.shape() == [c_out] && b.device().is_cpu())
        {
            let geom = UnfoldGeom { h, w, kh, kw, sh: stride.0, sw: stride.1, ph: padding.0, pw: padding.1, dh: dilation.0, dw: dilation.1, out_h, out_w };
            let (l, kdim) = (out_h * out_w, c_in * kh * kw);
            let bias_v = bias.map(|b| b.to_vec::<f32>()).transpose()?;
            let fused = with_f32_host(self, |src| {
                with_f32_host(weight, |wv| {
                    let total = n * c_out * l;
                    let mut out = crate::pool::take_f32(total).unwrap_or_else(|| vec![0.0; total]);
                    #[cfg(not(feature = "rayon"))]
                    let image = |(b, o): (usize, &mut [f32])| {
                        let mut cols = match crate::pool::take_f32(kdim * l) {
                            Some(mut v) => {
                                v.fill(0.0);
                                v
                            }
                            None => vec![0.0; kdim * l],
                        };
                        unfold_fill(&src[b * c_in * h * w..(b + 1) * c_in * h * w], &mut cols, &geom);
                        crate::gemm::gemm_f32_strided(wv, 0, kdim as isize, 1, &cols, 0, l as isize, 1, o, c_out, kdim, l);
                        if let Some(bv) = &bias_v {
                            o.chunks_mut(l).zip(bv).for_each(|(ch, &bb)| ch.iter_mut().for_each(|v| *v += bb));
                        }
                        crate::pool::give(cols);
                    };
                    if total > 0 && kdim * l > 0 {
                        // `Highest` takes the im2col + f64 GEMM route: the Winograd and direct kernels accumulate in f32 and are
                        // about half as accurate (the GEMM route is ~9x slower than Winograd on 3x3 layers)
                        #[cfg(feature = "rayon")]
                        let fast_kernels = crate::gemm::precision_mode() != crate::gemm::PrecisionMode::Highest;
                        #[cfg(feature = "rayon")]
                        if kh == 1 && kw == 1 && stride == (1, 1) && padding == (0, 0) {
                            // pointwise: each image is already the [c_in, l] column matrix, so one product per image, no unfolding
                            for (b, o) in out.chunks_mut(c_out * l).enumerate() {
                                crate::gemm::gemm_f32_strided(wv, 0, kdim as isize, 1, &src[b * c_in * h * w..(b + 1) * c_in * h * w], 0, l as isize, 1, o, c_out, kdim, l);
                                if let Some(bv) = &bias_v {
                                    o.chunks_mut(l).zip(bv).for_each(|(ch, &bb)| ch.iter_mut().for_each(|v| *v += bb));
                                }
                            }
                        } else if fast_kernels
                            && kh == 3
                            && kw == 3
                            && stride == (1, 1)
                            && dilation == (1, 1)
                            && c_in >= 8
                            && c_out >= 8
                            && out_h >= 4
                            && out_w >= 4
                        {
                            conv2d_winograd_3x3_f32(
                                src,
                                wv,
                                false,
                                bias_v.as_deref(),
                                &mut out,
                                n,
                                c_in,
                                h,
                                w,
                                c_out,
                                padding.0,
                                padding.1,
                                out_h,
                                out_w,
                            );
                        } else if fast_kernels
                            && stride == (1, 1)
                            && dilation == (1, 1)
                            && out_w >= 8
                            && c_out % 4 == 0
                            && crate::backend::simd_x86::has_avx2_fma()
                        {
                            let bv_slice = bias_v.as_deref();
                            let blocks_per_img = c_out / 4;
                            let img_elems = c_in * h * w;
                            crate::hot::for_chunks_mut(&mut out, 4 * l, |task_id, o_blk| {
                                let b = task_id / blocks_per_img;
                                let oc = (task_id % blocks_per_img) * 4;
                                let bb = bv_slice.map_or([0.0; 4], |bv| [bv[oc], bv[oc + 1], bv[oc + 2], bv[oc + 3]]);
                                crate::backend::simd_x86::conv2d_oc_block4_s1d1_f32(
                                    &src[b * img_elems..(b + 1) * img_elems],
                                    &wv[oc * kdim..(oc + 4) * kdim],
                                    bb,
                                    o_blk,
                                    c_in,
                                    h,
                                    w,
                                    kh,
                                    kw,
                                    padding.0,
                                    padding.1,
                                    out_h,
                                    out_w,
                                );
                            });
                        } else if fast_kernels
                            && stride == (1, 1)
                            && dilation == (1, 1)
                            && out_w >= 8
                            && crate::backend::simd_x86::has_avx2_fma()
                        {
                            let bv_slice = bias_v.as_deref();
                            crate::hot::for_chunks_mut(&mut out, c_out * l, |b, o| {
                                crate::backend::simd_x86::conv2d_image_s1d1_f32(
                                    &src[b * c_in * h * w..(b + 1) * c_in * h * w],
                                    wv,
                                    bv_slice,
                                    o,
                                    c_in,
                                    h,
                                    w,
                                    c_out,
                                    kh,
                                    kw,
                                    padding.0,
                                    padding.1,
                                    out_h,
                                    out_w,
                                );
                            });
                        } else if fast_kernels
                            && stride == (2, 2)
                            && dilation == (1, 1)
                            && out_w >= 8
                            && c_out % 4 == 0
                            && crate::backend::simd_x86::has_avx2_fma()
                        {
                            // stride 2: each image copied once into zero-padded even / odd column planes, then a direct kernel that
                            // reads them as stride-1 runs (im2col copied the input kh * kw / 4 times over and multiplied thin
                            // tiles: 4 x 4 downsampling layers took twice the reference's time)
                            let (hp, wh) = (2 * (out_h - 1) + kh, out_w.next_multiple_of(8) + (kw - 1) / 2);
                            let per_img = c_in * hp * 2 * wh;
                            let mut phase = crate::pool::take_f32(n * per_img).unwrap_or_else(|| vec![0.0; n * per_img]);
                            crate::hot::for_chunks_mut(&mut phase, per_img, |b, d| {
                                conv_s2_phase_fill(&src[b * c_in * h * w..(b + 1) * c_in * h * w], d, &geom, c_in, hp, wh)
                            });
                            let bv_slice = bias_v.as_deref();
                            let blocks_per_img = c_out / 4;
                            crate::hot::for_chunks_mut(&mut out, 4 * l, |task_id, o_blk| {
                                let b = task_id / blocks_per_img;
                                let oc = (task_id % blocks_per_img) * 4;
                                let bb = bv_slice.map_or([0.0; 4], |bv| [bv[oc], bv[oc + 1], bv[oc + 2], bv[oc + 3]]);
                                crate::backend::simd_x86::conv2d_oc_block4_s2_phase_f32(
                                    &phase[b * per_img..(b + 1) * per_img],
                                    &wv[oc * kdim..(oc + 4) * kdim],
                                    bb,
                                    o_blk,
                                    c_in,
                                    hp,
                                    wh,
                                    kh,
                                    kw,
                                    out_h,
                                    out_w,
                                );
                            });
                            crate::pool::give(phase);
                        } else {
                            // im2col + GEMM in tiles: each task unfolds a block of one image's output positions into a per-task
                            // buffer sized to stay in L2 and multiplies it straight into its place in the output. (A whole-batch
                            // column buffer was 30 MB for a 224 x 224 stem, past the L3, then copied once more to reorder its
                            // product; one image per task left most threads idle for small batches.)
                            use rayon::prelude::*;
                            // tile width from the problem alone (not the thread count, so results do not depend on it): L2-sized,
                            // and narrow enough that a small batch still gives about 64 tasks
                            let lc_cache = (CONV_TILE_ELEMS / kdim).clamp(64, 1024).next_multiple_of(16);
                            let lc_spread = (n * l).div_ceil(64).max(16).next_multiple_of(16);
                            let lc = lc_cache.min(lc_spread).min(l);
                            // ...except when the weights are past the L2 (1 MB and up) and the tiles narrow: every tile would
                            // stream all of them again (a ViT patch embedding, 768 x 768 weights over 8 x 196 positions, was 13%
                            // slower tiled), so the batch goes through one product, while its column buffer stays under 32 MB
                            if c_out * kdim >= 1 << 18 && lc < 128 && kdim * n * l <= 1 << 23 {
                                conv2d_im2col_batched_f32(src, wv, bias_v.as_deref(), &mut out, n, c_in, c_out, &geom);
                                return out;
                            }
                            let tiles = l.div_ceil(lc);
                            let padded = padding.0 > 0 || padding.1 > 0;
                            let out_ptr = out.as_mut_ptr() as usize;
                            let img_elems = c_in * h * w;
                            (0..n * tiles).into_par_iter().for_each_init(Vec::<f32>::new, |cols, t| {
                                let (b, l0) = (t / tiles, (t % tiles) * lc);
                                let lc_t = lc.min(l - l0);
                                if padded || cols.len() != kdim * lc_t {
                                    cols.clear();
                                    cols.resize(kdim * lc_t, 0.0);
                                }
                                unfold_fill_block(&src[b * img_elems..(b + 1) * img_elems], cols, &geom, c_in, l0, lc_t);
                                let o = (out_ptr as *mut f32).wrapping_add(b * c_out * l + l0);
                                // SAFETY: task (b, l0) alone writes columns [l0, l0 + lc_t) of image b's c_out rows (row stride l),
                                // all inside `out` (n * c_out * l elements), and nothing else touches `out` in this loop.
                                unsafe {
                                    crate::gemm::gemm_f32_seq_into(wv, 0, kdim as isize, 1, cols, 0, lc_t as isize, 1, o, l, c_out, kdim, lc_t);
                                    if let Some(bv) = &bias_v {
                                        for (oc, &bb) in bv.iter().enumerate() {
                                            std::slice::from_raw_parts_mut(o.add(oc * l), lc_t).iter_mut().for_each(|v| *v += bb);
                                        }
                                    }
                                }
                            });
                        }
                        #[cfg(not(feature = "rayon"))]
                        out.chunks_mut(c_out * l).enumerate().for_each(image);
                    }
                    out
                })
            })?;
            if let Some(inner) = fused
                && let Some(out) = inner?
            {
                let out_storage = Storage::new_cpu(CpuStorage::F32(out));
                let out_layout = Layout::contiguous(vec![n, c_out, out_h, out_w]);
                if !needs_grad {
                    return Ok(Tensor::from_storage(out_storage, out_layout));
                }
                let x_saved = self.clone();
                let w_saved = weight.clone();
                let b_saved = bias.cloned();
                let mut inputs = vec![x_saved.clone(), w_saved.clone()];
                if let Some(bv) = &b_saved {
                    inputs.push(bv.clone());
                }
                let backward: crate::tensor::BackwardFn = Box::new(move |gy: &Tensor| {
                    if crate::tensor::is_grad_enabled()
                        || gy.dtype() != DType::F32
                        || !gy.device().is_cpu()
                    {
                        let cols = x_saved.unfold2d((kh, kw), stride, padding, dilation)?;
                        let gy_flat = gy.reshape(&[n, c_out, l])?;
                        let w_flat = w_saved.reshape(&[1, c_out, kdim])?;
                        let gx = if x_saved.requires_grad() {
                            let dcols = w_flat.transpose(1, 2)?.matmul(&gy_flat)?;
                            Some(dcols.fold2d(
                                (h, w),
                                (kh, kw),
                                stride,
                                padding,
                                dilation,
                            )?)
                        } else {
                            None
                        };
                        let gw = if w_saved.requires_grad() {
                            let dw = gy_flat.matmul(&cols.transpose(1, 2)?)?.sum_axis(0, false)?;
                            Some(dw.reshape(&[c_out, c_in, kh, kw])?)
                        } else {
                            None
                        };
                        let mut grads = vec![gx, gw];
                        if let Some(bv) = &b_saved {
                            let gb = if bv.requires_grad() {
                                Some(gy.sum_axes(&[0, 2, 3], false)?)
                            } else {
                                None
                            };
                            grads.push(gb);
                        }
                        return Ok(grads);
                    }

                    // inputs read in place when they are contiguous host f32 (a copy is a fresh allocation, and on Windows the
                    // page faults of fresh memory cost more than the convolution's arithmetic at these sizes)
                    let gy_view = F32View::new(gy)?;
                    let gy_vec = gy_view.as_slice();
                    let gx = if x_saved.requires_grad() {
                        let w_view = F32View::new(&w_saved)?;
                        let w_vec = w_view.as_slice();
                        let img_elems = c_in * h * w;
                        let gy_img_elems = c_out * l;
                        let mut dx = crate::pool::take_f32(n * img_elems).unwrap_or_else(|| vec![0.0f32; n * img_elems]);
                        // the input gradient of a 3x3 stride-1 layer is itself such a convolution: of gy (padded by 2 - p) with each
                        // kernel flipped and the channel axes swapped. The Winograd kernel computes it with 2.25x fewer multiplications
                        // than the GEMM and writes every element of dx (no zeroing, no scatter-add). Same conditions as the forward
                        // pass's Winograd route (`Highest` keeps the GEMM).
                        #[cfg(feature = "rayon")]
                        let winograd = crate::gemm::precision_mode() != crate::gemm::PrecisionMode::Highest
                            && kh == 3
                            && kw == 3
                            && stride == (1, 1)
                            && dilation == (1, 1)
                            && padding.0 <= 2
                            && padding.1 <= 2
                            && c_in >= 8
                            && c_out >= 8
                            && h >= 4
                            && w >= 4;
                        #[cfg(not(feature = "rayon"))]
                        let winograd = false;
                        #[cfg(feature = "rayon")]
                        if winograd {
                            conv2d_winograd_3x3_f32(gy_vec, w_vec, true, None, &mut dx, n, c_out, out_h, out_w, c_in, 2 - padding.0, 2 - padding.1, h, w);
                        }
                        if !winograd && img_elems > 0 {
                            crate::backend::cpu::par_fill(&mut dx, 0.0);
                            let (hw, khw) = (h * w, kh * kw);
                            // input channels [c0, c0 + cw) of image b: dcols[cw * khw, l] = (rows c0 * khw.. of W^T) @ gy_b[c_out, l],
                            // added back onto those channel planes (col2im). The channel blocks give every thread about three tasks
                            // (one image per thread left the slower cores' share as the critical path); each writes only its planes.
                            let block = |b: usize, c0: usize, dx_blk: &mut [f32]| {
                                let cw = dx_blk.len() / hw;
                                with_f32_scratch(cw * khw * l, |dcols| {
                                    let gy_b = &gy_vec[b * gy_img_elems..(b + 1) * gy_img_elems];
                                    crate::gemm::gemm_f32_strided_seq(w_vec, c0 * khw, 1, kdim as isize, gy_b, 0, l as isize, 1, dcols, cw * khw, c_out, l);
                                    fold_add_seq(dcols, dx_blk, &geom);
                                })
                            };
                            #[cfg(feature = "rayon")]
                            {
                                use rayon::prelude::*;
                                let cb = c_in.div_ceil((3 * rayon::current_num_threads()).div_ceil(n.max(1)).clamp(1, c_in));
                                dx.par_chunks_mut(img_elems).enumerate().for_each(|(b, dx_img)| {
                                    dx_img.par_chunks_mut(cb * hw).enumerate().for_each(|(i, dx_blk)| block(b, i * cb, dx_blk));
                                });
                            }
                            #[cfg(not(feature = "rayon"))]
                            dx.chunks_mut(img_elems).enumerate().for_each(|(b, dx_img)| block(b, 0, dx_img));
                        } else if !winograd {
                            dx.fill(0.0);
                        }
                        Some(Tensor::from_storage(
                            Storage::new_cpu(CpuStorage::F32(dx)),
                            Layout::contiguous(vec![n, c_in, h, w]),
                        ))
                    } else {
                        None
                    };

                    #[cfg_attr(not(feature = "rayon"), allow(unused_labels))]
                    let gw = if w_saved.requires_grad() { 'gw: {
                        let x_view = F32View::new(&x_saved)?;
                        let x_vec = x_view.as_slice();
                        let (hw, khw) = (h * w, kh * kw);
                        let img_elems = c_in * hw;
                        let gy_img_elems = c_out * l;
                        let wlen = c_out * kdim;
                        // weights of 1 MB and up (a ViT patch embedding, a deep strided layer): dW = gy [c_out, n * l] x the batch's
                        // columns transposed, one parallel GEMM with the whole batch as its inner dimension. The task grid below gave
                        // such a layer a few dozen tasks, each holding a partial of dW past its core's L2 and adding image by image
                        // (patch embedding 8 x 196 x 768: dW 2.1x the reference's time). The same bounds as the forward's batched
                        // route (columns up to 32 MB).
                        #[cfg(feature = "rayon")]
                        if wlen >= 1 << 18 && kdim * n * l <= 1 << 23 && n * l >= 256 {
                            let nl = n * l;
                            let cols = im2col_batched_f32(x_vec, n, c_in, &geom);
                            // gy [n, c_out, l] -> [c_out, n, l]
                            let mut gyr = crate::pool::take_f32(c_out * nl).unwrap_or_else(|| vec![0.0f32; c_out * nl]);
                            crate::hot::for_chunks_mut(&mut gyr, nl, |oc, row| {
                                for b in 0..n {
                                    row[b * l..(b + 1) * l].copy_from_slice(&gy_vec[(b * c_out + oc) * l..(b * c_out + oc + 1) * l]);
                                }
                            });
                            let mut dw = crate::pool::take_f32(wlen).unwrap_or_else(|| vec![0.0f32; wlen]);
                            crate::gemm::gemm_f32_strided(&gyr, 0, nl as isize, 1, &cols, 0, 1, nl as isize, &mut dw, c_out, nl, kdim);
                            crate::pool::give(cols);
                            crate::pool::give(gyr);
                            break 'gw Some(Tensor::from_storage(
                                Storage::new_cpu(CpuStorage::F32(dw)),
                                Layout::contiguous(vec![c_out, c_in, kh, kw]),
                            ));
                        }
                        // with AVX2 the products run through `gemm_nn_acc_avx2`, transposed: the partials are dW^T, from the output
                        // gradient transposed once per image to [l, c_out] (`Highest` keeps the GEMM, which sums in f64)
                        #[cfg(all(feature = "rayon", target_arch = "x86_64"))]
                        let gy_t = (c_out % 8 == 0
                            && wlen > 0
                            && crate::gemm::precision_mode() != crate::gemm::PrecisionMode::Highest
                            && crate::backend::simd_x86::has_avx2_fma())
                        .then(|| {
                            let mut t = crate::pool::take_f32(n * gy_img_elems).unwrap_or_else(|| vec![0.0f32; n * gy_img_elems]);
                            if gy_img_elems > 0 {
                                crate::hot::for_chunks_mut(&mut t, gy_img_elems, |b, dst| {
                                    crate::gemm::transpose_pack_lhs(&gy_vec[b * gy_img_elems..(b + 1) * gy_img_elems], 0, l, l, c_out, dst);
                                });
                            }
                            t
                        });
                        #[cfg(not(all(feature = "rayon", target_arch = "x86_64")))]
                        let gy_t: Option<Vec<f32>> = None;
                        // input channels [c0, c0 + cw) of the images `imgs`, summed in image order into `acc`: [c_out, cw * khw], or
                        // its transpose [cw * khw, c_out] with `gy_t`
                        let block = |imgs: std::ops::Range<usize>, c0: usize, cw: usize, acc: &mut [f32]| {
                            let nk = cw * khw;
                            acc.fill(0.0);
                            // AVX2: the positions in tiles whose columns stay in L2 (~128 KB) while they are multiplied, instead of
                            // a whole image's columns (1.2 MB for 11 channels of a 56 x 56 3x3 layer, written out and read back from
                            // L3: dW took 1.8x the reference's time). Tiles are multiples of the kernel's 64-position k block, so
                            // the sums are grouped exactly as over whole images.
                            #[cfg(all(feature = "rayon", target_arch = "x86_64"))]
                            if let Some(gt) = &gy_t {
                                let lc = ((1usize << 15) / nk.max(1)).max(64) / 64 * 64;
                                let lc = lc.min(l.next_multiple_of(64));
                                let padded = padding.0 > 0 || padding.1 > 0;
                                with_f32_scratch(nk * lc, |cols| {
                                    for b in imgs {
                                        let img = &x_vec[b * img_elems + c0 * hw..b * img_elems + (c0 + cw) * hw];
                                        for l0 in (0..l).step_by(lc) {
                                            let lt = lc.min(l - l0);
                                            let tile = &mut cols[..nk * lt];
                                            if padded {
                                                tile.fill(0.0);
                                            }
                                            unfold_fill_block(img, tile, &geom, cw, l0, lt);
                                            // SAFETY: `gy_t` exists only when AVX2 and FMA were detected; c_out is a multiple of 8.
                                            unsafe { gemm_nn_acc_avx2(tile, &gt[b * gy_img_elems + l0 * c_out..], acc, nk, lt, c_out) };
                                        }
                                    }
                                });
                                return;
                            }
                            with_f32_scratch(nk * l + if gy_t.is_some() { 0 } else { c_out * nk }, |buf| {
                                let (cols, tmp) = buf.split_at_mut(nk * l);
                                for b in imgs {
                                    if padding.0 > 0 || padding.1 > 0 {
                                        cols.fill(0.0);
                                    }
                                    unfold_fill_seq(&x_vec[b * img_elems + c0 * hw..b * img_elems + (c0 + cw) * hw], cols, &geom);
                                    #[cfg(all(feature = "rayon", target_arch = "x86_64"))]
                                    if let Some(gt) = &gy_t {
                                        // SAFETY: `gy_t` exists only when AVX2 and FMA were detected; c_out is a multiple of 8.
                                        unsafe { gemm_nn_acc_avx2(cols, &gt[b * gy_img_elems..(b + 1) * gy_img_elems], acc, nk, l, c_out) };
                                        continue;
                                    }
                                    let gy_b = &gy_vec[b * gy_img_elems..(b + 1) * gy_img_elems];
                                    crate::gemm::gemm_f32_strided_seq(gy_b, 0, l as isize, 1, cols, 0, 1, l as isize, tmp, c_out, l, nk);
                                    acc.iter_mut().zip(tmp.iter()).for_each(|(a, &t)| *a += t);
                                }
                            })
                        };
                        let mut dw = crate::pool::take_f32(wlen).unwrap_or_else(|| vec![0.0f32; wlen]);
                        #[cfg(feature = "rayon")]
                        if wlen > 0 {
                            // A grid of tasks, image groups x input-channel blocks, about three per thread so the faster cores take more
                            // of them (one image per thread left the E-cores' share as the critical path: 8 threads were slower than 6).
                            // As few groups as give that many tasks with channel blocks of at least ~24 rows of dW, and that keep each
                            // task's share of the output gradient (which it streams once per image) within ~256 KB, so it stays in
                            // the core's L2: a 128-channel 8x8 layer splits over channels alone, with no partials to add up, while 32
                            // 16x16 images still go in 8 groups (2 groups, 1 MB per task, were 20% slower). Each task sums its images
                            // in order and the partials are added in group order, so dw is the same on every run whichever thread
                            // ran which task. (rayon's fold, used before, allocated fresh zeroed buffers per split, 0.6 MB each at
                            // 128 x 128 channels.) The task target is fixed, not three per thread of the running pool: the
                            // grouping of images decides the rounding of dw, which must not change with the thread count.
                            let target = CONV_BWD_TASKS;
                            let by_tasks = target.div_ceil((c_in * khw / 24).clamp(1, c_in));
                            let by_cache = (n * l * c_out).div_ceil(64 * 1024);
                            let groups = by_tasks.max(by_cache).clamp(1, n.clamp(1, 8));
                            let cb = c_in.div_ceil(target.div_ceil(groups).clamp(1, c_in));
                            let blocks = c_in.div_ceil(cb);
                            let slot = c_out * cb * khw; // one partial per (group, block), sized for a full block
                            let task = |t: usize, acc: &mut [f32]| {
                                let (g, blk) = (t / blocks, t % blocks);
                                let cw = cb.min(c_in - blk * cb);
                                block(g * n / groups..(g + 1) * n / groups, blk * cb, cw, &mut acc[..c_out * cw * khw]);
                            };
                            if gy_t.is_some() {
                                // dW^T [kdim, c_out]: the blocks are consecutive row ranges of it and every partial is already in its
                                // layout, so a single group writes it in place and more add contiguously; one blocked transpose gives dW
                                let mut dwt = crate::pool::take_f32(wlen).unwrap_or_else(|| vec![0.0f32; wlen]);
                                if groups == 1 {
                                    crate::hot::for_chunks_mut(&mut dwt, slot, |t, acc| task(t, acc));
                                } else {
                                    let mut parts = crate::pool::take_f32(groups * blocks * slot).unwrap_or_else(|| vec![0.0f32; groups * blocks * slot]);
                                    crate::hot::for_chunks_mut(&mut parts, slot, |t, acc| task(t, acc));
                                    crate::hot::for_chunks_mut(&mut dwt, slot, |blk, dst| {
                                        for g in 0..groups {
                                            let part = &parts[(g * blocks + blk) * slot..(g * blocks + blk) * slot + dst.len()];
                                            if g == 0 {
                                                dst.copy_from_slice(part);
                                            } else {
                                                dst.iter_mut().zip(part).for_each(|(a, &p)| *a += p);
                                            }
                                        }
                                    });
                                    crate::pool::give(parts);
                                }
                                crate::gemm::transpose_pack_lhs(&dwt, 0, c_out, c_out, kdim, &mut dw);
                                crate::pool::give(dwt);
                            } else {
                                let mut parts = crate::pool::take_f32(groups * blocks * slot).unwrap_or_else(|| vec![0.0f32; groups * blocks * slot]);
                                crate::hot::for_chunks_mut(&mut parts, slot, |t, acc| task(t, acc));
                                crate::hot::for_chunks_mut(&mut dw, kdim, |co, row| {
                                    for blk in 0..blocks {
                                        let nk = cb.min(c_in - blk * cb) * khw;
                                        let dst = &mut row[blk * cb * khw..blk * cb * khw + nk];
                                        for g in 0..groups {
                                            let part = &parts[(g * blocks + blk) * slot + co * nk..(g * blocks + blk) * slot + (co + 1) * nk];
                                            if g == 0 {
                                                dst.copy_from_slice(part);
                                            } else {
                                                dst.iter_mut().zip(part).for_each(|(a, &p)| *a += p);
                                            }
                                        }
                                    }
                                });
                                crate::pool::give(parts);
                            }
                        }
                        #[cfg(not(feature = "rayon"))]
                        block(0..n, 0, c_in, &mut dw);
                        if let Some(t) = gy_t {
                            crate::pool::give(t);
                        }
                        Some(Tensor::from_storage(
                            Storage::new_cpu(CpuStorage::F32(dw)),
                            Layout::contiguous(vec![c_out, c_in, kh, kw]),
                        ))
                    } } else {
                        None
                    };

                    let mut grads = vec![gx, gw];
                    if let Some(bv) = &b_saved {
                        let gb = if bv.requires_grad() {
                            // per channel the images in order (the same sum as before), the channels in parallel
                            let channel = |oc: usize| {
                                (0..n).fold(0.0f32, |acc, b| {
                                    let sl = &gy_vec[(b * c_out + oc) * l..(b * c_out + oc + 1) * l];
                                    acc + crate::backend::simd_x86::sum_f32_slice(sl).unwrap_or_else(|| sl.iter().sum())
                                })
                            };
                            #[cfg(feature = "rayon")]
                            let db: Vec<f32> = {
                                use rayon::prelude::*;
                                if n * c_out * l >= 1 << 16 {
                                    (0..c_out).into_par_iter().map(channel).collect()
                                } else {
                                    (0..c_out).map(channel).collect()
                                }
                            };
                            #[cfg(not(feature = "rayon"))]
                            let db: Vec<f32> = (0..c_out).map(channel).collect();
                            Some(Tensor::from_storage(
                                Storage::new_cpu(CpuStorage::F32(db)),
                                Layout::contiguous(vec![c_out]),
                            ))
                        } else {
                            None
                        };
                        grads.push(gb);
                    }
                    Ok(grads)
                });
                return Ok(Tensor::from_op(
                    out_storage,
                    out_layout,
                    "conv2d",
                    inputs,
                    backward,
                ));
            }
        }
        let cols = self.unfold2d((kh, kw), stride, padding, dilation)?; // [N, C_in*kH*kW, L]
        let w_flat = weight.reshape(&[1, c_out, c_in * kh * kw])?;
        let out = w_flat.matmul(&cols)?.reshape(&[n, c_out, out_h, out_w])?;
        match bias {
            Some(b) => out.add(&b.reshape(&[1, c_out, 1, 1])?),
            None => Ok(out),
        }
    }

    /// 1D convolution on `input: [N, C_in, L]` with `weight: [C_out, C_in, K]`.
    pub fn conv1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Result<Tensor> {
        if self.ndim() != 3 || weight.ndim() != 3 {
            return Err(Error::Msg("conv1d requires 3D input and 3D weight".into()));
        }
        let x4 = self.unsqueeze(2)?; // [N, C_in, 1, L]
        let w4 = weight.unsqueeze(2)?; // [C_out, C_in, 1, K]
        let y4 = x4.conv2d(&w4, bias, (1, stride), (0, padding), (1, dilation))?;
        y4.squeeze_axis(2)
    }

    /// Grouped 1D convolution supporting `groups >= 1`.
    pub fn conv1d_grouped(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Tensor> {
        if self.ndim() != 3 || weight.ndim() != 3 {
            return Err(Error::Msg("conv1d requires 3D input and 3D weight".into()));
        }
        let x4 = self.unsqueeze(2)?; // [N, C_in, 1, L]
        let w4 = weight.unsqueeze(2)?; // [C_out, C_in / groups, 1, K]
        let y4 = x4.conv2d_grouped(&w4, bias, (1, stride), (0, padding), (1, dilation), groups)?;
        y4.squeeze_axis(2)
    }

    /// 2D Max Pooling over `[N, C, H, W]`.
    pub fn max_pool2d(
        &self,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg(
                "max_pool2d expects 4D tensor [N, C, H, W]".into(),
            ));
        }
        let (n, c, h, w) = (
            self.shape()[0],
            self.shape()[1],
            self.shape()[2],
            self.shape()[3],
        );
        let (kh, kw) = kernel_size;
        if kh == 0 || kw == 0 {
            return Err(Error::Msg(
                "max_pool2d: kernel_size must be positive".into(),
            ));
        }
        if stride.0 == 0 || stride.1 == 0 {
            return Err(Error::Msg("max_pool2d: stride must be positive".into()));
        }
        if h + 2 * padding.0 < kh || w + 2 * padding.1 < kw {
            return Err(Error::Msg(
                "max_pool2d: kernel size exceeds padded input".into(),
            ));
        }
        // reference behaviour: padding may be at most half the kernel (per side).
        if 2 * padding.0 > kh || 2 * padding.1 > kw {
            return Err(Error::Msg(format!(
                "max_pool2d: padding ({}, {}) must be at most half of kernel size ({kh}, {kw})",
                padding.0, padding.1
            )));
        }
        let out_h = (h + 2 * padding.0 - kh) / stride.0 + 1;
        let out_w = (w + 2 * padding.1 - kw) / stride.1 + 1;
        let l = out_h * out_w;

        // contiguous f32 host images: one direct pass per plane (the general path below builds an im2col copy kh*kw
        // times the size of the input and reduces it)
        let geom = UnfoldGeom { h, w, kh, kw, sh: stride.0, sw: stride.1, ph: padding.0, pw: padding.1, dh: 1, dw: 1, out_h, out_w };
        let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
        if let Some(g) = crate::backend::cuda_ops::ConvGeo::new(n, c, h, w, kernel_size, stride, padding, (1, 1), out_h, out_w)
            && let Some((storage, arg)) = self.storage().cuda_max_pool(self.layout(), &g, needs_grad)?
        {
            let out_layout = Layout::contiguous(vec![n, c, out_h, out_w]);
            let Some(arg) = arg else { return Ok(Tensor::from_storage(storage, out_layout)) };
            return Ok(Tensor::from_op(storage, out_layout, "max_pool2d", vec![self.clone()], move |gy| {
                let gy = gy.contiguous()?;
                if let Some(gx) = gy.storage().cuda_max_pool_bwd(gy.layout(), &arg, &g)? {
                    return Ok(vec![Some(Tensor::from_storage(gx, Layout::contiguous(vec![n, c, h, w])))]);
                }
                Err(Error::Msg("max_pool2d backward: the gradient is not on the CUDA device of the forward pass".into()))
            }));
        }
        let direct = with_f32_host(self, |src| {
            let mut out = crate::pool::take_f32(n * c * l).unwrap_or_else(|| vec![0.0; n * c * l]);
            let mut arg = if needs_grad { vec![0i64; n * c * l] } else { Vec::new() };
            max_pool_fill(src, &mut out, &mut arg, &geom);
            (out, arg)
        })?;
        if let Some((out, arg)) = direct {
            let storage = Storage::new_cpu(CpuStorage::F32(out));
            let out_layout = Layout::contiguous(vec![n, c, out_h, out_w]);
            if !needs_grad {
                return Ok(Tensor::from_storage(storage, out_layout));
            }
            let arg_v = std::sync::Arc::new(arg);
            let arg = Tensor::from_slice(&arg_v[..], &[n, c, l])?;
            return Ok(Tensor::from_op(storage, out_layout, "max_pool2d", vec![self.clone()], move |g| {
                // plain backward of a float32 host gradient: each plane adds its outputs' gradients at the winning input
                // positions, planes in parallel (the general scatter_add below, after a zero tensor, took ~8x the
                // reference's backward for a 16x32x32x32 input)
                if !crate::tensor::is_grad_enabled() && g.device().is_cpu() && g.dtype() == DType::F32 && !g.requires_grad() {
                    let gc = g.contiguous()?;
                    let gv_owned;
                    let gv: &[f32] = {
                        gv_owned = with_f32_host(&gc, |v| v.to_vec())?.unwrap_or_default();
                        &gv_owned
                    };
                    let hw = h * w;
                    let mut out = crate::pool::take_f32(n * c * hw).unwrap_or_else(|| vec![0.0; n * c * hw]);
                    let plane = |(pl, dst): (usize, &mut [f32])| {
                        dst.fill(0.0);
                        let (a, gg) = (&arg_v[pl * l..(pl + 1) * l], &gv[pl * l..(pl + 1) * l]);
                        for (&ai, &gi) in a.iter().zip(gg) {
                            dst[ai as usize] += gi;
                        }
                    };
                    #[cfg(feature = "rayon")]
                    {
                        use rayon::prelude::*;
                        if n * c * hw >= 1 << 16 {
                            out.par_chunks_mut(hw.max(1)).enumerate().for_each(plane);
                        } else {
                            out.chunks_mut(hw.max(1)).enumerate().for_each(plane);
                        }
                    }
                    #[cfg(not(feature = "rayon"))]
                    out.chunks_mut(hw.max(1)).enumerate().for_each(plane);
                    let gx = Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(vec![n, c, h, w]));
                    return Ok(vec![Some(gx)]);
                }
                // each output sends its gradient to the input position that won its window
                let zeros = Tensor::zeros(&[n, c, h * w], g.dtype(), &g.device())?;
                Ok(vec![Some(zeros.scatter_add(2, &arg, &g.reshape(&[n, c, l])?)?.reshape(&[n, c, h, w])?)])
            }));
        }
        let cols = self.unfold2d(kernel_size, stride, padding, (1, 1))?; // [N, C*kh*kw, L]
        // unfold zero-fills padding, which would win over all-negative windows;
        // exclude padded entries (reference behaviour). Skipped for bool, where the
        // zero fill (false) already loses correctly, and when unpadded.
        // The -inf fill saturates to the dtype minimum for integer inputs.
        let cols = if (padding.0 != 0 || padding.1 != 0) && self.dtype() != DType::Bool {
            let validity = self
                .ones_like()?
                .unfold2d(kernel_size, stride, padding, (1, 1))?;
            let is_real = validity.gt(&validity.zeros_like()?)?;
            let fill = cols.full_like(f64::NEG_INFINITY)?;
            Tensor::where_cond(&is_real, &cols, &fill)?
        } else {
            cols
        };
        let cols_reshaped = cols.reshape(&[n, c, kh * kw, l])?;
        cols_reshaped
            .max_axis(2, false)?
            .reshape(&[n, c, out_h, out_w])
    }

    /// 2D Average Pooling over `[N, C, H, W]`.
    pub fn avg_pool2d(
        &self,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg(
                "avg_pool2d expects 4D tensor [N, C, H, W]".into(),
            ));
        }
        let (n, c, h, w) = (
            self.shape()[0],
            self.shape()[1],
            self.shape()[2],
            self.shape()[3],
        );
        let (kh, kw) = kernel_size;
        if kh == 0 || kw == 0 {
            return Err(Error::Msg(
                "avg_pool2d: kernel_size must be positive".into(),
            ));
        }
        if stride.0 == 0 || stride.1 == 0 {
            return Err(Error::Msg("avg_pool2d: stride must be positive".into()));
        }
        if h + 2 * padding.0 < kh || w + 2 * padding.1 < kw {
            return Err(Error::Msg(
                "avg_pool2d: kernel size exceeds padded input".into(),
            ));
        }
        // reference behaviour: padding may be at most half the kernel (per side).
        if 2 * padding.0 > kh || 2 * padding.1 > kw {
            return Err(Error::Msg(format!(
                "avg_pool2d: padding ({}, {}) must be at most half of kernel size ({kh}, {kw})",
                padding.0, padding.1
            )));
        }
        let out_h = (h + 2 * padding.0 - kh) / stride.0 + 1;
        let out_w = (w + 2 * padding.1 - kw) / stride.1 + 1;
        let l = out_h * out_w;

        let cols = self.unfold2d(kernel_size, stride, padding, (1, 1))?;
        let cols_reshaped = cols.reshape(&[n, c, kh * kw, l])?;
        cols_reshaped
            .mean_axis(2, false)?
            .reshape(&[n, c, out_h, out_w])
    }

    /// Global average pooling `[N, C, H, W] -> [N, C, 1, 1]`.
    pub fn global_avg_pool2d(&self) -> Result<Tensor> {
        self.mean_axes(&[2, 3], true)
    }

    /// Grouped 2D convolution supporting `groups >= 1` (including depthwise `groups == C_in`).
    /// `input: [N, C_in, H, W]`, `weight: [C_out, C_in / groups, kH, kW]`.
    pub fn conv2d_grouped(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> Result<Tensor> {
        if let Some((x, w)) = crate::amp::lowp_pair(self, weight)? {
            let b = bias.map(crate::amp::autocast_cast).transpose()?;
            return x.conv2d_grouped(&w, b.as_ref(), stride, padding, dilation, groups);
        }
        if groups == 1 {
            return self.conv2d(weight, bias, stride, padding, dilation);
        }
        if groups == 0 {
            return Err(Error::Msg("conv2d_grouped: groups must be positive".into()));
        }
        if self.ndim() != 4 || weight.ndim() != 4 {
            return Err(Error::Msg(format!(
                "conv2d_grouped expects 4D input/weight, got {:?}/{:?}",
                self.shape(),
                weight.shape()
            )));
        }
        let c_in = self.shape()[1];
        let c_out = weight.shape()[0];
        if c_in % groups != 0 || c_out % groups != 0 {
            return Err(Error::Msg(
                "conv2d_grouped: in_channels and out_channels must be divisible by groups".into(),
            ));
        }
        // With zero channels the divisibility check passes for any `groups`
        // (0 % g == 0); bound it so the loop below cannot spin uselessly.
        if groups > c_in.max(c_out).max(1) {
            return Err(Error::Msg(format!(
                "conv2d_grouped: groups ({groups}) exceeds channels [{c_in}, {c_out}]"
            )));
        }
        // a few input channels per group (up to 16 when there are many groups): the direct kernel (one convolution per group
        // was 6x the reference's time at 32 groups); wider groups are better served by `conv2d`'s own kernels
        if c_in / groups <= if groups >= 16 { 16 } else { 8 }
            && let Some(t) = crate::nn::conv_ext::depthwise_conv2d(self, weight, bias, stride, padding, dilation, groups)?
        {
            return Ok(t);
        }
        self.conv2d_grouped_loop(weight, bias, stride, padding, dilation, groups)
    }

    /// The grouped convolution as one `conv2d` per group and a concatenation (the general path, and the recorded form
    /// behind the depthwise kernel's higher-order gradients).
    pub(crate) fn conv2d_grouped_loop(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> Result<Tensor> {
        let (c_in, c_out) = (self.shape()[1], weight.shape()[0]);
        let cin_g = c_in / groups;
        let cout_g = c_out / groups;
        let mut group_outs = Vec::with_capacity(groups);
        for g in 0..groups {
            // a contiguous copy of the group's channels: a channel slice of a batch is a strided view, which kept `conv2d` off its
            // Winograd / AVX2 kernels (5x the reference's time for groups = 4)
            let xg = self.narrow(1, g * cin_g, cin_g)?.contiguous()?;
            let wg = weight.narrow(0, g * cout_g, cout_g)?;
            let bg = match bias {
                Some(b) => Some(b.narrow(0, g * cout_g, cout_g)?),
                None => None,
            };
            group_outs.push(xg.conv2d(&wg, bg.as_ref(), stride, padding, dilation)?);
        }
        Self::cat(&group_outs, 1)
    }

    /// 2D Transposed Convolution (`ConvTranspose2d` / deconvolution) on `input: [N, C_in, H, W]`
    /// with `weight: [C_in, C_out, kH, kW]` and optional `bias: [C_out]`.
    /// Implemented via differentiable `matmul` + [`Tensor::fold2d`] (`col2im`)!
    pub fn conv_transpose2d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: (usize, usize),
        padding: (usize, usize),
        output_padding: (usize, usize),
        dilation: (usize, usize),
    ) -> Result<Tensor> {
        if self.ndim() != 4 || weight.ndim() != 4 {
            return Err(Error::Msg(
                "conv_transpose2d requires 4D input [N, C_in, H, W] and 4D weight [C_in, C_out, kH, kW]"
                    .into(),
            ));
        }
        let (n, c_in, h, w) = (
            self.shape()[0],
            self.shape()[1],
            self.shape()[2],
            self.shape()[3],
        );
        let (wc_in, c_out, kh, kw) = (
            weight.shape()[0],
            weight.shape()[1],
            weight.shape()[2],
            weight.shape()[3],
        );
        if c_in != wc_in {
            return Err(Error::ShapeMismatch {
                op: "conv_transpose2d",
                expected: vec![c_in, c_out, kh, kw],
                got: weight.shape().to_vec(),
            });
        }
        if kh == 0 || kw == 0 {
            return Err(Error::Msg(
                "conv_transpose2d: kernel size must be positive".into(),
            ));
        }
        if h == 0 || w == 0 {
            return Err(Error::Msg(
                "conv_transpose2d: input must have non-empty spatial dims".into(),
            ));
        }
        let conv_t_out =
            |x: usize, s: usize, p: usize, d: usize, k: usize, op: usize| -> Result<usize> {
                let eff = (d as u128) * ((k - 1) as u128) + 1;
                let base = ((x - 1) as u128) * (s as u128) + eff + (op as u128);
                let sub = 2 * (p as u128);
                if base < sub {
                    return Err(Error::Msg(
                        "conv_transpose2d: padding exceeds the upsampled output size".into(),
                    ));
                }
                usize::try_from(base - sub)
                    .map_err(|_| Error::Msg("conv_transpose2d: output size overflows usize".into()))
            };
        let out_h = conv_t_out(h, stride.0, padding.0, dilation.0, kh, output_padding.0)?;
        let out_w = conv_t_out(w, stride.1, padding.1, dilation.1, kw, output_padding.1)?;
        if stride.0 == 0 || stride.1 == 0 {
            return Err(Error::Msg(
                "conv_transpose2d: stride must be positive".into(),
            ));
        }
        if dilation.0 == 0 || dilation.1 == 0 {
            return Err(Error::Msg(
                "conv_transpose2d: dilation must be positive".into(),
            ));
        }
        // reference behaviour: output_padding must be smaller than stride or dilation (per dim).
        for (o, s, d, name) in [
            (output_padding.0, stride.0, dilation.0, "height"),
            (output_padding.1, stride.1, dilation.1, "width"),
        ] {
            if o >= s && o >= d {
                return Err(Error::Msg(format!(
                    "conv_transpose2d: output_padding ({o}) must be smaller than stride ({s}) or dilation ({d}) ({name})"
                )));
            }
        }
        let l = h * w;

        // weight: [C_in, C_out * kH * kW] -> transpose -> [1, C_out * kH * kW, C_in]
        let col_c = c_out
            .checked_mul(kh)
            .and_then(|v| v.checked_mul(kw))
            .ok_or_else(|| Error::Msg("conv_transpose2d: channel arithmetic overflows".into()))?;
        // computed without a graph: the op's own backward below takes the gradients to the input and the weight
        let w_mat = weight.detach().reshape(&[c_in, col_c])?.t()?.unsqueeze(0)?;
        let x_flat = self.detach().reshape(&[n, c_in, l])?;
        let cols = w_mat.matmul(&x_flat)?; // [N, C_out * kH * kW, L]
        // Scatter over the input grid (h, w): with output_padding the output is
        // bigger than fold2d's forward-size check accepts, so bypass it; the
        // fringe cells no window covers stay zero.
        let gpu_img = match crate::backend::cuda_ops::ConvGeo::new(n, c_out, out_h, out_w, (kh, kw), stride, padding, dilation, h, w) {
            Some(g) => cols.storage().cuda_col2im(cols.layout(), &g)?,
            None => None,
        };
        let out_shape = vec![n, c_out, out_h, out_w];
        let geo = Fold2dGeo {
            h: out_h,
            w: out_w,
            gh: h,
            gw: w,
            kh,
            kw,
            sh: stride.0,
            sw: stride.1,
            ph: padding.0,
            pw: padding.1,
            dh: dilation.0,
            dw: dilation.1,
        };
        let storage = if let Some(s) = gpu_img {
            s
        } else if let Some(img) = Self::fold2d_scatter_f32(&cols, n, c_out, col_c, geo)? {
            Storage::new_cpu(CpuStorage::F32(img))
        } else {
            let col_vec = cols.to_vec::<f64>()?;
            let img = Self::fold2d_scatter(&col_vec, n, c_out, col_c, geo)?;
            let cpu = CpuStorage::F64(img).to_dtype(&Layout::contiguous(out_shape.clone()), self.dtype())?;
            Storage::new_cpu(cpu).to_device(&Layout::contiguous(out_shape.clone()), &self.device())?
        };
        // The unfolded gradient spans the full (H', W') grid; keep the (h, w)
        // subgrid whose columns exist (a no-op view when output_padding = 0).
        let eff_kh = (dilation.0 as u128) * ((kh - 1) as u128) + 1;
        let eff_kw = (dilation.1 as u128) * ((kw - 1) as u128) + 1;
        let full_gh = usize::try_from(
            (out_h as u128 + 2 * (padding.0 as u128) - eff_kh) / (stride.0 as u128) + 1,
        )
        .map_err(|_| Error::Msg("conv_transpose2d: gradient grid overflows".into()))?;
        let full_gw = usize::try_from(
            (out_w as u128 + 2 * (padding.1 as u128) - eff_kw) / (stride.1 as u128) + 1,
        )
        .map_err(|_| Error::Msg("conv_transpose2d: gradient grid overflows".into()))?;
        let (x_saved, w_saved) = (self.clone(), weight.clone());
        let out = Tensor::from_op(
            storage,
            Layout::contiguous(out_shape),
            "conv_transpose2d",
            vec![self.clone(), weight.clone()],
            move |g| {
                // input gradient: the forward convolution of `g` with the same weight (the direct kernels, no column matrix),
                // cropped to the (h, w) grid when output_padding grew the output
                let gx = if x_saved.requires_grad() {
                    let full = g.conv2d(&w_saved, None, stride, padding, dilation)?;
                    Some(if (full_gh, full_gw) == (h, w) { full } else { full.narrow(2, 0, h)?.narrow(3, 0, w)? })
                } else {
                    None
                };
                // weight gradient: sum over images of x_n · cols(g)_n^T, with the columns over the (h, w) subgrid
                let gw = if w_saved.requires_grad() {
                    let sub = g
                        .unfold2d((kh, kw), stride, padding, dilation)?
                        .reshape(&[n, col_c, full_gh, full_gw])?
                        .narrow(2, 0, h)?
                        .narrow(3, 0, w)?
                        .reshape(&[n, col_c, l])?;
                    let x_flat = x_saved.reshape(&[n, c_in, l])?;
                    Some(x_flat.matmul(&sub.transpose(1, 2)?)?.sum_axis(0, false)?.reshape(&[c_in, c_out, kh, kw])?)
                } else {
                    None
                };
                Ok(vec![gx, gw])
            },
        );
        match bias {
            Some(b) => out.add(&b.reshape(&[1, c_out, 1, 1])?),
            None => Ok(out),
        }
    }

    /// 1D Transposed Convolution on `input: [N, C_in, L]` with `weight: [C_in, C_out, K]`.
    pub fn conv_transpose1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
    ) -> Result<Tensor> {
        let x4 = self.unsqueeze(2)?;
        let w4 = weight.unsqueeze(2)?;
        let y4 = x4.conv_transpose2d(
            &w4,
            bias,
            (1, stride),
            (0, padding),
            (0, output_padding),
            (1, dilation),
        )?;
        y4.squeeze_axis(2)
    }

    /// 1D Max Pooling over `[N, C, L]`.
    pub fn max_pool1d(&self, kernel_size: usize, stride: usize, padding: usize) -> Result<Tensor> {
        if self.ndim() != 3 {
            return Err(Error::Msg("max_pool1d expects 3D input [N, C, L]".into()));
        }
        let x4 = self.unsqueeze(2)?;
        let y4 = x4.max_pool2d((1, kernel_size), (1, stride), (0, padding))?;
        y4.squeeze_axis(2)
    }

    /// 1D Average Pooling over `[N, C, L]`.
    pub fn avg_pool1d(&self, kernel_size: usize, stride: usize, padding: usize) -> Result<Tensor> {
        if self.ndim() != 3 {
            return Err(Error::Msg("avg_pool1d expects 3D input [N, C, L]".into()));
        }
        let x4 = self.unsqueeze(2)?;
        let y4 = x4.avg_pool2d((1, kernel_size), (1, stride), (0, padding))?;
        y4.squeeze_axis(2)
    }

    /// Adaptive 1D average pooling to target length `output_size` (`[N, C, L] -> [N, C, output_size]`).
    pub fn adaptive_avg_pool1d(&self, output_size: usize) -> Result<Tensor> {
        if self.ndim() != 3 {
            return Err(Error::Msg(
                "adaptive_avg_pool1d expects 3D input [N, C, L]".into(),
            ));
        }
        let x4 = self.unsqueeze(2)?;
        let y4 = x4.adaptive_avg_pool2d((1, output_size))?;
        y4.squeeze_axis(2)
    }

    /// Adaptive 1D max pooling to target length `output_size` (`[N, C, L] -> [N, C, output_size]`).
    pub fn adaptive_max_pool1d(&self, output_size: usize) -> Result<Tensor> {
        if self.ndim() != 3 {
            return Err(Error::Msg(
                "adaptive_max_pool1d expects 3D input [N, C, L]".into(),
            ));
        }
        let x4 = self.unsqueeze(2)?;
        let y4 = x4.adaptive_max_pool2d((1, output_size))?;
        y4.squeeze_axis(2)
    }

    /// 1D Power-average ($L_p$) pooling: $(\sum x^p)^{1/p}$ over `[N, C, L]`.
    pub fn lp_pool1d(&self, norm_type: f64, kernel_size: usize, stride: usize) -> Result<Tensor> {
        if self.ndim() != 3 {
            return Err(Error::Msg("lp_pool1d expects 3D input [N, C, L]".into()));
        }
        if norm_type.is_infinite() {
            return self.abs()?.max_pool1d(kernel_size, stride, 0);
        }
        let p_powered = self.abs()?.powf(norm_type)?;
        let summed = p_powered
            .avg_pool1d(kernel_size, stride, 0)?
            .mul_scalar(kernel_size as f64)?;
        summed.powf(1.0 / norm_type)
    }

    /// 2D Power-average ($L_p$) pooling: $(\sum x^p)^{1/p}$ over `[N, C, H, W]`.
    pub fn lp_pool2d(
        &self,
        norm_type: f64,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg("lp_pool2d expects 4D input [N, C, H, W]".into()));
        }
        if norm_type.is_infinite() {
            return self.abs()?.max_pool2d(kernel_size, stride, (0, 0));
        }
        let p_powered = self.abs()?.powf(norm_type)?;
        let (kh, kw) = kernel_size;
        let summed = p_powered
            .avg_pool2d(kernel_size, stride, (0, 0))?
            .mul_scalar((kh * kw) as f64)?;
        summed.powf(1.0 / norm_type)
    }

    /// Adaptive 2D average pooling to any target spatial size `(out_h, out_w)`.
    pub fn adaptive_avg_pool2d(&self, output_size: (usize, usize)) -> Result<Tensor> {
        self.adaptive_pool2d(output_size, false)
    }

    /// Adaptive 2D max pooling to any target spatial size `(out_h, out_w)`.
    pub fn adaptive_max_pool2d(&self, output_size: (usize, usize)) -> Result<Tensor> {
        self.adaptive_pool2d(output_size, true)
    }

    fn adaptive_pool2d(&self, output_size: (usize, usize), is_max: bool) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg("adaptive_pool2d expects 4D [N, C, H, W]".into()));
        }
        let (h, w) = (self.shape()[2], self.shape()[3]);
        let (oh, ow) = output_size;
        if oh == 1 && ow == 1 && !is_max {
            return self.global_avg_pool2d();
        }
        // Cap the output BEFORE the oh*ow patch loop: huge sizes would spin
        // (and overflow (i+1)*h) long before any downstream check fires.
        crate::limits::check_elements(
            "adaptive_pool2d",
            &[self.shape()[0], self.shape()[1], oh, ow],
        )?;
        if !is_max && let Some(t) = self.adaptive_avg_fused(oh, ow)? {
            return Ok(t);
        }
        let mut row_tensors = Vec::with_capacity(oh);
        for i in 0..oh {
            let h_start = (i * h) / oh;
            let h_end = ((i + 1) * h).div_ceil(oh).max(h_start + 1);
            let h_slice = self.narrow(2, h_start, h_end - h_start)?;
            let mut col_tensors = Vec::with_capacity(ow);
            for j in 0..ow {
                let w_start = (j * w) / ow;
                let w_end = ((j + 1) * w).div_ceil(ow).max(w_start + 1);
                let patch = h_slice.narrow(3, w_start, w_end - w_start)?;
                let pooled = if is_max {
                    patch.max_axis(2, true)?.max_axis(3, true)?
                } else {
                    patch.mean_axes(&[2, 3], true)?
                };
                col_tensors.push(pooled);
            }
            row_tensors.push(Self::cat(&col_tensors, 3)?);
        }
        Self::cat(&row_tensors, 2)
    }

    /// The input rows (or columns) `[start, end)` of adaptive-pooling bin `i` of `n_out` over `n_in`.
    fn adaptive_bin(i: usize, n_in: usize, n_out: usize) -> (usize, usize) {
        let s = (i * n_in) / n_out;
        (s, ((i + 1) * n_in).div_ceil(n_out).max(s + 1))
    }

    /// Adaptive average pooling of a contiguous host `F32` `[N, C, H, W]` in one pass (each bin summed in f64, as a mean
    /// over the patch), `None` for other dtypes, devices and layouts; the composite built `oh * ow` patch means and two
    /// concatenations. The backward ([`Tensor::adaptive_avg_scatter`]) is the adjoint, whose own backward is this pooling.
    fn adaptive_avg_fused(&self, oh: usize, ow: usize) -> Result<Option<Tensor>> {
        let (n, c, h, w) = (self.shape()[0], self.shape()[1], self.shape()[2], self.shape()[3]);
        if self.dtype() != DType::F32 || !self.device().is_cpu() || oh == 0 || ow == 0 || h == 0 || w == 0 || n * c == 0 {
            return Ok(None);
        }
        let len = n * c * oh * ow;
        let mut out = crate::pool::take_f32(len).unwrap_or_else(|| vec![0.0f32; len]);
        let done = with_f32_host(self, |x| {
            crate::hot::for_chunks_mut(&mut out, oh * ow, |p, o| {
                let src = &x[p * h * w..(p + 1) * h * w];
                for i in 0..oh {
                    let (hs, he) = Self::adaptive_bin(i, h, oh);
                    for j in 0..ow {
                        let (ws, we) = Self::adaptive_bin(j, w, ow);
                        let mut sum = 0.0f64;
                        for r in hs..he {
                            sum += src[r * w + ws..r * w + we].iter().map(|&v| v as f64).sum::<f64>();
                        }
                        o[i * ow + j] = (sum / ((he - hs) * (we - ws)) as f64) as f32;
                    }
                }
            });
        })?;
        if done.is_none() {
            return Ok(None);
        }
        let storage = Storage::new_cpu(CpuStorage::F32(out));
        let layout = Layout::contiguous(vec![n, c, oh, ow]);
        if !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
            return Ok(Some(Tensor::from_storage(storage, layout)));
        }
        Ok(Some(Tensor::from_op(storage, layout, "adaptive_avg_pool2d", vec![self.clone()], move |g| {
            Ok(vec![Some(g.adaptive_avg_scatter(h, w)?)])
        })))
    }

    /// The adjoint of [`Tensor::adaptive_avg_fused`]: each value of `self` `[N, C, oh, ow]` spread evenly over its bin of an
    /// `[N, C, h, w]` image (bins that overlap add).
    fn adaptive_avg_scatter(&self, h: usize, w: usize) -> Result<Tensor> {
        let g = self.contiguous()?;
        let (n, c, oh, ow) = (g.shape()[0], g.shape()[1], g.shape()[2], g.shape()[3]);
        let len = n * c * h * w;
        let mut out = crate::pool::take_f32(len).unwrap_or_else(|| vec![0.0f32; len]);
        let done = with_f32_host(&g, |x| {
            crate::hot::for_chunks_mut(&mut out, h * w, |p, o| {
                o.fill(0.0);
                let src = &x[p * oh * ow..(p + 1) * oh * ow];
                for i in 0..oh {
                    let (hs, he) = Self::adaptive_bin(i, h, oh);
                    for j in 0..ow {
                        let (ws, we) = Self::adaptive_bin(j, w, ow);
                        let v = (src[i * ow + j] as f64 / ((he - hs) * (we - ws)) as f64) as f32;
                        for r in hs..he {
                            o[r * w + ws..r * w + we].iter_mut().for_each(|d| *d += v);
                        }
                    }
                }
            });
        })?;
        if done.is_none() {
            return Err(Error::Msg("adaptive_avg_pool2d backward: gradient must be a host f32 tensor".into()));
        }
        let storage = Storage::new_cpu(CpuStorage::F32(out));
        let layout = Layout::contiguous(vec![n, c, h, w]);
        if !(crate::tensor::is_grad_enabled() && g.requires_grad()) {
            return Ok(Tensor::from_storage(storage, layout));
        }
        Ok(Tensor::from_op(storage, layout, "adaptive_avg_pool2d_backward", vec![g.clone()], move |gg| {
            gg.adaptive_avg_fused(oh, ow)?.map(|t| vec![Some(t)]).ok_or_else(|| Error::Msg("adaptive_avg_pool2d double backward: host f32 only".into()))
        }))
    }

    /// Differentiable 2D nearest-neighbor upsampling to `output_size = (out_h, out_w)`.
    pub fn upsample_nearest2d(&self, output_size: (usize, usize)) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg(
                "upsample_nearest2d expects 4D [N, C, H, W]".into(),
            ));
        }
        let (h, w) = (self.shape()[2], self.shape()[3]);
        let (oh, ow) = output_size;
        if h == 0 || w == 0 {
            return Err(Error::Msg(
                "upsample_nearest2d: input spatial dims must be non-empty".into(),
            ));
        }
        let (n, c) = (self.shape()[0], self.shape()[1]);
        // Cap the output BEFORE building oh+ow index vectors: huge sizes would
        // hang here, and i*h would wrap and silently sample wrong pixels.
        // (With an empty batch/channels the product check cannot bound oh/ow,
        // so return the empty output directly instead of looping oh*ow times.)
        crate::limits::check_elements("upsample_nearest2d", &[n, c, oh, ow])?;
        // Bound oh*ow on its own too: with an empty batch/channels the product
        // above is 0 and cannot bound the spatial dims for stride computation.
        crate::limits::check_elements("upsample_nearest2d", &[oh, ow])?;
        if n == 0 || c == 0 {
            return Tensor::zeros(&[n, c, oh, ow], self.dtype(), &self.device());
        }
        let idx_h: Vec<i64> = (0..oh).map(|i| ((i * h) / oh).min(h - 1) as i64).collect();
        let idx_w: Vec<i64> = (0..ow).map(|j| ((j * w) / ow).min(w - 1) as i64).collect();
        let th = Tensor::from_slice_on(&idx_h, &[oh], &self.device())?;
        let tw = Tensor::from_slice_on(&idx_w, &[ow], &self.device())?;
        self.index_select(2, &th)?.index_select(3, &tw)
    }

    /// Differentiable 2D bilinear interpolation to `output_size = (out_h, out_w)`.
    pub fn upsample_bilinear2d(
        &self,
        output_size: (usize, usize),
        align_corners: bool,
    ) -> Result<Tensor> {
        if self.ndim() != 4 {
            return Err(Error::Msg(
                "upsample_bilinear2d expects 4D [N, C, H, W]".into(),
            ));
        }
        let (h, w) = (self.shape()[2], self.shape()[3]);
        let (oh, ow) = output_size;
        let dev = self.device();
        let dtype = self.dtype();
        if h == 0 || w == 0 {
            return Err(Error::Msg(
                "upsample_bilinear2d: input spatial dims must be non-empty".into(),
            ));
        }
        let (n, c) = (self.shape()[0], self.shape()[1]);
        // Cap the output BEFORE the oh+ow weight loops (same hang rationale as
        // upsample_nearest2d); empty batch/channels return the empty output.
        crate::limits::check_elements("upsample_bilinear2d", &[n, c, oh, ow])?;
        // Bound oh*ow on its own too: with an empty batch/channels the product
        // above is 0 and cannot bound the spatial dims for stride computation.
        crate::limits::check_elements("upsample_bilinear2d", &[oh, ow])?;
        if n == 0 || c == 0 {
            return Tensor::zeros(&[n, c, oh, ow], dtype, &dev);
        }

        let compute_axis_weights =
            |in_len: usize, out_len: usize| -> (Vec<i64>, Vec<i64>, Vec<f64>) {
                let mut i0 = Vec::with_capacity(out_len);
                let mut i1 = Vec::with_capacity(out_len);
                let mut lam = Vec::with_capacity(out_len);
                for o in 0..out_len {
                    let src = if in_len == 1 {
                        0.0
                    } else if align_corners && out_len > 1 {
                        (o as f64) * ((in_len - 1) as f64) / ((out_len - 1) as f64)
                    } else {
                        ((o as f64 + 0.5) * (in_len as f64) / (out_len as f64) - 0.5).max(0.0)
                    };
                    let lo = (src.floor() as usize).min(in_len - 1);
                    let hi = (lo + 1).min(in_len - 1);
                    i0.push(lo as i64);
                    i1.push(hi as i64);
                    lam.push(src - (lo as f64));
                }
                (i0, i1, lam)
            };

        let (h0, h1, wy_vec) = compute_axis_weights(h, oh);
        let (w0, w1, wx_vec) = compute_axis_weights(w, ow);

        let th0 = Tensor::from_slice_on(&h0, &[oh], &dev)?;
        let th1 = Tensor::from_slice_on(&h1, &[oh], &dev)?;
        let tw0 = Tensor::from_slice_on(&w0, &[ow], &dev)?;
        let tw1 = Tensor::from_slice_on(&w1, &[ow], &dev)?;

        let wy = Tensor::from_slice_on(&wy_vec, &[1, 1, oh, 1], &dev)?.to_dtype(dtype)?;
        let wy_inv = wy.neg()?.add_scalar(1.0)?;
        let wx = Tensor::from_slice_on(&wx_vec, &[1, 1, 1, ow], &dev)?.to_dtype(dtype)?;
        let wx_inv = wx.neg()?.add_scalar(1.0)?;

        let top = self.index_select(2, &th0)?;
        let bot = self.index_select(2, &th1)?;
        let interp_h = top.mul(&wy_inv)?.add(&bot.mul(&wy)?)?;

        let left = interp_h.index_select(3, &tw0)?;
        let right = interp_h.index_select(3, &tw1)?;
        left.mul(&wx_inv)?.add(&right.mul(&wx)?)
    }

    // =========================================================================
    // 10. One-Hot Encoding & Stochastic Sampling (`multinomial`, `bernoulli`)
    // =========================================================================

    /// One-hot encodes an integer tensor of indices `[...]` into `[..., num_classes]`.
    pub fn one_hot(&self, num_classes: usize, dtype: DType) -> Result<Tensor> {
        if self.device().is_cuda() && self.numel() > 0 && num_classes > 0 {
            // on the device: range check through min / max (two scalars instead of every index), then ones scattered
            // into zeros (it was encoded on the host and uploaded)
            let mut shape = self.shape().to_vec();
            shape.push(num_classes);
            crate::limits::check_elements("one_hot", &shape)?;
            let idx = self.to_dtype(DType::I64)?;
            let (lo, hi) = (idx.min_all()?.item::<i64>()?, idx.max_all()?.item::<i64>()?);
            if let Some(c) = [lo, hi].into_iter().find(|&c| c < 0 || c as usize >= num_classes) {
                return Err(Error::IndexOutOfBounds { op: "one_hot", index: c as isize, dim_size: num_classes });
            }
            let col = idx.unsqueeze(-1)?;
            let ones = Tensor::ones(col.shape(), dtype, &self.device())?;
            return Tensor::zeros(&shape, dtype, &self.device())?.scatter(-1, &col, &ones);
        }
        let idx = self.to_vec::<i64>()?;
        let mut early_shape = self.shape().to_vec();
        early_shape.push(num_classes);
        // Refuse outputs that can never fit BEFORE allocating: idx.len() (from a
        // validated tensor) times user-controlled num_classes can overflow or OOM.
        let out_n = crate::limits::check_elements("one_hot", &early_shape)?;
        if let Some(&c) = idx.iter().find(|&&c| c < 0 || c as usize >= num_classes) {
            return Err(Error::IndexOutOfBounds { op: "one_hot", index: c as isize, dim_size: num_classes });
        }
        // int64 written directly (the f64 buffer and its conversion cost more than the encoding), rows in parallel
        // a pooled buffer cleared across threads when one is free (zero-filling 32 MB of fresh pages on one thread cost
        // most of the time)
        let (mut out, stale) = match crate::pool::take::<i64>(out_n) {
            Some(buf) => (buf, true),
            None => (crate::layout::try_filled(out_n, 0i64)?, false),
        };
        if let Some(rows_in_16k) = 16384usize.checked_div(num_classes) {
            // clearing and setting fused per block of rows, one pass while the block is in cache (a parallel clear, then
            // a parallel set were two dispatches and two sweeps over the output: 1.8x the reference)
            let rows_per = rows_in_16k.max(1);
            crate::hot::for_chunks_mut(&mut out, rows_per * num_classes, |b, c| {
                if stale {
                    c.fill(0);
                }
                for (row, &k) in c.chunks_mut(num_classes).zip(&idx[b * rows_per..]) {
                    row[k as usize] = 1;
                }
            });
        }
        let mut out_shape = self.shape().to_vec();
        out_shape.push(num_classes);
        let cpu = if dtype == DType::I64 {
            CpuStorage::I64(out)
        } else {
            CpuStorage::I64(out).to_dtype(&Layout::contiguous(out_shape.clone()), dtype)?
        };
        let storage = Storage::new_cpu(cpu)
            .to_device(&Layout::contiguous(out_shape.clone()), &self.device())?;
        Ok(Tensor::from_storage(storage, Layout::contiguous(out_shape)))
    }

    /// Draws `num_samples` indices (`DType::I64`) from each row of non-negative unnormalized
    /// probabilities (`[C]` or `[N, C]`), using an optional [`crate::rng::Generator`].
    pub fn multinomial_with_generator(
        &self,
        num_samples: usize,
        replacement: bool,
        mut generator: Option<&mut crate::rng::Generator>,
    ) -> Result<Tensor> {
        if self.ndim() != 1 && self.ndim() != 2 {
            return Err(Error::Msg(
                "multinomial expects 1D [C] or 2D [N, C] probs".into(),
            ));
        }
        let is_1d = self.ndim() == 1;
        let (rows, cols) = if is_1d {
            (1, self.shape()[0])
        } else {
            (self.shape()[0], self.shape()[1])
        };
        if !replacement && num_samples > cols {
            return Err(Error::Msg(
                "multinomial without replacement: num_samples > num_categories".into(),
            ));
        }
        crate::limits::check_iterations("num_samples", num_samples)?;
        let probs = self.to_vec::<f64>()?;
        let mut sampled =
            crate::layout::try_with_capacity(crate::layout::checked_numel(&[rows, num_samples])?)?;

        for r in 0..rows {
            let mut row_w = probs[r * cols..(r + 1) * cols].to_vec();
            for &w in &row_w {
                if w < 0.0 || w.is_nan() {
                    return Err(Error::Msg("multinomial probabilities must be >= 0".into()));
                }
            }
            // block sums, so a draw reads the blocks and one block of weights instead of the whole row twice (100 draws
            // from 50k categories took 3x the reference)
            const BLOCK: usize = 256;
            let mut blocks: Vec<f64> = row_w.chunks(BLOCK).map(|b| b.iter().sum()).collect();
            // with replacement the weights never change: one running sum, binary-searched per draw
            let cumulative: Vec<f64> = if replacement {
                row_w.iter().scan(0.0, |total, &w| {
                    *total += w;
                    Some(*total)
                }).collect()
            } else {
                Vec::new()
            };
            for _ in 0..num_samples {
                let sum: f64 = if replacement { cumulative.last().copied().unwrap_or(0.0) } else { blocks.iter().sum() };
                if sum <= 0.0 {
                    return Err(Error::Msg(
                        "multinomial row sum of probabilities must be > 0".into(),
                    ));
                }
                let rand_val = if let Some(ref mut g) = generator {
                    g.next_f64()
                } else {
                    crate::rng::with_rng(|rng| rng.next_f32() as f64)
                };
                let u = rand_val * sum;
                let mut acc = 0.0f64;
                let mut chosen = cols - 1;
                if replacement && !u.is_nan() {
                    // the first positive weight whose running sum reaches `u`
                    let from = cumulative.partition_point(|&total| total < u);
                    if let Some(skip) = row_w[from.min(cols)..].iter().position(|&w| w > 0.0) {
                        chosen = from + skip;
                    }
                }
                for (b, &s) in blocks.iter().enumerate().take(if replacement { 0 } else { usize::MAX }) {
                    if s > 0.0 && u <= acc + s {
                        let mut within = acc;
                        for (c, &w) in row_w.iter().enumerate().skip(b * BLOCK).take(BLOCK) {
                            within += w;
                            if w > 0.0 {
                                chosen = c; // stays on the block's last positive weight if rounding leaves `u` above it
                                if u <= within {
                                    break;
                                }
                            }
                        }
                        break;
                    }
                    acc += s;
                }
                sampled.push(chosen as i64);
                if !replacement {
                    row_w[chosen] = 0.0;
                    let b = chosen / BLOCK;
                    blocks[b] = row_w[b * BLOCK..cols.min((b + 1) * BLOCK)].iter().sum();
                }
            }
        }

        let out_shape = if is_1d {
            vec![num_samples]
        } else {
            vec![rows, num_samples]
        };
        Tensor::from_slice_on(&sampled, &out_shape, &self.device())
    }

    /// Draws `num_samples` indices (`DType::I64`) from each row of non-negative unnormalized
    /// probabilities (`[C]` or `[N, C]`).
    pub fn multinomial(&self, num_samples: usize, replacement: bool) -> Result<Tensor> {
        self.multinomial_with_generator(num_samples, replacement, None)
    }

    /// Samples a single token index from 1D logits using [`crate::sampling::SamplingConfig`].
    pub fn sample_token(
        &self,
        config: &crate::sampling::SamplingConfig,
        history: Option<&[usize]>,
        generator: Option<&mut crate::rng::Generator>,
    ) -> Result<usize> {
        config.sample_token(self, history, generator)
    }

    /// Inverted dropout of a contiguous float32 / float64 host tensor in one parallel pass: each element is kept with
    /// probability `1 - p` and multiplied by `1 / (1 - p)`, else multiplied by 0 (so a NaN stays NaN, as in the reference).
    /// The backward multiplies the gradient by the same mask. Element `i`'s draw is a hash of `i` and one key taken from the
    /// global generator, so `manual_seed` reproduces the mask, it does not depend on the thread count, and the backward
    /// recomputes it instead of keeping a mask tensor. `None` for other dtypes, devices and layouts.
    pub fn dropout_host(&self, p: f64) -> Result<Option<Tensor>> {
        if !(0.0..1.0).contains(&p) {
            return Err(Error::Msg(format!("dropout probability has to be in [0, 1), got {p}")));
        }
        if !self.device().is_cpu() || !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Ok(None);
        }
        let keep = 1.0 - p;
        let threshold = (keep * DROPOUT_UNIT as f64).round() as u64;
        let scale = 1.0 / keep;
        let n = self.numel();
        let out = {
            let guard = self.storage().cpu_ref()?;
            match &*guard {
                CpuStorage::F32(v) => {
                    let Some(r) = self.layout().contiguous_range_in(v.len()) else { return Ok(None) };
                    let key = crate::rng::with_rng(|g| g.next_u64());
                    let mut o = crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n]);
                    dropout_fill(&v[r], &mut o, key, threshold, scale as f32);
                    (CpuStorage::F32(o), key)
                }
                CpuStorage::F64(v) => {
                    let Some(r) = self.layout().contiguous_range_in(v.len()) else { return Ok(None) };
                    let key = crate::rng::with_rng(|g| g.next_u64());
                    let mut o = vec![0.0f64; n];
                    dropout_fill(&v[r], &mut o, key, threshold, scale);
                    (CpuStorage::F64(o), key)
                }
                _ => return Ok(None),
            }
        };
        let (storage, key) = (Storage::new_cpu(out.0), out.1);
        let shape = self.shape().to_vec();
        let layout = Layout::contiguous(shape.clone());
        if !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
            return Ok(Some(Tensor::from_storage(storage, layout)));
        }
        Ok(Some(Tensor::from_op(storage, layout, "dropout", vec![self.clone()], move |g| {
            // a plain host gradient: the same one-pass fill; a recorded one (or any other) multiplies by an explicit mask
            if !crate::tensor::is_grad_enabled() && !g.requires_grad() && g.device().is_cpu() {
                let gc = g.contiguous()?;
                let guard = gc.storage().cpu_ref()?;
                let filled = match &*guard {
                    CpuStorage::F32(v) => gc.layout().contiguous_range_in(v.len()).map(|r| {
                        let mut o = crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n]);
                        dropout_fill(&v[r], &mut o, key, threshold, scale as f32);
                        CpuStorage::F32(o)
                    }),
                    CpuStorage::F64(v) => gc.layout().contiguous_range_in(v.len()).map(|r| {
                        let mut o = vec![0.0f64; n];
                        dropout_fill(&v[r], &mut o, key, threshold, scale);
                        CpuStorage::F64(o)
                    }),
                    _ => None,
                };
                if let Some(s) = filled {
                    return Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(s), Layout::contiguous(shape.clone())))]);
                }
            }
            let mut mask = vec![0.0f64; n];
            dropout_fill(&vec![1.0f64; n], &mut mask, key, threshold, scale);
            let mask = Tensor::from_slice(&mask, &shape)?.to_dtype(g.dtype())?.to_device(&g.device())?;
            Ok(vec![Some(g.mul(&mask)?)])
        })))
    }

    /// Samples binary `0.0` / `1.0` values from Bernoulli distributions with probabilities `self`.
    pub fn bernoulli(&self) -> Result<Tensor> {
        let p = self.to_vec::<f32>()?;
        let samples: Vec<f32> = crate::rng::with_rng(|rng| {
            p.into_iter()
                .map(|prob| if rng.next_f32() < prob { 1.0 } else { 0.0 })
                .collect()
        });
        Tensor::from_slice_on(&samples, self.shape(), &self.device())?.to_dtype(self.dtype())
    }

    // =========================================================================
    // 11. the reference library Parity Tensor Manipulation & Math (`unfold`, `roll`, `tile`,
    //     `repeat_interleave`, `unbind`, `diag_embed`, `cumprod`, `diff`,
    //     `lerp`, `atan2`, `hypot`, `nan_to_num`, `bincount`, `histc`,
    //     `searchsorted`, `meshgrid`)
    // =========================================================================

    /// **Zero-Copy Strided Sliding Window (`unfold`)**:
    /// Returns a zero-copy view of `self` containing all slices of size `size` along `dim`
    /// stepped by `step`. The new window dimension of length `size` is appended as the last axis.
    /// Differentiable to arbitrary order: [`Tensor::as_strided`]'s backward scatters each
    /// window's gradient back to its source elements (overlapping windows accumulate).
    pub fn unfold(&self, dim: isize, size: usize, step: usize) -> Result<Tensor> {
        let ax = normalize_axis("unfold", dim, self.ndim())?;
        let dim_len = self.shape()[ax];
        if size == 0 || step == 0 || size > dim_len {
            return Err(Error::Msg(format!(
                "unfold: invalid size={size}, step={step} for dim_len={dim_len}"
            )));
        }
        let num_windows = (dim_len - size) / step + 1;
        let mut new_shape = self.shape().to_vec();
        new_shape[ax] = num_windows;
        new_shape.push(size);

        let step_i = isize::try_from(step)
            .map_err(|_| Error::Msg(format!("unfold: step={step} exceeds isize::MAX")))?;
        let old_strides = self.strides();
        let mut new_strides = old_strides.to_vec();
        // A wrapped stride could still pass as_strided's bounds check with a
        // smaller value and silently return wrong windows: refuse overflow.
        new_strides[ax] = old_strides[ax].checked_mul(step_i).ok_or_else(|| {
            Error::Msg(format!(
                "unfold: stride {} x step {step} overflows",
                old_strides[ax]
            ))
        })?;
        new_strides.push(old_strides[ax]);

        self.as_strided(&new_shape, &new_strides, self.storage_offset())
    }

    /// Cyclically shifts elements along `dim` by `shift` positions (wrapping around).
    pub fn roll(&self, shift: isize, dim: isize) -> Result<Tensor> {
        let ax = normalize_axis("roll", dim, self.ndim())?;
        let len = self.shape()[ax] as isize;
        if len <= 1 {
            return Ok(self.clone());
        }
        let s = shift.rem_euclid(len) as usize;
        if s == 0 {
            return Ok(self.clone());
        }
        if crate::tensor::is_grad_enabled() && self.requires_grad() {
            // the gradient is the roll back (through `narrow` and `cat` it was two full-size zero fills and an add)
            let value = crate::tensor::no_grad(|| self.roll(shift, dim))?;
            return Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "roll", vec![self.clone()], move |g| {
                Ok(vec![Some(g.roll(len - s as isize, ax as isize)?)])
            }));
        }
        let split_pt = (len as usize) - s;
        let part1 = self.narrow(ax as isize, split_pt, s)?;
        let part2 = self.narrow(ax as isize, 0, split_pt)?;
        Tensor::cat(&[part1, part2], ax as isize)
    }

    /// Constructs a tensor by repeating `self` according to `reps` along each dimension.
    /// When `reps` is longer than `self.ndim()`, the input is promoted with
    /// leading size-1 dims; when shorter, `reps` is promoted with leading 1s.
    pub fn tile(&self, reps: &[usize]) -> Result<Tensor> {
        let ndim = self.ndim();
        if reps.len() >= ndim {
            let mut shape = vec![1usize; reps.len() - ndim];
            shape.extend_from_slice(self.shape());
            self.reshape(&shape)?.repeat(reps)
        } else {
            let mut full = vec![1usize; ndim - reps.len()];
            full.extend_from_slice(reps);
            self.repeat(&full)
        }
    }

    /// Repeats each element along `dim` `repeats` times (`[a, b] -> [a, a, b, b]`).
    pub fn repeat_interleave(&self, repeats: usize, dim: isize) -> Result<Tensor> {
        let ax = normalize_axis("repeat_interleave", dim, self.ndim())?;
        if repeats == 0 {
            // reference behaviour: zero repeats yields an empty dim, not an error.
            return self.narrow(ax as isize, 0, 0);
        }
        let mut exp_shape = self.shape().to_vec();
        exp_shape.insert(ax + 1, repeats);
        let mut final_shape = self.shape().to_vec();
        final_shape[ax] = final_shape[ax].checked_mul(repeats).ok_or_else(|| {
            Error::Msg(format!(
                "repeat_interleave: output dim {ax} ({} x {repeats}) overflows",
                self.shape()[ax]
            ))
        })?;
        crate::limits::check_elements("repeat_interleave", &final_shape)?;

        self.unsqueeze((ax + 1) as isize)?
            .broadcast_to(&exp_shape)?
            .contiguous()?
            .reshape(&final_shape)
    }

    /// Removes a tensor dimension by returning a `Vec<Tensor>` of all zero-copy slices along `dim`.
    pub fn unbind(&self, dim: isize) -> Result<Vec<Tensor>> {
        let ax = normalize_axis("unbind", dim, self.ndim())?;
        let len = self.shape()[ax];
        // Each slice is a fat Tensor handle (~100 B): unbinding a huge dim
        // would OOM-abort on the Vec reserve, so cap the fan-out up front.
        crate::limits::check_repeats("unbind", len)?;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(self.select(ax as isize, i as isize)?);
        }
        Ok(out)
    }

    /// Embeds a 1D vector `[N]` into a 2D diagonal matrix `[N, N]` (differentiable via `eye` masking).
    pub fn diag_embed(&self) -> Result<Tensor> {
        if self.ndim() == 0 {
            return Err(Error::Msg("diag_embed expects a tensor of rank >= 1 ([..., N])".into()));
        }
        if let Some(out) = self.diag_embed_host()? {
            return Ok(out);
        }
        // [..., N] -> [..., N, N] with the last axis on the diagonal (diag_embed with default offset/dims)
        let n = self.shape()[self.ndim() - 1];
        let eye = Tensor::eye(n, self.dtype(), &self.device())?;
        let mut shape = self.shape().to_vec();
        shape.push(n);
        self.unsqueeze(-2)?.broadcast_to(&shape)?.mul(&eye)
    }

    /// Size-1 slices of `self` along `ax` and their exclusive prefix products `P_k = prod_{j<k} x_j`, built from
    /// recorded multiplications (exact under `create_graph`, and zero-safe: no division).
    fn slices_and_prefix(&self, ax: usize) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        let n = self.shape()[ax];
        let slices = (0..n).map(|k| self.narrow(ax as isize, k, 1)).collect::<Result<Vec<_>>>()?;
        let mut prefix = Vec::with_capacity(n);
        if n > 0 {
            prefix.push(slices[0].ones_like()?);
            for k in 1..n {
                let p = Tensor::mul(&prefix[k - 1], &slices[k - 1])?;
                prefix.push(p);
            }
        }
        Ok((slices, prefix))
    }

    /// Differentiable cumulative product $\prod_{k \le i} x_k$ along `axis`.
    pub fn cumprod(&self, axis: isize) -> Result<Tensor> {
        let ax = normalize_axis("cumprod", axis, self.ndim())?;
        if matches!(self.dtype(), DType::C64 | DType::C128) {
            return complex_scan(self, ax, true, false, false);
        }
        let shape = self.shape().to_vec();
        let dim_len = shape[ax];
        let outer: usize = shape[..ax].iter().product();
        let inner: usize = shape[ax + 1..].iter().product();

        if let Some(storage) = self.storage().cuda_cumsum(self.layout(), ax, true)? {
            let out_layout = Layout::contiguous(shape.clone());
            let x = self.detach();
            let out = Tensor::from_storage(storage.clone(), out_layout.clone());
            return Ok(Tensor::from_op(storage, out_layout, "cumprod", vec![self.clone()], move |go| {
                match x.storage().cuda_cumprod_bwd(x.layout(), out.storage(), out.layout(), go.storage(), go.layout(), ax)? {
                    Some(s) => Ok(vec![Some(Tensor::from_storage(s, Layout::contiguous(x.shape().to_vec())))]),
                    None => Err(Error::Msg("cumprod backward: CUDA kernel unavailable".into())),
                }
            }));
        }
        let out_layout = Layout::contiguous(shape.clone());
        let storage = match host_scan(self, ax, true, false)? {
            Some(s) => s,
            None if self.dtype() == DType::I64 => {
                // exact wrapping int64 products (the f64 path rounded past 2^53 and saturated on overflow)
                let mut v = self.to_vec::<i64>()?;
                for o in 0..outer {
                    for i in 0..inner {
                        let mut acc = 1i64;
                        for d in 0..dim_len {
                            let idx = (o * dim_len + d) * inner + i;
                            acc = acc.wrapping_mul(v[idx]);
                            v[idx] = acc;
                        }
                    }
                }
                Storage::new_cpu(CpuStorage::I64(v)).to_device(&out_layout, &self.device())?
            }
            None => {
                let x_vec = self.to_vec::<f64>()?;
                let mut out_vec = vec![0.0f64; x_vec.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let mut acc = 1.0f64;
                        for d in 0..dim_len {
                            let idx = (o * dim_len + d) * inner + i;
                            acc *= x_vec[idx];
                            out_vec[idx] = acc;
                        }
                    }
                }
                let cpu_s = CpuStorage::F64(out_vec).to_dtype(&out_layout, self.dtype())?;
                Storage::new_cpu(cpu_s).to_device(&out_layout, &self.device())?
            }
        };

        let dt = self.dtype();
        let dev = self.device();
        let xin = self.clone();
        Ok(Tensor::from_op(
            storage,
            out_layout,
            "cumprod",
            vec![self.clone()],
            move |grad_out| {
                if crate::tensor::is_grad_enabled() && dim_len > 0 {
                    // recorded form for higher-order gradients (the loop below works on detached numbers):
                    // gx_k = P_k R_k with R_{n-1} = go_{n-1}, R_k = go_k + x_{k+1} R_{k+1}
                    let (xs, pre) = xin.slices_and_prefix(ax)?;
                    let mut r: Vec<Option<Tensor>> = vec![None; dim_len];
                    for k in (0..dim_len).rev() {
                        let gk = grad_out.narrow(ax as isize, k, 1)?;
                        r[k] = Some(match &r.get(k + 1).cloned().flatten() {
                            Some(next) => Tensor::add(&gk, &Tensor::mul(&xs[k + 1], next)?)?,
                            None => gk,
                        });
                    }
                    let parts = (0..dim_len)
                        .map(|k| Tensor::mul(&pre[k], r[k].as_ref().unwrap()))
                        .collect::<Result<Vec<_>>>()?;
                    return Ok(vec![Some(Tensor::cat(&parts, ax as isize)?)]);
                }
                // gx_k = P_{k-1} R_k with P the exclusive prefix product and R_k = go_k + x_{k+1} R_{k+1}: O(n) per lane and
                // safe with zeros (no division); the suffix product was rebuilt for every k, O(n^2)
                let go = grad_out.to_vec::<f64>()?;
                let x_vec = xin.to_vec::<f64>()?;
                let mut gx = vec![0.0f64; x_vec.len()];
                let lane = |o: usize, i: usize, gx: &mut [f64]| {
                    let at = |k: usize| (o * dim_len + k) * inner + i;
                    let mut p = 1.0f64;
                    for k in 0..dim_len {
                        gx[at(k)] = p;
                        p *= x_vec[at(k)];
                    }
                    let mut r = 0.0f64;
                    for k in (0..dim_len).rev() {
                        r = go[at(k)] + if k + 1 < dim_len { x_vec[at(k + 1)] * r } else { 0.0 };
                        gx[at(k)] *= r;
                    }
                };
                for o in 0..outer {
                    for i in 0..inner {
                        lane(o, i, &mut gx);
                    }
                }
                let g_t = Tensor::from_slice_on(&gx, &shape, &dev)?.to_dtype(dt)?;
                Ok(vec![Some(g_t)])
            },
        ))
    }

    /// Computes the $n$-th forward discrete difference along `axis`:
    /// $\Delta x_i = x_{i+1} - x_i$. Short dimensions read
    /// empty (no error); `n = 0` returns the input unchanged.
    pub fn diff(&self, n: usize, axis: isize) -> Result<Tensor> {
        let ax = normalize_axis("diff", axis, self.ndim())?;
        let mut cur = self.clone();
        for _ in 0..n {
            let len = cur.shape()[ax];
            if len < 2 {
                cur = cur.narrow(ax as isize, 0, 0)?;
                continue;
            }
            let hi = cur.narrow(ax as isize, 1, len - 1)?;
            let lo = cur.narrow(ax as isize, 0, len - 1)?;
            cur = hi.sub(&lo)?;
        }
        Ok(cur)
    }

    /// Working dtype for gradient/trapezoid: float inputs keep their width,
    /// anything else computes in f32; any f64 input promotes to f64 (the reference library
    /// promotion; mixed f16/bf16 promotes to f32).
    fn grad_work_dtype(input: DType, others: &[DType]) -> DType {
        let mut kinds = vec![if input.is_floating_point() {
            input
        } else {
            DType::F32
        }];
        kinds.extend(others.iter().filter(|d| d.is_floating_point()).copied());
        if kinds.contains(&DType::F64) {
            DType::F64
        } else if kinds.contains(&DType::F32) {
            DType::F32
        } else if kinds.iter().all(|&k| k == kinds[0]) {
            kinds[0]
        } else {
            DType::F32
        }
    }

    /// Shared validation for gradient axes: non-bool input, edge_order 1/2,
    /// and at least edge_order+1 points (the reference library's rules and messages).
    fn check_gradient(&self, axis: isize, edge_order: isize) -> Result<(usize, usize)> {
        if self.dtype() == DType::Bool {
            return Err(Error::UnsupportedDType {
                op: "gradient",
                dtype: self.dtype(),
            });
        }
        if edge_order != 1 && edge_order != 2 {
            return Err(Error::Msg(format!(
                "gradient only supports edge_order=1 and edge_order=2 (got {edge_order})"
            )));
        }
        let ax = normalize_axis("gradient", axis, self.ndim())?;
        let n = self.shape()[ax];
        if n < edge_order as usize + 1 {
            return Err(Error::Msg(format!(
                "gradient expected each dimension size to be at least edge_order+1 (axis {ax} has size {n})"
            )));
        }
        Ok((ax, n))
    }

    /// First-order gradient along one axis with uniform spacing `h`
    /// (gradient parity): central differences inside, one-sided
    /// (first- or second-order) edges. Differentiable (slicing composition).
    pub fn gradient_axis(&self, axis: isize, edge_order: isize, h: f64) -> Result<Tensor> {
        let (ax, n) = self.check_gradient(axis, edge_order)?;
        let a = ax as isize;
        let y = self.to_dtype(Self::grad_work_dtype(self.dtype(), &[]))?;
        let two_h = 2.0 * h;
        let (left, right) = if edge_order == 1 {
            let l = Tensor::sub(&y.narrow(a, 1, 1)?, &y.narrow(a, 0, 1)?)?.div_scalar(h)?;
            let r =
                Tensor::sub(&y.narrow(a, n - 1, 1)?, &y.narrow(a, n - 2, 1)?)?.div_scalar(h)?;
            (l, r)
        } else {
            let l = Tensor::sub(
                &Tensor::add(
                    &y.narrow(a, 0, 1)?.mul_scalar(-3.0)?,
                    &y.narrow(a, 1, 1)?.mul_scalar(4.0)?,
                )?,
                &y.narrow(a, 2, 1)?,
            )?
            .div_scalar(two_h)?;
            let r = Tensor::add(
                &Tensor::sub(
                    &y.narrow(a, n - 1, 1)?.mul_scalar(3.0)?,
                    &y.narrow(a, n - 2, 1)?.mul_scalar(4.0)?,
                )?,
                &y.narrow(a, n - 3, 1)?,
            )?
            .div_scalar(two_h)?;
            (l, r)
        };
        if n == 2 {
            debug_assert_eq!(edge_order, 1);
            return Tensor::cat(&[left, right], a);
        }
        let mid = Tensor::sub(&y.narrow(a, 2, n - 2)?, &y.narrow(a, 0, n - 2)?)?.div_scalar(two_h)?;
        Tensor::cat(&[left, mid, right], a)
    }

    /// First-order gradient along one axis at 1-D coordinates `coords`
    /// (gradient parity): general second-order 3-point interior,
    /// one-sided edges (first-order for edge_order=1, general second-order
    /// for edge_order=2). Differentiable.
    pub fn gradient_axis_coords(
        &self,
        axis: isize,
        edge_order: isize,
        coords: &Tensor,
    ) -> Result<Tensor> {
        let (ax, n) = self.check_gradient(axis, edge_order)?;
        let a = ax as isize;
        if coords.ndim() != 1 {
            return Err(Error::Msg(format!(
                "gradient expected each element of spacing to have one dimension (got rank {})",
                coords.ndim()
            )));
        }
        if coords.numel() != n {
            return Err(Error::Msg(format!(
                "gradient: coordinate spacing length {} does not match dimension size {n}",
                coords.numel()
            )));
        }
        if coords.device() != self.device() {
            return Err(Error::DeviceMismatch {
                op: "gradient",
                lhs: self.device().to_string(),
                rhs: coords.device().to_string(),
            });
        }
        let w = Self::grad_work_dtype(self.dtype(), &[coords.dtype()]);
        let y = self.to_dtype(w)?;
        let t = coords.to_dtype(w)?;
        // Forward gaps h[i] = t[i+1] - t[i] (1-D, length n-1).
        let h = Tensor::sub(&t.narrow(0, 1, n - 1)?, &t.narrow(0, 0, n - 1)?)?;
        // Reshape a 1-D length-L vector into an axis-marked broadcast frame.
        let mark = |v: &Tensor, len: usize| -> Result<Tensor> {
            let mut s = vec![1usize; self.ndim()];
            s[ax] = len;
            v.reshape(&s)
        };
        let (left, right) = if edge_order == 1 {
            let l = Tensor::div(
                &Tensor::sub(&y.narrow(a, 1, 1)?, &y.narrow(a, 0, 1)?)?,
                &mark(&h.narrow(0, 0, 1)?, 1)?,
            )?;
            let r = Tensor::div(
                &Tensor::sub(&y.narrow(a, n - 1, 1)?, &y.narrow(a, n - 2, 1)?)?,
                &mark(&h.narrow(0, n - 2, 1)?, 1)?,
            )?;
            (l, r)
        } else {
            let tv = t.to_vec::<f64>()?;
            let (h0, h1) = (tv[1] - tv[0], tv[2] - tv[1]);
            let dd = h0 * h1 * (h0 + h1);
            let l = Tensor::add(
                &Tensor::add(
                    &y.narrow(a, 0, 1)?.mul_scalar(-(2.0 * h0 * h1 + h1 * h1))?,
                    &y.narrow(a, 1, 1)?.mul_scalar((h0 + h1) * (h0 + h1))?,
                )?,
                &y.narrow(a, 2, 1)?.mul_scalar(-(h0 * h0))?,
            )?
            .div_scalar(dd)?;
            let (g0, g1) = (tv[n - 2] - tv[n - 3], tv[n - 1] - tv[n - 2]);
            let ee = g0 * g1 * (g0 + g1);
            let r = Tensor::add(
                &Tensor::add(
                    &y.narrow(a, n - 3, 1)?.mul_scalar(g1 * g1)?,
                    &y.narrow(a, n - 2, 1)?.mul_scalar(-((g0 + g1) * (g0 + g1)))?,
                )?,
                &y.narrow(a, n - 1, 1)?.mul_scalar(2.0 * g0 * g1 + g0 * g0)?,
            )?
            .div_scalar(ee)?;
            (l, r)
        };
        if n == 2 {
            debug_assert_eq!(edge_order, 1);
            return Tensor::cat(&[left, right], a);
        }
        // General central scheme: [h0^2 f+ + (h1^2-h0^2) f - h1^2 f-] / h0 h1 (h0+h1).
        let h0v = mark(&h.narrow(0, 0, n - 2)?, n - 2)?;
        let h1v = mark(&h.narrow(0, 1, n - 2)?, n - 2)?;
        let h0sq = Tensor::mul(&h0v, &h0v)?;
        let h1sq = Tensor::mul(&h1v, &h1v)?;
        let num = Tensor::sub(
            &Tensor::add(
                &Tensor::mul(&h0sq, &y.narrow(a, 2, n - 2)?)?,
                &Tensor::mul(&Tensor::sub(&h1sq, &h0sq)?, &y.narrow(a, 1, n - 2)?)?,
            )?,
            &Tensor::mul(&h1sq, &y.narrow(a, 0, n - 2)?)?,
        )?;
        let den = Tensor::mul(&Tensor::mul(&h0v, &h1v)?, &Tensor::add(&h0v, &h1v)?)?;
        let mid = Tensor::div(&num, &den)?;
        Tensor::cat(&[left, mid, right], a)
    }

    /// Trapezoidal integral along one axis with uniform spacing `dx`
    /// (trapezoid parity). Fewer than 2 points integrate to zero.
    /// Differentiable (endpoints weigh half).
    pub fn trapezoid_axis(&self, axis: isize, dx: f64) -> Result<Tensor> {
        if self.dtype() == DType::Bool {
            return Err(Error::UnsupportedDType {
                op: "trapezoid",
                dtype: self.dtype(),
            });
        }
        let ax = normalize_axis("trapezoid", axis, self.ndim())?;
        let n = self.shape()[ax];
        let w = Self::grad_work_dtype(self.dtype(), &[]);
        if n <= 1 {
            let mut s = self.shape().to_vec();
            s.remove(ax);
            return Tensor::zeros(&s, w, &self.device());
        }
        let a = ax as isize;
        let y = self.to_dtype(w)?;
        let avg = Tensor::add(&y.narrow(a, 0, n - 1)?, &y.narrow(a, 1, n - 1)?)?
            .mul_scalar(0.5 * dx)?;
        avg.sum_axes(&[axis], false)
    }

    /// Trapezoidal integral along one axis at sample points `x`
    /// (trapezoid parity): `x` is 1-D with one value per sample, or
    /// shaped like the input. Differentiable in both operands.
    pub fn trapezoid_axis_x(&self, axis: isize, x: &Tensor) -> Result<Tensor> {
        if self.dtype() == DType::Bool {
            return Err(Error::UnsupportedDType {
                op: "trapezoid",
                dtype: self.dtype(),
            });
        }
        let ax = normalize_axis("trapezoid", axis, self.ndim())?;
        let n = self.shape()[ax];
        if !(x.ndim() == 1 && x.numel() == n || x.shape() == self.shape()) {
            return Err(Error::Msg(
                "trapezoid: There must be one `x` value for each sample point".to_string(),
            ));
        }
        if x.device() != self.device() {
            return Err(Error::DeviceMismatch {
                op: "trapezoid",
                lhs: self.device().to_string(),
                rhs: x.device().to_string(),
            });
        }
        let w = Self::grad_work_dtype(self.dtype(), &[x.dtype()]);
        if n <= 1 {
            let mut s = self.shape().to_vec();
            s.remove(ax);
            return Tensor::zeros(&s, w, &self.device());
        }
        let a = ax as isize;
        let y = self.to_dtype(w)?;
        let xx = x.to_dtype(w)?;
        let d = Tensor::sub(&xx.narrow(a, 1, n - 1)?, &xx.narrow(a, 0, n - 1)?)?;
        let dm = if x.ndim() == 1 {
            let mut s = vec![1usize; self.ndim()];
            s[ax] = n - 1;
            d.reshape(&s)?
        } else {
            d
        };
        let avg = Tensor::add(&y.narrow(a, 0, n - 1)?, &y.narrow(a, 1, n - 1)?)?.mul_scalar(0.5)?;
        Tensor::mul(&avg, &dm)?.sum_axes(&[axis], false)
    }

    /// Linear interpolation between `self` and `end`: $\operatorname{lerp}(x, y, w) = x + w (y - x)$.
    pub fn lerp(&self, end: &Tensor, weight: f64) -> Result<Tensor> {
        // one pass for same-shape f32 operands when no gradient is recorded (the composed form is three passes); like the
        // composed form below, it starts from the nearer endpoint, so lerp(a, b, 1) is exactly b
        let needs_grad = crate::tensor::is_grad_enabled() && (self.requires_grad() || end.requires_grad());
        if !needs_grad {
            let w = weight as f32;
            if let Some(t) = fused_rows_f32(&[self, end], |_, r, o| {
                if w.abs() < 0.5 {
                    o.iter_mut().zip(r[0]).zip(r[1]).for_each(|((o, &x), &y)| *o = x + w * (y - x));
                } else {
                    o.iter_mut().zip(r[0]).zip(r[1]).for_each(|((o, &x), &y)| *o = y - (y - x) * (1.0 - w));
                }
            })? {
                return Ok(t);
            }
        }
        let diff = end.sub(self)?;
        if weight.abs() < 0.5 {
            self.add(&diff.mul_scalar(weight)?)
        } else {
            end.sub(&diff.mul_scalar(1.0 - weight)?)
        }
    }

    /// Differentiable elementwise 4-quadrant inverse tangent $\operatorname{atan2}(y, x)$ (`self` = $y$, `other` = $x$)
    /// with exact analytical gradients $\frac{\partial}{\partial y} = \frac{x}{x^2 + y^2}$, $\frac{\partial}{\partial x} = \frac{-y}{x^2 + y^2}$.
    pub fn atan2(&self, other: &Tensor) -> Result<Tensor> {
        let out_shape = broadcast_shapes("atan2", self.shape(), other.shape())?;
        let y_b = self.broadcast_to(&out_shape)?;
        let x_b = other.broadcast_to(&out_shape)?;
        let out_layout = Layout::contiguous(out_shape);
        // CUDA: the same f64 atan2 on the device (it downloaded both operands and uploaded the result)
        let on_device = if self.device().is_cuda() && other.device() == self.device() {
            y_b.storage().cuda_atan2(y_b.layout(), x_b.storage(), x_b.layout())?
        } else {
            None
        };
        let host = if on_device.is_some() {
            None
        } else if let Some(s) = host_zip_f32_kernel(&y_b, &x_b, crate::backend::simd_x86::atan2_f32_slice)? {
            Some(s)
        } else {
            host_zip_f64(&y_b, &x_b, &f64::atan2)?
        };
        let storage = match on_device.or(host) {
            Some(s) => s,
            None => {
                let y_vec = y_b.to_vec::<f64>()?;
                let x_vec = x_b.to_vec::<f64>()?;
                let mut out_vec = vec![0.0f64; y_vec.len()];
                crate::hot::for_chunks_mut(&mut out_vec, MATH_CHUNK, |ci, o| {
                    let st = ci * MATH_CHUNK;
                    for ((d, &y), &x) in o.iter_mut().zip(&y_vec[st..]).zip(&x_vec[st..]) {
                        *d = y.atan2(x);
                    }
                });
                let cpu_s = CpuStorage::F64(out_vec).to_dtype(&out_layout, self.dtype())?;
                Storage::new_cpu(cpu_s).to_device(&out_layout, &self.device())?
            }
        };

        let (sa, sb) = (self.shape().to_vec(), other.shape().to_vec());
        let (ra, rb) = (self.requires_grad(), other.requires_grad());
        Ok(Tensor::from_op(
            storage,
            out_layout,
            "atan2",
            vec![self.clone(), other.clone()],
            move |grad_out| {
                // d/dy = x / (x^2 + y^2), d/dx = -y / (x^2 + y^2)
                let (dy, dx) = match radial_grads(grad_out, &x_b, &y_b)? {
                    Some((p, q)) => (p, q.neg()?),
                    None => {
                        let h = x_b.hypot(&y_b)?;
                        let h = Tensor::where_cond(&h.eq_tensor(&h.zeros_like()?)?, &h.full_like(1.0)?, &h)?;
                        (grad_out.mul(&Tensor::div(&x_b, &h)?)?.div(&h)?, grad_out.mul(&Tensor::div(&y_b, &h)?)?.div(&h)?.neg()?)
                    }
                };
                let (dy, dx) = (dy.sum_to_shape(&sa)?, dx.sum_to_shape(&sb)?);
                Ok(vec![
                    if ra { Some(dy) } else { None },
                    if rb { Some(dx) } else { None },
                ])
            },
        ))
    }

    /// Differentiable elementwise Euclidean hypotenuse $\sqrt{x^2 + y^2}$.
    pub fn hypot(&self, other: &Tensor) -> Result<Tensor> {
        // same-shape f32 host inputs without gradients: one pass, the squares summed in f64 (no overflow, one rounding);
        // the composed form below was 15 full-size passes
        if !(crate::tensor::is_grad_enabled() && (self.requires_grad() || other.requires_grad())) {
            let fused = fused_rows_f32(&[self, other], |_, rows, out| {
                for ((o, &x), &y) in out.iter_mut().zip(rows[0]).zip(rows[1]) {
                    let (x, y) = (x as f64, y as f64);
                    let h = (x * x + y * y).sqrt() as f32;
                    // IEEE 754 / C hypot: an infinite argument gives +inf even when the other one is NaN
                    *o = if x.is_infinite() || y.is_infinite() { f32::INFINITY } else { h };
                }
            })?;
            if let Some(out) = fused {
                return Ok(out);
            }
        }
        if crate::tensor::is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
            // the value without a graph, and x / h, y / h as its gradient (differentiating the scaled form below gave
            // NaN for tiny inputs)
            let value = crate::tensor::no_grad(|| self.hypot(other))?;
            let (a, b) = (self.clone(), other.clone());
            return Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "hypot", vec![self.clone(), other.clone()], move |g| {
                let h = a.hypot(&b)?;
                let h = Tensor::where_cond(&h.eq_tensor(&h.zeros_like()?)?, &h.full_like(1.0)?, &h)?;
                let da = if a.requires_grad() { Some(g.mul(&Tensor::div(&a, &h)?)?.sum_to_shape(a.shape())?) } else { None };
                let db = if b.requires_grad() { Some(g.mul(&Tensor::div(&b, &h)?)?.sum_to_shape(b.shape())?) } else { None };
                Ok(vec![da, db])
            }));
        }
        // scale by the larger magnitude so large finite inputs do not overflow in the squares
        let (ax, ay) = (self.abs()?, other.abs()?);
        let m = ax.maximum(&ay)?;
        let one = m.full_like(1.0)?;
        let safe_m = Tensor::where_cond(&m.eq_tensor(&m.zeros_like()?)?, &one, &m)?;
        let (rx, ry) = (ax.div(&safe_m)?, ay.div(&safe_m)?);
        let h = rx.square()?.add(&ry.square()?)?.sqrt()?.mul(&safe_m)?;
        // IEEE 754 / C hypot: an infinite argument gives +inf even when the other one is NaN
        let any_inf = self.isinf()?.logical_or(&other.isinf()?)?;
        Tensor::where_cond(&any_inf, &h.full_like(f64::INFINITY)?, &h)
    }

    /// [`nan_to_num`](Self::nan_to_num) of a contiguous host f32 / f64 tensor without a recorded gradient: one typed
    /// parallel pass (the f64 round trip, or the Python masked_fill chain, was 60x the reference). `None` otherwise.
    fn nan_to_num_host(&self, nan_val: f64, posinf_val: f64, neginf_val: f64) -> Result<Option<Tensor>> {
        if (crate::tensor::is_grad_enabled() && self.requires_grad()) || !self.device().is_cpu() {
            return Ok(None);
        }
        let guard = self.storage().cpu_ref()?;
        macro_rules! go {
            ($v:expr, $t:ty, $variant:ident) => {{
                let Some(r) = self.layout().contiguous_range_in($v.len()) else { return Ok(None) };
                let src = &$v[r];
                let (n, p, m) = (nan_val as $t, posinf_val as $t, neginf_val as $t);
                let f = move |x: $t| if x.is_finite() { x } else if x.is_nan() { n } else if x > 0.0 { p } else { m };
                // a pooled buffer: a fresh multi-MB vector costs its page faults, about the whole kernel
                let mut out = crate::pool::take::<$t>(src.len()).unwrap_or_else(|| vec![0.0 as $t; src.len()]);
                #[cfg(feature = "rayon")]
                if src.len() >= 1 << 18 {
                    use rayon::prelude::*;
                    out.par_chunks_mut(1 << 15).zip(src.par_chunks(1 << 15)).for_each(|(o, s)| o.iter_mut().zip(s).for_each(|(o, &x)| *o = f(x)));
                } else if src.len() >= 1 << 16 && crate::hot::warm() {
                    // a memory-bound pass: the warm workers beat one core from 64K elements (waking a cold pool does not)
                    crate::hot::for_chunks_mut(&mut out[..], 1 << 14, |i, o| {
                        let n = o.len();
                        o.iter_mut().zip(&src[i << 14..][..n]).for_each(|(o, &x)| *o = f(x));
                    });
                } else {
                    out.iter_mut().zip(src).for_each(|(o, &x)| *o = f(x));
                }
                #[cfg(not(feature = "rayon"))]
                out.iter_mut().zip(src).for_each(|(o, &x)| *o = f(x));
                Ok(Some(Tensor::from_storage(
                    Storage::new_cpu(crate::backend::CpuStorage::$variant(out)),
                    Layout::contiguous(self.shape().to_vec()),
                )))
            }};
        }
        match &*guard {
            crate::backend::CpuStorage::F32(v) => go!(v, f32, F32),
            crate::backend::CpuStorage::F64(v) => go!(v, f64, F64),
            _ => Ok(None),
        }
    }

    /// Replaces `NaN`, `+Inf`, and `-Inf` entries with `nan_val`, `posinf_val`, and `neginf_val`.
    pub fn nan_to_num(&self, nan_val: f64, posinf_val: f64, neginf_val: f64) -> Result<Tensor> {
        if self.device().is_cuda() && self.dtype().is_floating_point() {
            // on the device: NaN / +inf / -inf masks and where_cond (it downloaded the tensor and uploaded the result); the
            // replacements are constants, so replaced entries get a zero gradient like the host path
            let (isnan, posinf, neginf) = crate::tensor::no_grad(|| {
                Ok::<_, Error>((
                    self.ne_tensor(self)?,
                    self.eq_tensor(&self.full_like(f64::INFINITY)?)?,
                    self.eq_tensor(&self.full_like(f64::NEG_INFINITY)?)?,
                ))
            })?;
            let out = Tensor::where_cond(&neginf, &self.full_like(neginf_val)?, self)?;
            let out = Tensor::where_cond(&posinf, &self.full_like(posinf_val)?, &out)?;
            return Tensor::where_cond(&isnan, &self.full_like(nan_val)?, &out);
        }
        if let Some(t) = self.nan_to_num_host(nan_val, posinf_val, neginf_val)? {
            return Ok(t);
        }
        let vals = self.to_vec::<f64>()?;
        let cleaned: Vec<f64> = vals
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    nan_val
                } else if v.is_infinite() {
                    if v.is_sign_positive() {
                        posinf_val
                    } else {
                        neginf_val
                    }
                } else {
                    v
                }
            })
            .collect();
        let out = Tensor::from_slice_on(&cleaned, self.shape(), &self.device())?
            .to_dtype(self.dtype())?;
        if !self.requires_grad() {
            return Ok(out);
        }
        // Like the reference library, gradients flow through finite entries and are zeroed
        // where the input was NaN or infinite.
        let mask_vec: Vec<f64> = vals
            .iter()
            .map(|v| if v.is_finite() { 1.0 } else { 0.0 })
            .collect();
        let mask = Tensor::from_slice_on(&mask_vec, self.shape(), &self.device())?
            .to_dtype(self.dtype())?;
        Ok(Tensor::from_op(
            out.storage().clone(),
            out.layout().clone(),
            "nan_to_num",
            vec![self.clone()],
            move |g| Ok(vec![Some(g.mul(&mask)?)]),
        ))
    }

    /// Counts occurrences of each non-negative integer value in a 1D tensor
    /// optionally weighted. Unweighted output is `I64`;
    /// weighted output follows the weights dtype when floating, else `F64`
    /// (reference behaviour, probed). Non-differentiable.
    pub fn bincount(&self, weights: Option<&Tensor>, minlength: usize) -> Result<Tensor> {
        if self.ndim() != 1 || !self.dtype().is_int() {
            return Err(Error::Msg(format!(
                "bincount expects a 1D integer tensor, got {:?} {:?}",
                self.shape(),
                self.dtype()
            )));
        }
        if let Some(w) = weights {
            if w.ndim() != 1 || w.numel() != self.numel() {
                return Err(Error::Msg(
                    "bincount weights should be 1-d and have the same length as input".into(),
                ));
            }
        }
        // contiguous int64 values are read in place (a copy was a fresh full-size buffer: 1 ms of page faults)
        let view = IndexView::new(self)?;
        let vals = view.as_slice();
        // Reject negatives BEFORE sizing the output: a huge max next to a
        // negative must not allocate gigabytes before failing.
        let span = |c: &[i64]| c.iter().fold((i64::MAX, -1i64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        #[cfg(feature = "rayon")]
        let (min_v, max_v) = if vals.len() >= 1 << 16 {
            use rayon::prelude::*;
            vals.par_chunks(1 << 15).map(span).reduce(|| (i64::MAX, -1), |a, b| (a.0.min(b.0), a.1.max(b.1)))
        } else {
            span(vals)
        };
        #[cfg(not(feature = "rayon"))]
        let (min_v, max_v) = span(vals);
        if min_v < 0 {
            return Err(Error::Msg("bincount requires non-negative integers".into()));
        }
        let len = if max_v >= 0 {
            (max_v as usize)
                .checked_add(1)
                .ok_or_else(|| Error::Msg("bincount: value range overflows".into()))?
                .max(minlength)
        } else {
            minlength
        };
        crate::limits::check_elements("bincount", &[len])?;
        if let Some(w) = weights {
            let wvec = w.to_vec::<f64>()?;
            let mut counts = vec![0.0f64; len];
            for (v, w) in vals.iter().zip(wvec.iter()) {
                counts[*v as usize] += *w;
            }
            let out = Tensor::from_slice_on(&counts, &[len], &self.device())?;
            let dt = if w.dtype().is_floating_point() {
                w.dtype()
            } else {
                DType::F64
            };
            return out.to_dtype(dt);
        }
        let count = |c: &[i64]| {
            let mut h = vec![0i64; len];
            for &v in c {
                h[v as usize] += 1;
            }
            h
        };
        // exact integer counts: per-chunk histograms merged when the bins are few next to the values
        #[cfg(feature = "rayon")]
        if vals.len() >= 1 << 16 && len <= vals.len() / 16 {
            use rayon::prelude::*;
            let counts = vals.par_chunks(1 << 16).map(count).reduce(
                || vec![0i64; len],
                |mut a, b| {
                    a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                    a
                },
            );
            return Tensor::from_slice_on(&counts, &[len], &self.device());
        }
        Tensor::from_slice_on(&count(vals), &[len], &self.device())
    }

    /// Computes a 1D histogram with `bins` equal-width bins over `[min, max]`.
    /// `min == max` falls back to the data range (all-equal data expands by
    /// +/-0.5, empty input reads zeros, any NaN raises); with an
    /// explicit range NaN values are skipped. Integer inputs are accepted
    /// (the reference library rejects them) and read back in-kind.
    pub fn histc(&self, bins: usize, min: f64, max: f64) -> Result<Tensor> {
        if bins == 0 {
            return Err(Error::Msg("histc requires bins >= 1".into()));
        }
        if max < min {
            return Err(Error::Msg("histc requires max >= min".into()));
        }
        if !(min.is_finite() && max.is_finite()) {
            return Err(Error::Msg("histc: min and max must be finite".into()));
        }
        crate::limits::check_elements("histc", &[bins])?;
        // a host f32 tensor with explicit bounds is counted straight from its storage (the f64 copy below was a fresh 4 MB
        // buffer for 512K elements), in 32K-element chunks on the warm workers
        if self.dtype() == DType::F32 && self.device().is_cpu() {
            let g = self.storage().cpu_ref()?;
            if let CpuStorage::F32(v) = &*g
                && let Some(r) = self.layout().contiguous_range_in(v.len())
                && (max > min || !v[r.clone()].is_empty())
            {
                let s = &v[r];
                let (min, max) = if max > min {
                    (min, max)
                } else {
                    // min == max: the data range (any NaN raises, all-equal data expands by +-0.5), per chunk in parallel
                    let mut parts = vec![(f32::INFINITY, f32::NEG_INFINITY, false); s.len().div_ceil(1 << 15)];
                    crate::hot::for_each_mut(&mut parts, |i, p| {
                        *p = s[i << 15..s.len().min((i + 1) << 15)]
                            .iter()
                            .fold((f32::INFINITY, f32::NEG_INFINITY, false), |(l, h, n), &v| (l.min(v), h.max(v), n | v.is_nan()));
                    });
                    let (lo, hi, nan) = parts.iter().fold((f32::INFINITY, f32::NEG_INFINITY, false), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 | b.2));
                    if nan || lo.is_infinite() || hi.is_infinite() {
                        return Err(Error::Msg("histc: data range is not finite (NaN or infinity with min == max)".into()));
                    }
                    let (lo, hi) = (lo as f64, hi as f64);
                    if lo == hi { (lo - 0.5, hi + 0.5) } else { (lo, hi) }
                };
                let (lo32, hi32, bins32) = (min as f32, max as f32, bins as f32);
                let count = |c: &[f32]| {
                    // slot `bins` takes the values outside [min, max]
                    let mut h = vec![0u64; bins + 1];
                    let mut pos = [0u32; 512];
                    for blk in c.chunks(512) {
                        // the divisions of a block in one vectorized pass, then the (scattered) increments; the value at
                        // `max` falls in the last bin
                        for (p, &e) in pos.iter_mut().zip(blk) {
                            let q = (((e - lo32) * bins32 / (hi32 - lo32)) as u32).min(bins as u32 - 1);
                            *p = if e >= lo32 && e <= hi32 { q } else { bins as u32 };
                        }
                        for &p in &pos[..blk.len()] {
                            h[p as usize] += 1;
                        }
                    }
                    h.truncate(bins);
                    h
                };
                let mut parts: Vec<Vec<u64>> = vec![Vec::new(); s.len().div_ceil(1 << 15)];
                crate::hot::for_each_mut(&mut parts, |i, p| *p = count(&s[i << 15..s.len().min((i + 1) << 15)]));
                let mut counts = vec![0u64; bins];
                for p in &parts {
                    for (x, y) in counts.iter_mut().zip(p) {
                        *x += y;
                    }
                }
                drop(g);
                let h: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
                return Tensor::from_slice_on(&h, &[bins], &self.device())?.to_dtype(self.dtype());
            }
        }
        let vals = self.to_vec::<f64>()?;
        let (lo, hi) = if max > min {
            (min, max)
        } else {
            // min == max: data range. Any NaN poisons the range
            // (the reference library raises); empty input reads zeros.
            if vals.is_empty() {
                let h = vec![0.0f64; bins];
                return Tensor::from_slice_on(&h, &[bins], &self.device())?
                    .to_dtype(self.dtype());
            }
            // per-chunk (min, max, saw NaN) in parallel for large inputs
            use crate::rayon::prelude::*;
            let scan = |c: &[f64]| {
                c.iter().fold((f64::INFINITY, f64::NEG_INFINITY, false), |(l, h, n), &v| (l.min(v), h.max(v), n || v.is_nan()))
            };
            let merge = |a: (f64, f64, bool), b: (f64, f64, bool)| (a.0.min(b.0), a.1.max(b.1), a.2 || b.2);
            let (lo, hi, nan) = if vals.len() >= 1 << 16 {
                vals.par_chunks(1 << 15).map(scan).collect::<Vec<_>>().into_iter().fold((f64::INFINITY, f64::NEG_INFINITY, false), merge)
            } else {
                scan(&vals)
            };
            if nan || lo.is_infinite() || hi.is_infinite() {
                return Err(Error::Msg(
                    "histc: data range is not finite (NaN or infinity with min == max)".into(),
                ));
            }
            if lo == hi {
                (lo - 0.5, hi + 0.5)
            } else {
                (lo, hi)
            }
        };
        // the reference's binning, `(v - lo) * bins / (hi - lo)` truncated, in the input's own precision for f32 (an f64
        // `(v - lo) / width` put values that land on a bin edge after f32 rounding one bin off)
        let single = matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16);
        let (lo32, hi32, bins32) = (lo as f32, hi as f32, bins as f32);
        let bins64 = bins as f64;
        // integer counts per chunk (in parallel for large inputs), summed
        let count = |c: &[f64]| {
            let mut h = vec![0u64; bins];
            for &v in c {
                let pos = if single {
                    let e = v as f32;
                    if !(e >= lo32 && e <= hi32) {
                        continue;
                    }
                    ((e - lo32) * bins32 / (hi32 - lo32)) as usize
                } else {
                    if !(v >= lo && v <= hi) {
                        continue;
                    }
                    ((v - lo) * bins64 / (hi - lo)) as usize
                };
                // the value at `hi` falls in the last bin; the quotient is >= 0 here, so truncation is `floor`
                h[pos.min(bins - 1)] += 1;
            }
            h
        };
        let add = |mut a: Vec<u64>, b: Vec<u64>| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        };
        let counts = if vals.len() >= 1 << 16 {
            use crate::rayon::prelude::*;
            vals.par_chunks(1 << 15).map(count).collect::<Vec<_>>().into_iter().fold(vec![0u64; bins], add)
        } else {
            count(&vals)
        };
        let h: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
        Tensor::from_slice_on(&h, &[bins], &self.device())?.to_dtype(self.dtype())
    }

    /// `x * scale[c] + shift[c]` over dimension 1 of a contiguous host `f32` tensor (batch-norm inference with the statistics
    /// folded in), in one pass with no gradient. `None` for any other input (the caller composes the ops instead).
    pub fn channel_affine_f32(&self, scale: &Tensor, shift: &Tensor) -> Result<Option<Tensor>> {
        if self.ndim() < 2 || self.dtype() != DType::F32 || !self.device().is_cpu() || self.numel() == 0 {
            return Ok(None);
        }
        let c = self.shape()[1];
        let ok = |t: &Tensor| t.dtype() == DType::F32 && t.device().is_cpu() && t.numel() == c && t.ndim() == 1;
        if !ok(scale) || !ok(shift) {
            return Ok(None);
        }
        let (gx, gs, gb) = (self.storage().cpu_ref()?, scale.storage().cpu_ref()?, shift.storage().cpu_ref()?);
        let (CpuStorage::F32(xv), CpuStorage::F32(sv), CpuStorage::F32(bv)) = (&*gx, &*gs, &*gb) else { return Ok(None) };
        let (Some(rx), Some(rs), Some(rb)) =
            (self.layout().contiguous_range_in(xv.len()), scale.layout().contiguous_range_in(sv.len()), shift.layout().contiguous_range_in(bv.len()))
        else {
            return Ok(None);
        };
        let (x, sc, sh) = (&xv[rx], &sv[rs], &bv[rb]);
        let hw: usize = self.shape()[2..].iter().product();
        let total = x.len();
        let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
        let plane = |idx: usize, o: &mut [f32]| {
            let (s, b) = (sc[idx % c], sh[idx % c]);
            for (d, &v) in o.iter_mut().zip(&x[idx * hw..][..hw]) {
                *d = v * s + b;
            }
        };
        // planes in blocks of ~32K elements on the warm workers
        let per = (32768 / hw.max(1)).max(1);
        if total >= 1 << 16 {
            crate::hot::for_chunks_mut(&mut out, per * hw, |ci, blk| blk.chunks_mut(hw).enumerate().for_each(|(k, o)| plane(ci * per + k, o)));
        } else {
            out.chunks_mut(hw).enumerate().for_each(|(i, o)| plane(i, o));
        }
        drop((gx, gs, gb));
        Ok(Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(self.shape().to_vec()))))
    }

    /// Finds insertion indices of `values` in sorted `sorted_seq`.
    ///
    /// The sequence's last axis holds the sorted rows. A 1D sequence accepts
    /// any `values` shape; an N-D sequence needs `values` with the same ndim
    /// and exactly matching leading dims (no broadcasting).
    /// NaN queries read the row length (reference behaviour: NaN sorts last). The
    /// sequence must be sorted (unchecked); the `sorter`
    /// variant is not supported.
    pub fn searchsorted(sorted_seq: &Tensor, values: &Tensor, right: bool) -> Result<Tensor> {
        if sorted_seq.ndim() == 0 {
            return Err(Error::Msg("searchsorted: sorted_seq must be at least 1D".into()));
        }
        let nd = sorted_seq.ndim();
        let n = sorted_seq.shape()[nd - 1];
        let seq_lead = &sorted_seq.shape()[..nd - 1];
        if nd > 1 && (values.ndim() != nd || values.shape()[..nd - 1] != seq_lead[..]) {
            return Err(Error::Msg(format!(
                "searchsorted: N-D sorted_seq needs values with the same ndim and matching leading dims, got seq {:?} values {:?}",
                sorted_seq.shape(),
                values.shape()
            )));
        }
        let out_shape = values.shape().to_vec();
        let out_numel: usize = out_shape.iter().product();
        // CUDA: a binary search per query on the device (it downloaded the sequence and the queries). Mixed dtypes and
        // the narrower integers widen to f64 on the device, as the host path widens them
        let real = |t: &Tensor| !matches!(t.dtype(), DType::C64 | DType::C128);
        if sorted_seq.device().is_cuda() && values.device() == sorted_seq.device() && real(sorted_seq) && real(values) {
            let native = matches!(sorted_seq.dtype(), DType::F32 | DType::F64 | DType::F16 | DType::BF16 | DType::I64);
            let (s, q) = if sorted_seq.dtype() == values.dtype() && native {
                (sorted_seq.detach(), values.detach())
            } else {
                (sorted_seq.detach().to_dtype(DType::F64)?, values.detach().to_dtype(DType::F64)?)
            };
            let per_row = if nd > 1 { out_shape[nd - 1] } else { out_numel };
            if let Some(st) = s.storage().cuda_searchsorted(s.layout(), q.storage(), q.layout(), n, per_row, right)? {
                return Ok(Tensor::from_storage(st, Layout::contiguous(out_shape)));
            }
        }
        let row_strides = |shape: &[usize]| -> Vec<usize> {
            let mut s = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                s[i] = s[i + 1] * shape[i + 1].max(1);
            }
            s
        };
        let ostr = row_strides(&out_shape);
        let lstr = row_strides(seq_lead);
        // Sequence row of each output (the output shape always equals the values shape, so value offsets are the
        // identity; rows come from the leading multi-index).
        let srow_of = |f: usize| -> usize {
            let mut rem = f;
            let mut srow = 0usize;
            for (i, &st) in ostr.iter().enumerate() {
                let k = rem / st;
                rem %= st;
                if i < seq_lead.len() {
                    srow += k * lstr[i];
                }
            }
            srow
        };
        // every output's binary search is independent: in parallel above 16K outputs (the serial searches plus a
        // precomputed pair list were 7x the reference)
        fn par_map(n: usize, f: impl Fn(usize) -> i64 + Sync + Send) -> Vec<i64> {
            #[cfg(feature = "rayon")]
            if n >= 1 << 14 {
                use rayon::prelude::*;
                return (0..n).into_par_iter().with_min_len(1 << 11).map(f).collect();
            }
            (0..n).map(f).collect()
        }
        // I64 compares natively past 2^53 (f64 keys round and misplace);
        // every other dtype widens to f64 exactly or is float already.
        let indices: Vec<i64> = if sorted_seq.dtype() == DType::I64 && values.dtype() == DType::I64 {
            let seq = sorted_seq.to_vec::<i64>()?;
            let q = values.to_vec::<i64>()?;
            par_map(out_numel, |v| {
                let r = srow_of(v);
                let row = &seq[r * n..(r + 1) * n];
                let val = q[v];
                let pos = if right {
                    row.partition_point(|&x| x <= val)
                } else {
                    row.partition_point(|&x| x < val)
                };
                pos as i64
            })
        } else if sorted_seq.dtype() == DType::F32 && values.dtype() == DType::F32 {
            // f32 compares exactly as the widened f64 would (the conversion is monotone), without the two widened copies
            let seq = sorted_seq.to_vec::<f32>()?;
            let q = values.to_vec::<f32>()?;
            par_map(out_numel, |v| {
                let val = q[v];
                if val.is_nan() {
                    return n as i64;
                }
                let r = srow_of(v);
                let row = &seq[r * n..(r + 1) * n];
                let pos = if right {
                    row.partition_point(|&x| x <= val)
                } else {
                    row.partition_point(|&x| x < val)
                };
                pos as i64
            })
        } else {
            let seq = sorted_seq.to_vec::<f64>()?;
            let q = values.to_vec::<f64>()?;
            par_map(out_numel, |v| {
                let val = q[v];
                if val.is_nan() {
                    return n as i64;
                }
                let r = srow_of(v);
                let row = &seq[r * n..(r + 1) * n];
                let pos = if right {
                    row.partition_point(|&x| x <= val)
                } else {
                    row.partition_point(|&x| x < val)
                };
                pos as i64
            })
        };
        Tensor::from_slice_on(&indices, &out_shape, &values.device())
    }

    /// Generates $N$-D coordinate grids from 1D coordinate tensors.
    /// When `indexing_ij = true`, uses matrix (`"ij"`) indexing; when `false`, uses Cartesian (`"xy"`) indexing.
    pub fn meshgrid(tensors: &[&Tensor], indexing_ij: bool) -> Result<Vec<Tensor>> {
        if tensors.is_empty() {
            return Ok(Vec::new());
        }
        for t in tensors {
            if t.ndim() != 1 {
                return Err(Error::Msg("meshgrid expects 1D coordinate tensors".into()));
            }
        }
        let ndim = tensors.len();
        let mut grid_shape: Vec<usize> = tensors.iter().map(|t| t.shape()[0]).collect();
        if !indexing_ij && ndim >= 2 {
            grid_shape.swap(0, 1);
        }
        let mut grids = Vec::with_capacity(ndim);
        for (i, &t) in tensors.iter().enumerate() {
            let mut reshape_dims = vec![1usize; ndim];
            let target_axis = if !indexing_ij && ndim >= 2 {
                if i == 0 {
                    1
                } else if i == 1 {
                    0
                } else {
                    i
                }
            } else {
                i
            };
            reshape_dims[target_axis] = t.shape()[0];
            grids.push(t.reshape(&reshape_dims)?.broadcast_to(&grid_shape)?);
        }
        Ok(grids)
    }

    // =========================================================================
    // Core-1: Differentiable Trigonometric & Inverse Trigonometric Suite
    // =========================================================================

    fn run_unary_f64(
        &self,
        op_name: &'static str,
        fwd: impl Fn(f64) -> f64 + Sync,
        backward: impl Fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Result<Tensor> {
        self.run_unary_f64_with(op_name, |src| crate::backend::cpu::f32_named_unary(op_name, src), fwd, backward)
    }

    /// [`Tensor::run_unary_f64`] with its own f32 vector kernel (`None` when it does not apply).
    pub(crate) fn run_unary_f64_with(
        &self,
        op_name: &'static str,
        kernel: impl Fn(&[f32]) -> Option<Vec<f32>>,
        fwd: impl Fn(f64) -> f64 + Sync,
        backward: impl Fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Result<Tensor> {
        let out_dt = if matches!(self.dtype(), DType::F16 | DType::BF16 | DType::F32 | DType::F64) {
            self.dtype()
        } else {
            DType::F32
        };
        let out_layout = Layout::contiguous(self.shape().to_vec());
        // CUDA float tensors: the same f64 function on the device (it round-tripped through the host)
        let on_device = if self.device().is_cuda() && self.dtype() == out_dt { self.storage().cuda_unary_f64(self.layout(), op_name)? } else { None };
        let simd = if on_device.is_none() && self.dtype() == DType::F32 {
            with_f32_any(self, |src| kernel(src))?.flatten().map(|v| Storage::new_cpu(CpuStorage::F32(v)))
        } else {
            None
        };
        let host = if on_device.is_none() && simd.is_none() && self.dtype() == out_dt { host_map_f64(self, &fwd)? } else { None };
        let storage = match on_device.or(simd).or(host) {
            Some(s) => s,
            None => {
                let vals = self.to_vec::<f64>()?;
                let out_vec: Vec<f64> = vals.into_iter().map(fwd).collect();
                let cpu_s = CpuStorage::F64(out_vec).to_dtype(&out_layout, out_dt)?;
                Storage::new_cpu(cpu_s).to_device(&out_layout, &self.device())?
            }
        };
        let inp = self.to_dtype(out_dt)?;
        let out_for_bwd = Tensor::from_storage(storage.clone(), out_layout.clone());
        Ok(Tensor::from_op(
            storage,
            out_layout,
            op_name,
            vec![self.clone()],
            move |g| Ok(vec![Some(backward(g, &inp, &out_for_bwd)?)]),
        ))
    }

    /// A boolean mask of `self`'s shape, `true` where `pred(value)` holds. It is a constant in the graph, which is
    /// exact for the piecewise masks the backward passes below use.
    fn const_mask(&self, pred: impl Fn(f64) -> bool) -> Result<Tensor> {
        let v: Vec<f64> = self.to_vec::<f64>()?.into_iter().map(|e| if pred(e) { 1.0 } else { 0.0 }).collect();
        let m = Tensor::from_slice_on(&v, self.shape(), &self.device())?;
        m.gt(&m.zeros_like()?)
    }

    /// Differentiable tangent $\tan(x)$ with $\frac{d}{dx}\tan(x) = 1 + \tan^2(x)$.
    pub fn tan(&self) -> Result<Tensor> {
        self.run_unary_f64("tan", f64::tan, |g, x, y| {
            // the cached output is detached: under create_graph recompute it from x so the second derivative
            // (2 tan(x) sec^2(x)) is recorded (it used to raise, or drop that term inside a longer chain)
            let y = if crate::tensor::is_grad_enabled() { x.tan()? } else { y.clone() };
            let sec2 = y.square()?.add_scalar(1.0)?;
            g.mul(&sec2)
        })
    }

    /// Differentiable inverse sine $\arcsin(x)$ with $\frac{d}{dx}\arcsin(x) = \frac{1}{\sqrt{1 - x^2}}$.
    pub fn asin(&self) -> Result<Tensor> {
        self.run_unary_f64("asin", f64::asin, |g, x, _| {
            let denom = x.square()?.neg()?.add_scalar(1.0)?.sqrt()?;
            g.div(&denom)
        })
    }

    /// Differentiable inverse cosine $\arccos(x)$ with $\frac{d}{dx}\arccos(x) = \frac{-1}{\sqrt{1 - x^2}}$.
    pub fn acos(&self) -> Result<Tensor> {
        self.run_unary_f64("acos", f64::acos, |g, x, _| {
            let denom = x.square()?.neg()?.add_scalar(1.0)?.sqrt()?;
            g.div(&denom)?.neg()
        })
    }

    /// Differentiable inverse tangent $\arctan(x)$ with $\frac{d}{dx}\arctan(x) = \frac{1}{1 + x^2}$.
    pub fn atan(&self) -> Result<Tensor> {
        self.run_unary_f64("atan", f64::atan, |g, x, _| {
            let denom = x.square()?.add_scalar(1.0)?;
            g.div(&denom)
        })
    }

    /// Differentiable normalized sinc function $\operatorname{sinc}(x) = \frac{\sin(\pi x)}{\pi x}$
    /// with $\operatorname{sinc}(0) = 1$ and $\operatorname{sinc}'(0) = 0$.
    pub fn sinc(&self) -> Result<Tensor> {
        let pi = std::f64::consts::PI;
        self.run_unary_f64(
            "sinc",
            move |v| {
                let px = pi * v;
                if px.abs() < 1e-12 {
                    1.0 - (px * px) / 6.0
                } else {
                    px.sin() / px
                }
            },
            move |g, x, _| {
                if crate::tensor::is_grad_enabled() {
                    // recorded form for higher-order gradients: (cos(pi x) - sinc(x)) / x, and -pi^2 x / 3 near 0
                    let small = x.const_mask(|v| (pi * v).abs() < 1e-8)?;
                    let x_safe = Tensor::where_cond(&small, &x.ones_like()?, x)?;
                    let big = x_safe.mul_scalar(pi)?.cos()?.sub(&x_safe.sinc()?)?.div(&x_safe)?;
                    let d = Tensor::where_cond(&small, &x.mul_scalar(-pi * pi / 3.0)?, &big)?;
                    return g.mul(&d.to_dtype(g.dtype())?);
                }
                let xv = x.to_vec::<f64>()?;
                let deriv_vec: Vec<f64> = xv
                    .into_iter()
                    .map(|v| {
                        let px = pi * v;
                        if px.abs() < 1e-8 {
                            -pi * px / 3.0
                        } else {
                            (px * px.cos() - px.sin()) / (pi * v * v)
                        }
                    })
                    .collect();
                let d_t = Tensor::from_slice_on(&deriv_vec, x.shape(), &x.device())?
                    .to_dtype(g.dtype())?;
                g.mul(&d_t)
            },
        )
    }

    // =========================================================================
    // Core-2: Differentiable Hyperbolic & Inverse Hyperbolic Suite
    // =========================================================================

    /// Differentiable hyperbolic sine $\sinh(x)$ with $\frac{d}{dx}\sinh(x) = \cosh(x)$.
    pub fn sinh(&self) -> Result<Tensor> {
        self.run_unary_f64("sinh", f64::sinh, |g, x, _| g.mul(&x.cosh()?))
    }

    /// Differentiable hyperbolic cosine $\cosh(x)$ with $\frac{d}{dx}\cosh(x) = \sinh(x)$.
    pub fn cosh(&self) -> Result<Tensor> {
        self.run_unary_f64("cosh", f64::cosh, |g, x, _| g.mul(&x.sinh()?))
    }

    /// Differentiable inverse hyperbolic sine $\operatorname{asinh}(x)$ with $\frac{d}{dx}\operatorname{asinh}(x) = \frac{1}{\sqrt{x^2 + 1}}$.
    pub fn asinh(&self) -> Result<Tensor> {
        self.run_unary_f64("asinh", f64::asinh, |g, x, _| {
            let denom = x.square()?.add_scalar(1.0)?.sqrt()?;
            g.div(&denom)
        })
    }

    /// Differentiable inverse hyperbolic cosine $\operatorname{acosh}(x)$ with $\frac{d}{dx}\operatorname{acosh}(x) = \frac{1}{\sqrt{x^2 - 1}}$.
    pub fn acosh(&self) -> Result<Tensor> {
        self.run_unary_f64("acosh", f64::acosh, |g, x, _| {
            let denom = x.square()?.sub_scalar(1.0)?.sqrt()?;
            g.div(&denom)
        })
    }

    /// Differentiable inverse hyperbolic tangent $\operatorname{atanh}(x)$ with $\frac{d}{dx}\operatorname{atanh}(x) = \frac{1}{1 - x^2}$.
    pub fn atanh(&self) -> Result<Tensor> {
        self.run_unary_f64("atanh", f64::atanh, |g, x, _| {
            let denom = x.square()?.neg()?.add_scalar(1.0)?;
            g.div(&denom)
        })
    }

    // =========================================================================
    // Core-3: Numerically Stable Logarithmic & Exponential Primitives
    // =========================================================================

    /// Differentiable $e^x - 1$ accurate for small $|x|$.
    pub fn expm1(&self) -> Result<Tensor> {
        self.run_unary_f64("expm1", f64::exp_m1, |g, x, y| {
            if !crate::tensor::is_grad_enabled() {
                return g.mul(&y.add_scalar(1.0)?); // exp(x) = y + 1, from the output like the reference
            }
            g.mul(&x.exp()?)
        })
    }

    /// Differentiable $\ln(1 + x)$ accurate for small $|x|$.
    pub fn log1p(&self) -> Result<Tensor> {
        self.run_unary_f64("log1p", f64::ln_1p, |g, x, _| {
            g.div(&x.add_scalar(1.0)?)
        })
    }

    /// Differentiable base-2 logarithm $\log_2(x)$.
    pub fn log2(&self) -> Result<Tensor> {
        let ln2 = std::f64::consts::LN_2;
        self.run_unary_f64("log2", f64::log2, move |g, x, _| {
            g.div(&x.mul_scalar(ln2)?)
        })
    }

    /// Differentiable base-10 logarithm $\log_{10}(x)$.
    pub fn log10(&self) -> Result<Tensor> {
        let ln10 = std::f64::consts::LN_10;
        self.run_unary_f64("log10", f64::log10, move |g, x, _| {
            g.div(&x.mul_scalar(ln10)?)
        })
    }

    /// Differentiable base-2 exponential $2^x$.
    pub fn exp2(&self) -> Result<Tensor> {
        let ln2 = std::f64::consts::LN_2;
        self.run_unary_f64("exp2", f64::exp2, move |g, x, y| {
            let y = if crate::tensor::is_grad_enabled() { x.exp2()? } else { y.clone() };  // recorded for create_graph
            g.mul(&y.mul_scalar(ln2)?)
        })
    }

    /// Differentiable $x \ln(y)$ with exact $0 \cdot \ln(0) = 0$ convention.
    pub fn xlogy(&self, other: &Tensor) -> Result<Tensor> {
        let out_shape = broadcast_shapes("xlogy", self.shape(), other.shape())?;
        let x_b = self.broadcast_to(&out_shape)?;
        let y_b = other.broadcast_to(&out_shape)?;
        let term = |x: f64, y: f64| if x == 0.0 && !y.is_nan() { 0.0 } else { x * y.ln() };
        let host = host_zip_f64(&x_b, &y_b, &term)?;
        let out_dt = if matches!(self.dtype(), DType::F16 | DType::BF16 | DType::F32 | DType::F64) {
            self.dtype()
        } else {
            DType::F32
        };
        let out_layout = Layout::contiguous(out_shape.clone());
        let storage = match host {
            Some(s) => s,
            None => {
                let (xv, yv) = (x_b.to_vec::<f64>()?, y_b.to_vec::<f64>()?);
                let out_vec: Vec<f64> = xv.iter().zip(&yv).map(|(&x, &y)| term(x, y)).collect();
                let cpu_s = CpuStorage::F64(out_vec).to_dtype(&out_layout, out_dt)?;
                Storage::new_cpu(cpu_s).to_device(&out_layout, &self.device())?
            }
        };

        let (sa, sb) = (self.shape().to_vec(), other.shape().to_vec());
        let (ra, rb) = (self.requires_grad(), other.requires_grad());
        let dev = self.device();
        let (xt, yt) = (x_b.to_dtype(out_dt)?, y_b.to_dtype(out_dt)?);
        let (x0, y0) = (kept_values(self, ra || rb)?, kept_values(other, ra || rb)?);
        Ok(Tensor::from_op(
            storage,
            out_layout,
            "xlogy",
            vec![self.clone(), other.clone()],
            move |g| {
                let (xv, yv) = (x0.broadcast_to(&out_shape)?.to_vec::<f64>()?, y0.broadcast_to(&out_shape)?.to_vec::<f64>()?);
                if crate::tensor::is_grad_enabled() {
                    // recorded form for higher-order gradients (the raw path below detaches g, x and y):
                    // dx = g ln y (0 where x = y = 0), dy = g x / y (0 where x = 0)
                    let both0 = Tensor::from_slice_on(
                        &xv.iter().zip(&yv).map(|(&a, &b)| if a == 0.0 && b == 0.0 { 1.0 } else { 0.0 }).collect::<Vec<f64>>(),
                        &out_shape, &dev)?;
                    let x0 = Tensor::from_slice_on(
                        &xv.iter().map(|&a| if a == 0.0 { 1.0 } else { 0.0 }).collect::<Vec<f64>>(), &out_shape, &dev)?;
                    let (both0, x0) = (both0.gt(&both0.zeros_like()?)?, x0.gt(&x0.zeros_like()?)?);
                    let y_safe = Tensor::where_cond(&both0, &yt.ones_like()?, &yt)?;
                    let zero = g.zeros_like()?;
                    let dx = Tensor::where_cond(&both0, &zero, &g.mul(&y_safe.ln()?)?)?.sum_to_shape(&sa)?;
                    let dy = Tensor::where_cond(&x0, &zero, &g.mul(&xt)?.div(&y_safe)?)?.sum_to_shape(&sb)?;
                    return Ok(vec![if ra { Some(dx) } else { None }, if rb { Some(dy) } else { None }]);
                }
                let gv = g.to_vec::<f64>()?;
                let dx_vec: Vec<f64> = gv
                    .iter()
                    .zip( xv.iter().zip(&yv) )
                    .map(|(&gi, (&x, &y))| if x == 0.0 && y == 0.0 { 0.0 } else { gi * y.ln() })
                    .collect();
                let dy_vec: Vec<f64> = gv
                    .iter()
                    .zip( xv.iter().zip(&yv) )
                    .map(|(&gi, (&x, &y))| if x == 0.0 { 0.0 } else { gi * x / y })
                    .collect();
                let dx = Tensor::from_slice_on(&dx_vec, &out_shape, &dev)?
                    .to_dtype(out_dt)?
                    .sum_to_shape(&sa)?;
                let dy = Tensor::from_slice_on(&dy_vec, &out_shape, &dev)?
                    .to_dtype(out_dt)?
                    .sum_to_shape(&sb)?;
                Ok(vec![
                    if ra { Some(dx) } else { None },
                    if rb { Some(dy) } else { None },
                ])
            },
        ))
    }

    /// Differentiable logit function $\ln\left(\frac{p}{1 - p}\right)$ with optional clamping `eps`.
    pub fn logit(&self, eps: Option<f64>) -> Result<Tensor> {
        let kernel = move |src: &[f32]| {
            crate::backend::simd_x86::has_avx2_fma().then(|| {
                crate::backend::cpu::f32_kernel_map(src, |s, d| {
                    crate::backend::cpu::logit_slice(s, d, eps);
                })
            })
        };
        self.run_unary_f64_with(
            "logit",
            kernel,
            move |p| {
                let pc = match eps {
                    // `max` then `min`, so an `eps` above 0.5 gives `1 - eps` like the reference (`f64::clamp` panics)
                    Some(e) if !p.is_nan() => p.max(e).min(1.0 - e),
                    _ => p,
                };
                (pc / (1.0 - pc)).ln()
            },
            move |g, x, _| {
                if crate::tensor::is_grad_enabled() {
                    // recorded form for higher-order gradients: 1 / (p (1 - p)), zero outside [eps, 1 - eps]
                    let d = match eps {
                        Some(e) => {
                            let outside = x.const_mask(|p| p < e || p > 1.0 - e)?;
                            let xc = &x.clamp(e, 1.0 - e)?;
                            let inner = xc.ones_like()?.div(&xc.mul(&xc.neg()?.add_scalar(1.0)?)?)?;
                            Tensor::where_cond(&outside, &inner.zeros_like()?, &inner)?
                        }
                        None => x.ones_like()?.div(&x.mul(&x.neg()?.add_scalar(1.0)?)?)?,
                    };
                    return g.mul(&d.to_dtype(g.dtype())?);
                }
                let xv = x.to_vec::<f64>()?;
                let deriv: Vec<f64> = xv
                    .into_iter()
                    .map(|p| match eps {
                        Some(e) if p < e || p > 1.0 - e => 0.0,
                        _ => 1.0 / (p * (1.0 - p)),
                    })
                    .collect();
                let d_t = Tensor::from_slice_on(&deriv, x.shape(), &x.device())?
                    .to_dtype(g.dtype())?;
                g.mul(&d_t)
            },
        )
    }

    // =========================================================================
    // Core-4: Differentiable Cumulative Extremum & Log-Space Scans
    // =========================================================================

    /// Cumulative maximum along `axis`, returning `(values, argmax_indices_i64)`.
    /// Differentiable with respect to `values`: upstream gradients route via `scatter_add` to winning indices.
    pub fn cummax(&self, axis: isize) -> Result<(Tensor, Tensor)> {
        self.cumext_impl(axis, true)
    }

    /// Cumulative minimum along `axis`, returning `(values, argmin_indices_i64)`.
    /// Differentiable with respect to `values`: upstream gradients route via `scatter_add` to winning indices.
    pub fn cummin(&self, axis: isize) -> Result<(Tensor, Tensor)> {
        self.cumext_impl(axis, false)
    }

    fn cumext_impl(&self, axis: isize, is_max: bool) -> Result<(Tensor, Tensor)> {
        let ax = normalize_axis(if is_max { "cummax" } else { "cummin" }, axis, self.ndim())?;
        let dim = self.shape()[ax];
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        // an empty scan dim has nothing to visit (the scan reads element 0 of every slice)
        let outer = if dim == 0 { 0 } else { outer };
        /// Running extremum of each `[dim, inner]` block in place, with the index it came from: a value replaces the
        /// best when `>=` (`<=` for the minimum; ties move to the later index) or NaN, so once the best is NaN only a
        /// later NaN moves the index (the reference; a NaN best used to keep its first index).
        fn scan<T: Copy + PartialOrd + Send + Sync>(vals: &mut [T], idxs: &mut [i64], dim: usize, inner: usize, is_max: bool) {
            #[allow(clippy::eq_op)]
            let nan = |v: T| v != v;
            for i in 0..inner {
                let mut best_v = vals[i];
                let mut best_k = 0i64;
                idxs[i] = 0;
                for k in 1..dim {
                    let pos = k * inner + i;
                    let v = vals[pos];
                    let replace = if is_max { v >= best_v || nan(v) } else { v <= best_v || nan(v) };
                    if replace {
                        best_v = v;
                        best_k = k as i64;
                    }
                    vals[pos] = best_v;
                    idxs[pos] = best_k;
                }
            }
        }
        fn run<T: Copy + PartialOrd + Send + Sync>(vals: &mut [T], idxs: &mut [i64], outer: usize, dim: usize, inner: usize, is_max: bool) {
            let block = (dim * inner).max(1);
            let (vals, idxs) = (&mut vals[..outer * dim * inner], &mut idxs[..outer * dim * inner]);
            // outer blocks are independent: in parallel when large (one thread walked them all: 3.5x the reference)
            #[cfg(feature = "rayon")]
            if outer > 1 && vals.len() >= 1 << 15 {
                use rayon::prelude::*;
                vals.par_chunks_mut(block).zip(idxs.par_chunks_mut(block)).for_each(|(v, i)| scan(v, i, dim, inner, is_max));
                return;
            }
            vals.chunks_mut(block).zip(idxs.chunks_mut(block)).for_each(|(v, i)| scan(v, i, dim, inner, is_max));
        }
        let shape = self.shape().to_vec();
        let layout = Layout::contiguous(shape.clone());
        // CUDA: the scan on the device (it downloaded the tensor and uploaded values and indices)
        let on_device = if self.device().is_cuda() { self.storage().cuda_cumext(self.layout(), ax, is_max)? } else { None };
        let (storage_v, idx_tensor) = match on_device {
            Some((v, i)) => (v, Tensor::from_storage(i, layout.clone())),
            None => {
        // indices into a warm pooled buffer (a fresh one faulted in page by page), handed over without another copy
        let mut idxs: Vec<i64> = crate::pool::take::<i64>(self.numel()).unwrap_or_default();
        if idxs.len() != self.numel() {
            idxs = vec![0i64; self.numel()];
        }
        let cpu_v = match self.dtype() {
            // int64 scans natively (f64 rounded past 2^53); f32 / f64 in their own width (the f64 round trip of f32 data
            // was two more full-size passes); the rest widen to f64 as before
            DType::I64 => {
                let mut vals = self.to_vec::<i64>()?;
                run(&mut vals, &mut idxs, outer, dim, inner, is_max);
                CpuStorage::I64(vals)
            }
            DType::F32 => {
                let mut vals = self.to_vec::<f32>()?;
                run(&mut vals, &mut idxs, outer, dim, inner, is_max);
                CpuStorage::F32(vals)
            }
            _ => {
                let mut vals = self.to_vec::<f64>()?;
                run(&mut vals, &mut idxs, outer, dim, inner, is_max);
                CpuStorage::F64(vals).to_dtype(&layout, self.dtype())?
            }
        };
        let storage_v = Storage::new_cpu(cpu_v).to_device(&layout, &self.device())?;
        let idx_tensor = Tensor::from_storage(
            Storage::new_cpu(CpuStorage::I64(idxs)).to_device(&layout, &self.device())?,
            layout.clone(),
        );
        (storage_v, idx_tensor)
            }
        };
        let idx_for_bwd = idx_tensor.clone();
        let v_tensor = Tensor::from_op(
            storage_v,
            layout,
            if is_max { "cummax" } else { "cummin" },
            vec![self.clone()],
            move |g| {
                let z = g.zeros_like()?;
                let scattered = z.scatter_add(ax as isize, &idx_for_bwd, g)?;
                Ok(vec![Some(scattered)])
            },
        );
        Ok((v_tensor, idx_tensor))
    }

    /// Numerically stable cumulative log-sum-exp along `axis`: $y_k = \ln \sum_{j=0}^{k} e^{x_j}$.
    pub fn logcumsumexp(&self, axis: isize) -> Result<Tensor> {
        let ax = normalize_axis("logcumsumexp", axis, self.ndim())?;
        let dim = self.shape()[ax];
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        let mut data = self.to_vec::<f64>()?;
        lcse_scan(&mut data, outer, dim, inner);
        let shape = self.shape().to_vec();
        let layout = Layout::contiguous(shape.clone());
        let out_dt = if matches!(self.dtype(), DType::F16 | DType::BF16 | DType::F32 | DType::F64) {
            self.dtype()
        } else {
            DType::F32
        };
        let cpu_s = CpuStorage::F64(data).to_dtype(&layout, out_dt)?;
        let storage = Storage::new_cpu(cpu_s).to_device(&layout, &self.device())?;
        let out_for_bwd = Tensor::from_storage(storage.clone(), layout.clone());
        let inp = self.to_dtype(out_dt)?;
        Ok(Tensor::from_op(
            storage,
            layout,
            "logcumsumexp",
            vec![self.clone()],
            move |g| {
                // d y_k / d x_j = exp(x_j - y_k) for j <= k, so grad_x_j = sum_{k >= j} g_k exp(x_j - y_k). The old
                // `exp(x) * revcumsum(g * exp(-y))` overflowed: inputs near 100 (f32) or -1000 (f64) gave inf / NaN.
                if crate::tensor::is_grad_enabled() {
                    // a recorded graph: the reference library's log-space form, split by the sign of g, differentiable
                    let a = ax as isize;
                    let rev = |t: &Tensor| -> Result<Tensor> { t.flip(&[a])?.logcumsumexp(a)?.flip(&[a]) };
                    // y recomputed from the input so its own dependence on x is part of the recorded graph
                    let y = inp.logcumsumexp(a)?;
                    let pos = g.clamp(0.0, f64::INFINITY)?.ln()?.sub(&y)?;
                    let neg = g.neg()?.clamp(0.0, f64::INFINITY)?.ln()?.sub(&y)?;
                    let gp = Tensor::add(&inp, &rev(&pos)?)?.exp()?;
                    let gn = Tensor::add(&inp, &rev(&neg)?)?.exp()?;
                    return Ok(vec![Some(gp.sub(&gn)?)]);
                }
                // T_j = g_j + exp(y_j - y_{j+1}) T_{j+1}: y never decreases along the axis, so every factor is <= 1, and
                // grad_j = exp(x_j - y_j) T_j with x_j <= y_j: nothing overflows
                let gv = g.to_vec::<f64>()?;
                let xv = inp.to_vec::<f64>()?;
                let yv = out_for_bwd.to_vec::<f64>()?;
                let dx = lcse_backward(&gv, &xv, &yv, outer, dim, inner);
                Ok(vec![Some(Tensor::from_slice_on(&dx, inp.shape(), &inp.device())?.to_dtype(inp.dtype())?)])
            },
        ))
    }

    // =========================================================================
    // Core-5: Multiplicative, Quantifier & Non-Zero Reductions
    // =========================================================================

    /// Differentiable product of all elements, using a zero-safe prefix-suffix backward pass.
    pub fn prod(&self) -> Result<Tensor> {
        let flat = self.reshape(&[self.numel()])?;
        flat.prod_axis(0, false)
    }

    /// Recorded (differentiable) product gradient for higher-order gradients: gx_k = g * prod_{j<k} x_j * prod_{j>k} x_j.
    fn prod_grad_recorded(&self, ax: usize, g: &Tensor) -> Result<Tensor> {
        let dim = self.shape()[ax];
        let (xs, pre) = self.slices_and_prefix(ax)?;
        let mut keep = self.shape().to_vec();
        keep[ax] = 1;
        let gk = g.reshape(&keep)?;
        let mut suf: Vec<Option<Tensor>> = vec![None; dim];
        suf[dim - 1] = Some(xs[dim - 1].ones_like()?);
        for k in (0..dim - 1).rev() {
            suf[k] = Some(suf[k + 1].as_ref().unwrap().mul(&xs[k + 1])?);
        }
        let parts = (0..dim).map(|k| Tensor::mul(&gk, &pre[k])?.mul(suf[k].as_ref().unwrap())).collect::<Result<Vec<_>>>()?;
        Tensor::cat(&parts, ax as isize)
    }

    /// [`Tensor::prod_axis`] of a non-empty CUDA float / int64 axis on the device: half and single precision multiply in
    /// f64 like the host loop. The backward is g * (exclusive prefix product) * (exclusive suffix product) from two
    /// device cumprods, zero-safe like the host's prefix / suffix loop.
    fn prod_axis_cuda(&self, ax: usize, keepdim: bool) -> Result<Tensor> {
        let dt = self.dtype();
        let dim = self.shape()[ax];
        let wide = if dt.is_floating_point() && dt != DType::F64 { no_grad(|| self.to_dtype(DType::F64))? } else { self.detach() };
        let mut out_shape = self.shape().to_vec();
        if keepdim {
            out_shape[ax] = 1;
        } else {
            out_shape.remove(ax);
        }
        let s = wide.storage().reduce_op(wide.layout(), &[ax], ReduceOp::Prod)?;
        let value = Tensor::from_storage(s, Layout::contiguous(out_shape));
        let value = if value.dtype() == dt { value } else { no_grad(|| value.to_dtype(dt))? };
        let xin = self.clone();
        Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "prod_axis", vec![self.clone()], move |g| {
            if crate::tensor::is_grad_enabled() {
                return Ok(vec![Some(xin.prod_grad_recorded(ax, g)?)]);
            }
            let x = if xin.dtype() == DType::F64 { xin.detach() } else { xin.detach().to_dtype(DType::F64)? };
            let a = ax as isize;
            let ones = x.narrow(a, 0, 1)?.ones_like()?;
            let pre = Tensor::cat(&[ones.clone(), x.cumprod(a)?.narrow(a, 0, dim - 1)?], a)?;
            let suf = Tensor::cat(&[ones, x.flip(&[a])?.cumprod(a)?.narrow(a, 0, dim - 1)?], a)?.flip(&[a])?;
            let mut keep = xin.shape().to_vec();
            keep[ax] = 1;
            let gk = g.reshape(&keep)?;
            let gk = if gk.dtype() == DType::F64 { gk } else { gk.to_dtype(DType::F64)? };
            Ok(vec![Some(gk.mul(&pre)?.mul(&suf)?.to_dtype(xin.dtype())?)])
        }))
    }

    /// Differentiable product along `axis` with zero-safe prefix-suffix product backward.
    pub fn prod_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        let ax = normalize_axis("prod_axis", axis, self.ndim())?;
        if matches!(self.dtype(), DType::C64 | DType::C128) {
            return complex_scan(self, ax, true, true, keepdim);
        }
        let dim = self.shape()[ax];
        // CUDA float / int64: the product stays on the device (it downloaded the tensor and uploaded the result)
        if self.device().is_cuda() && dim > 0 && (self.dtype().is_floating_point() || self.dtype() == DType::I64) {
            return self.prod_axis_cuda(ax, keepdim);
        }
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        // host f32: the products are formed straight from the data in f64 on the warm workers (the whole tensor was converted to a
        // fresh f64 copy and multiplied on one thread: 53x the reference)
        let fast_f32 = self.dtype() == DType::F32 && self.device().is_cpu() && dim > 0;
        let out_vec = match if fast_f32 { with_f32_any(self, |x| prod_rows(x, outer, dim, inner))? } else { None } {
            Some(v) => v,
            // other dtypes and devices: the same parallel kernel over the f64 values (contiguous host f64 is read in place; the
            // serial loop over a fresh copy took 80x the reference's time)
            None => match host_f64_slice(self)? {
                Some(guard) => {
                    let CpuStorage::F64(v) = &*guard else { unreachable!() };
                    let r = self.layout().contiguous_range_in(v.len()).unwrap_or(0..0);
                    prod_rows(&v[r], outer, dim, inner)
                }
                None => prod_rows(&self.to_vec::<f64>()?, outer, dim, inner),
            },
        };

        let mut out_shape = Vec::new();
        for (d_idx, &s) in self.shape().iter().enumerate() {
            if d_idx == ax {
                if keepdim {
                    out_shape.push(1);
                }
            } else {
                out_shape.push(s);
            }
        }
        // a full reduction is 0-d, as the reference (it used to be promoted to shape [1])
        let out_layout = Layout::contiguous(out_shape.clone());
        let cpu_s = if self.dtype() == DType::I64 {
            // exact wrapping int64 products (the f64 product above rounded past 2^53 and saturated on overflow)
            let xi = self.to_vec::<i64>()?;
            let mut out = vec![1i64; outer * inner];
            for o in 0..outer {
                for k in 0..dim {
                    let base = (o * dim + k) * inner;
                    for i in 0..inner {
                        out[o * inner + i] = out[o * inner + i].wrapping_mul(xi[base + i]);
                    }
                }
            }
            CpuStorage::I64(out)
        } else {
            CpuStorage::F64(out_vec).to_dtype(&out_layout, self.dtype())?
        };
        let storage = Storage::new_cpu(cpu_s).to_device(&out_layout, &self.device())?;

        let in_shape = self.shape().to_vec();
        let dt = self.dtype();
        let dev = self.device();
        let xin = self.clone();
        let x0 = kept_values(self, self.requires_grad())?;
        Ok(Tensor::from_op(
            storage,
            out_layout,
            "prod_axis",
            vec![self.clone()],
            move |g| {
                if crate::tensor::is_grad_enabled() && dim > 0 {
                    return Ok(vec![Some(xin.prod_grad_recorded(ax, g)?)]);
                }
                if fast_f32 && g.dtype() == DType::F32 {
                    let r = match with_f32_any(g, |gv| with_f32_any(&x0, |xs| prod_grad_f32(xs, gv, outer, dim, inner)))? {
                        Some(inner_result) => inner_result?,
                        None => None,
                    };
                    if let Some(gx) = r {
                        return Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(gx)), Layout::contiguous(in_shape.clone())))]);
                    }
                }
                let x_vec = x0.to_vec::<f64>()?;
                let g_vec = g.to_vec::<f64>()?;
                let mut gx = vec![0.0f64; outer * dim * inner];
                for o in 0..outer {
                    for i in 0..inner {
                        let go = g_vec[o * inner + i];
                        let mut prefix = vec![1.0f64; dim];
                        let mut suffix = vec![1.0f64; dim];
                        for k in 1..dim {
                            prefix[k] = prefix[k - 1] * x_vec[(o * dim + k - 1) * inner + i];
                        }
                        for k in (0..dim.saturating_sub(1)).rev() {
                            suffix[k] = suffix[k + 1] * x_vec[(o * dim + k + 1) * inner + i];
                        }
                        for k in 0..dim {
                            gx[(o * dim + k) * inner + i] = go * prefix[k] * suffix[k];
                        }
                    }
                }
                let gx_t = Tensor::from_slice_on(&gx, &in_shape, &dev)?.to_dtype(dt)?;
                Ok(vec![Some(gx_t)])
            },
        ))
    }

    /// A real host tensor as a contiguous bool truthiness mask (`!= 0`, NaN truthy), or None (complex / device data).
    fn truthy_mask_host(&self) -> Result<Option<Tensor>> {
        if !self.device().is_cpu() || matches!(self.dtype(), DType::C64 | DType::C128) {
            return Ok(None);
        }
        Ok(Some(if self.dtype() == DType::Bool {
            self.contiguous()?
        } else {
            self.ne_tensor(&Tensor::zeros(&[], self.dtype(), &self.device())?)?
        }))
    }

    /// `all` / `any` of a host tensor over every element: a bool mask scanned in parallel chunks (the f64 copy of the
    /// data and the serial scan were 10x the reference).
    fn quantify_all_host(&self, is_any: bool) -> Result<Option<bool>> {
        let Some(mask) = self.truthy_mask_host()? else { return Ok(None) };
        let g = mask.storage().cpu_ref()?;
        let CpuStorage::Bool(v) = &*g else { return Ok(None) };
        let Some(r) = mask.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let s = &v[r];
        // blocks of 256 folded with | / & vectorize (an early exit per element did not); the pool only pays off from 256K
        let test = |c: &[bool]| {
            if is_any {
                c.chunks(256).any(|k| k.iter().fold(false, |a, &b| a | b))
            } else {
                c.chunks(256).all(|k| k.iter().fold(true, |a, &b| a & b))
            }
        };
        #[cfg(feature = "rayon")]
        if s.len() >= 1 << 18 {
            use rayon::prelude::*;
            return Ok(Some(if is_any {
                s.par_chunks(1 << 14).any(test)
            } else {
                s.par_chunks(1 << 14).all(test)
            }));
        }
        Ok(Some(test(s)))
    }

    /// Returns `true` if any element in the tensor is truthy (`!= 0`).
    pub fn any(&self) -> Result<Tensor> {
        if let Some(t) = self.quantify_cuda(None, false, true)? {
            return t.reshape(&[1]);
        }
        if let Some(res) = self.quantify_all_host(true)? {
            return Tensor::from_slice_on(&[res], &[1], &self.device());
        }
        let vals = self.to_vec::<f64>()?;
        let res = vals.iter().any(|&v| v != 0.0);
        Tensor::from_slice_on(&[res], &[1], &self.device())
    }

    /// Returns `true` along `axis` where any element is truthy (`!= 0`).
    pub fn any_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        self.quantifier_axis(axis, keepdim, true)
    }

    /// Returns `true` if all elements in the tensor are truthy (`!= 0`).
    pub fn all(&self) -> Result<Tensor> {
        if let Some(t) = self.quantify_cuda(None, false, false)? {
            return t.reshape(&[1]);
        }
        if let Some(res) = self.quantify_all_host(false)? {
            return Tensor::from_slice_on(&[res], &[1], &self.device());
        }
        let vals = self.to_vec::<f64>()?;
        let res = vals.iter().all(|&v| v != 0.0);
        Tensor::from_slice_on(&[res], &[1], &self.device())
    }

    /// Returns `true` along `axis` where all elements are truthy (`!= 0`).
    pub fn all_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        self.quantifier_axis(axis, keepdim, false)
    }

    /// `any` / `all` of a CUDA tensor on the device: `x != 0` (NaN counts as true, like the host test), then a max (any)
    /// or min (all) reduction, compared with zero. The host paths downloaded the whole tensor. `None` for other devices
    /// and for empty reductions (the host paths define those).
    fn quantify_cuda(&self, axis: Option<usize>, keepdim: bool, is_any: bool) -> Result<Option<Tensor>> {
        if !self.device().is_cuda() || self.numel() == 0 || axis.is_some_and(|a| self.shape()[a] == 0) {
            return Ok(None);
        }
        crate::tensor::no_grad(|| {
            let m = self.ne_tensor(&self.zeros_like()?)?.to_dtype(DType::F32)?;
            let r = match axis {
                None => {
                    let flat = m.reshape(&[m.numel()])?;
                    if is_any { flat.max_axis(0, false)? } else { flat.min_axis(0, false)? }
                }
                Some(a) => {
                    if is_any { m.max_axis(a as isize, keepdim)? } else { m.min_axis(a as isize, keepdim)? }
                }
            };
            Ok(Some(r.ne_tensor(&r.zeros_like()?)?))
        })
    }

    fn quantifier_axis(&self, axis: isize, keepdim: bool, is_any: bool) -> Result<Tensor> {
        let ax = normalize_axis(if is_any { "any_axis" } else { "all_axis" }, axis, self.ndim())?;
        if let Some(t) = self.quantify_cuda(Some(ax), keepdim, is_any)? {
            return Ok(t);
        }
        let dim = self.shape()[ax];
        let outer: usize = self.shape()[..ax].iter().product();
        let inner: usize = self.shape()[ax + 1..].iter().product();
        let mut out = vec![!is_any; outer * inner];
        // real host data: fold a bool mask, outer slices in parallel (the f64 copy and serial walk were 10x a float sum)
        let mask = self.truthy_mask_host()?;
        let host = match &mask {
            Some(m) => {
                let g = m.storage().cpu_ref()?;
                match &*g {
                    CpuStorage::Bool(v) => m.layout().contiguous_range_in(v.len()).map(|r| {
                        let s = &v[r];
                        let fold = |o: usize, acc: &mut [bool]| {
                            for k in 0..dim {
                                let row = &s[(o * dim + k) * inner..(o * dim + k + 1) * inner];
                                if is_any {
                                    acc.iter_mut().zip(row).for_each(|(a, &b)| *a |= b);
                                } else {
                                    acc.iter_mut().zip(row).for_each(|(a, &b)| *a &= b);
                                }
                            }
                        };
                        #[cfg(feature = "rayon")]
                        if outer > 1 && s.len() >= 1 << 15 && inner > 0 {
                            use rayon::prelude::*;
                            out.par_chunks_mut(inner).enumerate().for_each(|(o, acc)| fold(o, acc));
                            return;
                        }
                        if inner > 0 {
                            out.chunks_mut(inner).enumerate().for_each(|(o, acc)| fold(o, acc));
                        }
                    }),
                    _ => None,
                }
            }
            None => None,
        };
        if host.is_none() {
            let vals = self.to_vec::<f64>()?;
            for o in 0..outer {
                for k in 0..dim {
                    let base = (o * dim + k) * inner;
                    for i in 0..inner {
                        let truthy = vals[base + i] != 0.0;
                        if is_any {
                            out[o * inner + i] |= truthy;
                        } else {
                            out[o * inner + i] &= truthy;
                        }
                    }
                }
            }
        }
        let mut out_shape = Vec::new();
        for (d_idx, &s) in self.shape().iter().enumerate() {
            if d_idx == ax {
                if keepdim {
                    out_shape.push(1);
                }
            } else {
                out_shape.push(s);
            }
        }
        // a full reduction is 0-d, as the reference (it used to be promoted to shape [1])
        Tensor::from_slice_on(&out, &out_shape, &self.device())
    }

    /// Counts non-zero elements across the entire tensor or along `axis`.
    pub fn count_nonzero(&self, axis: Option<isize>, keepdim: bool) -> Result<Tensor> {
        match axis {
            None => {
                // real host tensors: `self != 0` (NaN counts) as a bool mask and a parallel count, not an f64 copy
                let fast = if self.device().is_cpu() && !matches!(self.dtype(), DType::C64 | DType::C128) {
                    let mask = if self.dtype() == DType::Bool {
                        self.contiguous()?
                    } else {
                        self.ne_tensor(&Tensor::zeros(&[], self.dtype(), &self.device())?)?
                    };
                    mask.bool_count_host()?
                } else {
                    None
                };
                let cnt = match fast {
                    Some(c) => c,
                    None => self.to_vec::<f64>()?.iter().filter(|&&v| v != 0.0).count() as i64,
                };
                let shape = if keepdim && self.ndim() > 0 {
                    vec![1usize; self.ndim()]
                } else {
                    vec![1usize]
                };
                Tensor::from_slice_on(&[cnt], &shape, &self.device())
            }
            Some(a) => {
                let ax = normalize_axis("count_nonzero", a, self.ndim())?;
                let dim = self.shape()[ax];
                let outer: usize = self.shape()[..ax].iter().product();
                let inner: usize = self.shape()[ax + 1..].iter().product();
                let vals = self.to_vec::<f64>()?;
                let mut counts = vec![0i64; outer * inner];
                for o in 0..outer {
                    for k in 0..dim {
                        let base = (o * dim + k) * inner;
                        for i in 0..inner {
                            if vals[base + i] != 0.0 {
                                counts[o * inner + i] += 1;
                            }
                        }
                    }
                }
                let mut out_shape = Vec::new();
                for (d_idx, &s) in self.shape().iter().enumerate() {
                    if d_idx == ax {
                        if keepdim {
                            out_shape.push(1);
                        }
                    } else {
                        out_shape.push(s);
                    }
                }
                // a full reduction is 0-d, as the reference (it used to be promoted to shape [1])
                Tensor::from_slice_on(&counts, &out_shape, &self.device())
            }
        }
    }

    ///Simultaneously computes `(min, max)` across all elements or along `axis`.
    pub fn aminmax(&self, axis: Option<isize>, keepdim: bool) -> Result<(Tensor, Tensor)> {
        match axis {
            None => {
                let flat = self.reshape(&[self.numel()])?;
                // aminmax shares the gradient among ties (amin / amax semantics)
                let mn = flat.amin(&[0], false)?;
                let mx = flat.amax(&[0], false)?;
                if keepdim && self.ndim() > 0 {
                    let s = vec![1usize; self.ndim()];
                    Ok((mn.reshape(&s)?, mx.reshape(&s)?))
                } else {
                    Ok((mn, mx))
                }
            }
            Some(a) => Ok((self.amin(&[a], keepdim)?, self.amax(&[a], keepdim)?)),
        }
    }

    // =========================================================================
    // Core-6: Differentiable Fused Pointwise & Modern Activation Primitives
    // =========================================================================

    /// Differentiable fused elementwise multiply-accumulate: $\text{self} + \text{value} \cdot (\text{tensor1} \odot \text{tensor2})$.
    pub fn addcmul(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> Result<Tensor> {
        // one pass for same-shape f32 operands when no gradient is recorded (the composed form is four passes)
        let needs_grad = crate::tensor::is_grad_enabled() && (self.requires_grad() || tensor1.requires_grad() || tensor2.requires_grad());
        if !needs_grad {
            let v = value as f32;
            if let Some(t) = fused_rows_f32(&[self, tensor1, tensor2], |_, r, o| {
                o.iter_mut().zip(r[0]).zip(r[1]).zip(r[2]).for_each(|(((o, &x), &a), &b)| *o = x + (a * b) * v);
            })? {
                return Ok(t);
            }
        }
        self.add(&tensor1.mul(tensor2)?.mul_scalar(value)?)
    }

    /// Differentiable fused elementwise divide-accumulate: $\text{self} + \text{value} \cdot (\text{tensor1} / \text{tensor2})$.
    pub fn addcdiv(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> Result<Tensor> {
        self.add(&tensor1.div(tensor2)?.mul_scalar(value)?)
    }


    /// Truncates fractional part toward zero.
    pub fn trunc(&self) -> Result<Tensor> {
        self.run_unary_f64("trunc", f64::trunc, |g, _, _| g.zeros_like())
    }

    /// Differentiable fractional part $x - \operatorname{trunc}(x)$.
    pub fn frac(&self) -> Result<Tensor> {
        // host f32: one fused pass (two tensor ops plus autograd cost 3x the reference); elsewhere the composition
        if self.dtype() == DType::F32 && matches!(self.device(), Device::Cpu) {
            return self.run_unary_f64("frac", |x| x - x.trunc(), |g, _, _| Ok(g.clone()));
        }
        self.sub(&self.trunc()?)
    }

    /// Differentiable elementwise magnitude of `self` with the sign of `other`.
    pub fn copysign(&self, other: &Tensor) -> Result<Tensor> {
        let out_shape = broadcast_shapes("copysign", self.shape(), other.shape())?;
        let a_b = self.broadcast_to(&out_shape)?;
        let b_b = other.broadcast_to(&out_shape)?;
        let out_layout = Layout::contiguous(out_shape.clone());
        let storage = match host_zip_f64(&a_b, &b_b, &f64::copysign)? {
            Some(s) => s,
            None => {
                let (av, bv) = (a_b.to_vec::<f64>()?, b_b.to_vec::<f64>()?);
                let out_vec: Vec<f64> = av.iter().zip(&bv).map(|(&a, &b)| a.copysign(b)).collect();
                let cpu_s = CpuStorage::F64(out_vec).to_dtype(&out_layout, self.dtype())?;
                Storage::new_cpu(cpu_s).to_device(&out_layout, &self.device())?
            }
        };
        let sa = self.shape().to_vec();
        let ra = self.requires_grad();
        let rb = other.requires_grad();
        let sb = other.shape().to_vec();
        let dev = self.device();
        let dt = self.dtype();
        let (a_t, b_t) = (self.clone(), other.clone());
        let (a0, b0) = (kept_values(self, ra || rb)?, kept_values(other, ra || rb)?);
        Ok(Tensor::from_op(
            storage,
            out_layout,
            "copysign",
            vec![self.clone(), other.clone()],
            move |g| {
                let (av, bv) = (a0.broadcast_to(&out_shape)?.to_vec::<f64>()?, b0.broadcast_to(&out_shape)?.to_vec::<f64>()?);
                let sign_vec: Vec<f64> = av
                    .iter()
                    .zip(&bv)
                    .map(|(&a, &b)| if a == 0.0 { 0.0 } else { (1.0f64).copysign(a) * (1.0f64).copysign(b) })
                    .collect();
                let st = Tensor::from_slice_on(&sign_vec, &out_shape, &dev)?.to_dtype(dt)?;
                let st = st.add(&zero_link(&a_t, &out_shape)?)?.add(&zero_link(&b_t, &out_shape)?)?;
                let da = g.mul(&st)?.sum_to_shape(&sa)?;
                let db = Tensor::zeros(&sb, dt, &dev)?;
                Ok(vec![
                    if ra { Some(da) } else { None },
                    if rb { Some(db) } else { None },
                ])
            },
        ))
    }

    /// Elementwise C-style floating-point remainder $a - \operatorname{trunc}(a / b) \cdot b$.
    pub fn fmod(&self, other: &Tensor) -> Result<Tensor> {
        self.division_family(other, DivKind::Fmod)
    }

    /// Elementwise Python-style modulo remainder $a - \lfloor a / b \rfloor \cdot b$.
    pub fn remainder(&self, other: &Tensor) -> Result<Tensor> {
        self.division_family(other, DivKind::Remainder)
    }

    /// `fmod`, `remainder` and `floor_divide` evaluated exactly per element (not as `a - round(a / b) * b`, which is
    /// off by one near exact multiples and truncates for integers). Integer tensors follow the reference library: `floor_divide`
    /// floors, `remainder` takes the sign of the divisor, `fmod` the sign of the dividend, and a zero divisor is an
    /// error. Gradients: `fmod` / `remainder` pass `g` to the dividend and `-quotient * g` to the divisor;
    /// `floor_divide` has none.
    pub(crate) fn division_family(&self, other: &Tensor, kind: DivKind) -> Result<Tensor> {
        let (op, bop) = match kind {
            DivKind::Fmod => ("fmod", BinaryOp::Fmod),
            DivKind::Remainder => ("remainder", BinaryOp::Remainder),
            DivKind::FloorDivide => ("floor_divide", BinaryOp::FloorDiv),
        };
        if self.dtype() != other.dtype() {
            return Err(Error::DTypeMismatch { op, expected: self.dtype(), got: other.dtype() });
        }
        let (la, lb, out_shape) = self.broadcast_pair(other, op)?;
        // evaluated by the backend (on the tensors' device, parallel on CPU); integer division by zero is an error there
        let s = self.storage().binary_op(&la, other.storage(), &lb, bop)?;
        let (a, b) = (self.clone(), other.clone());
        let is_floor = matches!(kind, DivKind::FloorDivide);
        // The quotient that multiplies the divisor gradient is only needed when `b` requires grad.
        // fmod / remainder: d/da = 1, d/db = -quotient (trunc / floor); floor_divide is piecewise constant (zero gradient).
        Ok(Tensor::from_op(s, Layout::contiguous(out_shape), op, vec![self.clone(), other.clone()], move |g| {
            if is_floor {
                let zero = |t: &Tensor| if t.requires_grad() { g.zeros_like()?.sum_to_shape(t.shape()).map(Some) } else { Ok(None) };
                return Ok(vec![zero(&a)?, zero(&b)?]);
            }
            let ga = if a.requires_grad() { Some(g.sum_to_shape(a.shape())?) } else { None };
            let gb = if b.requires_grad() {
                let (ad, bd) = (a.detach(), b.detach());
                let q = match kind {
                    DivKind::Remainder => ad.division_family(&bd, DivKind::FloorDivide)?,
                    _ => {
                        let m = ad.division_family(&bd, DivKind::Fmod)?;
                        // (a - fmod(a, b)) / b is an integer up to rounding, so round it: trunc turned 2.9999999 into 2
                        let exact = Tensor::sub(&ad, &m)?.div(&bd)?.round()?;
                        // fmod is NaN for a zero divisor or an infinite dividend; the reference's trunc(a / b) is inf there
                        Tensor::where_cond(&m.eq_tensor(&m)?, &exact, &ad.div(&bd)?.trunc()?)?
                    }
                };
                let shape = q.shape().to_vec();
                let q = q.add(&zero_link(&a, &shape)?)?.add(&zero_link(&b, &shape)?)?;
                Some(g.mul(&q)?.neg()?.sum_to_shape(b.shape())?)
            } else {
                None
            };
            Ok(vec![ga, gb])
        }))
    }

    // =========================================================================
    // Core-7: Differentiable 3D Vector Cross Product & Multi-Axis Tensordot
    // =========================================================================

    /// Differentiable 3D vector cross product $a \times b$ along dimension `dim` of size 3.
    /// Backward uses exact skew-symmetric adjoint: $\nabla_a = b \times g$, $\nabla_b = g \times a$.
    pub fn cross(&self, other: &Tensor, dim: isize) -> Result<Tensor> {
        let out_shape = broadcast_shapes("cross", self.shape(), other.shape())?;
        let ax = normalize_axis("cross", dim, out_shape.len())?;
        if out_shape[ax] != 3 {
            return Err(Error::Msg(format!(
                "cross: dimension {dim} must have size 3, got {}",
                out_shape[ax]
            )));
        }
        let a = self.broadcast_to(&out_shape)?;
        let b = other.broadcast_to(&out_shape)?;
        let a0 = a.select(ax as isize, 0)?;
        let a1 = a.select(ax as isize, 1)?;
        let a2 = a.select(ax as isize, 2)?;
        let b0 = b.select(ax as isize, 0)?;
        let b1 = b.select(ax as isize, 1)?;
        let b2 = b.select(ax as isize, 2)?;

        let c0 = Tensor::sub(&Tensor::mul(&a1, &b2)?, &Tensor::mul(&a2, &b1)?)?;
        let c1 = Tensor::sub(&Tensor::mul(&a2, &b0)?, &Tensor::mul(&a0, &b2)?)?;
        let c2 = Tensor::sub(&Tensor::mul(&a0, &b1)?, &Tensor::mul(&a1, &b0)?)?;
        Tensor::stack(&[c0, c1, c2], ax as isize)
    }

    /// Differentiable multi-axis tensor contraction,
    /// reducing arbitrary axis contractions to a single high-throughput `matmul`.
    pub fn tensordot(&self, other: &Tensor, dims_a: &[usize], dims_b: &[usize]) -> Result<Tensor> {
        if dims_a.len() != dims_b.len() {
            return Err(Error::Msg(format!(
                "tensordot: dims_a ({:?}) and dims_b ({:?}) must have the same length",
                dims_a, dims_b
            )));
        }
        for (&da, &db) in dims_a.iter().zip(dims_b) {
            if da >= self.ndim() || db >= other.ndim() {
                return Err(Error::Msg("tensordot: contraction axis out of bounds".into()));
            }
            if self.shape()[da] != other.shape()[db] {
                return Err(Error::Msg(format!(
                    "tensordot: contracted dimension size mismatch ({} vs {})",
                    self.shape()[da],
                    other.shape()[db]
                )));
            }
        }
        let free_a: Vec<usize> = (0..self.ndim()).filter(|d| !dims_a.contains(d)).collect();
        let free_b: Vec<usize> = (0..other.ndim()).filter(|d| !dims_b.contains(d)).collect();

        let mut perm_a = free_a.clone();
        perm_a.extend_from_slice(dims_a);
        let mut perm_b = dims_b.to_vec();
        perm_b.extend_from_slice(&free_b);

        let a_perm = if perm_a.iter().enumerate().all(|(i, &p)| i == p) {
            self.clone()
        } else {
            self.permute(&perm_a)?.contiguous()?
        };
        let b_perm = if perm_b.iter().enumerate().all(|(i, &p)| i == p) {
            other.clone()
        } else {
            other.permute(&perm_b)?.contiguous()?
        };

        // an empty product is 1 and a zero-length dimension gives 0: the matmul of an empty operand is the zero-filled result
        let m: usize = free_a.iter().map(|&d| self.shape()[d]).product::<usize>();
        let k: usize = dims_a.iter().map(|&d| self.shape()[d]).product::<usize>();
        let n: usize = free_b.iter().map(|&d| other.shape()[d]).product::<usize>();

        let a_2d = a_perm.reshape(&[m, k])?;
        let b_2d = b_perm.reshape(&[k, n])?;
        let prod = a_2d.matmul(&b_2d)?;

        let mut out_shape: Vec<usize> = free_a.iter().map(|&d| self.shape()[d]).collect();
        out_shape.extend(free_b.iter().map(|&d| other.shape()[d]));
        // a full reduction is 0-d, as the reference (it used to be promoted to shape [1])
        prod.reshape(&out_shape)
    }

    // =========================================================================
    // Core-8: Differentiable Block-Diagonal, Vandermonde & Cartesian Product
    // =========================================================================

    /// Differentiable block-diagonal matrix assembly.
    /// Backward slices each input tensor's diagonal block out of `grad_output`.
    pub fn block_diag(tensors: &[&Tensor]) -> Result<Tensor> {
        if tensors.is_empty() {
            return Tensor::zeros(&[0, 0], DType::F32, &Device::Cpu);
        }
        let dt = tensors[0].dtype();
        let dev = tensors[0].device();
        let blocks: Vec<Tensor> = tensors
            .iter()
            .map(|&t| {
                let (r, c) = match t.ndim() {
                    0 => (1, 1),
                    1 => (1, t.shape()[0]),
                    2 => (t.shape()[0], t.shape()[1]),
                    _ => return Err(Error::Msg("block_diag: input tensors must be 0D, 1D, or 2D".into())),
                };
                let t = if t.dtype() == dt { t.clone() } else { t.to_dtype(dt)? };
                t.reshape(&[r, c])
            })
            .collect::<Result<_>>()?;
        // each block's rows are zeros | block | zeros; the two `cat`s carry the gradient back to every block
        let total: usize = blocks.iter().map(|b| b.shape()[1]).sum();
        let mut left = 0;
        let mut rows = Vec::with_capacity(blocks.len());
        for b in &blocks {
            let (r, c) = (b.shape()[0], b.shape()[1]);
            let before = Tensor::zeros(&[r, left], dt, &dev)?;
            let after = Tensor::zeros(&[r, total - left - c], dt, &dev)?;
            rows.push(Tensor::cat(&[before, b.clone(), after], 1)?);
            left += c;
        }
        Tensor::cat(&rows, 0)
    }

    /// Differentiable Vandermonde matrix generation from a 1D tensor.
    pub fn vander(&self, n: Option<usize>, increasing: bool) -> Result<Tensor> {
        if self.ndim() != 1 {
            return Err(Error::Msg(format!(
                "vander expects a 1D tensor, got {:?}",
                self.shape()
            )));
        }
        let cols = n.unwrap_or(self.shape()[0]);
        if cols == 0 {
            return Tensor::zeros(&[self.shape()[0], 0], self.dtype(), &self.device());
        }
        let mut col_tensors = Vec::with_capacity(cols);
        for j in 0..cols {
            let exp = if increasing { j } else { cols - 1 - j };
            let col = if exp == 0 {
                self.ones_like()?
            } else if exp == 1 {
                self.clone()
            } else {
                self.powf(exp as f64)?
            };
            col_tensors.push(col);
        }
        Tensor::stack(&col_tensors, 1)
    }

    /// Generates the Cartesian product of 1D input tensors.
    pub fn cartesian_prod(tensors: &[&Tensor]) -> Result<Tensor> {
        if tensors.is_empty() {
            return Err(Error::Msg("cartesian_prod expects at least one tensor".into()));
        }
        for &t in tensors {
            if t.ndim() != 1 {
                return Err(Error::Msg("cartesian_prod expects 1D tensors".into()));
            }
        }
        if tensors.len() == 1 {
            return Ok(tensors[0].clone());
        }
        let grids = Tensor::meshgrid(tensors, true)?;
        let flat_grids: Result<Vec<Tensor>> = grids.iter().map(|g| g.reshape(&[g.numel()])).collect();
        Tensor::stack(&flat_grids?, 1)
    }
}

/// Geometry for [`Tensor::fold2d_scatter`]: image `(h, w)`, col grid `(gh, gw)`,
/// kernel, stride, padding, dilation.
#[derive(Clone, Copy)]
struct Fold2dGeo {
    h: usize,
    w: usize,
    gh: usize,
    gw: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
}

// ---------------------------------------------------------------------------
// Einsum helpers
// ---------------------------------------------------------------------------
/// einsum built from permute / reshape / matmul / sum: runs on whatever device the operands live on and differentiates
/// through those ops. Operands are contracted left to right; a label is summed out as soon as no later operand or the
/// output needs it. A label repeated inside one operand (a diagonal, as in `ii->i`) is folded with an identity mask and a
/// sum; operands of different float/integer dtypes are cast to the widest one. Returns `None` (so the scalar loop below
/// reports the error) for malformed equations, operands on different devices, or bool/complex data.
fn expand_einsum_specs(
    eq: &str,
    operands: &[&Tensor],
) -> Result<(Vec<String>, String, Vec<Tensor>)> {
    let (lhs_str, rhs_opt) = match eq.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (eq, None),
    };
    let raw_specs: Vec<&str> = lhs_str.split(',').collect();
    if raw_specs.len() != operands.len() {
        return Err(Error::Msg(format!(
            "einsum: equation expects {} operands, got {}",
            raw_specs.len(),
            operands.len()
        )));
    }
    let has_dots = raw_specs.iter().any(|s| s.contains('.'))
        || rhs_opt.is_some_and(|r| r.contains('.'));
    if !has_dots {
        let out = match rhs_opt {
            Some(r) => r.to_string(),
            None => {
                let mut counts = HashMap::<char, usize>::new();
                for c in lhs_str.chars().filter(|&c| c != ',') {
                    *counts.entry(c).or_insert(0) += 1;
                }
                let mut implicit: Vec<char> = counts
                    .into_iter()
                    .filter(|&(_, cnt)| cnt == 1)
                    .map(|(c, _)| c)
                    .collect();
                implicit.sort_unstable();
                implicit.into_iter().collect()
            }
        };
        return Ok((
            raw_specs.into_iter().map(|s| s.to_string()).collect(),
            out,
            operands.iter().map(|&t| t.clone()).collect(),
        ));
    }

    let parse_spec = |spec: &str| -> Result<Option<(String, String)>> {
        if !spec.contains('.') {
            return Ok(None);
        }
        let parts: Vec<&str> = spec.split("...").collect();
        if parts.len() != 2 || parts[0].contains('.') || parts[1].contains('.') {
            return Err(Error::Msg(format!(
                "einsum: invalid ellipsis in subscript '{spec}'"
            )));
        }
        Ok(Some((parts[0].to_string(), parts[1].to_string())))
    };

    let mut parsed_in = Vec::with_capacity(raw_specs.len());
    let mut bcast_rank = 0usize;
    for (&spec, &t) in raw_specs.iter().zip(operands) {
        let p = parse_spec(spec)?;
        if let Some((ref pre, ref post)) = p {
            let fixed = pre.chars().count() + post.chars().count();
            if fixed > t.ndim() {
                return Err(Error::Msg(format!(
                    "einsum: subscript '{spec}' has at least {fixed} labels for tensor of rank {}",
                    t.ndim()
                )));
            }
            bcast_rank = bcast_rank.max(t.ndim() - fixed);
        }
        parsed_in.push(p);
    }

    let mut bcast_shape = vec![1usize; bcast_rank];
    for (p, &t) in parsed_in.iter().zip(operands) {
        if let Some((ref pre, ref post)) = *p {
            let pre_len = pre.chars().count();
            let ell_len = t.ndim() - pre_len - post.chars().count();
            let offset = bcast_rank - ell_len;
            for (i, &d) in t.shape()[pre_len..pre_len + ell_len].iter().enumerate() {
                let target = &mut bcast_shape[offset + i];
                if *target == 1 {
                    *target = d;
                } else if d != 1 && d != *target {
                    return Err(Error::Msg(format!(
                        "einsum: ellipsis broadcast dimension mismatch ({} vs {d})",
                        *target
                    )));
                }
            }
        }
    }

    let used_chars: Vec<char> = eq.chars().collect();
    let mut ell_labels = Vec::with_capacity(bcast_rank);
    let mut code = 0xE000u32;
    while ell_labels.len() < bcast_rank {
        let ch = char::from_u32(code).expect("valid PUA char");
        code += 1;
        if !used_chars.contains(&ch) {
            ell_labels.push(ch);
        }
    }
    let ell_str: String = ell_labels.iter().collect();

    let mut expanded_specs = Vec::with_capacity(raw_specs.len());
    let mut expanded_ops = Vec::with_capacity(operands.len());
    for ((p, &spec), &t) in parsed_in.iter().zip(&raw_specs).zip(operands) {
        match p {
            None => {
                expanded_specs.push(spec.to_string());
                expanded_ops.push(t.clone());
            }
            Some((pre, post)) => {
                let pre_len = pre.chars().count();
                let post_len = post.chars().count();
                let ell_len = t.ndim() - pre_len - post_len;
                let mut reshaped_shape = Vec::with_capacity(pre_len + bcast_rank + post_len);
                let mut target_shape = Vec::with_capacity(pre_len + bcast_rank + post_len);
                reshaped_shape.extend_from_slice(&t.shape()[..pre_len]);
                reshaped_shape.extend(std::iter::repeat_n(1usize, bcast_rank - ell_len));
                reshaped_shape.extend_from_slice(&t.shape()[pre_len..pre_len + ell_len]);
                reshaped_shape.extend_from_slice(&t.shape()[pre_len + ell_len..]);

                target_shape.extend_from_slice(&t.shape()[..pre_len]);
                target_shape.extend_from_slice(&bcast_shape);
                target_shape.extend_from_slice(&t.shape()[pre_len + ell_len..]);

                let mut cur = if reshaped_shape != t.shape() {
                    t.reshape(&reshaped_shape)?
                } else {
                    t.clone()
                };
                if target_shape != cur.shape() {
                    cur = cur.broadcast_to(&target_shape)?;
                }
                expanded_ops.push(cur);
                expanded_specs.push(format!("{pre}{ell_str}{post}"));
            }
        }
    }

    let out_spec = match rhs_opt {
        Some(r) => match parse_spec(r)? {
            Some((pre, post)) => format!("{pre}{ell_str}{post}"),
            None => r.to_string(),
        },
        None => {
            let mut counts = HashMap::<char, usize>::new();
            for (p, &spec) in parsed_in.iter().zip(&raw_specs) {
                let non_ell = match p {
                    Some((pre, post)) => pre.chars().chain(post.chars()).collect::<Vec<_>>(),
                    None => spec.chars().collect::<Vec<_>>(),
                };
                for c in non_ell {
                    *counts.entry(c).or_insert(0) += 1;
                }
            }
            let mut implicit: Vec<char> = counts
                .into_iter()
                .filter(|&(_, cnt)| cnt == 1)
                .map(|(c, _)| c)
                .collect();
            implicit.sort_unstable();
            let rest: String = implicit.into_iter().collect();
            format!("{ell_str}{rest}")
        }
    };

    Ok((expanded_specs, out_spec, expanded_ops))
}

/// In-place running `log(sum(exp))` along the middle axis of contiguous `[outer, dim, inner]` data, one task per outer
/// block: `acc = hi + ln_1p(exp(lo - hi))` (one exp and one log per element; the old form took two exps and a log).
/// NaN propagates, `-inf` entries leave the running value unchanged, a leading run of `-inf` stays `-inf`.
fn lcse_scan(data: &mut [f64], outer: usize, dim: usize, inner: usize) {
    if outer == 0 || dim == 0 || inner == 0 {
        return;
    }
    let block = |b: &mut [f64]| {
        for k in 1..dim {
            let (prev, cur) = b.split_at_mut(k * inner);
            let prev = &prev[(k - 1) * inner..];
            for (c, &acc) in cur[..inner].iter_mut().zip(prev) {
                let x = *c;
                *c = if acc == f64::NEG_INFINITY {
                    x
                } else {
                    let (hi, lo) = if acc > x { (acc, x) } else { (x, acc) };
                    hi + (lo - hi).exp().ln_1p()
                };
            }
        }
    };
    use crate::rayon::prelude::*;
    if outer < 8 && inner >= 128 && dim * inner >= 1 << 14 {
        // few outer blocks (a scan over the leading axis): split each block's columns across tasks instead; every task
        // owns a disjoint column range of every row
        const COLS: usize = 64;
        for blk in data.chunks_mut(dim * inner) {
            let ptr = SendPtr(blk.as_mut_ptr());
            (0..inner.div_ceil(COLS)).into_par_iter().for_each(|cg| {
                let p = ptr.get();
                let (c0, c1) = (cg * COLS, ((cg + 1) * COLS).min(inner));
                for k in 1..dim {
                    for i in c0..c1 {
                        // SAFETY: row k-1 / k, column i < inner of this block; columns c0..c1 belong to this task alone
                        let (acc, x) = unsafe { (*p.add((k - 1) * inner + i), *p.add(k * inner + i)) };
                        let v = if acc == f64::NEG_INFINITY {
                            x
                        } else {
                            let (hi, lo) = if acc > x { (acc, x) } else { (x, acc) };
                            hi + (lo - hi).exp().ln_1p()
                        };
                        unsafe { *p.add(k * inner + i) = v };
                    }
                }
            });
        }
        return;
    }
    if outer > 1 && outer * dim * inner >= 1 << 14 {
        data.par_chunks_mut(dim * inner).for_each(block);
    } else {
        data.chunks_mut(dim * inner).for_each(block);
    }
}

/// Gradient of [`lcse_scan`]: `grad_j = exp(x_j - y_j) T_j`, `T_j = g_j + exp(y_j - y_{j+1}) T_{j+1}` (every factor at
/// most 1 since `y` never decreases); a `-inf` input gets a zero gradient.
fn lcse_backward(g: &[f64], x: &[f64], y: &[f64], outer: usize, dim: usize, inner: usize) -> Vec<f64> {
    let mut dx = vec![0.0f64; g.len()];
    if outer == 0 || dim == 0 || inner == 0 {
        return dx;
    }
    let block = |(o, d): (usize, &mut [f64])| {
        let base = o * dim * inner;
        let mut t = vec![0.0f64; inner];
        for k in (0..dim).rev() {
            for i in 0..inner {
                let p = base + k * inner + i;
                let carry = if k + 1 < dim {
                    let (yj, yn) = (y[p], y[p + inner]);
                    if yj == f64::NEG_INFINITY { 0.0 } else { (yj - yn).exp() * t[i] }
                } else {
                    0.0
                };
                t[i] = g[p] + carry;
                d[k * inner + i] = if x[p] == f64::NEG_INFINITY { 0.0 } else { (x[p] - y[p]).exp() * t[i] };
            }
        }
    };
    use crate::rayon::prelude::*;
    if outer > 1 && g.len() >= 1 << 14 {
        dx.par_chunks_mut(dim * inner).enumerate().for_each(block);
    } else {
        dx.chunks_mut(dim * inner).enumerate().for_each(block);
    }
    dx
}

/// Coordinates (`[count, shape.len()]`, row major) of the `true` entries of a mask of the given shape, with their count: chunks
/// of 64K entries are counted on the warm workers, then each writes the coordinates of its own entries straight into its slice of
/// the output (no list of flat positions and no second unravelling pass).
pub(crate) fn nonzero_coords(bits: &[bool], shape: &[usize]) -> (Vec<i64>, usize) {
    const CH: usize = 1 << 14;
    let nd = shape.len();
    if bits.is_empty() || nd == 0 {
        return (Vec::new(), 0);
    }
    let nch = bits.len().div_ceil(CH);
    let chunk = |ci: usize| &bits[ci * CH..((ci + 1) * CH).min(bits.len())];
    let mut counts = vec![0usize; nch];
    if nch >= 2 {
        crate::hot::for_each_mut(&mut counts, |ci, c| *c = chunk(ci).iter().map(|&b| b as usize).sum());
    } else {
        counts[0] = chunk(0).iter().map(|&b| b as usize).sum();
    }
    let total: usize = counts.iter().sum();
    // every slot is written below, so a pooled buffer needs no clearing
    let mut out = crate::pool::take::<i64>(total * nd).unwrap_or_else(|| vec![0i64; total * nd]);
    let mut pieces = Vec::with_capacity(nch);
    let mut rest = &mut out[..];
    for (ci, &cnt) in counts.iter().enumerate() {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(cnt * nd);
        pieces.push((ci, head));
        rest = tail;
    }
    // the leading coordinates are worked out once per run of the last axis (a divide per element per axis was most of the time)
    let last = shape[nd - 1];
    let write = |ci: usize, dst: &mut [i64]| {
        let bits = chunk(ci);
        let mut rows = dst.chunks_exact_mut(nd);
        let mut prefix = vec![0i64; nd - 1];
        let (mut p, mut off) = (ci * CH, 0);
        while off < bits.len() {
            let col = p % last;
            let mut q = p / last;
            for d in (0..nd - 1).rev() {
                prefix[d] = (q % shape[d]) as i64;
                q /= shape[d];
            }
            let take = (last - col).min(bits.len() - off);
            let set = bits[off..off + take].iter().enumerate().filter(|(_, b)| **b);
            match *prefix.as_slice() {
                [] => set.for_each(|(j, _)| rows.next().unwrap()[0] = (col + j) as i64),
                [r] => set.for_each(|(j, _)| rows.next().unwrap().copy_from_slice(&[r, (col + j) as i64])),
                _ => set.for_each(|(j, _)| {
                    let row = rows.next().unwrap();
                    row[..nd - 1].copy_from_slice(&prefix);
                    row[nd - 1] = (col + j) as i64;
                }),
            }
            off += take;
            p += take;
        }
    };
    if nch >= 2 {
        crate::hot::for_each_mut(&mut pieces, |_, (ci, dst)| write(*ci, dst));
    } else {
        for (ci, dst) in pieces.iter_mut() {
            write(*ci, dst);
        }
    }
    (out, total)
}

/// Flat positions of the `true` entries, in order: large masks are counted per chunk in parallel, then each chunk writes its
/// own slice of the output.
fn true_positions(bits: &[bool]) -> Vec<i64> {
    const CH: usize = 1 << 16;
    if bits.len() < 2 * CH {
        return bits.iter().enumerate().filter(|(_, b)| **b).map(|(i, _)| i as i64).collect();
    }
    use crate::rayon::prelude::*;
    let counts: Vec<usize> = bits.par_chunks(CH).map(|c| c.iter().filter(|b| **b).count()).collect();
    // every slot is written below, so a pooled buffer needs no clearing (fresh pages cost more than the scan)
    let total: usize = counts.iter().sum();
    let mut pos = crate::pool::take::<i64>(total).unwrap_or_else(|| vec![0i64; total]);
    let mut pieces = Vec::with_capacity(counts.len());
    let mut rest = &mut pos[..];
    for (ci, &cnt) in counts.iter().enumerate() {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(cnt);
        pieces.push((ci, head));
        rest = tail;
    }
    pieces.into_par_iter().for_each(|(ci, dst)| {
        let base = ci * CH;
        let mut k = 0;
        for (j, &b) in bits[base..(base + CH).min(bits.len())].iter().enumerate() {
            if b {
                dst[k] = (base + j) as i64;
                k += 1;
            }
        }
    });
    pos
}

/// Storage offsets of every outer slab `[shape[ax..]]` of a view whose dims from `ax` inward are laid out contiguously (a
/// `narrow` along `ax`, or any view that only re-strides the leading dims), or `None` when it is not such a view.
fn slab_starts(layout: &Layout, ax: usize, storage_len: usize) -> Option<Vec<usize>> {
    let (shape, strides) = (layout.shape(), layout.strides());
    let mut expect: isize = 1;
    for d in (ax..shape.len()).rev() {
        if shape[d] != 1 && strides[d] != expect {
            return None;
        }
        expect = expect.checked_mul(shape[d] as isize)?;
    }
    let slab = expect as usize;
    // short slabs: a start per few elements (built serially) cost more than gathering the view into one buffer (`cat` of
    // two `narrow(-1, i, 1)` views of 64 x 2047 pairs: 1.6 ms, against 0.02 ms per gather)
    if slab < 64 {
        return None;
    }
    let outer_dims = &shape[..ax];
    let outer: usize = outer_dims.iter().product();
    let mut starts = Vec::with_capacity(outer);
    let mut coord = vec![0usize; ax];
    for _ in 0..outer {
        let mut off = layout.offset() as isize;
        for d in 0..ax {
            off += coord[d] as isize * strides[d];
        }
        if off < 0 || off as usize + slab > storage_len {
            return None;
        }
        starts.push(off as usize);
        for d in (0..ax).rev() {
            coord[d] += 1;
            if coord[d] < outer_dims[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    Some(starts)
}

/// Inclusive sum or product scan along `ax` of a contiguous host `f32` / `f64` tensor (`reverse` scans from the end),
/// accumulated in `f64` like the reference CPU kernels and written straight in the input dtype, or `None` when the tensor
/// does not qualify. Independent lanes run in parallel. The generic path converted the whole tensor to `f64`, scanned
/// one lane at a time and converted back.
fn host_scan(t: &Tensor, ax: usize, prod: bool, reverse: bool) -> Result<Option<Storage>> {
    if !t.device().is_cpu() {
        return Ok(None);
    }
    let shape = t.shape();
    let (dim, inner) = (shape[ax], shape[ax + 1..].iter().product::<usize>());
    let g = t.storage().cpu_ref()?;
    Ok(match &*g {
        CpuStorage::F32(v) => match t.layout().contiguous_range_in(v.len()) {
            Some(r) => {
                let mut out = crate::pool::take_f32(r.len()).unwrap_or_else(|| vec![0.0f32; r.len()]);
                scan_lanes(&v[r], &mut out, dim, inner, prod, reverse, |a| a as f32);
                Some(Storage::new_cpu(CpuStorage::F32(out)))
            }
            // a view (the broadcast gradient of a `sum`): its elements gathered once, then scanned
            None => {
                let n = t.numel();
                let mut out = crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0f32; n]);
                if out.len() != n {
                    out = vec![0.0f32; n];
                }
                with_f32_any(t, |data| scan_lanes(data, &mut out, dim, inner, prod, reverse, |a| a as f32))?.map(|()| Storage::new_cpu(CpuStorage::F32(out)))
            }
        },
        CpuStorage::F64(v) => match t.layout().contiguous_range_in(v.len()) {
            Some(r) => {
                let mut out = crate::pool::take::<f64>(r.len()).unwrap_or_else(|| vec![0.0f64; r.len()]);
                scan_lanes(&v[r], &mut out, dim, inner, prod, reverse, |a| a);
                Some(Storage::new_cpu(CpuStorage::F64(out)))
            }
            None => {
                let data = t.to_vec::<f64>()?;
                let mut out = crate::pool::take::<f64>(data.len()).unwrap_or_else(|| vec![0.0f64; data.len()]);
                scan_lanes(&data, &mut out, dim, inner, prod, reverse, |a| a);
                Some(Storage::new_cpu(CpuStorage::F64(out)))
            }
        },
        _ => None,
    })
}

/// Width of the column blocks of the middle-axis softmax kernels: a block of `dim` rows stays in L1.
fn softmax_mid_block(dim: usize, inner: usize) -> usize {
    (8192 / dim.max(1)).clamp(16, 1024).min(inner)
}

/// Shared mutable pointer for the disjoint column blocks the softmax kernels write.
struct SharedF32(*mut f32);
// SAFETY: every task writes only its own (outer block, column block) elements
unsafe impl Sync for SharedF32 {}
unsafe impl Send for SharedF32 {}
impl SharedF32 {
    /// The pointer at element `i` (a method, so closures capture the whole `Sync` wrapper, not its raw pointer field).
    fn at(&self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

/// `softmax` (`log` false) or `log_softmax` along the middle axis of `[outer, dim, inner]`; `None` when a column has a non-finite
/// maximum or sum (infinities / NaN take the composite path).
fn softmax_mid_f32(x: &[f32], outer: usize, dim: usize, inner: usize, log: bool) -> Option<Vec<f32>> {
    let total = outer * dim * inner;
    let mut out: Vec<f32> = crate::pool::take::<f32>(total).unwrap_or_default();
    if out.len() != total {
        out = vec![0.0f32; total];
    }
    let bw = softmax_mid_block(dim, inner);
    let nb = inner.div_ceil(bw);
    let ok = std::sync::atomic::AtomicBool::new(true);
    let p = SharedF32(out.as_mut_ptr());
    crate::hot::for_each(outer * nb, |u| {
        let (o, b) = (u / nb, u % nb);
        let (j0, j1) = (b * bw, ((b + 1) * bw).min(inner));
        let w = j1 - j0;
        let base = o * dim * inner;
        let row = |k: usize| &x[base + k * inner + j0..base + k * inner + j1];
        let mut m = row(0).to_vec();
        for k in 1..dim {
            for (a, &v) in m.iter_mut().zip(row(k)) {
                if v > *a {
                    *a = v;
                }
            }
        }
        let (mut s, mut t, mut e) = (vec![0.0f64; w], vec![0.0f32; w], vec![0.0f32; w]);
        for k in 0..dim {
            for ((d, &v), &mm) in t.iter_mut().zip(row(k)).zip(&m) {
                *d = v - mm;
            }
            if !crate::backend::simd_x86::exp_f32_slice(&t, &mut e) {
                for (d, &v) in e.iter_mut().zip(&t) {
                    *d = v.exp();
                }
            }
            for (a, &v) in s.iter_mut().zip(&e) {
                *a += f64::from(v);
            }
            // SAFETY: this task's columns [j0, j1) of row k of block o: no other task writes them
            let dst = unsafe { std::slice::from_raw_parts_mut(p.at(base + k * inner + j0), w) };
            dst.copy_from_slice(if log { &t } else { &e });
        }
        if m.iter().any(|v| !v.is_finite()) || s.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            ok.store(false, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if log {
            let lns: Vec<f64> = s.iter().map(|v| v.ln()).collect();
            for k in 0..dim {
                // SAFETY: as above
                let dst = unsafe { std::slice::from_raw_parts_mut(p.at(base + k * inner + j0), w) };
                for (d, &l) in dst.iter_mut().zip(&lns) {
                    *d = (f64::from(*d) - l) as f32;
                }
            }
        } else {
            let s32: Vec<f32> = s.iter().map(|&v| v as f32).collect();
            for k in 0..dim {
                // SAFETY: as above
                let dst = unsafe { std::slice::from_raw_parts_mut(p.at(base + k * inner + j0), w) };
                for (d, &v) in dst.iter_mut().zip(&s32) {
                    *d /= v;
                }
            }
        }
    });
    if ok.load(std::sync::atomic::Ordering::Relaxed) { Some(out) } else { None }
}

/// The gradient of [`softmax_mid_f32`]: `y * (g - sum(g * y))` (`g - exp(y) * sum(g)` for the log form), the sums in f64.
fn softmax_mid_backward_f32(g: &[f32], y: &[f32], outer: usize, dim: usize, inner: usize, log: bool) -> Vec<f32> {
    let total = outer * dim * inner;
    let mut out: Vec<f32> = crate::pool::take::<f32>(total).unwrap_or_default();
    if out.len() != total {
        out = vec![0.0f32; total];
    }
    let bw = softmax_mid_block(dim, inner);
    let nb = inner.div_ceil(bw);
    let p = SharedF32(out.as_mut_ptr());
    crate::hot::for_each(outer * nb, |u| {
        let (o, b) = (u / nb, u % nb);
        let (j0, j1) = (b * bw, ((b + 1) * bw).min(inner));
        let w = j1 - j0;
        let base = o * dim * inner;
        let at = |k: usize| base + k * inner + j0;
        let mut s = vec![0.0f64; w];
        for k in 0..dim {
            let (gr, yr) = (&g[at(k)..at(k) + w], &y[at(k)..at(k) + w]);
            if log {
                for (a, &gv) in s.iter_mut().zip(gr) {
                    *a += f64::from(gv);
                }
            } else {
                for ((a, &gv), &yv) in s.iter_mut().zip(gr).zip(yr) {
                    *a += f64::from(gv) * f64::from(yv);
                }
            }
        }
        let s32: Vec<f32> = s.iter().map(|&v| v as f32).collect();
        let mut e = vec![0.0f32; w];
        for k in 0..dim {
            let (gr, yr) = (&g[at(k)..at(k) + w], &y[at(k)..at(k) + w]);
            // SAFETY: this task's columns of row k of block o: no other task writes them
            let dst = unsafe { std::slice::from_raw_parts_mut(p.at(at(k)), w) };
            if log {
                if !crate::backend::simd_x86::exp_f32_slice(yr, &mut e) {
                    for (d, &v) in e.iter_mut().zip(yr) {
                        *d = v.exp();
                    }
                }
                for (((d, &gv), &ev), &sv) in dst.iter_mut().zip(gr).zip(&e).zip(&s32) {
                    *d = gv - ev * sv;
                }
            } else {
                for (((d, &gv), &yv), &sv) in dst.iter_mut().zip(gr).zip(yr).zip(&s32) {
                    *d = yv * (gv - sv);
                }
            }
        }
    });
    out
}

/// Shared mutable pointer for the disjoint blocks the product kernels write.
struct SharedF64(*mut f64);
// SAFETY: every task writes only its own (outer, column block) elements
unsafe impl Sync for SharedF64 {}
unsafe impl Send for SharedF64 {}
impl SharedF64 {
    fn at(&self, i: usize) -> *mut f64 {
        self.0.wrapping_add(i)
    }
}

/// [`Tensor::repeat`] on host f32 / f64 / integer / bool data: every output row is one input row repeated. `None` when not
/// applicable.
fn host_repeat(x: &Tensor, repeats: &[usize], out_shape: &[usize]) -> Result<Option<Tensor>> {
    let dtype = x.dtype();
    if !x.device().is_cpu() || x.ndim() == 0 || x.numel() == 0 || repeats.contains(&0) || matches!(dtype, DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let src = x.contiguous()?;
    let (shape, reps) = (x.shape().to_vec(), repeats.to_vec());
    let n_out: usize = out_shape.iter().product();
    let storage = {
        let guard = src.storage().cpu_ref()?;
        macro_rules! tiled {
            ($($v:ident),*) => {
                match &*guard {
                    $(CpuStorage::$v(d) => match src.layout().contiguous_range_in(d.len()) {
                        Some(r) => CpuStorage::$v(repeat_rows(&d[r], &shape, &reps, n_out)),
                        None => return Ok(None),
                    },)*
                    _ => return Ok(None),
                }
            };
        }
        tiled!(F32, F64, I64, I32, I16, I8, U8, Bool)
    };
    let layout = Layout::contiguous(out_shape.to_vec());
    let storage = Storage::new_cpu(storage);
    if !matches!(dtype, DType::F32 | DType::F64) {
        return Ok(Some(Tensor::from_storage(storage, layout)));
    }
    Ok(Some(Tensor::from_op(storage, layout, "repeat", vec![x.clone()], move |g| {
        if crate::tensor::is_grad_enabled() {
            // a recorded graph: the sum over the repeat axes, itself differentiable
            let mut mid = Vec::with_capacity(2 * shape.len());
            for (&d, &r) in shape.iter().zip(&reps) {
                mid.extend([r, d]);
            }
            let axes: Vec<isize> = (0..shape.len()).map(|a| 2 * a as isize).collect();
            return Ok(vec![Some(g.reshape(&mid)?.sum_axes(&axes, false)?)]);
        }
        let gc = g.contiguous()?.to_dtype(dtype)?;
        let guard = gc.storage().cpu_ref()?;
        let summed = match &*guard {
            CpuStorage::F32(v) => gc.layout().contiguous_range_in(v.len()).map(|r| CpuStorage::F32(repeat_sum(&v[r], &shape, &reps, |s| s as f32))),
            CpuStorage::F64(v) => gc.layout().contiguous_range_in(v.len()).map(|r| CpuStorage::F64(repeat_sum(&v[r], &shape, &reps, |s| s))),
            _ => None,
        };
        let summed = summed.ok_or_else(|| Error::Msg("repeat backward: expected a contiguous float gradient".into()))?;
        Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(summed), Layout::contiguous(shape.clone())))])
    })))
}

fn repeat_rows<T: Copy + Default + Send + Sync + 'static>(x: &[T], shape: &[usize], reps: &[usize], n_out: usize) -> Vec<T> {
    let last = shape.len() - 1;
    let (row_in, row_out) = (shape[last], shape[last] * reps[last]);
    let mut out = crate::pool::take::<T>(n_out).unwrap_or_else(|| vec![T::default(); n_out]);
    let per = (1 << 14) / row_out.max(1) + 1;
    crate::hot::for_chunks_mut(&mut out, per * row_out, |c, chunk| {
        for (j, row) in chunk.chunks_mut(row_out).enumerate() {
            // the input row under output row `at`: each coordinate modulo the input's extent
            let (mut at, mut src, mut stride) = (c * per + j, 0, 1);
            for a in (0..last).rev() {
                let extent = shape[a] * reps[a];
                src += at % extent % shape[a] * stride;
                at /= extent;
                stride *= shape[a];
            }
            let from = &x[src * row_in..][..row_in];
            for piece in row.chunks_mut(row_in) {
                piece.copy_from_slice(from);
            }
        }
    });
    out
}

/// The gradient of [`repeat_rows`]: every input element sums its copies, in f64.
fn repeat_sum<T: Copy + Default + Into<f64> + Send + Sync + 'static>(g: &[T], shape: &[usize], reps: &[usize], cast: impl Fn(f64) -> T + Sync + Send) -> Vec<T> {
    let last = shape.len() - 1;
    let (row_in, row_out) = (shape[last], shape[last] * reps[last]);
    let n_in: usize = shape.iter().product();
    let copies: usize = reps[..last].iter().product();
    let mut out = crate::pool::take::<T>(n_in).unwrap_or_else(|| vec![T::default(); n_in]);
    let per = (1 << 14) / (row_out * copies).max(1) + 1;
    crate::hot::for_chunks_mut(&mut out, per * row_in, |c, chunk| {
        let mut acc = vec![0.0f64; row_in];
        for (j, dst) in chunk.chunks_mut(row_in).enumerate() {
            acc.fill(0.0);
            for k in 0..copies {
                // copy `k` of input row `c * per + j`: coordinate `a` moved by (digit of `k`) input extents
                let (mut i, mut k, mut at, mut stride) = (c * per + j, k, 0, 1);
                for a in (0..last).rev() {
                    at += (i % shape[a] + k % reps[a] * shape[a]) * stride;
                    i /= shape[a];
                    k /= reps[a];
                    stride *= shape[a] * reps[a];
                }
                for piece in g[at * row_out..][..row_out].chunks(row_in) {
                    for (s, &v) in acc.iter_mut().zip(piece) {
                        *s += v.into();
                    }
                }
            }
            for (d, &s) in dst.iter_mut().zip(&acc) {
                *d = cast(s);
            }
        }
    });
    out
}

/// The read guard of a contiguous host f64 tensor's storage, `None` for any other tensor.
fn host_f64_slice(t: &Tensor) -> Result<Option<impl std::ops::Deref<Target = CpuStorage> + '_>> {
    if t.dtype() != DType::F64 || !t.device().is_cpu() {
        return Ok(None);
    }
    let guard = t.storage().cpu_ref()?;
    let ok = matches!(&*guard, CpuStorage::F64(v) if t.layout().contiguous_range_in(v.len()).is_some());
    Ok(ok.then_some(guard))
}

/// The product over the middle axis of `[outer, dim, inner]` host data, formed in f64 (tasks over an outer index and a block of
/// columns). The result is the f64 products, rounded once by the caller.
fn prod_rows<T: Copy + Send + Sync + Into<f64>>(x: &[T], outer: usize, dim: usize, inner: usize) -> Vec<f64> {
    let mut out = vec![1.0f64; outer * inner];
    if inner == 1 {
        // contiguous rows: eight independent f64 chains (one running product is bound by multiply latency)
        let p = SharedF64(out.as_mut_ptr());
        crate::hot::for_each(outer, |o| {
            let mut acc = [1.0f64; 8];
            let mut chunks = x[o * dim..(o + 1) * dim].chunks_exact(8);
            for c in &mut chunks {
                for k in 0..8 {
                    acc[k] *= c[k].into();
                }
            }
            let head: f64 = acc.iter().product();
            // SAFETY: task `o` writes only element `o`
            unsafe { *p.at(o) = chunks.remainder().iter().fold(head, |p, &v| p * v.into()) };
        });
        return out;
    }
    // a single outer block still splits into several column tasks
    let ib = (inner / (8 / outer.min(8)).max(1)).clamp(64, 4096).min(inner.max(1));
    let nib = inner.div_ceil(ib);
    let p = SharedF64(out.as_mut_ptr());
    crate::hot::for_each(outer * nib, |u| {
        let (o, bi) = (u / nib, u % nib);
        let (i0, i1) = (bi * ib, ((bi + 1) * ib).min(inner));
        // SAFETY: this task's (o, block) columns; no other task writes them
        let dst = unsafe { std::slice::from_raw_parts_mut(p.at(o * inner + i0), i1 - i0) };
        for k in 0..dim {
            let src = &x[(o * dim + k) * inner + i0..(o * dim + k) * inner + i1];
            for (d, &v) in dst.iter_mut().zip(src) {
                *d *= v.into();
            }
        }
    });
    out
}

/// The gradient of [`prod_rows`]: `g * prod_{j < k} x_j * prod_{j > k} x_j` per element, in f64 with the same multiplication
/// order as the scalar loop (exclusive prefix, running suffix), rounded once to f32.
fn prod_grad_f32(x: &[f32], g: &[f32], outer: usize, dim: usize, inner: usize) -> Vec<f32> {
    let total = outer * dim * inner;
    let mut out: Vec<f32> = crate::pool::take::<f32>(total).unwrap_or_default();
    if out.len() != total {
        out = vec![0.0f32; total];
    }
    let ib = inner.clamp(1, 256);
    let nib = inner.div_ceil(ib);
    let p = SharedF32(out.as_mut_ptr());
    crate::hot::for_each(outer * nib, |u| {
        let (o, bi) = (u / nib, u % nib);
        let (i0, i1) = (bi * ib, ((bi + 1) * ib).min(inner));
        let w = i1 - i0;
        let mut prefix = vec![1.0f64; dim * w];
        for k in 1..dim {
            for j in 0..w {
                prefix[k * w + j] = prefix[(k - 1) * w + j] * f64::from(x[(o * dim + k - 1) * inner + i0 + j]);
            }
        }
        let mut suffix = vec![1.0f64; w];
        for k in (0..dim).rev() {
            // SAFETY: this task's columns of row k of block o; no other task writes them
            let dst = unsafe { std::slice::from_raw_parts_mut(p.at((o * dim + k) * inner + i0), w) };
            for j in 0..w {
                let go = f64::from(g[o * inner + i0 + j]);
                dst[j] = (go * prefix[k * w + j] * suffix[j]) as f32;
                suffix[j] *= f64::from(x[(o * dim + k) * inner + i0 + j]);
            }
        }
    });
    out
}

/// The gradient of a last-axis `logsumexp` of a host `f32` tensor in one pass per row: `g * exp(x - lse)`, with a zero row where
/// `lse` is infinite (NaN rows still propagate NaN). `None` when the operands are not contiguous host `f32` data.
fn logsumexp_backward_f32(x: &Tensor, lse: &Tensor, g: &Tensor) -> Result<Option<Tensor>> {
    if x.dtype() != DType::F32 || !x.device().is_cpu() || g.dtype() != DType::F32 || lse.dtype() != DType::F32 || x.ndim() == 0 {
        return Ok(None);
    }
    let n = x.shape()[x.ndim() - 1];
    if n == 0 {
        return Ok(None);
    }
    let rows = x.numel() / n;
    let (gv, lv) = (g.to_vec::<f32>()?, lse.to_vec::<f32>()?);
    if gv.len() != rows || lv.len() != rows {
        return Ok(None);
    }
    let len = rows * n;
    let mut out: Vec<f32> = crate::pool::take::<f32>(len).unwrap_or_default();
    if out.len() != len {
        out = vec![0.0f32; len];
    }
    let done = with_f32_host(x, |xd| {
        let rows_per = (32768 / n).max(1);
        crate::hot::for_chunks_mut(&mut out, rows_per * n, |ci, os| {
            let mut tmp = vec![0.0f32; n];
            for (j, row) in os.chunks_mut(n).enumerate() {
                let i = ci * rows_per + j;
                let l = lv[i];
                if l.is_infinite() {
                    row.fill(0.0);
                    continue;
                }
                for (t, &v) in tmp.iter_mut().zip(&xd[i * n..(i + 1) * n]) {
                    *t = v - l;
                }
                if !crate::backend::simd_x86::exp_f32_slice(&tmp, row) {
                    for (d, &t) in row.iter_mut().zip(&tmp) {
                        *d = t.exp();
                    }
                }
                let gi = gv[i];
                for d in row.iter_mut() {
                    *d *= gi;
                }
            }
        });
    })?;
    if done.is_none() {
        return Ok(None);
    }
    Ok(Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(x.shape().to_vec()))))
}

fn scan_lanes<T: Copy + Into<f64> + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    dim: usize,
    inner: usize,
    prod: bool,
    reverse: bool,
    // a generic closure, inlined into the loops (a function pointer was an indirect call per element)
    cast: impl Fn(f64) -> T + Copy + Send + Sync,
) {
    let block = dim * inner;
    if block == 0 {
        return;
    }
    let init = if prod { 1.0 } else { 0.0 };
    let step = |acc: f64, x: f64| if prod { acc * x } else { acc + x };
    // one outer block [dim, inner]; `cols` selects a range of the inner lanes
    let one = |s: &[T], d: &mut [T], cols: std::ops::Range<usize>| {
        if inner == 1 {
            // one lane: a plain running scan (the lane machinery below cost several ns per element here)
            let mut acc = init;
            if reverse {
                for (o, &x) in d.iter_mut().zip(s).rev() {
                    acc = step(acc, x.into());
                    *o = cast(acc);
                }
            } else {
                for (o, &x) in d.iter_mut().zip(s) {
                    acc = step(acc, x.into());
                    *o = cast(acc);
                }
            }
            return;
        }
        let mut acc = vec![init; cols.len()];
        for kk in 0..dim {
            let k = if reverse { dim - 1 - kk } else { kk };
            let base = k * inner;
            for (a, i) in acc.iter_mut().zip(cols.clone()) {
                *a = step(*a, s[base + i].into());
                d[base + i] = cast(*a);
            }
        }
    };
    let outer = src.len() / block;
    if inner == 1 && outer >= 8 {
        // eight rows interleaved: the add's latency (about four cycles) times the two ports it can issue to is eight independent
        // chains in flight (four left half of them idle)
        const R: usize = 8;
        // segments of 256 columns go through a small transposed scratch (`[column][row]`): reading eight rows in lock step
        // put eight loads and eight stores on the same cache sets whenever the row length is a power of two (a 4 KB stride
        // at 1024 columns: 4x the reference's time)
        const SEG: usize = 256;
        let many = |s: &[T], d: &mut [T], buf: &mut [[f64; R]; SEG]| {
            if s.len() != R * dim {
                for (d, s) in d.chunks_mut(dim).zip(s.chunks(dim)) {
                    one(s, d, 0..1);
                }
                return;
            }
            let mut acc = [init; R];
            let mut base = 0;
            while base < dim {
                let n = SEG.min(dim - base);
                for r in 0..R {
                    let row = &s[r * dim..(r + 1) * dim];
                    if reverse {
                        for (j, b) in buf[..n].iter_mut().enumerate() {
                            b[r] = row[dim - 1 - (base + j)].into();
                        }
                    } else {
                        for (b, &x) in buf[..n].iter_mut().zip(&row[base..base + n]) {
                            b[r] = x.into();
                        }
                    }
                }
                // eight independent chains: the add's latency (about four cycles) times the two ports it can issue to
                for b in buf[..n].iter_mut() {
                    for r in 0..R {
                        acc[r] = step(acc[r], b[r]);
                        b[r] = acc[r];
                    }
                }
                for r in 0..R {
                    let row = &mut d[r * dim..(r + 1) * dim];
                    if reverse {
                        for (j, b) in buf[..n].iter().enumerate() {
                            row[dim - 1 - (base + j)] = cast(b[r]);
                        }
                    } else {
                        for (o, b) in row[base..base + n].iter_mut().zip(&buf[..n]) {
                            *o = cast(b[r]);
                        }
                    }
                }
                base += n;
            }
        };
        let chunk = (8192 / dim).max(1).next_multiple_of(R) * dim;
        let blocks = |b: usize, d: &mut [T]| {
            let s = &src[b * chunk..][..d.len()];
            let mut buf = [[0.0f64; R]; SEG];
            d.chunks_mut(R * dim).zip(s.chunks(R * dim)).for_each(|(d, s)| many(s, d, &mut buf));
        };
        if src.len() < 16384 || crate::hot::in_parallel() {
            blocks(0, dst);
        } else {
            crate::hot::for_chunks_mut(dst, chunk, blocks);
        }
        return;
    }
    if inner == 1 && outer >= 4 {
        // last-axis scans: four rows interleaved, so four independent add chains overlap (one row at a time waited on each
        // add's latency: 2x the reference)
        let four = |s: &[T], d: &mut [T]| {
            if s.len() != 4 * dim {
                for (d, s) in d.chunks_mut(dim).zip(s.chunks(dim)) {
                    one(s, d, 0..1);
                }
                return;
            }
            let (s01, s23) = s.split_at(2 * dim);
            let ((s0, s1), (s2, s3)) = (s01.split_at(dim), s23.split_at(dim));
            let (d01, d23) = d.split_at_mut(2 * dim);
            let ((d0, d1), (d2, d3)) = (d01.split_at_mut(dim), d23.split_at_mut(dim));
            let mut acc = [init; 4];
            let mut lane = |k: usize| {
                acc[0] = step(acc[0], s0[k].into());
                acc[1] = step(acc[1], s1[k].into());
                acc[2] = step(acc[2], s2[k].into());
                acc[3] = step(acc[3], s3[k].into());
                d0[k] = cast(acc[0]);
                d1[k] = cast(acc[1]);
                d2[k] = cast(acc[2]);
                d3[k] = cast(acc[3]);
            };
            if reverse {
                (0..dim).rev().for_each(&mut lane);
            } else {
                (0..dim).for_each(&mut lane);
            }
        };
        // blocks of rows (a multiple of four) on the warm workers: a rayon task per four rows cost more than the scan
        let chunk = (8192 / dim).max(1).next_multiple_of(4) * dim;
        let blocks = |b: usize, d: &mut [T]| {
            let s = &src[b * chunk..][..d.len()];
            d.chunks_mut(4 * dim).zip(s.chunks(4 * dim)).for_each(|(d, s)| four(s, d));
        };
        if src.len() < 16384 || crate::hot::in_parallel() {
            blocks(0, dst);
        } else {
            crate::hot::for_chunks_mut(dst, chunk, blocks);
        }
        return;
    }
    if src.len() < 16384 {
        for (d, s) in dst.chunks_mut(block).zip(src.chunks(block)) {
            one(s, d, 0..inner);
        }
    } else if outer > 1 {
        use crate::rayon::prelude::*;
        dst.par_chunks_mut(block).zip(src.par_chunks(block)).for_each(|(d, s)| one(s, d, 0..inner));
    } else {
        // a single block: split the independent inner lanes across threads (each writes only its own columns)
        use crate::rayon::prelude::*;
        let lanes = inner.div_ceil(crate::rayon::current_num_threads().max(1)).max(64);
        let dp = SendPtr(dst.as_mut_ptr());
        (0..inner.div_ceil(lanes)).into_par_iter().for_each(|c| {
            let cols = c * lanes..((c + 1) * lanes).min(inner);
            // SAFETY: column ranges are disjoint, so no two tasks write the same element; `dst` outlives the scope.
            let d = unsafe { std::slice::from_raw_parts_mut(dp.get(), block) };
            one(src, d, cols);
        });
    }
}

/// A raw pointer that may cross threads (the tasks using it write disjoint elements).
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

/// The values of a tensor as `&[f32]`: borrowed from contiguous `f32` host storage, otherwise converted into a copy.
pub(crate) enum F32View<'a> {
    Borrowed(crate::backend::CpuRef<'a>, std::ops::Range<usize>),
    Owned(Vec<f32>),
}

impl<'a> F32View<'a> {
    pub(crate) fn new(t: &'a Tensor) -> Result<Self> {
        if t.dtype() == DType::F32 && t.device().is_cpu() {
            let g = t.storage().cpu_ref()?;
            let range = match &*g {
                CpuStorage::F32(v) => t.layout().contiguous_range_in(v.len()),
                _ => None,
            };
            if let Some(r) = range {
                return Ok(Self::Borrowed(g, r));
            }
        }
        Ok(Self::Owned(t.to_vec::<f32>()?))
    }

    pub(crate) fn as_slice(&self) -> &[f32] {
        match self {
            Self::Borrowed(g, r) => match &**g {
                CpuStorage::F32(v) => &v[r.clone()],
                _ => &[],
            },
            Self::Owned(v) => v,
        }
    }
}

/// Runs `f` with a per-thread scratch buffer of `len` f32 (contents unspecified), kept between calls so the kernels that
/// need a large temporary per task (the im2col buffers of a convolution's backward pass) stop faulting in fresh pages on
/// every call. A nested call on the same thread gets a fresh buffer.
pub(crate) fn with_f32_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut buf) => {
            if buf.len() < len {
                buf.resize(len, 0.0);
            }
            f(&mut buf[..len])
        }
        Err(_) => f(&mut vec![0.0f32; len]),
    })
}

/// The values of an index tensor as `&[i64]`: borrowed from contiguous `i64` host storage (gather / scatter used to copy
/// the whole index first, a fresh allocation whose page faults cost more than the gather itself), otherwise converted.
pub(crate) enum IndexView<'a> {
    Borrowed(crate::backend::CpuRef<'a>, std::ops::Range<usize>),
    Owned(Vec<i64>),
}

impl Drop for IndexView<'_> {
    fn drop(&mut self) {
        // a converted index goes back to the pool, so the next conversion of this size reuses warm pages
        if let Self::Owned(v) = self {
            crate::pool::give_typed(std::mem::take(v));
        }
    }
}

impl<'a> IndexView<'a> {
    pub(crate) fn new(t: &'a Tensor) -> Result<Self> {
        if t.dtype() == DType::I64 && t.device().is_cpu() {
            let g = t.storage().cpu_ref()?;
            let range = match &*g {
                CpuStorage::I64(v) => t.layout().contiguous_range_in(v.len()),
                _ => None,
            };
            if let Some(r) = range {
                return Ok(Self::Borrowed(g, r));
            }
        }
        if t.dtype() == DType::I32 && t.device().is_cpu() {
            // NumPy's default integer on Windows: a straight widening loop (the generic conversion took 320 us for 131K
            // indices, 6x the gather it fed)
            let g = t.storage().cpu_ref()?;
            if let CpuStorage::I32(v) = &*g
                && let Some(r) = t.layout().contiguous_range_in(v.len())
            {
                // into a recycled buffer: a fresh 1 MB allocation spent most of its time in page faults
                let src = &v[r];
                let mut out = crate::pool::take::<i64>(src.len()).unwrap_or_else(|| vec![0; src.len()]);
                out.iter_mut().zip(src).for_each(|(o, &x)| *o = x as i64);
                return Ok(Self::Owned(out));
            }
        }
        Ok(Self::Owned(t.to_vec::<i64>()?))
    }

    pub(crate) fn as_slice(&self) -> &[i64] {
        match self {
            Self::Borrowed(g, r) => match &**g {
                CpuStorage::I64(v) => &v[r.clone()],
                _ => &[],
            },
            Self::Owned(v) => v,
        }
    }
}

/// `(g p / (p^2 + q^2), g q / (p^2 + q^2))` (`0` at the origin) in one pass over same-shape f32 host tensors, in `f64` so no
/// square over- or underflows; `None` when that does not apply or the pass itself must be differentiable.
fn radial_grads(g: &Tensor, p: &Tensor, q: &Tensor) -> Result<Option<(Tensor, Tensor)>> {
    if crate::tensor::is_grad_enabled() {
        return Ok(None);
    }
    let g = &g.contiguous()?; // `sum`'s gradient is a broadcast view
    let pass = |take_q: bool| {
        fused_rows_f32(&[g, p, q], move |_, rows, out| {
            for (((o, &g), &p), &q) in out.iter_mut().zip(rows[0]).zip(rows[1]).zip(rows[2]) {
                let (p, q) = (f64::from(p), f64::from(q));
                let d = p * p + q * q;
                *o = if d == 0.0 { 0.0 } else { (f64::from(g) * if take_q { q } else { p } / d) as f32 };
            }
        })
    };
    Ok(match (pass(false)?, pass(true)?) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    })
}

/// A row-wise fused kernel over contiguous `f32` host tensors of one shape (rows are the last dimension): `f(row, input rows,
/// output row)` fills each output row, rows in parallel when large, the output in a pooled buffer. `None` when an input does
/// not qualify (another dtype or device, a strided view, a different shape), for the caller to take its composed fallback.
pub(crate) fn fused_rows_f32(inputs: &[&Tensor], f: impl Fn(usize, &[&[f32]], &mut [f32]) + Sync) -> Result<Option<Tensor>> {
    let Some(first) = inputs.first() else { return Ok(None) };
    let shape = first.shape().to_vec();
    let ok = |t: &&Tensor| t.dtype() == DType::F32 && t.device().is_cpu() && t.shape() == shape.as_slice();
    if shape.is_empty() || first.numel() == 0 || !inputs.iter().all(ok) {
        return Ok(None);
    }
    let d = shape[shape.len() - 1];
    let n = first.numel();
    // views are copied to contiguous rows first: the expanded scalar gradient of a `.sum()` loss (stride 0) used to send
    // every caller to its composed fallback, about 8 full-size passes for a layer norm's backward (11x the reference's time)
    let owned = inputs.iter().map(|t| if t.is_contiguous() { Ok(None) } else { t.contiguous().map(Some) }).collect::<Result<Vec<_>>>()?;
    let inputs: Vec<&Tensor> = inputs.iter().zip(&owned).map(|(t, o)| o.as_ref().unwrap_or(t)).collect();
    let guards = inputs.iter().map(|t| t.storage().cpu_ref()).collect::<Result<Vec<_>>>()?;
    let mut srcs: Vec<&[f32]> = Vec::with_capacity(inputs.len());
    for (t, gd) in inputs.iter().zip(&guards) {
        let CpuStorage::F32(v) = &**gd else { return Ok(None) };
        let Some(range) = t.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        srcs.push(&v[range]);
    }
    let mut out = crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n]);
    let rows_per = (8192 / d).max(1);
    let task = |c: usize, o: &mut [f32]| {
        let mut row_in: Vec<&[f32]> = Vec::with_capacity(srcs.len());
        for (j, or) in o.chunks_mut(d).enumerate() {
            let r = c * rows_per + j;
            row_in.clear();
            row_in.extend(srcs.iter().map(|s| &s[r * d..(r + 1) * d]));
            f(r, &row_in, or);
        }
    };
    if n >= 16384 {
        crate::hot::for_chunks_mut(&mut out, rows_per * d, |c, o| task(c, o));
    } else {
        task(0, &mut out);
    }
    drop(srcs);
    drop(guards);
    Ok(Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(shape))))
}

/// Top-`k` positions of every row (`outer` x `inner` rows of length `dim`), as i64 in `[outer, k, inner]` order.
/// Ties break by position, so the chosen elements and their order match a stable sort; only the `k` winners are
/// sorted (selection first), and rows run in parallel.
#[allow(clippy::too_many_arguments)]
fn topk_rows<T: Copy + Send + Sync>(
    data: &[T],
    outer: usize,
    dim: usize,
    inner: usize,
    k: usize,
    largest: bool,
    sorted: bool,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering + Sync,
) -> Vec<i64> {
    let row = |oi: usize| -> Vec<i64> {
        let (o, i) = (oi / inner.max(1), oi % inner.max(1));
        let at = |d: usize| (d, data[(o * dim + d) * inner + i]);
        let key = |a: &(usize, T), b: &(usize, T)| {
            let c = if largest { cmp(&b.1, &a.1) } else { cmp(&a.1, &b.1) };
            c.then(a.0.cmp(&b.0))
        };
        if sorted && k > 0 && k <= 32 && k * 16 <= dim {
            // small k: one scan keeping the best k in key order; an element enters only when it beats the current k-th
            // (one compare for almost all of them; the select below built and partitioned the whole row: 3x the reference)
            let mut best: Vec<(usize, T)> = (0..k).map(at).collect();
            best.sort_unstable_by(key);
            for d in k..dim {
                let p = at(d);
                if key(&p, &best[k - 1]) == std::cmp::Ordering::Less {
                    let pos = best.partition_point(|q| key(q, &p) == std::cmp::Ordering::Less);
                    best.pop();
                    best.insert(pos, p);
                }
            }
            return best.iter().map(|p| p.0 as i64).collect();
        }
        let mut pairs: Vec<(usize, T)> = (0..dim).map(at).collect();
        if k > 0 && k < dim {
            pairs.select_nth_unstable_by(k - 1, key);
        }
        if sorted {
            pairs[..k].sort_unstable_by(key);
        }
        pairs[..k].iter().map(|p| p.0 as i64).collect()
    };
    let rows = outer * inner;
    #[cfg(feature = "rayon")]
    let per_row: Vec<Vec<i64>> = {
        use rayon::prelude::*;
        if rows > 1 && rows * dim >= 16384 {
            (0..rows).into_par_iter().map(row).collect()
        } else {
            (0..rows).map(row).collect()
        }
    };
    #[cfg(not(feature = "rayon"))]
    let per_row: Vec<Vec<i64>> = (0..rows).map(row).collect();
    let mut out = vec![0i64; outer * k * inner];
    for (oi, r) in per_row.iter().enumerate() {
        let (o, i) = (oi / inner.max(1), oi % inner.max(1));
        for (rank, &v) in r.iter().enumerate() {
            out[(o * k + rank) * inner + i] = v;
        }
    }
    out
}

/// For every row of `[outer, dim, inner]` data, the position of its first NaN, or -1.
fn first_nan_rows<T: Sync>(data: &[T], outer: usize, dim: usize, inner: usize, is_nan: impl Fn(&T) -> bool + Sync) -> Vec<i64> {
    let row = |oi: usize| -> i64 {
        let (o, i) = (oi / inner.max(1), oi % inner.max(1));
        (0..dim).find(|&d| is_nan(&data[(o * dim + d) * inner + i])).map_or(-1, |d| d as i64)
    };
    let rows = outer * inner;
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        if rows > 1 && rows * dim >= 1 << 15 {
            return (0..rows).into_par_iter().map(row).collect();
        }
    }
    (0..rows).map(row).collect()
}

/// For every row, the position a stable ascending sort places at rank `m` (selection, O(n) per row): the value comes
/// from quickselect, and among elements equal to it the `(m - #smaller)`-th in original order is reported.
fn select_rows<T: Copy + Send + Sync>(
    data: &[T],
    outer: usize,
    dim: usize,
    inner: usize,
    m: usize,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering + Sync,
) -> Vec<i64> {
    select_rows_ranked(data, outer, dim, inner, |_| m, cmp)
}

/// [`select_rows`] with each row's own rank (`rank(row)` < `dim`).
fn select_rows_ranked<T: Copy + Send + Sync>(
    data: &[T],
    outer: usize,
    dim: usize,
    inner: usize,
    rank: impl Fn(usize) -> usize + Sync,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering + Sync,
) -> Vec<i64> {
    use std::cmp::Ordering;
    let row = |oi: usize| -> i64 {
        let m = rank(oi);
        let (o, i) = (oi / inner.max(1), oi % inner.max(1));
        let vals: Vec<T> = (0..dim).map(|d| data[(o * dim + d) * inner + i]).collect();
        let mut buf = vals.clone();
        let v = *buf.select_nth_unstable_by(m, |a, b| cmp(a, b)).1;
        let less = vals.iter().filter(|x| cmp(x, &v) == Ordering::Less).count();
        let mut need = m - less;
        for (d, x) in vals.iter().enumerate() {
            if cmp(x, &v) == Ordering::Equal {
                if need == 0 {
                    return d as i64;
                }
                need -= 1;
            }
        }
        unreachable!("select_rows: the selected value is in the row")
    };
    let rows = outer * inner;
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        if rows > 1 && rows * dim >= 16384 {
            return (0..rows).into_par_iter().map(row).collect();
        }
    }
    (0..rows).map(row).collect()
}

/// Cumulative sum / product (or the full product, `reduce`) of a complex tensor along `ax`. The real-valued paths read
/// the data as f64 and so kept only the real part. Not differentiable (complex autograd is not supported).
fn complex_scan(t: &Tensor, ax: usize, mul: bool, reduce: bool, keepdim: bool) -> Result<Tensor> {
    let shape = t.shape().to_vec();
    let dim = shape[ax];
    let outer: usize = shape[..ax].iter().product();
    let inner: usize = shape[ax + 1..].iter().product();
    let wide = t.dtype() == DType::C128;
    let x: Vec<[f64; 2]> = if wide {
        t.to_c128_vec()?
    } else {
        t.to_c64_vec()?.into_iter().map(|[r, i]| [r as f64, i as f64]).collect()
    };
    let unit = if mul { [1.0, 0.0] } else { [0.0, 0.0] };
    let step = |acc: [f64; 2], v: [f64; 2]| {
        if mul {
            [acc[0] * v[0] - acc[1] * v[1], acc[0] * v[1] + acc[1] * v[0]]
        } else {
            [acc[0] + v[0], acc[1] + v[1]]
        }
    };
    let mut out = if reduce { vec![unit; outer * inner] } else { vec![unit; x.len()] };
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = unit;
            for d in 0..dim {
                let idx = (o * dim + d) * inner + i;
                acc = step(acc, x[idx]);
                if !reduce {
                    out[idx] = acc;
                }
            }
            if reduce {
                out[o * inner + i] = acc;
            }
        }
    }
    let out_shape: Vec<usize> = if reduce {
        let mut s: Vec<usize> = Vec::new();
        for (k, &n) in shape.iter().enumerate() {
            if k != ax {
                s.push(n);
            } else if keepdim {
                s.push(1);
            }
        }
        s
    } else {
        shape
    };
    let res = if wide {
        Tensor::from_c128_vec(out, &out_shape)?
    } else {
        Tensor::from_c64_vec(out.into_iter().map(|[r, i]| [r as f32, i as f32]).collect(), &out_shape)?
    };
    res.to_device(&t.device())
}

/// einsum with complex operands: einsum is linear in each operand, so it expands over the real / imaginary parts of the
/// complex operands (2^k real einsums for k complex operands), combined with the powers of i. The real path read the
/// data as f64 and dropped the imaginary parts.
fn einsum_complex(equation: &str, operands: &[&Tensor]) -> Result<Tensor> {
    let parts: Vec<(Tensor, Option<Tensor>)> = operands
        .iter()
        .map(|t| {
            if matches!(t.dtype(), DType::C64 | DType::C128) {
                Ok((t.real()?, Some(t.imag()?)))
            } else {
                Ok(((*t).clone(), None))
            }
        })
        .collect::<Result<_>>()?;
    let complex_idx: Vec<usize> = (0..parts.len()).filter(|&k| parts[k].1.is_some()).collect();
    let mut re: Option<Tensor> = None;
    let mut im: Option<Tensor> = None;
    for mask in 0u32..(1u32 << complex_idx.len()) {
        let picks: Vec<Tensor> = (0..parts.len())
            .map(|k| match complex_idx.iter().position(|&c| c == k) {
                Some(bit) if mask & (1 << bit) != 0 => parts[k].1.clone().unwrap(),
                _ => parts[k].0.clone(),
            })
            .collect();
        let refs: Vec<&Tensor> = picks.iter().collect();
        let v = Tensor::einsum(equation, &refs)?;
        let (slot, negate) = match mask.count_ones() % 4 {
            0 => (&mut re, false),
            1 => (&mut im, false),
            2 => (&mut re, true),
            _ => (&mut im, true),
        };
        *slot = Some(match (slot.take(), negate) {
            (None, false) => v,
            (None, true) => v.neg()?,
            (Some(a), false) => a.add(&v)?,
            (Some(a), true) => a.sub(&v)?,
        });
    }
    let re = re.expect("einsum_complex: at least one term");
    let im = match im {
        Some(t) => t,
        None => re.zeros_like()?,
    };
    crate::complex::Complex::new(re, im)?.to_native()
}

fn einsum_composed(in_specs: &[&str], out_spec: &str, ops: &[&Tensor]) -> Result<Option<Tensor>> {
    let mut labels: Vec<Vec<char>> = in_specs.iter().map(|s| s.chars().collect()).collect();
    let out: Vec<char> = out_spec.chars().collect();
    let rank = |d: DType| match d {
        DType::F64 => 6,
        DType::F32 => 5,
        DType::BF16 => 4,
        DType::F16 => 3,
        DType::I64 => 2,
        DType::I32 => 1,
        _ => 0,
    };
    let dtype = ops.iter().map(|t| t.dtype()).max_by_key(|&d| rank(d)).unwrap();
    if rank(dtype) == 0 || ops.iter().any(|t| rank(t.dtype()) == 0 || t.device() != ops[0].device()) {
        return Ok(None);
    }
    let mut dim = HashMap::<char, usize>::new();
    for (l, t) in labels.iter().zip(ops) {
        if l.len() != t.ndim() {
            return Ok(None);
        }
        for (i, c) in l.iter().enumerate() {
            let size = t.shape()[i];
            if dim.insert(*c, size).is_some_and(|p| p != size) {
                return Ok(None);
            }
        }
    }
    if out.iter().enumerate().any(|(i, c)| !dim.contains_key(c) || out[..i].contains(c)) {
        return Ok(None);
    }
    // fold repeated labels: keep the first occurrence of the label, drop the second by masking with an identity and summing
    let mut tensors: Vec<Tensor> = Vec::with_capacity(ops.len());
    for (k, t) in ops.iter().enumerate() {
        let mut t = t.to_dtype(dtype)?;
        while let Some((p, q)) = (0..labels[k].len()).find_map(|q| (0..q).find(|&p| labels[k][p] == labels[k][q]).map(|p| (p, q))) {
            let n = t.shape()[p];
            let mut eye = vec![0.0f64; n * n];
            (0..n).for_each(|i| eye[i * n + i] = 1.0);
            let mut shape = vec![1usize; t.ndim()];
            (shape[p], shape[q]) = (n, n);
            let mask = Tensor::from_slice_on(&eye, &[n, n], &t.device())?.to_dtype(dtype)?.reshape(&shape)?;
            t = t.mul(&mask)?.sum_axes(&[q as isize], false)?;
            labels[k].remove(q);
        }
        tensors.push(t);
    }
    let first = &tensors[0];
    let needed_after = |k: usize| -> Vec<char> { out.iter().chain(labels[k + 1..].iter().flatten()).copied().collect() };
    let sum_unneeded = |t: Tensor, l: Vec<char>, keep: &[char]| -> Result<(Tensor, Vec<char>)> {
        let axes: Vec<isize> = l.iter().enumerate().filter(|(_, c)| !keep.contains(c)).map(|(i, _)| i as isize).collect();
        if axes.is_empty() {
            return Ok((t, l));
        }
        let kept = l.into_iter().filter(|c| keep.contains(c)).collect();
        Ok((t.sum_axes(&axes, false)?, kept))
    };
    let pos = |l: &[char], want: &[char]| -> Vec<usize> { want.iter().map(|c| l.iter().position(|x| x == c).unwrap()).collect() };
    let prod = |cs: &[char]| cs.iter().map(|c| dim[c]).product::<usize>();

    let (mut acc, mut al) = sum_unneeded(first.clone(), labels[0].clone(), &needed_after(0))?;
    for k in 1..ops.len() {
        let needed = needed_after(k);
        let keep: Vec<char> = needed.iter().chain(al.iter()).copied().collect();
        let (b, bl) = sum_unneeded(tensors[k].clone(), labels[k].clone(), &keep)?;
        let both = |c: &&char| al.contains(c) && bl.contains(c);
        let batch: Vec<char> = al.iter().filter(both).filter(|c| needed.contains(c)).copied().collect();
        let contr: Vec<char> = al.iter().filter(both).filter(|c| !needed.contains(c)).copied().collect();
        let lonly: Vec<char> = al.iter().filter(|c| !bl.contains(c)).copied().collect();
        let ronly: Vec<char> = bl.iter().filter(|c| !al.contains(c)).copied().collect();
        let a2 = acc.permute(&pos(&al, &[&batch[..], &lonly, &contr].concat()))?.reshape(&[prod(&batch), prod(&lonly), prod(&contr)])?;
        let b2 = b.permute(&pos(&bl, &[&batch[..], &contr, &ronly].concat()))?.reshape(&[prod(&batch), prod(&contr), prod(&ronly)])?;
        al = [&batch[..], &lonly, &ronly].concat();
        acc = a2.matmul(&b2)?.reshape(&al.iter().map(|c| dim[c]).collect::<Vec<_>>())?;
    }
    let order = pos(&al, &out);
    if order.iter().enumerate().all(|(i, &p)| i == p) {
        return Ok(Some(acc));
    }
    Ok(Some(acc.permute(&order)?))
}

fn eval_einsum_forward(in_specs: &[&str], out_spec: &str, ops: &[&Tensor]) -> Result<Tensor> {
    let mut dim_sizes = HashMap::<char, usize>::new();
    let mut all_labels = Vec::<char>::new();

    for (&spec, &t) in in_specs.iter().zip(ops) {
        let label_count = spec.chars().count();
        if label_count != t.ndim() {
            return Err(Error::Msg(format!(
                "einsum: subscript '{spec}' has {label_count} labels for tensor of rank {}",
                t.ndim()
            )));
        }
        for (ch, &d) in spec.chars().zip(t.shape()) {
            if let Some(&prev) = dim_sizes.get(&ch) {
                if prev != d {
                    return Err(Error::Msg(format!(
                        "einsum: dimension mismatch for label '{ch}' ({prev} vs {d})"
                    )));
                }
            } else {
                dim_sizes.insert(ch, d);
                all_labels.push(ch);
            }
        }
    }

    let out_labels: Vec<char> = out_spec.chars().collect();
    {
        let mut seen = Vec::with_capacity(out_labels.len());
        for &c in &out_labels {
            if !dim_sizes.contains_key(&c) {
                return Err(Error::Msg(format!(
                    "einsum: output subscript '{c}' does not appear in the inputs"
                )));
            }
            if seen.contains(&c) {
                return Err(Error::Msg(format!(
                    "einsum: output subscript '{c}' appears more than once"
                )));
            }
            seen.push(c);
        }
    }
    let sum_labels: Vec<char> = all_labels
        .iter()
        .copied()
        .filter(|c| !out_labels.contains(c))
        .collect();

    let out_shape: Vec<usize> = out_labels.iter().map(|c| dim_sizes[c]).collect();
    let sum_shape: Vec<usize> = sum_labels.iter().map(|c| dim_sizes[c]).collect();
    // Labels come from validated tensors, but an outer product over disjoint
    // labels multiplies INDEPENDENT sizes: the product can overflow usize
    // (debug panic / silently wrong contraction) or OOM-abort the vec below.
    let out_numel = crate::limits::check_elements("einsum", &out_shape)?;
    // The contraction-trip count needs overflow refusal (correctness), but no
    // size cap: like matmul's k, big contractions are legitimate slow work.
    let sum_numel = crate::layout::checked_numel(&sum_shape)?;

    let op_vecs: Vec<Vec<f64>> = ops
        .iter()
        .map(|t| t.to_vec::<f64>())
        .collect::<Result<_>>()?;
    let op_strides: Vec<Vec<isize>> = ops
        .iter()
        .map(|t| Layout::contiguous(t.shape().to_vec()).strides().to_vec())
        .collect();
    let op_chars: Vec<Vec<char>> = in_specs.iter().map(|s| s.chars().collect()).collect();

    let mut out_data = crate::layout::try_filled(out_numel, 0.0f64)?;
    let mut out_coord = vec![0usize; out_labels.len()];
    let mut label_val = HashMap::<char, usize>::new();

    for out_item in out_data.iter_mut().take(out_numel) {
        for (&ch, &v) in out_labels.iter().zip(&out_coord) {
            label_val.insert(ch, v);
        }
        let mut sum_coord = vec![0usize; sum_labels.len()];
        let mut acc = 0.0f64;
        for _ in 0..sum_numel {
            for (&ch, &v) in sum_labels.iter().zip(&sum_coord) {
                label_val.insert(ch, v);
            }
            let mut prod = 1.0f64;
            for op_idx in 0..ops.len() {
                let mut off = 0isize;
                for (ax, &ch) in op_chars[op_idx].iter().enumerate() {
                    off += (label_val[&ch] as isize) * op_strides[op_idx][ax];
                }
                prod *= op_vecs[op_idx][off as usize];
            }
            acc += prod;

            for d in (0..sum_shape.len()).rev() {
                sum_coord[d] += 1;
                if sum_coord[d] < sum_shape[d] {
                    break;
                }
                sum_coord[d] = 0;
            }
        }
        *out_item = acc;

        for d in (0..out_shape.len()).rev() {
            out_coord[d] += 1;
            if out_coord[d] < out_shape[d] {
                break;
            }
            out_coord[d] = 0;
        }
    }

    let dtype = ops[0].dtype();
    let dev = ops[0].device();
    let cpu = CpuStorage::F64(out_data).to_dtype(&Layout::contiguous(out_shape.clone()), dtype)?;
    let storage = Storage::new_cpu(cpu).to_device(&Layout::contiguous(out_shape.clone()), &dev)?;
    Ok(Tensor::from_storage(storage, Layout::contiguous(out_shape)))
}

fn einsum_backward_single(
    in_spec: &str,
    out_spec: &str,
    in_shape: &[usize],
    grad_out: &Tensor,
) -> Result<Tensor> {
    // General adjoint of 1-operand einsum: every output element `out[coord]` received a
    // contribution from `in[in_coord]`, so scatter/broadcast `grad_out` back into `in_shape`.
    let in_chars: Vec<char> = in_spec.chars().collect();
    let out_chars: Vec<char> = out_spec.chars().collect();
    let mut dim_sizes = HashMap::<char, usize>::new();
    for (&c, &d) in in_chars.iter().zip(in_shape) {
        dim_sizes.insert(c, d);
    }

    let g_vec = grad_out.to_vec::<f64>()?;
    let g_strides = Layout::contiguous(grad_out.shape().to_vec())
        .strides()
        .to_vec();
    let in_numel: usize = in_shape.iter().product();
    let mut grad_in = vec![0.0f64; in_numel];
    let mut coord = vec![0usize; in_shape.len()];

    for dst in grad_in.iter_mut().take(in_numel) {
        // Check if repeated indices in `in_spec` are equal at this coordinate (e.g. "ii->i").
        let mut valid = true;
        let mut vals = HashMap::<char, usize>::new();
        for (&ch, &c) in in_chars.iter().zip(&coord) {
            if let Some(&prev) = vals.get(&ch) {
                if prev != c {
                    valid = false;
                    break;
                }
            } else {
                vals.insert(ch, c);
            }
        }
        if valid {
            let mut g_off = 0isize;
            for (ax, &och) in out_chars.iter().enumerate() {
                g_off += (vals[&och] as isize) * g_strides[ax];
            }
            *dst = g_vec[g_off as usize];
        }
        for d in (0..in_shape.len()).rev() {
            coord[d] += 1;
            if coord[d] < in_shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }

    let cpu = CpuStorage::F64(grad_in)
        .to_dtype(&Layout::contiguous(in_shape.to_vec()), grad_out.dtype())?;
    let storage = Storage::new_cpu(cpu)
        .to_device(&Layout::contiguous(in_shape.to_vec()), &grad_out.device())?;
    Ok(Tensor::from_storage(
        storage,
        Layout::contiguous(in_shape.to_vec()),
    ))
}

fn einsum_backward_pair(
    target_spec: &str,
    other_spec: &str,
    out_spec: &str,
    target_shape: &[usize],
    grad_out: &Tensor,
    other: &Tensor,
) -> Result<Tensor> {
    // When target_spec has no repeated labels and every label in target_spec appears in
    // either out_spec or other_spec, the gradient is simply `einsum("{out},{other}->{target}", [grad_out, other])`!
    let mut unique = Vec::new();
    let mut has_dup = false;
    for c in target_spec.chars() {
        if unique.contains(&c) {
            has_dup = true;
        } else {
            unique.push(c);
        }
    }
    let all_covered = target_spec
        .chars()
        .all(|c| out_spec.contains(c) || other_spec.contains(c));
    if !has_dup && all_covered {
        let eq = format!("{out_spec},{other_spec}->{target_spec}");
        return Tensor::einsum(&eq, &[grad_out, other]);
    }
    // General fallback when target_spec has uncontracted free dims not in out_spec or other_spec:
    let mut reduced_target = String::new();
    let mut kept_shape = Vec::new();
    for (c, &d) in target_spec.chars().zip(target_shape) {
        if (out_spec.contains(c) || other_spec.contains(c)) && !reduced_target.contains(c) {
            reduced_target.push(c);
            kept_shape.push(d);
        } else {
            kept_shape.push(1);
        }
    }
    let eq = format!("{out_spec},{other_spec}->{reduced_target}");
    let g_red = Tensor::einsum(&eq, &[grad_out, other])?;
    let g_full = g_red.reshape(&kept_shape)?.broadcast_to(target_shape)?;
    if !has_dup {
        return Ok(g_full);
    }
    // Repeated target labels only receive gradient where all their axes agree
    // (diagonal semantics); the broadcast above fills the off-diagonal too.
    let mask = einsum_dup_mask(target_spec, target_shape, &grad_out.device())?;
    Tensor::where_cond(&mask, &g_full, &g_full.zeros_like()?)
}

/// Boolean mask over `target_shape` that is true exactly where every repeated
/// label of `target_spec` has equal coordinates on all its axes.
fn einsum_dup_mask(target_spec: &str, target_shape: &[usize], dev: &Device) -> Result<Tensor> {
    let chars: Vec<char> = target_spec.chars().collect();
    let numel: usize = target_shape.iter().product();
    let mut mask = Tensor::from_slice_on(&vec![true; numel], target_shape, dev)?;
    let mut done = Vec::new();
    for (ax, &c) in chars.iter().enumerate() {
        if done.contains(&c) {
            continue;
        }
        done.push(c);
        let axes: Vec<usize> = chars
            .iter()
            .enumerate()
            .filter(|(_, x)| **x == c)
            .map(|(i, _)| i)
            .collect();
        if axes.len() < 2 {
            continue;
        }
        let d = target_shape[ax];
        let idx: Vec<i64> = (0..d as i64).collect();
        for pair in axes.windows(2) {
            let mut shape_a = vec![1usize; target_shape.len()];
            let mut shape_b = vec![1usize; target_shape.len()];
            shape_a[pair[0]] = d;
            shape_b[pair[1]] = d;
            let a = Tensor::from_slice_on(&idx, &shape_a, dev)?.broadcast_to(target_shape)?;
            let b = Tensor::from_slice_on(&idx, &shape_b, dev)?.broadcast_to(target_shape)?;
            mask = Tensor::mul(&mask, &a.eq_tensor(&b)?)?;
        }
    }
    Ok(mask)
}

// ---------------------------------------------------------------------------
// Operator Overloading (`Result<Tensor>` like Candle)
// ---------------------------------------------------------------------------
macro_rules! impl_op {
    ($trait:ident, $m:ident) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Result<Tensor>;
            fn $m(self, rhs: &Tensor) -> Result<Tensor> {
                Tensor::$m(self, rhs)
            }
        }
        impl $trait<Tensor> for &Tensor {
            type Output = Result<Tensor>;
            fn $m(self, rhs: Tensor) -> Result<Tensor> {
                Tensor::$m(self, &rhs)
            }
        }
        impl $trait<&Tensor> for Tensor {
            type Output = Result<Tensor>;
            fn $m(self, rhs: &Tensor) -> Result<Tensor> {
                Tensor::$m(&self, rhs)
            }
        }
        impl $trait<Tensor> for Tensor {
            type Output = Result<Tensor>;
            fn $m(self, rhs: Tensor) -> Result<Tensor> {
                Tensor::$m(&self, &rhs)
            }
        }
    };
}

impl_op!(Add, add);
impl_op!(Sub, sub);
impl_op!(Mul, mul);
impl_op!(Div, div);

impl std::ops::Neg for &Tensor {
    type Output = Result<Tensor>;
    fn neg(self) -> Result<Tensor> {
        Tensor::neg(self)
    }
}

impl std::ops::Neg for Tensor {
    type Output = Result<Tensor>;
    fn neg(self) -> Result<Tensor> {
        Tensor::neg(&self)
    }
}

/// What `Tensor::to` can convert to: a device, a dtype, both, or a reference tensor.
pub trait ToTarget {
    fn resolve(self, src: &Tensor) -> Result<(Option<Device>, Option<DType>)>;
}
impl ToTarget for &Device {
    fn resolve(self, _: &Tensor) -> Result<(Option<Device>, Option<DType>)> {
        Ok((Some(self.clone()), None))
    }
}
impl ToTarget for Device {
    fn resolve(self, _: &Tensor) -> Result<(Option<Device>, Option<DType>)> {
        Ok((Some(self), None))
    }
}
impl ToTarget for DType {
    fn resolve(self, _: &Tensor) -> Result<(Option<Device>, Option<DType>)> {
        Ok((None, Some(self)))
    }
}
impl ToTarget for &str {
    fn resolve(self, _: &Tensor) -> Result<(Option<Device>, Option<DType>)> {
        Ok((Some(self.parse::<Device>()?), None))
    }
}
impl ToTarget for (Device, DType) {
    fn resolve(self, _: &Tensor) -> Result<(Option<Device>, Option<DType>)> {
        Ok((Some(self.0), Some(self.1)))
    }
}
impl ToTarget for &Tensor {
    fn resolve(self, _: &Tensor) -> Result<(Option<Device>, Option<DType>)> {
        Ok((Some(self.device()), Some(self.dtype())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn nn_accumulating_kernel_matches_a_scalar_product() {
        if !crate::backend::simd_x86::has_avx2_fma() {
            return;
        }
        // edges in every direction: m % 6, an 8-wide last column block, k around and beyond one 64-long stretch, k = 0
        for (m, k, n) in [(1, 1, 8), (6, 64, 16), (7, 65, 24), (13, 300, 40), (99, 256, 64), (5, 0, 8), (2, 63, 8)] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.37).sin()).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.71).cos()).collect();
            let mut c: Vec<f32> = (0..m * n).map(|i| i as f32 * 0.5).collect();
            let start = c.clone();
            unsafe { gemm_nn_acc_avx2(&a, &b, &mut c, m, k, n) };
            for i in 0..m {
                for j in 0..n {
                    let exact: f64 = (0..k).map(|q| a[i * k + q] as f64 * b[q * n + j] as f64).sum::<f64>() + start[i * n + j] as f64;
                    let scale: f64 = (0..k).map(|q| (a[i * k + q] * b[q * n + j]).abs() as f64).sum::<f64>() + start[i * n + j].abs() as f64;
                    assert!((c[i * n + j] as f64 - exact).abs() <= 1e-6 * scale.max(1.0), "m{m} k{k} n{n} at ({i}, {j}): {} vs {exact}", c[i * n + j]);
                }
            }
        }
    }

    fn assert_close(got: &[f64], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{what} element {i}: {g} vs {w} (tol {tol})"
            );
        }
    }

    #[test]
    fn topk_sorts_i64_beyond_f64_range_exactly() {
        // 2^53+1 rounds to 2^53 in f64; an f64 comparison key misorders them.
        let vals = [9_007_199_254_740_993i64, 9_007_199_254_740_992, 0];
        let t = Tensor::from_slice(&vals, &[3]).unwrap();
        let (sorted, idx) = t.topk(3, 0, false, true).unwrap();
        assert_eq!(sorted.to_vec::<i64>().unwrap(), vec![0, 9_007_199_254_740_992, 9_007_199_254_740_993]);
        assert_eq!(idx.to_vec::<i64>().unwrap(), vec![2, 1, 0]);
        let (sorted_d, idx_d) = t.topk(3, 0, true, true).unwrap();
        assert_eq!(sorted_d.to_vec::<i64>().unwrap(), vec![9_007_199_254_740_993, 9_007_199_254_740_992, 0]);
        assert_eq!(idx_d.to_vec::<i64>().unwrap(), vec![0, 1, 2]);
    }

    #[test]
    fn searchsorted_compares_i64_beyond_f64_range_exactly() {
        let seq = Tensor::from_slice(
            &[9_007_199_254_740_992i64, 9_007_199_254_740_994, 9_007_199_254_740_996],
            &[3],
        )
        .unwrap();
        let q = Tensor::from_slice(&[9_007_199_254_740_993i64, 9_007_199_254_740_995], &[2]).unwrap();
        let pos = Tensor::searchsorted(&seq, &q, false).unwrap();
        assert_eq!(pos.to_vec::<i64>().unwrap(), vec![1, 2]);
        let pos_r = Tensor::searchsorted(&seq, &q, true).unwrap();
        assert_eq!(pos_r.to_vec::<i64>().unwrap(), vec![1, 2]);
    }

    #[test]
    fn searchsorted_nd_rows_nan_query_and_shape_rule() {
        let seq =
            Tensor::from_slice(&[1.0, 3.0, 5.0, 2.0, 4.0, 6.0], &[2, 3]).unwrap();
        let q = Tensor::from_slice(&[0.0, 3.0, 9.0, 1.0, 4.0, f64::NAN], &[2, 3]).unwrap();
        let pos = Tensor::searchsorted(&seq, &q, false).unwrap();
        assert_eq!(pos.to_vec::<i64>().unwrap(), vec![0, 1, 3, 0, 1, 3]);
        let pos_r = Tensor::searchsorted(&seq, &q, true).unwrap();
        assert_eq!(pos_r.to_vec::<i64>().unwrap(), vec![0, 2, 3, 0, 2, 3]);
        // Leading dims must match exactly (reference behaviour, no broadcasting).
        let bad = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]).unwrap();
        assert!(Tensor::searchsorted(&seq, &bad, false).is_err());
        // 1D sequences accept anything, including scalars.
        let seq1 = Tensor::from_slice(&[1.0, 3.0, 5.0], &[3]).unwrap();
        let scalar = Tensor::from_slice(&[4.0], &[]).unwrap();
        let pos1 = Tensor::searchsorted(&seq1, &scalar, false).unwrap();
        assert_eq!(pos1.to_vec::<i64>().unwrap(), vec![2]);
        assert!(pos1.shape().is_empty());
    }

    #[test]
    fn kthvalue_selects_ranked_values_keepdim_and_rejects_bad_k() {
        let t = Tensor::from_slice(&[3.0, 1.0, 2.0, 0.0, -1.0, 4.0], &[2, 3]).unwrap();
        for (k, want_v, want_i) in [
            (1, vec![1.0, -1.0], vec![1, 1]),
            (2, vec![2.0, 0.0], vec![2, 0]),
            (3, vec![3.0, 4.0], vec![0, 2]),
        ] {
            let (v, i) = t.kthvalue(k, 1, false).unwrap();
            assert_eq!(v.shape(), &[2]);
            assert_eq!(v.to_vec::<f64>().unwrap(), want_v, "k={k} values");
            assert_eq!(i.to_vec::<i64>().unwrap(), want_i, "k={k} indices");
        }
        let (v, i) = t.kthvalue(2, 0, true).unwrap();
        assert_eq!(v.shape(), &[1, 3]);
        assert_eq!(v.to_vec::<f64>().unwrap(), vec![3.0, 1.0, 4.0]);
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![0, 0, 1]);
        assert!(t.kthvalue(0, 1, false).is_err());
        assert!(t.kthvalue(4, 1, false).is_err());
    }

    #[test]
    fn scatter_writes_last_wins_and_zeros_scattered_grads() {
        let base = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let idx = Tensor::from_slice(&[2i64, 0, 0, 2], &[2, 2]).unwrap();
        let src = Tensor::from_slice(&[10.0, 20.0, 30.0, 40.0], &[2, 2]).unwrap();
        let out = base.scatter(1, &idx, &src).unwrap();
        assert_eq!(
            out.to_vec::<f64>().unwrap(),
            vec![20.0, 2.0, 10.0, 30.0, 5.0, 40.0]
        );
        // Duplicate index 0: last write (8.0) wins, deterministically.
        let dup = Tensor::from_slice(&[0i64, 0], &[1, 2]).unwrap();
        let dsrc = Tensor::from_slice(&[7.0, 8.0], &[1, 2]).unwrap();
        let row = Tensor::from_slice(&[1.0, 2.0, 3.0], &[1, 3]).unwrap();
        let out = row.scatter(1, &dup, &dsrc).unwrap();
        assert_eq!(out.to_vec::<f64>().unwrap(), vec![8.0, 2.0, 3.0]);
        // Gradients: scattered positions read 0 wrt the base, src gathers grad.
        let b = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        let s = Tensor::from_slice(&[10.0, 20.0], &[2])
            .unwrap()
            .requires_grad_(true);
        let ii = Tensor::from_slice(&[2i64, 0], &[2]).unwrap();
        b.scatter(0, &ii, &s).unwrap().sum().unwrap().backward().unwrap();
        assert_eq!(b.grad().unwrap().to_vec::<f64>().unwrap(), vec![0.0, 1.0, 0.0]);
        assert_eq!(s.grad().unwrap().to_vec::<f64>().unwrap(), vec![1.0, 1.0]);
    }

    #[test]
    fn erf_matches_reference_values_at_f64_precision() {
        // Reference values: Abramowitz & Stegun / erf (float64).
        let xs = [0.0, 0.5, 1.0, 2.0, -1.0, -0.25, 6.0];
        let want = [
            0.0,
            0.5204998778130465,
            0.8427007929497149,
            0.9953222650189527,
            -0.8427007929497149,
            -0.2763263901682369,
            1.0,
        ];
        let got = Tensor::from_slice(&xs, &[xs.len()])
            .unwrap()
            .erf()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&got, &want, 1e-12, "erf");
    }

    #[test]
    fn gelu_exact_matches_normal_cdf_form_at_f64_precision() {
        // GELU(x) = x * Phi(x), Phi the standard normal CDF.
        // Anchor: gelu(1) = Phi(1) = 0.8413447460685429 (the reference library float64).
        let xs = [-2.0, -0.5, 0.0, 0.5, 1.0, 3.0];
        let got = Tensor::from_slice(&xs, &[xs.len()])
            .unwrap()
            .gelu()
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        let want: Vec<f64> = xs
            .iter()
            .map(|&x| x * 0.5 * (1.0 + libm::erf(x / std::f64::consts::SQRT_2)))
            .collect();
        assert_close(&got, &want, 1e-12, "gelu-vs-cdf-form");
        assert!(
            (got[4] - 0.8413447460685429).abs() <= 1e-12,
            "gelu(1) anchor: {}",
            got[4]
        );
    }

    #[test]
    fn logsumexp_all_negative_infinity_returns_negative_infinity() {
        for keepdim in [true, false] {
            let x = Tensor::from_slice(&[f64::NEG_INFINITY; 3], &[3]).unwrap();
            let got = x.logsumexp(0, keepdim).unwrap().to_vec::<f64>().unwrap();
            assert_eq!(got.len(), 1);
            assert_eq!(got[0], f64::NEG_INFINITY, "keepdim={keepdim}");
        }
        // a single finite entry keeps the row finite
        let x = Tensor::from_slice(&[f64::NEG_INFINITY, 2.0, f64::NEG_INFINITY], &[3]).unwrap();
        let got = x.logsumexp(-1, false).unwrap().item::<f64>().unwrap();
        assert!((got - 2.0).abs() <= 1e-12, "got {got}");
        // fully-masked rows must not poison gradients with NaN
        let x = Tensor::from_slice(&[f64::NEG_INFINITY; 3], &[3])
            .unwrap()
            .requires_grad_(true);
        x.logsumexp(0, false).unwrap().backward().unwrap();
        let grad = x.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&grad, &[0.0, 0.0, 0.0], 0.0, "all-neg-inf grad");
    }

    #[test]
    fn logsumexp_matches_hand_computed_values_and_softmax_grads() {
        let x = Tensor::from_slice(&[0.0, 0.0], &[2]).unwrap();
        let got = x.logsumexp(0, false).unwrap().item::<f64>().unwrap();
        assert!((got - 2.0f64.ln()).abs() <= 1e-12, "got {got}");
        // d/dx logsumexp = softmax: grads are positive and sum to 1
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        x.logsumexp(0, false).unwrap().backward().unwrap();
        let grad = x.grad().unwrap().to_vec::<f64>().unwrap();
        assert!(grad.iter().all(|&g| g > 0.0));
        assert!((grad.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn softmax_of_large_values_is_finite_and_normalized() {
        let x = Tensor::from_slice(&[1000.0, 1001.0, 999.0], &[3]).unwrap();
        let got = x.softmax(0).unwrap().to_vec::<f64>().unwrap();
        assert!(got.iter().all(|v| v.is_finite()));
        assert!((got.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        let max_i = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(max_i, 1);
    }

    #[test]
    fn topk_nan_sorts_as_largest() {
        let x = Tensor::from_slice(&[3.0, f64::NAN, 1.0, 2.0], &[4]).unwrap();
        let (values, indices) = x.topk(2, 0, true, true).unwrap();
        let v = values.to_vec::<f64>().unwrap();
        let idx = indices.to_vec::<i64>().unwrap();
        assert!(v[0].is_nan() && idx[0] == 1, "largest first: {v:?} {idx:?}");
        assert!(
            (v[1] - 3.0).abs() <= 0.0 && idx[1] == 0,
            "largest rest: {v:?} {idx:?}"
        );
        let (values, indices) = x.topk(2, 0, false, true).unwrap();
        let v = values.to_vec::<f64>().unwrap();
        let idx = indices.to_vec::<i64>().unwrap();
        assert_eq!((v, idx), (vec![1.0, 2.0], vec![2, 3]));
    }

    #[test]
    fn sort_and_argsort_inherit_nan_ordering() {
        let x = Tensor::from_slice(&[2.0, f64::NAN, 1.0], &[3]).unwrap();
        let (values, _) = x.sort(0, true).unwrap();
        let v = values.to_vec::<f64>().unwrap();
        assert!(v[0].is_nan(), "descending starts with NaN: {v:?}");
        assert_close(&v[1..], &[2.0, 1.0], 0.0, "descending rest");
        let idx = x.argsort(0, false).unwrap().to_vec::<i64>().unwrap();
        assert_eq!(idx, vec![2, 0, 1], "ascending puts NaN last");
    }

    #[test]
    fn logsumexp_positive_infinity_and_nan_slices() {
        // +inf max (no NaN): +inf with zero gradient
        let x = Tensor::from_slice(&[f64::INFINITY, 1.0, 2.0], &[3])
            .unwrap()
            .requires_grad_(true);
        let y = x.logsumexp(0, false).unwrap();
        assert_eq!(y.item::<f64>().unwrap(), f64::INFINITY);
        y.backward().unwrap();
        let grad = x.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&grad, &[0.0, 0.0, 0.0], 0.0, "+inf grad");
        // NaN is never silenced: all-NaN and mixed rows stay NaN
        for data in [
            vec![f64::NAN, f64::NAN],
            vec![1.0, f64::NAN],
            vec![f64::INFINITY, f64::NAN],
        ] {
            let x = Tensor::from_slice(&data, &[2]).unwrap();
            let got = x.logsumexp(0, false).unwrap().item::<f64>().unwrap();
            assert!(got.is_nan(), "{data:?} -> {got}");
        }
    }

    #[test]
    fn softmax_positive_infinity_is_one_hot() {
        let x = Tensor::from_slice(&[f64::INFINITY, 1.0, 2.0], &[3]).unwrap();
        let got = x.softmax(0).unwrap().to_vec::<f64>().unwrap();
        assert_close(&got, &[1.0, 0.0, 0.0], 0.0, "single +inf");
        let x = Tensor::from_slice(&[f64::INFINITY, f64::INFINITY, 1.0], &[3]).unwrap();
        let got = x.softmax(0).unwrap().to_vec::<f64>().unwrap();
        assert_close(&got, &[0.5, 0.5, 0.0], 1e-12, "split +inf");
        // all -inf stays NaN (reference behaviour)
        let x = Tensor::from_slice(&[f64::NEG_INFINITY, f64::NEG_INFINITY], &[2]).unwrap();
        let got = x.softmax(0).unwrap().to_vec::<f64>().unwrap();
        assert!(got.iter().all(|v| v.is_nan()));
        // zero gradient at the one-hot corner (the Jacobian is flat there)
        let x = Tensor::from_slice(&[f64::INFINITY, 1.0], &[2])
            .unwrap()
            .requires_grad_(true);
        let y = x.softmax(0).unwrap().sum().unwrap();
        y.backward().unwrap();
        let grad = x.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&grad, &[0.0, 0.0], 0.0, "softmax +inf grad");
        // NaN still poisons, even mixed with +inf
        for data in [vec![f64::INFINITY, f64::NAN], vec![f64::NAN, f64::NAN]] {
            let x = Tensor::from_slice(&data, &[2]).unwrap();
            let got = x.softmax(0).unwrap().to_vec::<f64>().unwrap();
            assert!(got.iter().all(|v| v.is_nan()), "{data:?} -> {got:?}");
        }
    }

    #[test]
    fn log_softmax_positive_infinity_and_matches_log_softmax() {
        let x = Tensor::from_slice(&[f64::INFINITY, 1.0], &[2]).unwrap();
        let got = x.log_softmax(0).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(got[0], 0.0);
        assert_eq!(got[1], f64::NEG_INFINITY);
        let x = Tensor::from_slice(&[f64::INFINITY, f64::INFINITY, 1.0], &[3]).unwrap();
        let got = x.log_softmax(0).unwrap().to_vec::<f64>().unwrap();
        assert_close(&got[..2], &[0.5f64.ln(), 0.5f64.ln()], 1e-12, "split +inf");
        assert_eq!(got[2], f64::NEG_INFINITY);
        // all -inf stays NaN (reference behaviour)
        let x = Tensor::from_slice(&[f64::NEG_INFINITY, f64::NEG_INFINITY], &[2]).unwrap();
        let got = x.log_softmax(0).unwrap().to_vec::<f64>().unwrap();
        assert!(got.iter().all(|v| v.is_nan()));
        // finite inputs agree with log(softmax)
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let a = x.log_softmax(0).unwrap().to_vec::<f64>().unwrap();
        let b = x.softmax(0).unwrap().ln().unwrap().to_vec::<f64>().unwrap();
        assert_close(&a, &b, 1e-12, "log_softmax vs ln(softmax)");
        // NaN still poisons, even mixed with +inf
        for data in [vec![f64::INFINITY, f64::NAN], vec![f64::NAN, f64::NAN]] {
            let x = Tensor::from_slice(&data, &[2]).unwrap();
            let got = x.log_softmax(0).unwrap().to_vec::<f64>().unwrap();
            assert!(got.iter().all(|v| v.is_nan()), "{data:?} -> {got:?}");
        }
    }

    #[test]
    fn var_matches_hand_values_and_unbiased_single_is_nan() {
        // [1,2,3,4]: biased 5/4, unbiased 5/3
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let b = x.var_axis(0, false, false).unwrap().item::<f64>().unwrap();
        assert!((b - 1.25).abs() <= 1e-12, "biased {b}");
        let u = x.var_axis(0, true, false).unwrap().item::<f64>().unwrap();
        assert!((u - 5.0 / 3.0).abs() <= 1e-12, "unbiased {u}");
        // an unbiased single element is undefined -> NaN
        let one = Tensor::from_slice(&[5.0], &[1]).unwrap();
        assert!(
            one.var_axis(0, true, false)
                .unwrap()
                .item::<f64>()
                .unwrap()
                .is_nan()
        );
        assert_eq!(
            one.var_axis(0, false, false)
                .unwrap()
                .item::<f64>()
                .unwrap(),
            0.0
        );
        // std of a constant is exactly 0, with a zero (not NaN) gradient
        let c = Tensor::from_slice(&[2.0, 2.0], &[2]).unwrap().requires_grad_(true);
        let s = c.std_axis(0, false, false).unwrap();
        assert_eq!(s.item::<f64>().unwrap(), 0.0);
        s.backward().unwrap();
        assert_eq!(c.grad().unwrap().to_vec::<f64>().unwrap(), vec![0.0, 0.0]);
    }

    #[test]
    fn empty_reductions_match_reference_nan_and_zero() {
        let e = Tensor::from_slice(&[] as &[f64], &[0]).unwrap();
        assert!(e.mean().unwrap().item::<f64>().unwrap().is_nan());
        assert_eq!(e.sum().unwrap().item::<f64>().unwrap(), 0.0);
        // duplicate axes must not inflate the divisor
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let once = x.mean_axes(&[0], false).unwrap().to_vec::<f64>().unwrap();
        let twice = x
            .mean_axes(&[0, 0], false)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&once, &[2.0, 3.0], 1e-12, "mean axis 0");
        assert_close(&twice, &[2.0, 3.0], 1e-12, "dedup axes");
    }

    #[test]
    fn cumsum_values_and_backward_match_hand_computation() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let got = x.cumsum(0).unwrap().to_vec::<f64>().unwrap();
        assert_close(&got, &[1.0, 3.0, 6.0, 10.0], 1e-12, "cumsum");
        // d sum(cumsum(x))/dx[i] = n - i
        let xg = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4])
            .unwrap()
            .requires_grad_(true);
        xg.cumsum(0).unwrap().sum().unwrap().backward().unwrap();
        let grad = xg.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&grad, &[4.0, 3.0, 2.0, 1.0], 1e-12, "cumsum grad");
    }

    #[test]
    fn cumprod_values_and_zero_safe_backward() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let got = x.cumprod(0).unwrap().to_vec::<f64>().unwrap();
        assert_close(&got, &[1.0, 2.0, 6.0, 24.0], 1e-12, "cumprod");
        // zeros flow through the backward without any division (reference-verified)
        let xz = Tensor::from_slice(&[1.0, 0.0, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        xz.cumprod(0).unwrap().sum().unwrap().backward().unwrap();
        let grad = xz.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&grad, &[1.0, 4.0, 0.0], 1e-12, "cumprod zero grad");
    }

    #[test]
    fn nanmean_nansum_skip_nan_and_match_hand_computation() {
        let x = Tensor::from_slice(&[1.0, f64::NAN, 3.0, 5.0], &[2, 2]).unwrap();
        assert_close(
            &x.nanmean().unwrap().to_vec::<f64>().unwrap(),
            &[3.0],
            1e-12,
            "nanmean",
        );
        assert_close(
            &x.nansum().unwrap().to_vec::<f64>().unwrap(),
            &[9.0],
            1e-12,
            "nansum",
        );
        assert_close(
            &x.nanmean_axes(&[1], false)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[1.0, 4.0],
            1e-12,
            "nanmean axis",
        );
        // all-NaN: mean NaN, sum 0
        let a = Tensor::from_slice(&[f64::NAN, f64::NAN], &[2]).unwrap();
        assert!(a.nanmean().unwrap().to_vec::<f64>().unwrap()[0].is_nan());
        assert_close(
            &a.nansum().unwrap().to_vec::<f64>().unwrap(),
            &[0.0],
            0.0,
            "nansum all-nan",
        );
        // integer input: nansum fine, nanmean fails closed
        let xi = Tensor::from_slice(&[1i64, 2, 3], &[3]).unwrap();
        assert_eq!(xi.nansum().unwrap().to_vec::<i64>().unwrap(), vec![6]);
        assert!(xi.nanmean().is_err());
        // d nanmean/dx = 1/count on valid entries, 0 on NaN
        let xg = Tensor::from_slice(&[1.0, f64::NAN, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        xg.nanmean_axes(&[0], false)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &xg.grad().unwrap().to_vec::<f64>().unwrap(),
            &[0.5, 0.0, 0.5],
            1e-12,
            "nanmean grad",
        );
    }

    #[test]
    fn nanmedian_takes_lower_middle_with_original_indices() {
        // odd count
        let x = Tensor::from_slice(&[3.0, 1.0, 2.0], &[3]).unwrap();
        let (v, i) = x.nanmedian_axis(0, false).unwrap();
        assert_close(&v.to_vec::<f64>().unwrap(), &[2.0], 0.0, "nanmedian odd");
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![2]);
        // even count: LOWER middle, no averaging (reference behaviour)
        let e = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let (v, i) = e.nanmedian_axis(0, false).unwrap();
        assert_close(&v.to_vec::<f64>().unwrap(), &[2.0], 0.0, "nanmedian even");
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![1]);
        // NaN ignored for the count, indices still address the original tensor
        let n = Tensor::from_slice(&[3.0, f64::NAN, 1.0, 2.0], &[4]).unwrap();
        let (v, i) = n.nanmedian_axis(-1, true).unwrap();
        assert_eq!(v.shape(), &[1]);
        assert_close(&v.to_vec::<f64>().unwrap(), &[2.0], 0.0, "nanmedian nan");
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![3]);
        // full reduction (even valid count -> lower middle)
        let f = Tensor::from_slice(&[3.0, f64::NAN, 1.0], &[3]).unwrap();
        assert_close(
            &f.nanmedian().unwrap().to_vec::<f64>().unwrap(),
            &[1.0],
            0.0,
            "nanmedian full",
        );
        // all-NaN reads NaN, empty errors
        let a = Tensor::from_slice(&[f64::NAN, f64::NAN], &[2]).unwrap();
        assert!(a.nanmedian().unwrap().to_vec::<f64>().unwrap()[0].is_nan());
        let empty = Tensor::from_slice(&[] as &[f64], &[0]).unwrap();
        assert!(empty.nanmedian_axis(0, false).is_err());
        assert!(empty.nanmedian().is_err());
        // gradient flows to the chosen element only
        let g = Tensor::from_slice(&[1.0, f64::NAN, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        g.nanmedian_axis(0, false)
            .unwrap()
            .0
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &g.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 0.0, 0.0],
            0.0,
            "nanmedian grad",
        );
    }

    #[test]
    fn median_takes_lower_middle_and_propagates_first_nan() {
        // odd count
        let x = Tensor::from_slice(&[3.0, 1.0, 2.0], &[3]).unwrap();
        let (v, i) = x.median_axis(0, false).unwrap();
        assert_close(&v.to_vec::<f64>().unwrap(), &[2.0], 0.0, "median odd");
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![2]);
        // even count: LOWER middle, never averaged (unlike numpy)
        let e = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let (v, i) = e.median_axis(-1, true).unwrap();
        assert_eq!(v.shape(), &[1]);
        assert_close(&v.to_vec::<f64>().unwrap(), &[2.0], 0.0, "median even");
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![1]);
        // integers: lower middle, no averaging
        let xi = Tensor::from_slice(&[1i64, 2, 3, 4], &[4]).unwrap();
        let (v, i) = xi.median_axis(0, false).unwrap();
        assert_eq!(v.to_vec::<i64>().unwrap(), vec![2]);
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![1]);
        // NaN propagates; values/indices address the FIRST NaN
        let n = Tensor::from_slice(&[1.0, f64::NAN, 3.0, f64::NAN, 5.0], &[5]).unwrap();
        let (v, i) = n.median_axis(0, false).unwrap();
        assert!(v.to_vec::<f64>().unwrap()[0].is_nan());
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![1]);
        // full reduction + empty errors
        let f = Tensor::from_slice(&[3.0, 1.0, 2.0, 0.0], &[2, 2]).unwrap();
        assert_close(
            &f.median().unwrap().to_vec::<f64>().unwrap(),
            &[1.0],
            0.0,
            "median full",
        );
        let empty = Tensor::from_slice(&[] as &[f64], &[0]).unwrap();
        assert!(empty.median_axis(0, false).is_err());
        assert!(empty.median().is_err());
        // gradient flows to the winner only (first NaN when present)
        let g = Tensor::from_slice(&[1.0, f64::NAN, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        g.median_axis(0, false)
            .unwrap()
            .0
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &g.grad().unwrap().to_vec::<f64>().unwrap(),
            &[0.0, 1.0, 0.0],
            0.0,
            "median grad",
        );
    }

    #[test]
    fn quantile_methods_match_hand_computation_and_validate() {
        // sorted: [1,1,2,3,4,5,6,9]; q=0.5 -> pos 3.5, q=0.3 -> pos 2.1
        let x = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0], &[8]).unwrap();
        for (m, half, third) in [
            ("linear", 3.5, 2.1),
            ("lower", 3.0, 2.0),
            ("higher", 4.0, 3.0),
            ("nearest", 4.0, 2.0),
            ("midpoint", 3.5, 2.5),
        ] {
            assert_close(
                &x.quantile(&[0.5], m).unwrap().to_vec::<f64>().unwrap(),
                &[half],
                1e-12,
                m,
            );
            assert_close(
                &x.quantile(&[0.3], m).unwrap().to_vec::<f64>().unwrap(),
                &[third],
                1e-12,
                m,
            );
        }
        // vector q prepends its dim
        let v = x.quantile_axis(0, &[0.25, 0.75], false, "linear").unwrap();
        assert_eq!(v.shape(), &[2]);
        assert_close(&v.to_vec::<f64>().unwrap(), &[1.75, 5.25], 1e-12, "vq");
        // midpoint at an exactly integral position reads the element (ceil rule)
        let f = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        assert_close(
            &f.quantile(&[0.5], "midpoint").unwrap().to_vec::<f64>().unwrap(),
            &[3.0],
            0.0,
            "midpoint exact",
        );
        // validation mirrors the reference library's RuntimeErrors
        let xi = Tensor::from_slice(&[1i64, 2, 3, 4], &[4]).unwrap();
        assert!(xi.quantile(&[0.5], "linear").is_err());
        assert!(x.quantile(&[1.5], "linear").is_err());
        assert!(x.quantile(&[f64::NAN], "linear").is_err());
        assert!(x.quantile(&[0.5], "foo").is_err());
        let empty = Tensor::from_slice(&[] as &[f64], &[0]).unwrap();
        assert!(empty.quantile(&[0.5], "linear").is_err());
    }

    #[test]
    fn nanquantile_skips_nan_and_quantile_propagates_first_nan() {
        // valid [1,3,4], q=0.5 -> pos 1.0 -> 3.0
        let x = Tensor::from_slice(&[1.0, f64::NAN, 3.0, 4.0], &[4]).unwrap();
        assert_close(
            &x.nanquantile(&[0.5], "linear")
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[3.0],
            1e-12,
            "nanquantile",
        );
        let a = Tensor::from_slice(&[f64::NAN, f64::NAN], &[2]).unwrap();
        assert!(
            a.nanquantile(&[0.5], "linear")
                .unwrap()
                .to_vec::<f64>()
                .unwrap()[0]
                .is_nan()
        );
        // quantile propagates; gradient addresses the first NaN
        assert!(
            x.quantile(&[0.5], "lower")
                .unwrap()
                .to_vec::<f64>()
                .unwrap()[0]
                .is_nan()
        );
        let xg = Tensor::from_slice(&[1.0, f64::NAN, 3.0, 4.0], &[4])
            .unwrap()
            .requires_grad_(true);
        xg.quantile(&[0.5], "linear")
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &xg.grad().unwrap().to_vec::<f64>().unwrap(),
            &[0.0, 1.0, 0.0, 0.0],
            0.0,
            "quantile nan grad",
        );
    }

    #[test]
    fn mode_counts_per_slice_with_smallest_tiebreak_and_first_index() {
        // ties resolve to the smallest value; indices address first occurrences
        let x = Tensor::from_slice(&[1.0, 3.0, 3.0, 1.0, 2.0], &[5]).unwrap();
        let (v, i) = x.mode_axis(-1, false).unwrap();
        assert_close(&v.to_vec::<f64>().unwrap(), &[1.0], 0.0, "mode");
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![0]);
        // NaN groups and sorts smallest
        let n = Tensor::from_slice(&[f64::NAN, 1.0, 2.0], &[3]).unwrap();
        let (v, i) = n.mode_axis(0, false).unwrap();
        assert!(v.to_vec::<f64>().unwrap()[0].is_nan());
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![0]);
        // i64 keys stay exact past 2^53
        let b = Tensor::from_slice(&[9_007_199_254_740_993i64, 9_007_199_254_740_993, 0], &[3])
            .unwrap();
        let (v, i) = b.mode_axis(0, true).unwrap();
        assert_eq!(v.shape(), &[1]);
        assert_eq!(v.to_vec::<i64>().unwrap(), vec![9_007_199_254_740_993]);
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![0]);
        // gradient flows to the reported index
        let g = Tensor::from_slice(&[1.0, 3.0, 3.0, 1.0, 2.0], &[5])
            .unwrap()
            .requires_grad_(true);
        g.mode_axis(0, false)
            .unwrap()
            .0
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &g.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 0.0, 0.0, 0.0, 0.0],
            0.0,
            "mode grad",
        );
    }

    #[test]
    fn masked_select_scatter_values_broadcast_and_grad() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let m = Tensor::from_slice(&[true, false, true, false, true, false], &[2, 3]).unwrap();
        assert_close(
            &x.masked_select(&m).unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 3.0, 5.0],
            0.0,
            "select",
        );
        // masks broadcast
        let mb = Tensor::from_slice(&[true, false, true], &[3]).unwrap();
        assert_close(
            &x.masked_select(&mb).unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 3.0, 4.0, 6.0],
            0.0,
            "select broadcast",
        );
        // non-boolean masks fail closed
        let mi = Tensor::from_slice(&[1i64, 0, 1, 0, 1, 0], &[2, 3]).unwrap();
        assert!(x.masked_select(&mi).is_err());
        // scatter writes in order, drops the tail, rejects short sources
        let s = Tensor::from_slice(&[10.0, 20.0, 30.0, 40.0], &[4]).unwrap();
        assert_close(
            &x.masked_scatter(&m, &s)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[10.0, 2.0, 20.0, 4.0, 30.0, 6.0],
            0.0,
            "scatter",
        );
        let short = Tensor::from_slice(&[10.0, 20.0], &[2]).unwrap();
        assert!(x.masked_scatter(&m, &short).is_err());
        // gradients: select scatters back, scatter splits base/complement
        let xg = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
            .unwrap()
            .requires_grad_(true);
        xg.masked_select(&m).unwrap().sum().unwrap().backward().unwrap();
        assert_close(
            &xg.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            0.0,
            "select grad",
        );
        let xb = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
            .unwrap()
            .requires_grad_(true);
        let sb = Tensor::from_slice(&[10.0, 20.0, 30.0, 40.0], &[4])
            .unwrap()
            .requires_grad_(true);
        xb.masked_scatter(&m, &sb).unwrap().sum().unwrap().backward().unwrap();
        assert_close(
            &xb.grad().unwrap().to_vec::<f64>().unwrap(),
            &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            0.0,
            "scatter base grad",
        );
        assert_close(
            &sb.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 1.0, 1.0, 0.0],
            0.0,
            "scatter src grad",
        );
    }

    #[test]
    fn index_fill_wraps_negatives_rejects_bad_index_and_flows_grad() {
        let x = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
        let idx = Tensor::from_slice(&[0i64, -1], &[2]).unwrap();
        assert_close(
            &x.index_fill(1, &idx, 9.0).unwrap().to_vec::<f64>().unwrap(),
            &[9.0, 1.0, 9.0, 9.0, 4.0, 9.0],
            0.0,
            "fill",
        );
        let oob = Tensor::from_slice(&[3i64], &[1]).unwrap();
        assert!(x.index_fill(1, &oob, 9.0).is_err());
        let bad = Tensor::from_slice(&[0i32], &[1]).unwrap();
        assert!(x.index_fill(1, &bad, 9.0).is_err());
        let mat = Tensor::from_slice(&[0i64], &[1, 1]).unwrap();
        assert!(x.index_fill(1, &mat, 9.0).is_err());
        let xg = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3])
            .unwrap()
            .requires_grad_(true);
        xg.index_fill(1, &idx, 9.0)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &xg.grad().unwrap().to_vec::<f64>().unwrap(),
            &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            0.0,
            "fill grad",
        );
    }

    #[test]
    fn gradient_uniform_and_coords_match_hand_computation() {
        let x = Tensor::from_slice(&[1.0, 2.0, 4.0, 7.0, 11.0], &[5]).unwrap();
        assert_close(
            &x.gradient_axis(0, 1, 1.0).unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 1.5, 2.5, 3.5, 4.0],
            1e-12,
            "grad e1",
        );
        assert_close(
            &x.gradient_axis(0, 2, 1.0).unwrap().to_vec::<f64>().unwrap(),
            &[0.5, 1.5, 2.5, 3.5, 4.5],
            1e-12,
            "grad e2",
        );
        // non-uniform coordinates: general second-order schemes
        let t = Tensor::from_slice(&[0.0, 1.0, 3.0, 6.0], &[4]).unwrap();
        let y = Tensor::from_slice(&[0.0, 1.0, 9.0, 36.0], &[4]).unwrap();
        assert_close(
            &y.gradient_axis_coords(0, 1, &t)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[1.0, 2.0, 6.0, 9.0],
            1e-9,
            "grad coords e1",
        );
        assert_close(
            &y.gradient_axis_coords(0, 2, &t)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[0.0, 2.0, 6.0, 12.0],
            1e-9,
            "grad coords e2",
        );
        assert!(x.gradient_axis(0, 3, 1.0).is_err());
        let one = Tensor::from_slice(&[5.0], &[1]).unwrap();
        assert!(one.gradient_axis(0, 1, 1.0).is_err());
    }

    #[test]
    fn trapezoid_uniform_and_coords_match_hand_computation() {
        let x = Tensor::from_slice(&[1.0, 2.0, 4.0, 7.0, 11.0], &[5]).unwrap();
        assert_close(
            &x.trapezoid_axis(0, 1.0).unwrap().to_vec::<f64>().unwrap(),
            &[19.0],
            1e-12,
            "trapz",
        );
        assert_close(
            &x.trapezoid_axis(0, 2.0).unwrap().to_vec::<f64>().unwrap(),
            &[38.0],
            1e-12,
            "trapz dx",
        );
        let t = Tensor::from_slice(&[0.0, 1.0, 3.0, 6.0, 10.0], &[5]).unwrap();
        assert_close(
            &x.trapezoid_axis_x(0, &t).unwrap().to_vec::<f64>().unwrap(),
            &[60.0],
            1e-9,
            "trapz x",
        );
        let one = Tensor::from_slice(&[5.0], &[1]).unwrap();
        assert_close(
            &one.trapezoid_axis(0, 1.0).unwrap().to_vec::<f64>().unwrap(),
            &[0.0],
            0.0,
            "trapz n=1",
        );
        let short = Tensor::from_slice(&[0.0, 1.0], &[2]).unwrap();
        assert!(x.trapezoid_axis_x(0, &short).is_err());
    }

    #[test]
    fn squeeze_axis_removes_one_and_rejects_other_sizes() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0], &[1, 3]).unwrap();
        let got = x.squeeze_axis(0).unwrap();
        assert_eq!(got.shape(), &[3]);
        assert_close(
            &got.to_vec::<f64>().unwrap(),
            &[1.0, 2.0, 3.0],
            0.0,
            "squeeze",
        );
        // the reference library errors here; a silent no-op would hide shape bugs
        let y = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert!(y.squeeze_axis(0).is_err());
    }

    #[test]
    fn index_add_strided_source_matches_contiguous_and_is_timed() {
        let (v, n, d) = (1000usize, 4096usize, 256usize);
        let idx: Vec<i64> = (0..n as i64).map(|i| (i * 7919) % v as i64).collect();
        let ids = Tensor::from_slice_on(&idx, &[n], &crate::Device::Cpu).unwrap();
        let z = Tensor::zeros(&[v, d], crate::DType::F32, &crate::Device::Cpu).unwrap();
        let strided = Tensor::from_slice_on(&[1.5f32], &[1, 1], &crate::Device::Cpu).unwrap().broadcast_to(&[n, d]).unwrap();
        let dense = strided.contiguous().unwrap();
        let t = std::time::Instant::now();
        let a = z.index_add(0, &ids, &strided).unwrap();
        let t_strided = t.elapsed();
        let t = std::time::Instant::now();
        let b = z.index_add(0, &ids, &dense).unwrap();
        let t_dense = t.elapsed();
        eprintln!("index_add strided {t_strided:?} dense {t_dense:?}");
        assert_eq!(a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
    }

    #[test]
    fn index_select_values_bounds_and_duplicate_grads() {
        // rows of [[0,1],[2,3],[4,5]] picked by [2,0,2]
        let x = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[3, 2]).unwrap();
        let idx = Tensor::from_slice(&[2i64, 0, 2], &[3]).unwrap();
        let got = x.index_select(0, &idx).unwrap();
        assert_eq!(got.shape(), &[3, 2]);
        assert_close(
            &got.to_vec::<f64>().unwrap(),
            &[4.0, 5.0, 0.0, 1.0, 4.0, 5.0],
            0.0,
            "rows",
        );
        // negative indices wrap
        let neg = Tensor::from_slice(&[-1i64], &[1]).unwrap();
        let gotn = x.index_select(0, &neg).unwrap().to_vec::<f64>().unwrap();
        assert_close(&gotn, &[4.0, 5.0], 0.0, "negative");
        // out of bounds (either side) errors
        for bad in [vec![3i64], vec![-4i64]] {
            let b = Tensor::from_slice(&bad, &[1]).unwrap();
            assert!(x.index_select(0, &b).is_err(), "{bad:?} OOB");
        }
        // empty selection is fine
        let e = Tensor::from_slice(&[] as &[i64], &[0]).unwrap();
        assert_eq!(x.index_select(0, &e).unwrap().shape(), &[0, 2]);
        // duplicate indices accumulate gradients
        let xg = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[3, 2])
            .unwrap()
            .requires_grad_(true);
        xg.index_select(0, &idx)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        let grad = xg.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&grad, &[1.0, 1.0, 0.0, 0.0, 2.0, 2.0], 0.0, "dup grad");
        // index_add forward (also the engine behind the grad above)
        let base = Tensor::from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[3, 2]).unwrap();
        let add_src = Tensor::from_slice(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0], &[3, 2]).unwrap();
        let added = base
            .index_add(0, &idx, &add_src)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&added, &[2.0, 2.0, 0.0, 0.0, 4.0, 4.0], 0.0, "index_add");
        let wrong = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert!(base.index_add(0, &idx, &wrong).is_err());
    }

    #[test]
    fn gather_values_bounds_and_rank_checks() {
        // [[0,1,2],[3,4,5]] gather rows [2,0]/[1,1] along axis 1
        let x = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
        let idx = Tensor::from_slice(&[2i64, 0, 1, 1], &[2, 2]).unwrap();
        let got = x.gather(1, &idx).unwrap();
        assert_eq!(got.shape(), &[2, 2]);
        assert_close(
            &got.to_vec::<f64>().unwrap(),
            &[2.0, 0.0, 4.0, 4.0],
            0.0,
            "gather",
        );
        // negative indices wrap
        let neg = Tensor::from_slice(&[-1i64, 0, 0, -1], &[2, 2]).unwrap();
        let gotn = x.gather(1, &neg).unwrap().to_vec::<f64>().unwrap();
        assert_close(&gotn, &[2.0, 0.0, 3.0, 5.0], 0.0, "neg gather");
        // out of bounds errors; index rank must match input rank
        let oob = Tensor::from_slice(&[3i64], &[1, 1]).unwrap();
        assert!(x.narrow(0, 0, 1).unwrap().gather(1, &oob).is_err());
        let flat = Tensor::from_slice(&[0i64, 1], &[2]).unwrap();
        assert!(x.gather(1, &flat).is_err());
        // backward scatters ones back to gathered positions
        let xg = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3])
            .unwrap()
            .requires_grad_(true);
        xg.gather(1, &idx)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        let grad = xg.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&grad, &[1.0, 0.0, 1.0, 0.0, 2.0, 0.0], 0.0, "gather grad");
    }

    #[test]
    fn scatter_add_accumulates_duplicates_and_validates() {
        let z = Tensor::from_slice(&[0.0, 0.0, 0.0, 0.0], &[2, 2]).unwrap();
        let idx = Tensor::from_slice(&[1i64, 0, 1, 1], &[2, 2]).unwrap();
        let src = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        // row 0: dst[1]+=1, dst[0]+=2 -> [2,1]; row 1: dst[1]+=3+4 -> [0,7]
        let got = z
            .scatter_add(1, &idx, &src)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&got, &[2.0, 1.0, 0.0, 7.0], 0.0, "accumulate");
        // negative indices wrap
        let neg = Tensor::from_slice(&[-1i64], &[1, 1]).unwrap();
        let one = Tensor::from_slice(&[5.0], &[1, 1]).unwrap();
        let gotn = z
            .narrow(0, 0, 1)
            .unwrap()
            .scatter_add(1, &neg, &one)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&gotn, &[0.0, 5.0], 0.0, "neg scatter");
        // OOB index and src/index shape mismatch error
        let oob = Tensor::from_slice(&[2i64], &[1, 1]).unwrap();
        assert!(
            z.narrow(0, 0, 1)
                .unwrap()
                .scatter_add(1, &oob, &one)
                .is_err()
        );
        let wrong = Tensor::from_slice(&[1.0, 2.0, 3.0], &[1, 3]).unwrap();
        assert!(
            z.narrow(0, 0, 1)
                .unwrap()
                .scatter_add(1, &neg, &wrong)
                .is_err()
        );
        // backward: grad flows to base unchanged, to src via gather
        let zb = Tensor::from_slice(&[0.0, 0.0, 0.0, 0.0], &[2, 2])
            .unwrap()
            .requires_grad_(true);
        let sb = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
            .unwrap()
            .requires_grad_(true);
        zb.scatter_add(1, &idx, &sb)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        let ga = zb.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&ga, &[1.0, 1.0, 1.0, 1.0], 0.0, "base grad");
        let gb = sb.grad().unwrap().to_vec::<f64>().unwrap();
        assert_close(&gb, &[1.0, 1.0, 1.0, 1.0], 0.0, "src grad");
    }

    #[test]
    fn narrow_select_slice_flip_roll_behave() {
        let x = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
        let n = x.narrow(1, 1, 2).unwrap().to_vec::<f64>().unwrap();
        assert_close(&n, &[1.0, 2.0, 4.0, 5.0], 0.0, "narrow");
        // overrun and past-the-end starts error; empty-at-end is fine
        assert!(x.narrow(1, 2, 2).is_err());
        assert!(x.narrow(1, 4, 0).is_err());
        assert_eq!(x.narrow(1, 3, 0).unwrap().shape(), &[2, 0]);
        let s = x.select(1, -1).unwrap().to_vec::<f64>().unwrap();
        assert_close(&s, &[2.0, 5.0], 0.0, "select");
        assert!(x.select(1, 3).is_err());
        assert!(x.select(1, -4).is_err());
        let f = x.flip(&[0]).unwrap().to_vec::<f64>().unwrap();
        assert_close(&f, &[3.0, 4.0, 5.0, 0.0, 1.0, 2.0], 0.0, "flip");
        assert!(x.flip(&[0, 0]).is_err());
        let r = x.roll(1, 1).unwrap().to_vec::<f64>().unwrap();
        assert_close(&r, &[2.0, 0.0, 1.0, 5.0, 3.0, 4.0], 0.0, "roll");
        let rn = x.roll(-4, 1).unwrap().to_vec::<f64>().unwrap();
        assert_close(&rn, &[1.0, 2.0, 0.0, 4.0, 5.0, 3.0], 0.0, "roll neg");
    }

    #[test]
    fn topk_unsorted_returns_the_winning_set() {
        let x = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0], &[8]).unwrap();
        for largest in [true, false] {
            let (values, indices) = x.topk(3, 0, largest, false).unwrap();
            let mut v = values.to_vec::<f64>().unwrap();
            let idx = indices.to_vec::<i64>().unwrap();
            // indices point at the returned values
            let src = x.to_vec::<f64>().unwrap();
            for (j, &one) in v.iter().enumerate() {
                assert_eq!(one, src[idx[j] as usize], "index consistency");
            }
            v.sort_by(|a, b| a.total_cmp(b));
            let want = if largest {
                vec![5.0, 6.0, 9.0]
            } else {
                vec![1.0, 1.0, 2.0]
            };
            assert_eq!(v, want, "winning set largest={largest}");
        }
        // k = 0 selects nothing; k = dim selects everything
        let (v0, i0) = x.topk(0, 0, true, false).unwrap();
        assert_eq!(v0.numel(), 0);
        assert_eq!(i0.numel(), 0);
        let (vd, _) = x.topk(8, 0, true, false).unwrap();
        let mut all = vd.to_vec::<f64>().unwrap();
        all.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(all, vec![1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0]);
    }

    #[test]
    fn maximum_minimum_nan_propagates_and_tie_grads_split() {
        // maximum/minimum propagate NaN from either side
        for (x, y) in [(f64::NAN, 1.0), (1.0, f64::NAN)] {
            let a = Tensor::from_slice(&[x], &[1]).unwrap();
            let b = Tensor::from_slice(&[y], &[1]).unwrap();
            assert!(a.maximum(&b).unwrap().item::<f64>().unwrap().is_nan());
            assert!(a.minimum(&b).unwrap().item::<f64>().unwrap().is_nan());
        }
        // ties split the gradient 0.5 / 0.5 (reference-verified)
        for is_max in [true, false] {
            let a = Tensor::from_slice(&[1.0], &[1])
                .unwrap()
                .requires_grad_(true);
            let b = Tensor::from_slice(&[1.0], &[1])
                .unwrap()
                .requires_grad_(true);
            let y = if is_max {
                a.maximum(&b).unwrap()
            } else {
                a.minimum(&b).unwrap()
            };
            y.sum().unwrap().backward().unwrap();
            assert_eq!(a.grad().unwrap().item::<f64>().unwrap(), 0.5);
            assert_eq!(b.grad().unwrap().item::<f64>().unwrap(), 0.5);
        }
        // strict winner still takes all the gradient
        let a = Tensor::from_slice(&[2.0], &[1])
            .unwrap()
            .requires_grad_(true);
        let b = Tensor::from_slice(&[1.0], &[1])
            .unwrap()
            .requires_grad_(true);
        a.maximum(&b).unwrap().sum().unwrap().backward().unwrap();
        assert_eq!(a.grad().unwrap().item::<f64>().unwrap(), 1.0);
        assert_eq!(b.grad().unwrap().item::<f64>().unwrap(), 0.0);
        let a = Tensor::from_slice(&[2.0], &[1])
            .unwrap()
            .requires_grad_(true);
        let b = Tensor::from_slice(&[1.0], &[1])
            .unwrap()
            .requires_grad_(true);
        a.minimum(&b).unwrap().sum().unwrap().backward().unwrap();
        assert_eq!(a.grad().unwrap().item::<f64>().unwrap(), 0.0);
        assert_eq!(b.grad().unwrap().item::<f64>().unwrap(), 1.0);
        // NaN inputs route full gradient to both sides (reference-verified)
        let a = Tensor::from_slice(&[f64::NAN], &[1])
            .unwrap()
            .requires_grad_(true);
        let b = Tensor::from_slice(&[1.0], &[1])
            .unwrap()
            .requires_grad_(true);
        a.maximum(&b).unwrap().sum().unwrap().backward().unwrap();
        assert_eq!(a.grad().unwrap().item::<f64>().unwrap(), 1.0);
        assert_eq!(b.grad().unwrap().item::<f64>().unwrap(), 1.0);
    }

    #[test]
    fn clamp_boundary_grads_are_zero() {
        // clamp, as in the reference library 2.15: no gradient at the bounds (2.13 passed it there)
        for (x0, want) in [(1.0, 0.0), (2.0, 0.0), (1.5, 1.0), (0.0, 0.0), (3.0, 0.0)] {
            let x = Tensor::from_slice(&[x0], &[1])
                .unwrap()
                .requires_grad_(true);
            x.clamp(1.0, 2.0)
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .unwrap();
            assert_eq!(x.grad().unwrap().item::<f64>().unwrap(), want, "x={x0}");
        }
        let x = Tensor::from_slice(&[0.0, 1.5, 3.0], &[3]).unwrap();
        let got = x.clamp(1.0, 2.0).unwrap().to_vec::<f64>().unwrap();
        assert_close(&got, &[1.0, 1.5, 2.0], 0.0, "clamp fwd");
    }

    #[test]
    fn pow_zero_base_matches_reference() {
        // (exponent, fwd, base-grad, exp-grad), all reference-verified
        for (e, fwd, gb, ge) in [
            (0.0, 1.0, 0.0, 0.0),
            (1.0, 0.0, 1.0, 0.0),
            (2.0, 0.0, 0.0, 0.0),
            (0.5, 0.0, f64::INFINITY, 0.0),
            (-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        ] {
            let base = Tensor::from_slice(&[0.0], &[1])
                .unwrap()
                .requires_grad_(true);
            let exp = Tensor::from_slice(&[e], &[1]).unwrap();
            let y = base.pow(&exp).unwrap();
            assert_eq!(y.item::<f64>().unwrap(), fwd, "pow(0,{e}) fwd");
            y.sum().unwrap().backward().unwrap();
            assert_eq!(
                base.grad().unwrap().item::<f64>().unwrap(),
                gb,
                "pow(0,{e}) gbase"
            );
            let base = Tensor::from_slice(&[0.0], &[1]).unwrap();
            let exp = Tensor::from_slice(&[e], &[1]).unwrap().requires_grad_(true);
            base.pow(&exp).unwrap().sum().unwrap().backward().unwrap();
            assert_eq!(
                exp.grad().unwrap().item::<f64>().unwrap(),
                ge,
                "pow(0,{e}) gexp"
            );
        }
        // scalar-exponent twin: 0^0 = 1 with zero gradient (reference-verified)
        let x = Tensor::from_slice(&[0.0], &[1])
            .unwrap()
            .requires_grad_(true);
        let y = x.powf(0.0).unwrap();
        assert_eq!(y.item::<f64>().unwrap(), 1.0);
        y.sum().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().item::<f64>().unwrap(), 0.0);
        // ordinary point still exact: d(x^2)/dx at 3 = 6
        let x = Tensor::from_slice(&[3.0], &[1])
            .unwrap()
            .requires_grad_(true);
        x.powf(2.0).unwrap().sum().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().item::<f64>().unwrap(), 6.0);
    }

    #[test]
    fn singular_unary_grads_match_reference() {
        // (op, fwd(0), grad(0)), all reference-verified
        for (name, make) in [
            ("sqrt", Tensor::sqrt as fn(&Tensor) -> Result<Tensor>),
            ("ln", Tensor::ln as fn(&Tensor) -> Result<Tensor>),
            ("recip", Tensor::recip as fn(&Tensor) -> Result<Tensor>),
            ("rsqrt", Tensor::rsqrt as fn(&Tensor) -> Result<Tensor>),
        ] {
            let x = Tensor::from_slice(&[0.0], &[1])
                .unwrap()
                .requires_grad_(true);
            let y = make(&x).unwrap();
            let (want_fwd, want_grad) = match name {
                "sqrt" => (0.0, f64::INFINITY),
                "ln" => (f64::NEG_INFINITY, f64::INFINITY),
                "recip" => (f64::INFINITY, f64::NEG_INFINITY),
                _ => (f64::INFINITY, f64::NEG_INFINITY),
            };
            assert_eq!(y.item::<f64>().unwrap(), want_fwd, "{name} fwd");
            y.sum().unwrap().backward().unwrap();
            assert_eq!(
                x.grad().unwrap().item::<f64>().unwrap(),
                want_grad,
                "{name} grad"
            );
        }
    }

    #[test]
    fn div_by_zero_matches_reference() {
        // the reference library: 1/0 = inf, d/da = inf, d/db = -inf
        let a = Tensor::from_slice(&[1.0], &[1])
            .unwrap()
            .requires_grad_(true);
        let b = Tensor::from_slice(&[0.0], &[1])
            .unwrap()
            .requires_grad_(true);
        let y = Tensor::div(&a, &b).unwrap();
        assert_eq!(y.item::<f64>().unwrap(), f64::INFINITY);
        y.sum().unwrap().backward().unwrap();
        assert_eq!(a.grad().unwrap().item::<f64>().unwrap(), f64::INFINITY);
        assert_eq!(b.grad().unwrap().item::<f64>().unwrap(), f64::NEG_INFINITY);
    }

    #[test]
    fn sign_nan_is_zero() {
        // sign(nan) = 0, and the CPU/GPU kernels already agree
        let x = Tensor::from_slice(&[f64::NAN, -2.0, 0.0, 3.0], &[4]).unwrap();
        let got = x.sign().unwrap().to_vec::<f64>().unwrap();
        assert_close(&got, &[0.0, -1.0, 0.0, 1.0], 0.0, "sign");
    }

    fn arange_f64(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64).collect()
    }

    #[test]
    fn conv2d_matches_reference_across_configs() {
        // multi-channel + bias, stride 1 (reference-verified)
        let x = Tensor::from_slice(&arange_f64(18), &[1, 2, 3, 3]).unwrap();
        let w = Tensor::from_slice(&arange_f64(16), &[2, 2, 2, 2]).unwrap();
        let b = Tensor::from_slice(&[1.0, -1.0], &[2]).unwrap();
        let y = x
            .conv2d(&w, Some(&b), (1, 1), (0, 0), (1, 1))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[269.0, 297.0, 353.0, 381.0, 683.0, 775.0, 959.0, 1051.0],
            1e-9,
            "c1",
        );
        // stride + padding + dilation (reference-verified)
        let x = Tensor::from_slice(&arange_f64(49), &[1, 1, 7, 7]).unwrap();
        let w = Tensor::from_slice(
            &(1..10).map(|i| i as f64).collect::<Vec<_>>(),
            &[1, 1, 3, 3],
        )
        .unwrap();
        let y = x
            .conv2d(&w, None, (2, 2), (1, 1), (2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                492.0, 734.0, 476.0, 930.0, 1344.0, 846.0, 524.0, 722.0, 428.0,
            ],
            1e-9,
            "c2",
        );
        // conv1d via the unsqueeze path (reference-verified)
        let x = Tensor::from_slice(&arange_f64(14), &[1, 2, 7]).unwrap();
        let w =
            Tensor::from_slice(&(1..13).map(|i| i as f64).collect::<Vec<_>>(), &[2, 2, 3]).unwrap();
        let b = Tensor::from_slice(&[0.5, -0.5], &[2]).unwrap();
        let y = x
            .conv1d(&w, Some(&b), 2, 1, 1)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[86.5, 151.5, 193.5, 130.5, 181.5, 348.5, 462.5, 345.5],
            1e-9,
            "c1d",
        );
    }

    #[test]
    fn conv2d_grouped_matches_reference_and_validates() {
        // groups = 2 (reference-verified)
        let x = Tensor::from_slice(&arange_f64(36), &[1, 4, 3, 3]).unwrap();
        let w = Tensor::from_slice(&arange_f64(32), &[4, 2, 2, 2]).unwrap();
        let y = x
            .conv2d_grouped(&w, None, (1, 1), (0, 0), (1, 1), 2)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                268.0, 296.0, 352.0, 380.0, 684.0, 776.0, 960.0, 1052.0, 3908.0, 4064.0, 4376.0,
                4532.0, 5476.0, 5696.0, 6136.0, 6356.0,
            ],
            1e-9,
            "grouped",
        );
        // depthwise (reference-verified)
        let x = Tensor::from_slice(&arange_f64(27), &[1, 3, 3, 3]).unwrap();
        let w = Tensor::from_slice(&arange_f64(12), &[3, 1, 2, 2]).unwrap();
        let y = x
            .conv2d_grouped(&w, None, (1, 1), (0, 0), (1, 1), 3)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                19.0, 25.0, 37.0, 43.0, 249.0, 271.0, 315.0, 337.0, 767.0, 805.0, 881.0, 919.0,
            ],
            1e-9,
            "depthwise",
        );
        // validation: zero groups, non-divisible channels, full-Cin weight under groups
        assert!(
            x.conv2d_grouped(&w, None, (1, 1), (0, 0), (1, 1), 0)
                .is_err()
        );
        let x4 = Tensor::from_slice(&arange_f64(36), &[1, 4, 3, 3]).unwrap();
        assert!(
            x4.conv2d_grouped(&w, None, (1, 1), (0, 0), (1, 1), 3)
                .is_err()
        );
        let w_full = Tensor::from_slice(&arange_f64(64), &[4, 4, 2, 2]).unwrap();
        assert!(
            x4.conv2d_grouped(&w_full, None, (1, 1), (0, 0), (1, 1), 2)
                .is_err()
        );
    }

    #[test]
    fn conv_transpose2d_matches_reference() {
        let x5 = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let w5 = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2]).unwrap();
        // stride 1 (reference-verified)
        let y = x5
            .conv_transpose2d(&w5, None, (1, 1), (0, 0), (0, 0), (1, 1))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[1.0, 2.0, 0.0, 3.0, 5.0, 2.0, 0.0, 3.0, 4.0],
            1e-9,
            "t1",
        );
        // output_padding appends zero rows/cols (reference-verified)
        let y = x5
            .conv_transpose2d(&w5, None, (2, 2), (0, 0), (1, 1), (1, 1))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 0.0, 0.0,
                3.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            1e-9,
            "t2",
        );
        // stride + padding (reference-verified)
        let x7 = Tensor::from_slice(&arange_f64(9), &[1, 1, 3, 3]).unwrap();
        let w7 = Tensor::from_slice(&arange_f64(9), &[1, 1, 3, 3]).unwrap();
        let y = x7
            .conv_transpose2d(&w7, None, (2, 2), (1, 1), (0, 0), (1, 1))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                0.0, 3.0, 4.0, 11.0, 8.0, 3.0, 12.0, 11.0, 28.0, 19.0, 12.0, 27.0, 16.0, 35.0,
                20.0, 27.0, 60.0, 35.0, 76.0, 43.0, 24.0, 51.0, 28.0, 59.0, 32.0,
            ],
            1e-9,
            "t3",
        );
        // output_padding with stride 1 needs dilation headroom in the reference library (reference-verified)
        let y = x5
            .conv_transpose2d(&w5, None, (1, 1), (0, 0), (1, 1), (2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0,
                0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            1e-9,
            "t4",
        );
        let y = x5
            .conv_transpose2d(&w5, None, (2, 2), (0, 0), (1, 1), (2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 5.0, 0.0,
                2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
            1e-9,
            "t5",
        );
        // the reference library: output_padding must be smaller than stride or dilation (per dim)
        let err = x5
            .conv_transpose2d(&w5, None, (2, 2), (0, 0), (2, 2), (1, 1))
            .unwrap_err();
        assert!(format!("{err:?}").contains("output_padding"), "{err:?}");
        assert!(
            x5.conv_transpose2d(&w5, None, (0, 1), (0, 0), (0, 0), (1, 1))
                .is_err()
        );
        assert!(
            x5.conv_transpose2d(&w5, None, (1, 1), (0, 0), (0, 0), (0, 1))
                .is_err()
        );
    }

    #[test]
    fn unfold2d_matches_reference_and_fold_roundtrips() {
        // im2col column layout equals unfold (reference-verified)
        let x = Tensor::from_slice(&arange_f64(9), &[1, 1, 3, 3]).unwrap();
        let y = x.unfold2d((2, 2), (1, 1), (0, 0), (1, 1)).unwrap();
        assert_eq!(y.shape(), &[1, 4, 4]);
        assert_close(
            &y.to_vec::<f64>().unwrap(),
            &[
                0.0, 1.0, 3.0, 4.0, 1.0, 2.0, 4.0, 5.0, 3.0, 4.0, 6.0, 7.0, 4.0, 5.0, 7.0, 8.0,
            ],
            1e-9,
            "unfold",
        );
        // 1x1 fold∘unfold is the identity; overlapping folds accumulate
        let x = Tensor::from_slice(&arange_f64(6), &[1, 2, 1, 3]).unwrap();
        let rt = x
            .unfold2d((1, 1), (1, 1), (0, 0), (1, 1))
            .unwrap()
            .fold2d((1, 3), (1, 1), (1, 1), (0, 0), (1, 1))
            .unwrap();
        assert_close(
            &rt.to_vec::<f64>().unwrap(),
            &arange_f64(6),
            1e-9,
            "roundtrip",
        );
        let ones = Tensor::from_slice(&[1.0f64; 16], &[1, 4, 4]).unwrap();
        let acc = ones
            .fold2d((3, 3), (2, 2), (1, 1), (0, 0), (1, 1))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &acc,
            &[1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0],
            1e-9,
            "overlap",
        );
    }

    #[test]
    fn max_pool2d_excludes_padding_and_validates() {
        // padding must not win over all-negative windows (reference-verified: -5s)
        let x = Tensor::from_slice(&[-5.0f64; 9], &[1, 1, 3, 3]).unwrap();
        let y = x
            .max_pool2d((2, 2), (2, 2), (1, 1))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[-5.0, -5.0, -5.0, -5.0], 1e-9, "negpad");
        // integer inputs exclude padding too (fill saturates to dtype minimum)
        let xi = Tensor::from_slice(&[-5i64; 9], &[1, 1, 3, 3]).unwrap();
        let yi = xi
            .max_pool2d((2, 2), (2, 2), (1, 1))
            .unwrap()
            .to_vec::<i64>()
            .unwrap();
        assert_eq!(yi, vec![-5, -5, -5, -5]);
        // the reference library rejects padding beyond half the kernel (both poolings)
        let z = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        assert!(z.max_pool2d((1, 1), (1, 1), (2, 2)).is_err());
        assert!(z.avg_pool2d((1, 1), (1, 1), (2, 2)).is_err());
        // ...while pad == kernel/2 stays legal
        assert!(z.max_pool2d((2, 2), (1, 1), (1, 1)).is_ok());
        assert!(z.avg_pool2d((2, 2), (1, 1), (1, 1)).is_ok());
    }

    #[test]
    fn avg_pool2d_matches_reference_padding() {
        // count_include_pad=True semantics (reference-verified)
        let x = Tensor::from_slice(&[1.0f64; 9], &[1, 1, 3, 3]).unwrap();
        let y = x
            .avg_pool2d((2, 2), (1, 1), (1, 1))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                0.25, 0.5, 0.5, 0.25, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.25, 0.5, 0.5, 0.25,
            ],
            1e-9,
            "avgpad",
        );
    }

    #[test]
    fn upsample_nearest2d_matches_reference_indices() {
        // floor(o*h/oh) index convention (all reference-verified)
        for (h, oh, want) in [
            (2, 3, vec![0.0, 0.0, 1.0]),
            (3, 2, vec![0.0, 1.0]),
            (2, 4, vec![0.0, 0.0, 1.0, 1.0]),
            (4, 2, vec![0.0, 2.0]),
            (3, 5, vec![0.0, 0.0, 1.0, 1.0, 2.0]),
        ] {
            let x =
                Tensor::from_slice(&(0..h).map(|i| i as f64).collect::<Vec<_>>(), &[1, 1, h, 1])
                    .unwrap();
            let y = x
                .upsample_nearest2d((oh, 1))
                .unwrap()
                .to_vec::<f64>()
                .unwrap();
            assert_close(&y, &want, 0.0, &format!("nearest {h}->{oh}"));
        }
    }

    #[test]
    fn upsample_bilinear2d_matches_reference() {
        // both align_corners modes (reference-verified)
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let y = x
            .upsample_bilinear2d((4, 4), false)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                1.0, 1.25, 1.75, 2.0, 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3.0, 3.25, 3.75,
                4.0,
            ],
            1e-9,
            "nocorner",
        );
        let y = x
            .upsample_bilinear2d((4, 4), true)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[
                1.0,
                1.3333333333333335,
                1.6666666666666665,
                2.0,
                1.6666666666666667,
                2.0,
                2.333333333333333,
                2.666666666666667,
                2.333333333333333,
                2.666666666666667,
                3.0,
                3.333333333333333,
                3.0,
                3.3333333333333335,
                3.6666666666666665,
                4.0,
            ],
            1e-9,
            "corner",
        );
    }

    #[test]
    fn adaptive_pool_matches_reference() {
        // even and uneven (overlapping) windows, avg and max (reference-verified)
        let x = Tensor::from_slice(&arange_f64(16), &[1, 1, 4, 4]).unwrap();
        let y = x
            .adaptive_avg_pool2d((2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[2.5, 4.5, 10.5, 12.5], 1e-9, "adapt44");
        let x3 = Tensor::from_slice(&arange_f64(9), &[1, 1, 3, 3]).unwrap();
        let y = x3
            .adaptive_avg_pool2d((2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[2.0, 3.0, 5.0, 6.0], 1e-9, "adapt32");
        let y = x3
            .adaptive_max_pool2d((2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[4.0, 5.0, 7.0, 8.0], 1e-9, "adaptmax32");
    }

    #[test]
    fn lp_pool_matches_hand_values() {
        // (3^2 + 4^2)^(1/2) = 5; p=inf reduces to max|x|
        let x = Tensor::from_slice(&[3.0, 4.0], &[1, 1, 2]).unwrap();
        let y = x.lp_pool1d(2.0, 2, 2).unwrap().to_vec::<f64>().unwrap();
        assert_close(&y, &[5.0], 1e-9, "lp1d");
        let x = Tensor::from_slice(&[3.0, -4.0, 1.0, 2.0], &[1, 1, 2, 2]).unwrap();
        let y = x
            .lp_pool2d(2.0, (2, 2), (2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[(9.0 + 16.0 + 1.0 + 4.0f64).sqrt()], 1e-9, "lp2d");
        let y = x
            .lp_pool2d(f64::INFINITY, (2, 2), (2, 2))
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[4.0], 1e-9, "lpinf");
    }

    #[test]
    fn matmul_1d_vectors_match_reference() {
        // vector-vector contracts to a scalar (reference-verified: 3.0)
        let a = Tensor::from_slice(&[1.0, 1.0, 1.0], &[3]).unwrap();
        let b = Tensor::from_slice(&[1.0, 1.0, 1.0], &[3]).unwrap();
        assert_eq!(a.matmul(&b).unwrap().item::<f64>().unwrap(), 3.0);
        // matrix-vector and vector-matrix (reference-verified)
        let m = Tensor::from_slice(&[1.0f64; 6], &[2, 3]).unwrap();
        let v = Tensor::from_slice(&[1.0, 1.0, 1.0], &[3]).unwrap();
        assert_close(
            &m.matmul(&v).unwrap().to_vec::<f64>().unwrap(),
            &[3.0, 3.0],
            0.0,
            "mv",
        );
        let w = Tensor::from_slice(&[1.0f64; 6], &[3, 2]).unwrap();
        assert_close(
            &v.matmul(&w).unwrap().to_vec::<f64>().unwrap(),
            &[3.0, 3.0],
            0.0,
            "vm",
        );
        // batched partners broadcast against the vector side
        let mb = Tensor::from_slice(&[1.0f64; 12], &[2, 2, 3]).unwrap();
        assert_close(
            &mb.matmul(&v).unwrap().to_vec::<f64>().unwrap(),
            &[3.0; 4],
            0.0,
            "bmv",
        );
        let wb = Tensor::from_slice(&[1.0f64; 12], &[2, 3, 2]).unwrap();
        assert_close(
            &v.matmul(&wb).unwrap().to_vec::<f64>().unwrap(),
            &[3.0; 4],
            0.0,
            "vbm",
        );
        // gradients flow through the vector views
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        let y = Tensor::from_slice(&[4.0, 5.0, 6.0], &[3])
            .unwrap()
            .requires_grad_(true);
        x.matmul(&y).unwrap().backward().unwrap();
        assert_close(
            &x.grad().unwrap().to_vec::<f64>().unwrap(),
            &[4.0, 5.0, 6.0],
            0.0,
            "vv-ga",
        );
        assert_close(
            &y.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 2.0, 3.0],
            0.0,
            "vv-gb",
        );
        let mo = Tensor::from_slice(&[1.0f64; 6], &[2, 3]).unwrap();
        let vo = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3])
            .unwrap()
            .requires_grad_(true);
        mo.matmul(&vo).unwrap().sum().unwrap().backward().unwrap();
        assert_close(
            &vo.grad().unwrap().to_vec::<f64>().unwrap(),
            &[2.0, 2.0, 2.0],
            0.0,
            "mv-g",
        );
    }

    #[test]
    fn matmul_broadcast_and_empty_edges() {
        // unbatched partners broadcast across batch dims (reference behaviour)
        let a = Tensor::from_slice(&[1.0f64; 24], &[2, 3, 4]).unwrap();
        let b = Tensor::from_slice(&[1.0f64; 20], &[4, 5]).unwrap();
        let y = a.matmul(&b).unwrap();
        assert_eq!(y.shape(), &[2, 3, 5]);
        assert_close(&y.to_vec::<f64>().unwrap(), &[4.0; 30], 0.0, "bcast-r");
        let c = Tensor::from_slice(&[1.0f64; 20], &[4, 5]).unwrap();
        let d = Tensor::from_slice(&[1.0f64; 60], &[2, 5, 6]).unwrap();
        let y = c.matmul(&d).unwrap();
        assert_eq!(y.shape(), &[2, 4, 6]);
        assert_close(&y.to_vec::<f64>().unwrap(), &[5.0; 48], 0.0, "bcast-l");
        // empty contractions are zeros, empty batches stay empty
        let e1 = Tensor::from_slice(&[] as &[f64], &[2, 0]).unwrap();
        let e2 = Tensor::from_slice(&[] as &[f64], &[0, 3]).unwrap();
        let y = e1.matmul(&e2).unwrap();
        assert_eq!(y.shape(), &[2, 3]);
        assert_close(&y.to_vec::<f64>().unwrap(), &[0.0; 6], 0.0, "empty-k");
        let e3 = Tensor::from_slice(&[] as &[f64], &[0, 3]).unwrap();
        let e4 = Tensor::from_slice(&[1.0f64; 6], &[3, 2]).unwrap();
        assert_eq!(e3.matmul(&e4).unwrap().shape(), &[0, 2]);
    }

    #[test]
    fn einsum_values_match_reference() {
        // batched matmul, trace, diagonal, transpose, outer (hand-exact, f64)
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]).unwrap();
        let b = Tensor::from_slice(&[5.0, 6.0, 7.0, 8.0], &[1, 2, 2]).unwrap();
        let y = Tensor::einsum("bik,bkj->bij", &[&a, &b])
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[19.0, 22.0, 43.0, 50.0], 0.0, "bmm");
        let m = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert_eq!(
            Tensor::einsum("ii->", &[&m])
                .unwrap()
                .item::<f64>()
                .unwrap(),
            5.0
        );
        assert_close(
            &Tensor::einsum("ii->i", &[&m])
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[1.0, 4.0],
            0.0,
            "diag",
        );
        assert_close(
            &Tensor::einsum("ij->ji", &[&m])
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[1.0, 3.0, 2.0, 4.0],
            0.0,
            "trans",
        );
        let u = Tensor::from_slice(&[1.0, 2.0], &[2]).unwrap();
        let v = Tensor::from_slice(&[3.0, 4.0], &[2]).unwrap();
        assert_close(
            &Tensor::einsum("a,b->ab", &[&u, &v])
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[3.0, 4.0, 6.0, 8.0],
            0.0,
            "outer",
        );
        // 3-operand forward (reference-verified)
        let x = Tensor::from_slice(&arange_f64(6), &[2, 3]).unwrap();
        let w = Tensor::from_slice(&arange_f64(12), &[3, 4]).unwrap();
        let z = Tensor::from_slice(&arange_f64(8), &[2, 4]).unwrap();
        let y = Tensor::einsum("bn,nm,bm->b", &[&x, &w, &z])
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&y, &[162.0, 1688.0], 1e-9, "3op");
        // implicit outputs: 'ij' is the identity, 'ii' is the trace (reference behaviour)
        assert_close(
            &Tensor::einsum("ij", &[&m])
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            &[1.0, 2.0, 3.0, 4.0],
            0.0,
            "impl-id",
        );
        assert_eq!(
            Tensor::einsum("ii", &[&m]).unwrap().item::<f64>().unwrap(),
            5.0
        );
    }

    #[test]
    fn einsum_diagonal_pair_backward_matches_reference() {
        // 'ii,ij->ij': the diagonal operand gets gradient on the diagonal only
        // (reference-verified values and grads).
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
            .unwrap()
            .requires_grad_(true);
        let b = Tensor::from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2])
            .unwrap()
            .requires_grad_(true);
        let y = Tensor::einsum("ii,ij->ij", &[&a, &b]).unwrap();
        assert_close(
            &y.to_vec::<f64>().unwrap(),
            &[5.0, 6.0, 28.0, 32.0],
            0.0,
            "fwd",
        );
        y.sum().unwrap().backward().unwrap();
        assert_close(
            &a.grad().unwrap().to_vec::<f64>().unwrap(),
            &[11.0, 0.0, 0.0, 15.0],
            1e-9,
            "ga",
        );
        assert_close(
            &b.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 1.0, 4.0, 4.0],
            1e-9,
            "gb",
        );
    }

    #[test]
    fn einsum_validation_and_3op_backward() {
        let m = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert!(Tensor::einsum("ij,jk->ik", &[&m]).is_err());
        assert!(Tensor::einsum("ij->ik", &[&m]).is_err());
        assert!(Tensor::einsum("ij->ii", &[&m]).is_err());
        let v = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]).unwrap();
        assert!(Tensor::einsum("ij,jk->ik", &[&m, &v]).is_err());
        // 3 operands: forward and backward both work
        let x = Tensor::from_slice(&arange_f64(6), &[2, 3])
            .unwrap()
            .requires_grad_(true);
        let w = Tensor::from_slice(&arange_f64(12), &[3, 4])
            .unwrap()
            .requires_grad_(true);
        let z = Tensor::from_slice(&arange_f64(8), &[2, 4])
            .unwrap()
            .requires_grad_(true);
        let y = Tensor::einsum("bn,nm,bm->b", &[&x, &w, &z]).unwrap();
        y.sum().unwrap().backward().unwrap();
        // d/dx[b,n] = sum_m w[n,m] z[b,m]; for b=0, n=0: 0*0 + 1*1 + 2*2 + 3*3
        assert_eq!(x.grad().unwrap().to_vec::<f64>().unwrap()[0], 14.0);
    }

    #[test]
    fn split_chunk_unbind_empty_dims() {
        // the reference library: split of an empty dim yields ONE empty view ...
        let e = Tensor::from_slice(&[] as &[f64], &[0]).unwrap();
        let parts = e.split(2, 0).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].shape(), &[0]);
        // ... chunk yields `chunks` empty views ...
        let parts = e.chunk(3, 0).unwrap();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|t| t.shape() == [0]));
        // ... and unbind yields none at all.
        let e2 = Tensor::from_slice(&[] as &[f64], &[0, 3]).unwrap();
        assert!(e2.unbind(0).unwrap().is_empty());
        // uneven tails: split(7 by 3) -> [3,3,1], chunk(5 by 3) -> [2,2,1]
        let s = Tensor::from_slice(&arange_f64(7), &[7]).unwrap();
        let lens: Vec<usize> = s
            .split(3, 0)
            .unwrap()
            .iter()
            .map(|t| t.shape()[0])
            .collect();
        assert_eq!(lens, vec![3, 3, 1]);
        let c = Tensor::from_slice(&arange_f64(5), &[5]).unwrap();
        let lens: Vec<usize> = c
            .chunk(3, 0)
            .unwrap()
            .iter()
            .map(|t| t.shape()[0])
            .collect();
        assert_eq!(lens, vec![2, 2, 1]);
        assert!(s.split(0, 0).is_err());
        assert!(s.chunk(0, 0).is_err());
    }

    #[test]
    fn pad_modes_dtypes_and_backward() {
        // constant pad values incl. nonzero (hand-exact)
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let y = x
            .pad(&[(1, 0), (0, 1)], 9.0)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &y,
            &[9.0, 9.0, 9.0, 1.0, 2.0, 9.0, 3.0, 4.0, 9.0],
            0.0,
            "pad",
        );
        // bool pads with cast constants (reference-verified)
        let b = Tensor::from_slice(&[true, false], &[2]).unwrap();
        assert_eq!(
            b.pad(&[(1, 1)], 1.0).unwrap().to_vec::<bool>().unwrap(),
            vec![true, true, false, true]
        );
        assert_eq!(
            b.pad(&[(1, 1)], 0.0).unwrap().to_vec::<bool>().unwrap(),
            vec![false, true, false, false]
        );
        // backward reaches the data region only
        let xg = Tensor::from_slice(&[1.0, 2.0], &[2])
            .unwrap()
            .requires_grad_(true);
        xg.pad(&[(2, 1)], 5.0)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &xg.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 1.0],
            0.0,
            "pad-g",
        );
        assert!(x.pad(&[(1, 1)], 0.0).is_err());
    }

    #[test]
    fn diagonal_offsets_and_backward() {
        // main/super/sub diagonals (reference-verified)
        let m = Tensor::from_slice(&arange_f64(12), &[3, 4]).unwrap();
        assert_close(
            &m.diagonal(0, 0, 1).unwrap().to_vec::<f64>().unwrap(),
            &[0.0, 5.0, 10.0],
            0.0,
            "d0",
        );
        assert_close(
            &m.diagonal(1, 0, 1).unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 6.0, 11.0],
            0.0,
            "d1",
        );
        assert_close(
            &m.diagonal(-1, 0, 1).unwrap().to_vec::<f64>().unwrap(),
            &[4.0, 9.0],
            0.0,
            "dm1",
        );
        // gradient scatters back onto the diagonal only
        let mg = Tensor::from_slice(&arange_f64(12), &[3, 4])
            .unwrap()
            .requires_grad_(true);
        mg.diagonal(0, 0, 1)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(
            &mg.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            0.0,
            "diag-g",
        );
    }

    #[test]
    fn repeat_interleave_and_diag_embed() {
        let v = Tensor::from_slice(&[1.0, 2.0], &[2]).unwrap();
        assert_close(
            &v.repeat_interleave(3, 0).unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            0.0,
            "ri",
        );
        assert_eq!(v.repeat_interleave(0, 0).unwrap().shape(), &[0]);
        let d = Tensor::from_slice(&[5.0, 7.0], &[2]).unwrap();
        assert_close(
            &d.diag_embed().unwrap().to_vec::<f64>().unwrap(),
            &[5.0, 0.0, 0.0, 7.0],
            0.0,
            "dembed",
        );
        let dg = Tensor::from_slice(&[5.0, 7.0], &[2])
            .unwrap()
            .requires_grad_(true);
        dg.diag_embed().unwrap().sum().unwrap().backward().unwrap();
        assert_close(
            &dg.grad().unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 1.0],
            0.0,
            "dembed-g",
        );
        // batched like diag_embed: [2, 2] -> [2, 2, 2]
        assert_eq!(d.diag_embed().unwrap().diag_embed().unwrap().shape(), [2, 2, 2]);
    }

    #[test]
    fn comparisons_nan_bool_broadcast_match_reference() {
        // NaN is unordered: only `ne` holds (reference-verified)
        let n = f64::NAN;
        let a = Tensor::from_slice(&[n, 1.0, f64::INFINITY], &[3]).unwrap();
        let b = Tensor::from_slice(&[n, 1.0, f64::INFINITY], &[3]).unwrap();
        let v = |t: Tensor| t.to_vec::<bool>().unwrap();
        assert_eq!(v(a.eq_tensor(&b).unwrap()), vec![false, true, true]);
        assert_eq!(v(a.ne_tensor(&b).unwrap()), vec![true, false, false]);
        assert_eq!(v(a.lt(&b).unwrap()), vec![false, false, false]);
        assert_eq!(v(a.le(&b).unwrap()), vec![false, true, true]);
        assert_eq!(v(a.gt(&b).unwrap()), vec![false, false, false]);
        assert_eq!(v(a.ge(&b).unwrap()), vec![false, true, true]);
        // bool operands + singleton broadcast (reference-verified)
        let t = Tensor::from_slice(&[true, false], &[2]).unwrap();
        let u = Tensor::from_slice(&[true, true], &[2]).unwrap();
        assert_eq!(v(t.eq_tensor(&u).unwrap()), vec![true, false]);
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let y = Tensor::from_slice(&[2.0], &[1]).unwrap();
        assert_eq!(v(x.lt(&y).unwrap()), vec![true, false, false]);
        // mixed dtypes fail closed (the reference library promotes: deliberate, matches binary_op)
        let i = Tensor::from_slice(&[1i64], &[1]).unwrap();
        let f = Tensor::from_slice(&[1.0], &[1]).unwrap();
        assert!(i.eq_tensor(&f).is_err());
    }

    #[test]
    fn comparisons_i64_exact_beyond_2pow53() {
        // f64 rounding must not leak into integer equality (reference-verified)
        let big = 2i64.pow(53);
        let a = Tensor::from_slice(&[big, big + 1], &[2]).unwrap();
        let b = Tensor::from_slice(&[big + 1, big + 1], &[2]).unwrap();
        let v = |t: Tensor| t.to_vec::<bool>().unwrap();
        assert_eq!(v(a.eq_tensor(&b).unwrap()), vec![false, true]);
        assert_eq!(v(a.ne_tensor(&b).unwrap()), vec![true, false]);
        assert_eq!(v(a.lt(&b).unwrap()), vec![true, false]);
        assert_eq!(v(a.ge(&b).unwrap()), vec![false, true]);
    }

    #[test]
    fn logical_not_matches_reference() {
        // nonzero (incl. NaN) -> false, zero (incl. -0.0) -> true (reference-verified)
        let f = Tensor::from_slice(&[0.0, 2.0, f64::NAN, -0.0], &[4]).unwrap();
        assert_eq!(
            f.logical_not().unwrap().to_vec::<bool>().unwrap(),
            vec![true, false, false, true]
        );
        let i = Tensor::from_slice(&[0i32, 3, -2], &[3]).unwrap();
        assert_eq!(
            i.logical_not().unwrap().to_vec::<bool>().unwrap(),
            vec![true, false, false]
        );
        let b = Tensor::from_slice(&[true, false], &[2]).unwrap();
        assert_eq!(
            b.logical_not().unwrap().to_vec::<bool>().unwrap(),
            vec![false, true]
        );
    }

    #[test]
    fn allclose_inf_broadcast_and_errors_match_reference() {
        // same-signed inf is close, NaN is not (equal_nan=false, reference-verified)
        let inf = Tensor::from_slice(&[f64::INFINITY], &[1]).unwrap();
        let ninf = Tensor::from_slice(&[f64::NEG_INFINITY], &[1]).unwrap();
        let nan = Tensor::from_slice(&[f64::NAN], &[1]).unwrap();
        assert!(inf.allclose(&inf, 1e-5, 1e-8).unwrap());
        assert!(ninf.allclose(&ninf, 1e-5, 1e-8).unwrap());
        assert!(!inf.allclose(&ninf, 1e-5, 1e-8).unwrap());
        assert!(!nan.allclose(&nan, 1e-5, 1e-8).unwrap());
        // singleton dims broadcast; incompatible shapes error raises
        let z3 = Tensor::from_slice(&[0.0, 0.0, 0.0], &[3]).unwrap();
        let z1 = Tensor::from_slice(&[0.0], &[1]).unwrap();
        let z2 = Tensor::from_slice(&[0.0, 0.0], &[2]).unwrap();
        assert!(z3.allclose(&z1, 1e-5, 1e-8).unwrap());
        assert!(z3.allclose(&z2, 1e-5, 1e-8).is_err());
        // cross-dtype and empty keep working
        let f32t = Tensor::from_slice(&[1.0f32], &[1]).unwrap();
        let f64t = Tensor::from_slice(&[1.0], &[1]).unwrap();
        assert!(f32t.allclose(&f64t, 1e-5, 1e-8).unwrap());
        let e = Tensor::from_slice(&[] as &[f64], &[0]).unwrap();
        assert!(e.allclose(&e, 1e-5, 1e-8).unwrap());
    }

    #[test]
    fn bitwise_int_bool_and_broadcast_match_reference() {
        // u8 nibble patterns (reference-verified)
        let a = Tensor::from_slice(&[12u8, 10, 0], &[3]).unwrap();
        let b = Tensor::from_slice(&[10u8, 6, 255], &[3]).unwrap();
        assert_eq!(
            a.bitwise_and(&b).unwrap().to_vec::<u8>().unwrap(),
            vec![8, 2, 0]
        );
        assert_eq!(
            a.bitwise_or(&b).unwrap().to_vec::<u8>().unwrap(),
            vec![14, 14, 255]
        );
        assert_eq!(
            a.bitwise_xor(&b).unwrap().to_vec::<u8>().unwrap(),
            vec![6, 12, 255]
        );
        assert_eq!(
            a.bitwise_not().unwrap().to_vec::<u8>().unwrap(),
            vec![243, 245, 255]
        );
        // i32 two's-complement negatives (reference-verified)
        let x = Tensor::from_slice(&[-1i32, -8, 5], &[3]).unwrap();
        let y = Tensor::from_slice(&[5i32, 3, -3], &[3]).unwrap();
        assert_eq!(
            x.bitwise_and(&y).unwrap().to_vec::<i32>().unwrap(),
            vec![5, 0, 5]
        );
        assert_eq!(
            x.bitwise_or(&y).unwrap().to_vec::<i32>().unwrap(),
            vec![-1, -5, -3]
        );
        assert_eq!(
            x.bitwise_not().unwrap().to_vec::<i32>().unwrap(),
            vec![0, 7, -6]
        );
        // i64 beyond 2^53 stays bit-exact (no f64 roundtrip)
        let big = 2i64.pow(53);
        let p = Tensor::from_slice(&[big + 1], &[1]).unwrap();
        let q = Tensor::from_slice(&[big + 3], &[1]).unwrap();
        assert_eq!(
            p.bitwise_and(&q).unwrap().to_vec::<i64>().unwrap(),
            vec![big + 1]
        );
        // bool operands + singleton broadcast (reference-verified)
        let t = Tensor::from_slice(&[true, false, true], &[3]).unwrap();
        let u = Tensor::from_slice(&[true], &[1]).unwrap();
        assert_eq!(
            t.bitwise_and(&u).unwrap().to_vec::<bool>().unwrap(),
            vec![true, false, true]
        );
        assert_eq!(
            t.bitwise_not().unwrap().to_vec::<bool>().unwrap(),
            vec![false, true, false]
        );
        // floats rejected; mixed ints fail closed (the reference library promotes:
        // deliberate, matches binary_op/cmp_op)
        let f = Tensor::from_slice(&[1.0f32], &[1]).unwrap();
        assert!(f.bitwise_and(&f).is_err());
        assert!(f.bitwise_not().is_err());
        let i32t = Tensor::from_slice(&[1i32], &[1]).unwrap();
        let i64t = Tensor::from_slice(&[1i64], &[1]).unwrap();
        assert!(i32t.bitwise_and(&i64t).is_err());
    }

    #[test]
    fn index_ops_wrap_negatives_and_reject_mixed_dtypes() {
        // Deliberate divergence: negatives wrap (the reference library rejects them in these
        // four ops but wraps in take/advanced indexing; wrapping is pinned by
        // three sibling tests below). Still-OOB indices error either way.
        let v = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let neg = Tensor::from_slice(&[-1i64], &[1]).unwrap();
        let src = Tensor::from_slice(&[9.0], &[1]).unwrap();
        assert_eq!(
            v.index_select(0, &neg).unwrap().to_vec::<f64>().unwrap(),
            vec![3.0]
        );
        assert_eq!(
            v.index_add(0, &neg, &src).unwrap().to_vec::<f64>().unwrap(),
            vec![1.0, 2.0, 12.0]
        );
        let neg3 = Tensor::from_slice(&[-1i64, 0, 0], &[3]).unwrap();
        assert_eq!(
            v.gather(0, &neg3).unwrap().to_vec::<f64>().unwrap(),
            vec![3.0, 1.0, 1.0]
        );
        assert_eq!(
            v.scatter_add(0, &neg3, &v)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            vec![6.0, 2.0, 4.0]
        );
        let oob = Tensor::from_slice(&[-4i64], &[1]).unwrap();
        assert!(v.index_select(0, &oob).is_err());
        // mixed value dtypes fail closed (the reference library raises)
        let f = Tensor::from_slice(&[1.0], &[1]).unwrap();
        let i = Tensor::from_slice(&[1i64], &[1]).unwrap();
        let z = Tensor::from_slice(&[0i64], &[1]).unwrap();
        assert!(f.index_add(0, &z, &i).is_err());
        assert!(f.scatter_add(0, &z, &i).is_err());
        // duplicates accumulate; empty selection yields empty (reference-verified)
        let d = Tensor::from_slice(&[0.0, 0.0], &[2]).unwrap();
        let dup = Tensor::from_slice(&[1i64, 1, 0], &[3]).unwrap();
        let s3 = Tensor::from_slice(&[1.0, 2.0, 4.0], &[3]).unwrap();
        assert_eq!(
            d.index_add(0, &dup, &s3).unwrap().to_vec::<f64>().unwrap(),
            vec![4.0, 3.0]
        );
        let e = Tensor::from_slice(&[] as &[i64], &[0]).unwrap();
        assert_eq!(v.index_select(0, &e).unwrap().shape(), &[0]);
    }

    #[test]
    fn index_ops_are_exact_for_integers_like_reference() {
        // values beyond 2^53 survive selection exactly (no f64 roundtrip)
        let big = 2i64.pow(53);
        let v = Tensor::from_slice(&[big + 1, 5], &[2]).unwrap();
        let z = Tensor::from_slice(&[0i64], &[1]).unwrap();
        assert_eq!(
            v.index_select(0, &z).unwrap().to_vec::<i64>().unwrap(),
            vec![big + 1]
        );
        let g = Tensor::from_slice(&[0i64, 1], &[2]).unwrap();
        assert_eq!(
            v.gather(0, &g).unwrap().to_vec::<i64>().unwrap(),
            vec![big + 1, 5]
        );
        // integer add wraps (the reference library: 2^30 + 2^30 -> -2^31)
        let a = Tensor::from_slice(&[1073741824i32], &[1]).unwrap();
        let s = Tensor::from_slice(&[1073741824i32], &[1]).unwrap();
        assert_eq!(
            a.index_add(0, &z, &s).unwrap().to_vec::<i32>().unwrap(),
            vec![-2147483648]
        );
        assert_eq!(
            a.scatter_add(0, &z, &s).unwrap().to_vec::<i32>().unwrap(),
            vec![-2147483648]
        );
        // bool add is OR (the reference library truth table)
        for (x, y, want) in [
            (false, false, false),
            (false, true, true),
            (true, false, true),
            (true, true, true),
        ] {
            let xb = Tensor::from_slice(&[x], &[1]).unwrap();
            let yb = Tensor::from_slice(&[y], &[1]).unwrap();
            assert_eq!(
                xb.index_add(0, &z, &yb).unwrap().to_vec::<bool>().unwrap(),
                vec![want]
            );
            assert_eq!(
                xb.scatter_add(0, &z, &yb)
                    .unwrap()
                    .to_vec::<bool>()
                    .unwrap(),
                vec![want]
            );
        }
    }

    #[test]
    fn masked_fill_and_where_coerce_nonbool_masks_by_design() {
        // Deliberate divergence: the reference library errors on non-bool masks, oxideon reads
        // them with != 0 truthiness (documented on masked_fill).
        let v = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let m = Tensor::from_slice(&[1i64, 0, 0], &[3]).unwrap();
        assert_eq!(
            v.masked_fill(&m, 5.0).unwrap().to_vec::<f64>().unwrap(),
            vec![5.0, 2.0, 3.0]
        );
        let t = Tensor::from_slice(&[1.0, 2.0], &[2]).unwrap();
        let f = Tensor::from_slice(&[3.0, 4.0], &[2]).unwrap();
        let c = Tensor::from_slice(&[1i64, 0], &[2]).unwrap();
        assert_eq!(
            Tensor::where_cond(&c, &t, &f)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            vec![1.0, 4.0]
        );
    }

    #[test]
    fn logical_truthiness_match_reference() {
        // NaN is truthy (proved by or/xor); -0.0 is falsy (reference-verified)
        let f = Tensor::from_slice(&[0.0, 2.0, f64::NAN, -0.0], &[4]).unwrap();
        let t = Tensor::from_slice(&[true, true, false, true], &[4]).unwrap();
        let v = |x: Tensor| x.to_vec::<bool>().unwrap();
        assert_eq!(
            v(f.logical_and(&t).unwrap()),
            vec![false, true, false, false]
        );
        assert_eq!(v(f.logical_or(&t).unwrap()), vec![true, true, true, true]);
        assert_eq!(v(f.logical_xor(&t).unwrap()), vec![true, false, true, true]);
        // int operands (reference-verified)
        let i = Tensor::from_slice(&[0i32, 2], &[2]).unwrap();
        let z = Tensor::from_slice(&[0i32, 0], &[2]).unwrap();
        assert_eq!(v(i.logical_and(&z).unwrap()), vec![false, false]);
        assert_eq!(v(i.logical_or(&z).unwrap()), vec![false, true]);
        // mixed dtypes work (per-side truthiness needs no promotion)
        let g = Tensor::from_slice(&[1.0, 0.0], &[2]).unwrap();
        let h = Tensor::from_slice(&[1i64, 0], &[2]).unwrap();
        assert_eq!(v(g.logical_and(&h).unwrap()), vec![true, false]);
        assert_eq!(v(g.logical_or(&h).unwrap()), vec![true, false]);
    }

    #[test]
    fn is_predicates_match_reference() {
        // float NaN/inf/finite (reference-verified, incl. -inf)
        let f = Tensor::from_slice(&[1.0, f64::NAN, f64::INFINITY], &[3]).unwrap();
        let v = |x: Tensor| x.to_vec::<bool>().unwrap();
        assert_eq!(v(f.isnan().unwrap()), vec![false, true, false]);
        assert_eq!(v(f.isinf().unwrap()), vec![false, false, true]);
        assert_eq!(v(f.isfinite().unwrap()), vec![true, false, false]);
        let n = Tensor::from_slice(&[f32::NEG_INFINITY], &[1]).unwrap();
        assert_eq!(v(n.isinf().unwrap()), vec![true]);
        assert_eq!(v(n.isfinite().unwrap()), vec![false]);
        // integers/bools: never NaN/inf, always finite (reference-verified)
        let i = Tensor::from_slice(&[1i32, 0], &[2]).unwrap();
        assert_eq!(v(i.isnan().unwrap()), vec![false, false]);
        assert_eq!(v(i.isinf().unwrap()), vec![false, false]);
        assert_eq!(v(i.isfinite().unwrap()), vec![true, true]);
        let b = Tensor::from_slice(&[true, false], &[2]).unwrap();
        assert_eq!(v(b.isfinite().unwrap()), vec![true, true]);
    }
}

