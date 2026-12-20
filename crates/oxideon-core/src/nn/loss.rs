//! Differentiable loss functions and similarity metrics:
//! - Regression: [`mse_loss`], [`l1_loss`], [`huber_loss`]
//! - Classification: [`nll_loss`], [`cross_entropy`], [`cross_entropy_with_smoothing`],
//!   [`binary_cross_entropy_with_logits`], [`focal_loss`]
//! - Divergence & Metric Learning: [`kl_div_loss`], [`cosine_similarity`],
//!   [`cosine_embedding_loss`], [`triplet_margin_loss`], [`info_nce_loss`]

use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// Sum over two equal-length slices of `f(a_i, b_i)`, in parallel blocks above 32K elements.
fn pair_total<T: Copy + Send + Sync>(a: &[T], b: &[T], f: impl Fn(T, T) -> f64 + Sync) -> f64 {
    let part = |(x, y): (&[T], &[T])| x.iter().zip(y).map(|(&p, &q)| f(p, q)).sum::<f64>();
    #[cfg(feature = "rayon")]
    if a.len() >= 1 << 15 {
        use rayon::prelude::*;
        return a.par_chunks(1 << 14).zip(b.par_chunks(1 << 14)).map(part).sum();
    }
    part((a, b))
}

/// Mean squared error: `mean((pred - target)^2)`.
pub fn mse_loss(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
    if let Some(t) = diff_mean_host(pred, target, true)? {
        return Ok(t);
    }
    pred.sub(target)?.square()?.mean()
}

/// Mean squared (or, with `square` false, absolute) error of two same-shape contiguous f32 / f64 host tensors in one pass (the difference in the input width as the
/// composite computes it, squared and summed in f64; the composite ran a subtraction, a square and a mean over full-size temporaries).
/// The backward is `2 g (pred - target) / n` (`g sign(pred - target) / n` for the absolute error), minus that for the target.
fn diff_mean_host(pred: &Tensor, target: &Tensor, square: bool) -> Result<Option<Tensor>> {
    use crate::backend::CpuStorage;
    use crate::dtype::DType;
    let n = pred.numel();
    if !pred.device().is_cpu()
        || !target.device().is_cpu()
        || pred.shape() != target.shape()
        || pred.dtype() != target.dtype()
        || !matches!(pred.dtype(), DType::F32 | DType::F64)
        || n == 0
    {
        return Ok(None);
    }
    let sum = {
        let (ga, gb) = (pred.storage().cpu_ref()?, target.storage().cpu_ref()?);
        match (&*ga, &*gb) {
            (CpuStorage::F32(a), CpuStorage::F32(b)) => {
                let (Some(ra), Some(rb)) = (pred.layout().contiguous_range_in(a.len()), target.layout().contiguous_range_in(b.len())) else {
                    return Ok(None);
                };
                if square {
                    crate::backend::cpu::sq_diff_sum_f64_of_f32(&a[ra], &b[rb])
                } else {
                    crate::backend::cpu::abs_diff_sum_f64_of_f32(&a[ra], &b[rb])
                }
            }
            (CpuStorage::F64(a), CpuStorage::F64(b)) => {
                let (Some(ra), Some(rb)) = (pred.layout().contiguous_range_in(a.len()), target.layout().contiguous_range_in(b.len())) else {
                    return Ok(None);
                };
                pair_total(&a[ra], &b[rb], |p, q| if square { (p - q) * (p - q) } else { (p - q).abs() })
            }
            _ => return Ok(None),
        }
    };
    let value = Tensor::from_slice_on(&[sum / n as f64], &[], &pred.device())?.to_dtype(pred.dtype())?;
    if !(crate::tensor::is_grad_enabled() && (pred.requires_grad() || target.requires_grad())) {
        return Ok(Some(value));
    }
    let (p, t) = (pred.clone(), target.clone());
    // taken now: `pred` or `target` may be written in place before the backward
    let diff = crate::tensor::no_grad(|| pred.sub(target))?;
    Ok(Some(Tensor::from_op(value.storage().clone(), value.layout().clone(), if square { "mse_loss" } else { "l1_loss" }, vec![pred.clone(), target.clone()], move |g| {
        // a recorded backward rebuilds it, so the graph reaches `pred` and `target`
        let d = if crate::tensor::is_grad_enabled() { p.sub(&t)? } else { diff.clone() };
        let dx = if square { d.mul(&g.mul_scalar(2.0 / n as f64)?)? } else { d.sign()?.mul(&g.div_scalar(n as f64)?)? };
        let dt = dx.neg()?;
        Ok(vec![Some(dx), Some(dt)])
    })))
}

/// Mean absolute error (L1 loss): `mean(|pred - target|)`.
pub fn l1_loss(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
    if let Some(t) = diff_mean_host(pred, target, false)? {
        return Ok(t);
    }
    pred.sub(target)?.abs()?.mean()
}

/// Huber / Smooth L1 loss with transition threshold `delta`.
pub fn huber_loss(pred: &Tensor, target: &Tensor, delta: f64) -> Result<Tensor> {
    if delta <= 0.0 || !delta.is_finite() {
        return Err(Error::Msg(format!(
            "huber_loss requires a positive finite delta, got {delta}"
        )));
    }
    if let Some(t) = huber_mean_host(pred, target, delta)? {
        return Ok(t);
    }
    let diff = pred.sub(target)?.abs()?;
    let thresh = diff.full_like(delta)?;
    let cond = diff.le(&thresh)?;
    let quad = diff.square()?.mul_scalar(0.5)?;
    let lin = diff.sub_scalar(0.5 * delta)?.mul_scalar(delta)?;
    Tensor::where_cond(&cond, &quad, &lin)?.mean()
}

/// Mean Huber loss of two same-shape contiguous f32 / f64 host tensors in one parallel pass (per element in the input
/// width as the composite computes it, summed in f64; the composite ran eight full-size ops: 13x the reference). The
/// backward is `g * clamp(pred - target, -delta, delta) / n` (minus that for the target), itself differentiable.
fn huber_mean_host(pred: &Tensor, target: &Tensor, delta: f64) -> Result<Option<Tensor>> {
    use crate::backend::CpuStorage;
    use crate::dtype::DType;
    let n = pred.numel();
    if !pred.device().is_cpu()
        || !target.device().is_cpu()
        || pred.shape() != target.shape()
        || pred.dtype() != target.dtype()
        || !matches!(pred.dtype(), DType::F32 | DType::F64)
        || n == 0
    {
        return Ok(None);
    }
    let sum = {
        let (ga, gb) = (pred.storage().cpu_ref()?, target.storage().cpu_ref()?);
        match (&*ga, &*gb) {
            (CpuStorage::F32(a), CpuStorage::F32(b)) => {
                let (Some(ra), Some(rb)) = (pred.layout().contiguous_range_in(a.len()), target.layout().contiguous_range_in(b.len())) else {
                    return Ok(None);
                };
                let (a, b, d) = (&a[ra], &b[rb], delta as f32);
                // each element as before in f32 (m (e - m / 2) with m = min(e, delta) is 0.5 e^2 or (e - delta / 2) delta bit
                // for bit, without a branch that random data mispredicts), into blocks summed by the SIMD f64 summer on the
                // warm workers as L1 / MSE are: the one-element-at-a-time f64 chain of `pair_total` took 1.9x the reference
                const C: usize = 4096;
                let block = |i: usize| -> f64 {
                    let (lo, hi) = (i * C, a.len().min((i + 1) * C));
                    let mut buf = [0.0f32; C];
                    let v = &mut buf[..hi - lo];
                    for ((o, &p), &q) in v.iter_mut().zip(&a[lo..hi]).zip(&b[lo..hi]) {
                        let e = (p - q).abs();
                        let m = e.min(d);
                        *o = m * (e - 0.5 * m);
                    }
                    crate::backend::cpu::sum_f64_of_f32(v)
                };
                let mut parts = vec![0.0f64; a.len().div_ceil(C)];
                if a.len() >= 1 << 15 {
                    crate::hot::for_each_mut(&mut parts, |i, p| *p = block(i));
                } else {
                    parts.iter_mut().enumerate().for_each(|(i, p)| *p = block(i));
                }
                parts.iter().sum::<f64>()
            }
            (CpuStorage::F64(a), CpuStorage::F64(b)) => {
                let (Some(ra), Some(rb)) = (pred.layout().contiguous_range_in(a.len()), target.layout().contiguous_range_in(b.len())) else {
                    return Ok(None);
                };
                pair_total(&a[ra], &b[rb], |p, q| {
                    let e = (p - q).abs();
                    let m = e.min(delta);
                    m * (e - 0.5 * m)
                })
            }
            _ => return Ok(None),
        }
    };
    let value = Tensor::from_slice_on(&[sum / n as f64], &[], &pred.device())?.to_dtype(pred.dtype())?;
    if !(crate::tensor::is_grad_enabled() && (pred.requires_grad() || target.requires_grad())) {
        return Ok(Some(value));
    }
    let (p, t) = (pred.clone(), target.clone());
    Ok(Some(Tensor::from_op(value.storage().clone(), value.layout().clone(), "huber_loss", vec![pred.clone(), target.clone()], move |g| {
        // first order, f32: one pass instead of sub, clamp and mul
        let fused = if !crate::tensor::is_grad_enabled() && g.numel() == 1 && p.dtype() == DType::F32 {
            let (s, d) = ((g.to_vec::<f64>()?[0] / n as f64) as f32, delta as f32);
            crate::ops::fused_rows_f32(&[&p, &t], move |_, rows, out| {
                for ((o, &a), &b) in out.iter_mut().zip(rows[0]).zip(rows[1]) {
                    *o = (a - b).clamp(-d, d) * s;
                }
            })?
        } else {
            None
        };
        let dx = match fused {
            Some(dx) => dx,
            None => p.sub(&t)?.clamp(-delta, delta)?.mul(&g.div_scalar(n as f64)?)?,
        };
        let dt = if t.requires_grad() { Some(dx.neg()?) } else { None };
        Ok(vec![Some(dx), dt])
    })))
}

/// Negative log-likelihood loss on `log_probs: [batch, classes]` with class targets.
pub fn nll_loss(log_probs: &Tensor, targets: &[usize]) -> Result<Tensor> {
    if log_probs.ndim() != 2 {
        return Err(Error::Msg(format!(
            "nll_loss expects 2D [batch, classes], got {:?}",
            log_probs.shape()
        )));
    }
    let n = log_probs.shape()[0];
    if n == 0 {
        return Err(Error::Msg(
            "nll_loss: empty batch (mean over zero rows would be NaN)".into(),
        ));
    }
    if targets.len() != n {
        return Err(Error::ShapeMismatch {
            op: "nll_loss",
            expected: vec![n],
            got: vec![targets.len()],
        });
    }
    // Targets past i64::MAX would wrap negative under `as i64` and gather
    // would then silently score them as from-the-end classes.
    if let Some(&bad) = targets.iter().find(|&&t| t > i64::MAX as usize) {
        return Err(Error::Msg(format!(
            "nll_loss: target class {bad} exceeds i64::MAX"
        )));
    }
    let idx_i64: Vec<i64> = targets.iter().map(|&t| t as i64).collect();
    let idx = Tensor::from_slice_on(&idx_i64, &[n, 1], &log_probs.device())?;
    let picked = log_probs.gather(1, &idx)?;
    picked.neg()?.mean()
}

/// `nll_loss` of `log_probs: [N, C, *spatial]` (host f32) against `target: [N, *spatial]` class indices, the mean (over the
/// positions whose class is not `ignore_index`, NaN when there are none) or the sum, in one pass; the gradient scatters
/// `-g / count` to each position's class. `None` when the operands are not host f32 / int64 data.
pub fn nll_loss_nd(log_probs: &Tensor, target: &Tensor, ignore_index: i64, mean: bool) -> Result<Option<Tensor>> {
    use crate::backend::CpuStorage;
    use crate::dtype::DType;
    if log_probs.ndim() < 2 || log_probs.dtype() != DType::F32 || !log_probs.device().is_cpu() || target.dtype() != DType::I64 || !target.device().is_cpu() {
        return Ok(None);
    }
    let (n, c) = (log_probs.shape()[0], log_probs.shape()[1]);
    let s: usize = log_probs.shape()[2..].iter().product();
    if n == 0 || c == 0 || s == 0 || target.numel() != n * s {
        return Ok(None);
    }
    let tv = target.to_vec::<i64>()?;
    let bad = std::sync::atomic::AtomicI64::new(i64::MIN);
    // (sum, count) per (image, block of positions)
    const BLOCK: usize = 8192;
    let nb = s.div_ceil(BLOCK);
    let mut parts = vec![(0.0f64, 0u64); n * nb];
    let ran = crate::ops::with_f32_host(log_probs, |lp| {
        crate::hot::for_chunks_mut(&mut parts, 1, |u, out| {
            let (ni, b) = (u / nb, u % nb);
            let (p0, p1) = (b * BLOCK, ((b + 1) * BLOCK).min(s));
            let (mut sum, mut cnt) = (0.0f64, 0u64);
            for pos in p0..p1 {
                let t = tv[ni * s + pos];
                if t == ignore_index {
                    continue;
                }
                if t < 0 || t >= c as i64 {
                    bad.store(t, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                sum += f64::from(lp[(ni * c + t as usize) * s + pos]);
                cnt += 1;
            }
            out[0] = (sum, cnt);
        });
    })?;
    if ran.is_none() {
        return Ok(None);
    }
    let b = bad.load(std::sync::atomic::Ordering::Relaxed);
    if b != i64::MIN {
        return Err(Error::Msg(format!("nll_loss: Target {b} is out of bounds.")));
    }
    let (sum, cnt) = parts.iter().fold((0.0f64, 0u64), |a, p| (a.0 + p.0, a.1 + p.1));
    let value = if mean { (-sum / cnt as f64) as f32 } else { (-sum) as f32 };
    let out = Tensor::from_slice(&[value], &[])?;
    if !(crate::tensor::is_grad_enabled() && log_probs.requires_grad()) {
        return Ok(Some(out));
    }
    let shape = log_probs.shape().to_vec();
    let scale = if mean { 1.0 / cnt as f64 } else { 1.0 };
    Ok(Some(Tensor::from_op(out.storage().clone(), out.layout().clone(), "nll_loss", vec![log_probs.clone()], move |g| {
        // constant -1/count at every position's class (linear in `g`, so a recorded graph differentiates through `g` only)
        let total = n * c * s;
        let mut dx: Vec<f32> = crate::pool::take::<f32>(total).unwrap_or_default();
        if dx.len() != total {
            dx = vec![0.0f32; total];
        }
        let scaled = !crate::tensor::is_grad_enabled();
        let gs = if scaled { g.to_vec::<f32>()?[0] } else { 1.0 };
        let v = (-(f64::from(gs) * scale)) as f32;
        crate::hot::for_chunks_mut(&mut dx, c * s, |ni, d| {
            d.fill(0.0);
            for pos in 0..s {
                let t = tv[ni * s + pos];
                if t != ignore_index && t >= 0 && (t as usize) < c {
                    d[t as usize * s + pos] = v;
                }
            }
        });
        let dxt = Tensor::from_storage(crate::backend::Storage::new_cpu(CpuStorage::F32(dx)), crate::layout::Layout::contiguous(shape.clone()));
        Ok(vec![Some(if scaled { dxt } else { dxt.mul(g)? })])
    })))
}

/// Cross-entropy loss between raw `logits: [batch, classes]` and integer class `targets`.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Result<Tensor> {
    nll_loss(&logits.log_softmax(1)?, targets)
}

/// Cross-entropy loss with label smoothing $\varepsilon \in [0, 1)$.
pub fn cross_entropy_with_smoothing(
    logits: &Tensor,
    targets: &[usize],
    label_smoothing: f64,
) -> Result<Tensor> {
    if !(0.0..1.0).contains(&label_smoothing) {
        return Err(Error::Msg(format!(
            "cross_entropy_with_smoothing requires label_smoothing in [0, 1), got {label_smoothing}"
        )));
    }
    let log_probs = logits.log_softmax(1)?;
    let hard_loss = nll_loss(&log_probs, targets)?;
    if label_smoothing <= 0.0 {
        return Ok(hard_loss);
    }
    let smooth_loss = log_probs.neg()?.mean()?;
    hard_loss
        .mul_scalar(1.0 - label_smoothing)?
        .add(&smooth_loss.mul_scalar(label_smoothing)?)
}

/// Numerically stable binary cross-entropy with logits:
/// `max(x, 0) - x * t + log(1 + exp(-|x|))`.
pub fn binary_cross_entropy_with_logits(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    bce_with_logits_elem(logits, targets)?.mean()
}

/// `f(x, t, out)` over two equally shaped contiguous host f32 tensors, in chunks on the warm workers when large. The
/// composed operations in [`bce_with_logits_elem`] built about a dozen temporaries (2x the reference's time); the
/// kernels passed here do the same arithmetic in one pass. `None` when the inputs do not qualify.
fn bce_host(x: &Tensor, t: &Tensor, par_min: usize, f: impl Fn(&[f32], &[f32], &mut [f32]) + Sync) -> Result<Option<Tensor>> {
    use crate::backend::{CpuStorage, Storage};
    // one storage twice would take its read lock twice
    if x.shape() != t.shape() || std::ptr::eq(x.storage(), t.storage()) {
        return Ok(None);
    }
    let n = x.numel();
    let mut out = crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n]);
    let done = crate::ops::with_f32_host(x, |xv| {
        crate::ops::with_f32_host(t, |tv| {
            if n >= par_min {
                crate::hot::for_chunks_mut(&mut out, 8192, |i, o| f(&xv[i * 8192..][..o.len()], &tv[i * 8192..][..o.len()], o));
            } else {
                f(xv, tv, &mut out);
            }
        })
    })?;
    if done.transpose()?.flatten().is_none() {
        return Ok(None);
    }
    Ok(Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), crate::layout::Layout::contiguous(x.shape().to_vec()))))
}

/// `-|x|` of each 256-element block through `kernel` into `out`, then `finish(x, t, out)` per element.
fn bce_blocks(x: &[f32], t: &[f32], out: &mut [f32], kernel: fn(&[f32], &mut [f32]), finish: impl Fn(f32, f32, f32) -> f32) {
    let mut m = [0.0f32; 256];
    for ((x, t), o) in x.chunks(256).zip(t.chunks(256)).zip(out.chunks_mut(256)) {
        let m = &mut m[..x.len()];
        m.iter_mut().zip(x).for_each(|(m, &v)| *m = -v.abs());
        kernel(m, o);
        o.iter_mut().zip(x.iter().zip(t)).for_each(|(o, (&v, &t))| *o = finish(v, t, *o));
    }
}

fn sigmoid_slice(src: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::backend::simd_x86::sigmoid_f32_slice(src, dst) {
        return;
    }
    dst.iter_mut().zip(src).for_each(|(d, &x)| *d = crate::backend::cpu::fast_sigmoid_f32(x));
}

/// `max(x, 0) - x t + ln(1 + e^-|x|)` elementwise, with its gradient `sigmoid(x) - t`. (Differentiating the formula itself
/// gave `-t` at `x = 0`, where the `relu` and `abs` subgradients are both 0: twice the true value for `t = 1`.)
pub fn bce_with_logits_elem(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    let fused = bce_host(logits, targets, 1 << 14, |x, t, out| {
        bce_blocks(x, t, out, crate::backend::cpu::softplus_slice, |v, t, soft| ((if v < 0.0 { 0.0 } else { v }) - v * t) + soft)
    })?;
    let value = match fused {
        Some(value) => value,
        None => crate::tensor::no_grad(|| {
            let soft = logits.abs()?.neg()?.softplus()?;
            logits.relu()?.sub(&logits.mul(targets)?)?.add(&soft)
        })?,
    };
    if !(crate::tensor::is_grad_enabled() && (logits.requires_grad() || targets.requires_grad())) {
        return Ok(value);
    }
    let (x, t) = (logits.clone(), targets.clone());
    Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "bce_with_logits", vec![logits.clone(), targets.clone()], move |g| {
        let dx = if x.requires_grad() {
            // for x > 0 as `(1 - t) - sigmoid(-x)`: `sigmoid(x) - t` rounded a confident correct prediction's gradient to 0
            let fused = if crate::tensor::is_grad_enabled() {
                None // create_graph: the recorded operations below
            } else {
                bce_host(&x, &t, 1 << 16, |x, t, out| bce_blocks(x, t, out, sigmoid_slice, |v, t, s| if v > 0.0 { (-t + 1.0) - s } else { s - t }))?
            };
            let d = match fused {
                Some(d) => d,
                None => {
                    let s = x.abs()?.neg()?.sigmoid()?;
                    Tensor::where_cond(&x.gt(&x.zeros_like()?)?, &t.neg()?.add_scalar(1.0)?.sub(&s)?, &s.sub(&t)?)?
                }
            };
            // at x = 0 both forms give 0.5 - t; a NaN logit stays NaN through `s`
            Some(g.mul(&d)?.sum_to_shape(x.shape())?)
        } else {
            None
        };
        let dt = if t.requires_grad() { Some(g.mul(&x)?.neg()?.sum_to_shape(t.shape())?) } else { None };
        Ok(vec![dx, dt])
    }))
}

/// Multi-class Focal Loss (Lin et al., 2017): $-\alpha (1 - p_t)^\gamma \log(p_t)$.
pub fn focal_loss(logits: &Tensor, targets: &[usize], alpha: f64, gamma: f64) -> Result<Tensor> {
    if logits.ndim() != 2 {
        return Err(Error::Msg(format!(
            "focal_loss expects 2D [batch, classes], got {:?}",
            logits.shape()
        )));
    }
    let n = logits.shape()[0];
    if n == 0 {
        return Err(Error::Msg(
            "focal_loss: empty batch (mean over zero rows would be NaN)".into(),
        ));
    }
    if targets.len() != n {
        return Err(Error::ShapeMismatch {
            op: "focal_loss",
            expected: vec![n],
            got: vec![targets.len()],
        });
    }
    let log_probs = logits.log_softmax(1)?;
    // Same wrap hazard as nll_loss: reject unrepresentable targets loudly.
    if let Some(&bad) = targets.iter().find(|&&t| t > i64::MAX as usize) {
        return Err(Error::Msg(format!(
            "focal_loss: target class {bad} exceeds i64::MAX"
        )));
    }
    let idx_i64: Vec<i64> = targets.iter().map(|&t| t as i64).collect();
    let idx = Tensor::from_slice_on(&idx_i64, &[n, 1], &logits.device())?;
    let log_pt = log_probs.gather(1, &idx)?;
    let pt = log_pt.exp()?;
    let one_minus_pt = pt.neg()?.add_scalar(1.0)?.clamp(1e-8, 1.0)?;
    let weight = one_minus_pt.powf(gamma)?.mul_scalar(-alpha)?;
    weight.mul(&log_pt)?.mean()
}

/// Kullback-Leibler divergence $D_{\text{KL}}(P \parallel Q) = \sum P (\ln P - \ln Q)$
/// where `log_probs` is $\ln Q$ and `target_probs` is $P$.
pub fn kl_div_loss(log_probs: &Tensor, target_probs: &Tensor) -> Result<Tensor> {
    let safe_t = target_probs.clamp(1e-12, f64::INFINITY)?;
    let log_t = safe_t.ln()?;
    target_probs
        .mul(&log_t.sub(log_probs)?)?
        .sum_axis(-1, false)?
        .mean()
}

/// [`cosine_similarity`] along the last axis of two contiguous host `f32` tensors of the same shape when no gradient is recorded:
/// the dot product and the norms are accumulated in `f64` and divided once, so the many cancelling terms of a nearly orthogonal pair
/// are not rounded to `f32` one by one (normalizing first and multiplying afterwards, as the differentiable path does, loses
/// about a thousand times more on such pairs). `None` when the tensors do not qualify.
fn cosine_similarity_host(a: &Tensor, b: &Tensor, axis: isize, eps: f64) -> Result<Option<Tensor>> {
    use crate::backend::CpuStorage;
    use crate::dtype::DType;
    let host_f32 = |t: &Tensor| t.dtype() == DType::F32 && t.device().is_cpu();
    let needs_grad = crate::tensor::is_grad_enabled() && (a.requires_grad() || b.requires_grad());
    let nd = a.ndim() as isize;
    if needs_grad || a.shape() != b.shape() || nd == 0 || !host_f32(a) || !host_f32(b) || (axis != -1 && axis != nd - 1) {
        return Ok(None);
    }
    let d = *a.shape().last().unwrap();
    if d == 0 {
        return Ok(None);
    }
    let (ga, gb) = (a.storage().cpu_ref()?, b.storage().cpu_ref()?);
    let (CpuStorage::F32(va), CpuStorage::F32(vb)) = (&*ga, &*gb) else { return Ok(None) };
    let (Some(ra), Some(rb)) = (a.layout().contiguous_range_in(va.len()), b.layout().contiguous_range_in(vb.len())) else { return Ok(None) };
    let (xa, xb) = (&va[ra], &vb[rb]);
    let dot = crate::backend::cpu::dot_f64_of_f32;
    let row = |(x, y): (&[f32], &[f32])| -> f32 {
        let (na, nb) = (dot(x, x).sqrt().max(eps), dot(y, y).sqrt().max(eps));
        (dot(x, y) / (na * nb)) as f32
    };
    let rows = xa.len() / d;
    let mut out = vec![0.0f32; rows];
    #[cfg(feature = "rayon")]
    if xa.len() >= 1 << 16 {
        use rayon::prelude::*;
        out.par_iter_mut().zip(xa.par_chunks(d).zip(xb.par_chunks(d))).for_each(|(o, p)| *o = row(p));
        return Ok(Some(Tensor::from_slice(&out, &a.shape()[..a.ndim() - 1])?));
    }
    for (o, p) in out.iter_mut().zip(xa.chunks(d).zip(xb.chunks(d))) {
        *o = row(p);
    }
    Ok(Some(Tensor::from_slice(&out, &a.shape()[..a.ndim() - 1])?))
}

/// Cosine similarity between `a` and `b` along `axis`: $\frac{a \cdot b}{\max(\|a\|_2 \|b\|_2, \varepsilon)}$.
pub fn cosine_similarity(a: &Tensor, b: &Tensor, axis: isize, eps: f64) -> Result<Tensor> {
    if let Some(r) = cosine_similarity_host(a, b, axis, eps)? {
        return Ok(r);
    }
    let na = a.normalize(2.0, axis, eps)?;
    let nb = b.normalize(2.0, axis, eps)?;
    na.mul(&nb)?.sum_axis(axis, false)
}

/// Cosine embedding loss for pairs `(a, b)` with `labels` in `{1.0, -1.0}` and `margin`.
pub fn cosine_embedding_loss(
    a: &Tensor,
    b: &Tensor,
    labels: &Tensor,
    margin: f64,
) -> Result<Tensor> {
    let cos = cosine_similarity(a, b, -1, 1e-8)?;
    let pos_loss = cos.neg()?.add_scalar(1.0)?;
    let neg_loss = cos.sub_scalar(margin)?.relu()?;
    let is_pos = labels.gt(&labels.zeros_like()?)?;
    Tensor::where_cond(&is_pos, &pos_loss, &neg_loss)?.mean()
}

/// Triplet margin loss: $\max(0, \|a - p\|_2 - \|a - n\|_2 + \text{margin})$.
pub fn triplet_margin_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    margin: f64,
) -> Result<Tensor> {
    // triplet_margin_loss measures ||a - b + eps||_2 with eps = 1e-6
    let d_pos = anchor.pairwise_distance(positive, 2.0, 1e-6, false)?;
    let d_neg = anchor.pairwise_distance(negative, 2.0, 1e-6, false)?;
    d_pos.sub(&d_neg)?.add_scalar(margin)?.relu()?.mean()
}

/// InfoNCE / SimCLR contrastive loss between `[batch, dim]` query embeddings and
/// `[batch, dim]` positive key embeddings with temperature $\tau$.
pub fn info_nce_loss(queries: &Tensor, keys: &Tensor, temperature: f64) -> Result<Tensor> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(Error::Msg(format!(
            "info_nce_loss requires a positive finite temperature, got {temperature}"
        )));
    }
    if queries.ndim() != 2 || keys.ndim() != 2 {
        return Err(Error::Msg(format!(
            "info_nce_loss expects 2D [batch, dim] inputs, got {:?} and {:?}",
            queries.shape(),
            keys.shape()
        )));
    }
    if queries.shape()[0] != keys.shape()[0] {
        return Err(Error::ShapeMismatch {
            op: "info_nce_loss",
            expected: queries.shape().to_vec(),
            got: keys.shape().to_vec(),
        });
    }
    let q = queries.normalize(2.0, -1, 1e-8)?;
    let k = keys.normalize(2.0, -1, 1e-8)?;
    let logits = q.matmul(&k.t()?)?.div_scalar(temperature)?;
    let batch = queries.shape()[0];
    let targets: Vec<usize> = (0..batch).collect();
    cross_entropy(&logits, &targets)
}

/// Direct Preference Optimization (`DPO`, Rafailov et al. 2023) loss:
/// $$\mathcal{L}_{\text{DPO}} = \mathbb{E}\!\left[\operatorname{softplus}\!\left(-\beta \left((\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))\right)\right)\right]$$
pub fn dpo_loss(
    policy_chosen_logps: &Tensor,
    policy_rejected_logps: &Tensor,
    ref_chosen_logps: &Tensor,
    ref_rejected_logps: &Tensor,
    beta: f64,
) -> Result<Tensor> {
    let chosen_logratios = policy_chosen_logps.sub(ref_chosen_logps)?;
    let rejected_logratios = policy_rejected_logps.sub(ref_rejected_logps)?;
    let margins = chosen_logratios
        .sub(&rejected_logratios)?
        .mul_scalar(-beta)?;
    margins.softplus()?.mean()
}

/// Proximal Policy Optimization (`PPO`, Schulman et al. 2017) clipped surrogate loss:
/// $$r(\theta) = \exp(\log \pi_\theta - \log \pi_{\text{old}}), \quad \mathcal{L}_{\text{PPO}} = -\mathbb{E}\!\left[\min\!\left(r(\theta) A, \operatorname{clamp}(r(\theta), 1 - \epsilon, 1 + \epsilon) A\right)\right]$$
pub fn ppo_clipped_loss(
    new_logps: &Tensor,
    old_logps: &Tensor,
    advantages: &Tensor,
    clip_eps: f64,
) -> Result<Tensor> {
    let ratio = new_logps.sub(&old_logps.detach())?.exp()?;
    let adv = advantages.detach();
    let surr1 = ratio.mul(&adv)?;
    let surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)?.mul(&adv)?;
    let use_surr1 = surr1.lt(&surr2)?;
    let min_surr = Tensor::where_cond(&use_surr1, &surr1, &surr2)?;
    min_surr.neg()?.mean()
}

/// Generalized Advantage Estimation (`GAE`, Schulman et al. 2015) over a trajectory of length $T$,
/// returning `(advantages, returns)`.
pub fn compute_gae(
    rewards: &[f64],
    values: &[f64],
    dones: &[bool],
    next_value: f64,
    gamma: f64,
    gae_lambda: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let t_len = rewards.len();
    if values.len() != t_len || dones.len() != t_len {
        return Err(Error::Msg(format!(
            "compute_gae: rewards/values/dones length mismatch ({} vs {} vs {})",
            t_len,
            values.len(),
            dones.len()
        )));
    }
    let mut advantages = vec![0.0f64; t_len];
    let mut returns = vec![0.0f64; t_len];
    let mut gae = 0.0f64;

    for t in (0..t_len).rev() {
        let non_terminal = if dones[t] { 0.0 } else { 1.0 };
        let v_next = if t + 1 == t_len {
            next_value
        } else {
            values[t + 1]
        };
        let delta = rewards[t] + gamma * v_next * non_terminal - values[t];
        gae = delta + gamma * gae_lambda * non_terminal * gae;
        advantages[t] = gae;
        returns[t] = gae + values[t];
    }
    Ok((advantages, returns))
}

/// VICReg self-supervised representation learning loss (Bardes et al. 2022) combining
/// invariance (MSE), variance hinge regularization, and off-diagonal covariance regularization
/// on `[batch, dim]` representations `z_a` and `z_b`.
pub fn vicreg_loss(
    z_a: &Tensor,
    z_b: &Tensor,
    sim_coeff: f64,
    std_coeff: f64,
    cov_coeff: f64,
) -> Result<Tensor> {
    if z_a.ndim() != 2 || z_b.ndim() != 2 {
        return Err(Error::Msg(format!(
            "vicreg_loss expects 2D [batch, dim] inputs, got {:?} and {:?}",
            z_a.shape(),
            z_b.shape()
        )));
    }
    let n = z_a.shape()[0] as f64;
    let d = z_a.shape()[1] as f64;

    // 1. Invariance term: MSE(z_a, z_b)
    let sim_loss = mse_loss(z_a, z_b)?;

    // 2. Variance hinge term: mean(relu(1 - std(z)))
    let std_a = z_a.var_axis(0, false, false)?.add_scalar(1e-4)?.sqrt()?;
    let std_b = z_b.var_axis(0, false, false)?.add_scalar(1e-4)?.sqrt()?;
    let var_loss = std_a
        .neg()?
        .add_scalar(1.0)?
        .relu()?
        .mean()?
        .add(&std_b.neg()?.add_scalar(1.0)?.relu()?.mean()?)?
        .mul_scalar(0.5)?;

    // 3. Covariance term: off-diagonal squared elements of centered covariance matrix / D
    let za_centered = z_a.sub(&z_a.mean_axis(0, true)?)?;
    let zb_centered = z_b.sub(&z_b.mean_axis(0, true)?)?;
    let cov_a = za_centered
        .t()?
        .matmul(&za_centered)?
        .div_scalar((n - 1.0).max(1.0))?;
    let cov_b = zb_centered
        .t()?
        .matmul(&zb_centered)?
        .div_scalar((n - 1.0).max(1.0))?;

    let off_diag_a = cov_a
        .square()?
        .sum()?
        .sub(&cov_a.diagonal(0, 0, 1)?.square()?.sum()?)?
        .div_scalar(d)?;
    let off_diag_b = cov_b
        .square()?
        .sum()?
        .sub(&cov_b.diagonal(0, 0, 1)?.square()?.sum()?)?
        .div_scalar(d)?;
    let cov_loss = off_diag_a.add(&off_diag_b)?;

    sim_loss
        .mul_scalar(sim_coeff)?
        .add(&var_loss.mul_scalar(std_coeff)?)?
        .add(&cov_loss.mul_scalar(cov_coeff)?)
}

/// **Group Relative Policy Optimization (`GRPO`)** loss (DeepSeekMath / DeepSeek-R1, Shao et al. 2024):
/// Computes group-normalized relative advantages $\hat{A}_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r) + 10^{-8}}$
/// across a group of sampled completions for a prompt, then minimizes the negative clipped
/// surrogate objective plus the unbiased Schulman KL divergence penalty against `ref_log_probs`:
/// $$\mathcal{L}_{\text{GRPO}} = -\operatorname{mean}\!\left(\min(\rho_i \hat{A}_i, \operatorname{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\hat{A}_i) - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right)$$
pub fn grpo_loss(
    new_log_probs: &Tensor,
    old_log_probs: &Tensor,
    ref_log_probs: &Tensor,
    rewards: &Tensor,
    clip_eps: f64,
    kl_beta: f64,
) -> Result<Tensor> {
    let r_det = rewards.detach();
    let r_flat = r_det.reshape(&[r_det.numel()])?;
    let r_mean = r_flat.mean()?;
    // Global (not axis-0) std so N-D reward tensors normalize correctly.
    let r_std = r_flat.var_axis(0, false, false)?.add_scalar(1e-8)?.sqrt()?;
    let advantages = r_det
        .sub(&r_mean.broadcast_to(r_det.shape())?)?
        .div(&r_std.broadcast_to(r_det.shape())?)?;

    let ratio = new_log_probs.sub(&old_log_probs.detach())?.exp()?;
    let surr1 = ratio.mul(&advantages)?;
    let surr2 = ratio
        .clamp(1.0 - clip_eps, 1.0 + clip_eps)?
        .mul(&advantages)?;
    let min_surr = Tensor::where_cond(&surr1.lt(&surr2)?, &surr1, &surr2)?;

    // Unbiased non-negative KL estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1
    let log_diff = ref_log_probs.detach().sub(new_log_probs)?;
    let kl_pen = log_diff.exp()?.sub(&log_diff)?.sub_scalar(1.0)?;

    min_surr.sub(&kl_pen.mul_scalar(kl_beta)?)?.mean()?.neg()
}

/// **Simple Preference Optimization (`SimPO`)** loss (Meng et al. 2024):
/// Reference-free preference alignment using length-normalized log-probabilities
/// (`chosen_avg_logps`, `rejected_avg_logps`) and target reward margin `gamma`:
/// $$\mathcal{L}_{\text{SimPO}} = -\mathbb{E}\!\left[\log \sigma\!\left(\beta (\bar{\ell}_w - \bar{\ell}_l) - \gamma\right)\right]$$
pub fn simpo_loss(
    chosen_avg_logps: &Tensor,
    rejected_avg_logps: &Tensor,
    beta: f64,
    gamma: f64,
) -> Result<Tensor> {
    let logits = chosen_avg_logps
        .sub(rejected_avg_logps)?
        .mul_scalar(beta)?
        .sub_scalar(gamma)?;
    logits.neg()?.softplus()?.mean()
}

/// **Sigmoid Loss for Language-Image Pre-Training (`SigLIP`)** (Zhai et al. 2023):
/// Pairwise sigmoid binary classification over the `[N, N]` normalized cosine similarity matrix
/// between `z_img` (`[N, D]`) and `z_txt` (`[N, D]`):
/// $$\mathcal{L}_{\text{SigLIP}} = \frac{1}{N^2} \sum_{i=1}^N \sum_{j=1}^N \log\!\left(1 + \exp\!\left(-y_{ij} (t \cdot \hat{z}_i^{\text{img}} \cdot \hat{z}_j^{\text{txt}} + b)\right)\right)$$
/// where $y_{ii} = +1$ for matched pairs and $y_{ij} = -1$ for $i \ne j$.
pub fn siglip_loss(z_img: &Tensor, z_txt: &Tensor, temperature: f64, bias: f64) -> Result<Tensor> {
    if z_img.ndim() != 2 || z_txt.ndim() != 2 || z_img.shape() != z_txt.shape() {
        return Err(Error::ShapeMismatch {
            op: "siglip_loss",
            expected: z_img.shape().to_vec(),
            got: z_txt.shape().to_vec(),
        });
    }
    let n = z_img.shape()[0];
    let img_norm = z_img.normalize(2.0, -1, 1e-12)?;
    let txt_norm = z_txt.normalize(2.0, -1, 1e-12)?;
    let logits = img_norm
        .matmul(&txt_norm.t()?)?
        .mul_scalar(temperature)?
        .add_scalar(bias)?;

    let mut labels = vec![-1.0f64; n * n];
    for i in 0..n {
        labels[i * n + i] = 1.0;
    }
    let y = Tensor::from_slice_on(&labels, &[n, n], &logits.device())?.to_dtype(logits.dtype())?;
    logits.mul(&y)?.neg()?.softplus()?.mean()
}

/// **Barlow Twins** self-supervised redundancy-reduction loss (Zbontar et al. 2021):
/// Standardizes representations `z_a` and `z_b` (`[B, D]`) along the batch dimension, computes
/// the empirical cross-correlation matrix $C = \frac{1}{B} \hat{Z}_A^T \hat{Z}_B$ (`[D, D]`),
/// and minimizes:
/// $$\mathcal{L}_{\text{BT}} = \sum_{i=1}^D (1 - C_{ii})^2 + \lambda \sum_{i \ne j} C_{ij}^2$$
pub fn barlow_twins_loss(z_a: &Tensor, z_b: &Tensor, lambda: f64) -> Result<Tensor> {
    if z_a.ndim() != 2 || z_b.ndim() != 2 || z_a.shape() != z_b.shape() {
        return Err(Error::ShapeMismatch {
            op: "barlow_twins_loss",
            expected: z_a.shape().to_vec(),
            got: z_b.shape().to_vec(),
        });
    }
    let b = z_a.shape()[0] as f64;
    let za_norm = z_a
        .sub(&z_a.mean_axis(0, true)?.broadcast_to(z_a.shape())?)?
        .div(
            &z_a.var_axis(0, true, false)?
                .add_scalar(1e-5)?
                .sqrt()?
                .broadcast_to(z_a.shape())?,
        )?;
    let zb_norm = z_b
        .sub(&z_b.mean_axis(0, true)?.broadcast_to(z_b.shape())?)?
        .div(
            &z_b.var_axis(0, true, false)?
                .add_scalar(1e-5)?
                .sqrt()?
                .broadcast_to(z_b.shape())?,
        )?;

    let c_mat = za_norm.t()?.matmul(&zb_norm)?.div_scalar(b)?;
    let diag = c_mat.diagonal(0, 0, 1)?;
    let invariance = diag.sub_scalar(1.0)?.square()?.sum()?;
    let off_diag_sq = c_mat.square()?.sum()?.sub(&diag.square()?.sum()?)?;
    invariance.add(&off_diag_sq.mul_scalar(lambda)?)
}

/// Margin Ranking Loss:
/// $\text{loss}(x_1, x_2, y) = \max(0, -y(x_1 - x_2) + \text{margin})$
pub fn margin_ranking_loss(
    x1: &Tensor,
    x2: &Tensor,
    target: &Tensor,
    margin: f64,
) -> Result<Tensor> {
    let diff = x1.sub(x2)?;
    let scaled = diff.mul(target)?.neg()?.add_scalar(margin)?;
    scaled.relu()?.mean()
}

/// Margin Ranking Loss module.
#[derive(Clone, Copy, Debug)]
pub struct MarginRankingLoss {
    pub margin: f64,
}
impl Default for MarginRankingLoss {
    fn default() -> Self {
        Self { margin: 0.0 }
    }
}
impl MarginRankingLoss {
    pub fn new(margin: f64) -> Self {
        Self { margin }
    }
    pub fn forward(&self, x1: &Tensor, x2: &Tensor, target: &Tensor) -> Result<Tensor> {
        margin_ranking_loss(x1, x2, target, self.margin)
    }
}

/// Hinge Embedding Loss:
/// $l_n = x_n$ if $y_n = 1$, and $\max(0, \text{margin} - x_n)$ if $y_n = -1$.
pub fn hinge_embedding_loss(input: &Tensor, target: &Tensor, margin: f64) -> Result<Tensor> {
    let pos = input.clone();
    let neg = input.neg()?.add_scalar(margin)?.relu()?;
    let cond = target.gt(&target.full_like(0.0)?)?;
    Tensor::where_cond(&cond, &pos, &neg)?.mean()
}

/// Hinge Embedding Loss module.
#[derive(Clone, Copy, Debug)]
pub struct HingeEmbeddingLoss {
    pub margin: f64,
}
impl Default for HingeEmbeddingLoss {
    fn default() -> Self {
        Self { margin: 1.0 }
    }
}
impl HingeEmbeddingLoss {
    pub fn new(margin: f64) -> Self {
        Self { margin }
    }
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        hinge_embedding_loss(input, target, self.margin)
    }
}

/// Soft Margin Loss:
/// $\text{loss}(x, y) = \frac{1}{N} \sum_i \ln(1 + \exp(-y_i \cdot x_i))$
pub fn soft_margin_loss(input: &Tensor, target: &Tensor) -> Result<Tensor> {
    input.mul(target)?.neg()?.softplus()?.mean()
}

/// Soft Margin Loss module.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftMarginLoss;
impl SoftMarginLoss {
    pub fn new() -> Self {
        Self
    }
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        soft_margin_loss(input, target)
    }
}

/// Multi-Label Margin Loss:
/// $\text{loss}(x, y) = \sum_{ij} \frac{\max(0, 1 - (x\[y\[j\]\] - x\[i\]))}{x.size(0)}$
pub fn multilabel_margin_loss(input: &Tensor, target: &Tensor) -> Result<Tensor> {
    if input.ndim() != 2 || target.ndim() != 2 {
        return Err(Error::Msg(
            "multilabel_margin_loss expects 2D tensors [N, C]".into(),
        ));
    }
    let (n, c) = (input.shape()[0], input.shape()[1]);
    if n == 0 || c == 0 {
        return Err(Error::Msg(format!(
            "multilabel_margin_loss requires non-empty [N, C], got [{n}, {c}]"
        )));
    }
    let y_vec = target.to_vec::<f64>()?;
    // Collect every (target class, non-target class) pair; the hinge terms are then built from differentiable gathers.
    let (mut idx_t, mut idx_i): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
    for b in 0..n {
        let y_b = &y_vec[b * c..(b + 1) * c];
        // the target list ends at the first negative entry; classes in it are never used as the "negative" side
        let mut is_target = vec![false; c];
        for &yj in y_b {
            let target_idx = yj as isize;
            if target_idx < 0 {
                break;
            }
            if (target_idx as usize) < c {
                is_target[target_idx as usize] = true;
            }
        }
        for &yj in y_b {
            let target_idx = yj as isize;
            if target_idx < 0 {
                break;
            }
            let tj = target_idx as usize;
            if tj >= c {
                continue;
            }
            for (i, _) in is_target.iter().enumerate().filter(|(_, t)| !**t) {
                idx_t.push((b * c + tj) as i64);
                idx_i.push((b * c + i) as i64);
            }
        }
    }
    if idx_t.is_empty() {
        return input.sum()?.mul_scalar(0.0);
    }
    let flat = input.reshape(&[n * c])?;
    let it = Tensor::from_slice_on(&idx_t, &[idx_t.len()], &input.device())?;
    let ii = Tensor::from_slice_on(&idx_i, &[idx_i.len()], &input.device())?;
    // sum over pairs of max(0, 1 - (x[target] - x[other])), divided by C per sample and averaged over the batch
    let hinge = flat.gather(0, &it)?.sub(&flat.gather(0, &ii)?)?.neg()?.add_scalar(1.0)?.relu()?;
    hinge.sum()?.div_scalar((c * n) as f64)
}

/// Negative log-likelihood of one CTC `target` over frames `0..t_len` and, with `need_grad`, its gradient d nll / d log_probs
/// for those frames (`[t_len * c]`, the reference library's `exp(lp) - exp(log(alpha beta) - lp + nll)` form, so it also matches
/// when fed through log_softmax; empty without `need_grad`). `None` when no alignment exists (too few frames for the labels and
/// their repeats).
fn ctc_single(lp: &impl Fn(usize, usize) -> f64, t_len: usize, c: usize, target: &[usize], blank: usize, need_grad: bool) -> Option<(f64, Vec<f64>)> {
    let neg_inf = f64::NEG_INFINITY;
    // ln(e^a + e^b + e^c), with one logarithm
    let lse3 = |a: f64, b: f64, c: f64| -> f64 {
        let m = a.max(b).max(c);
        if m == neg_inf {
            m
        } else {
            m + ((a - m).exp() + (b - m).exp() + (c - m).exp()).ln()
        }
    };
    let lse2 = |a: f64, b: f64| -> f64 {
        if a == neg_inf {
            b
        } else if b == neg_inf {
            a
        } else {
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
    };
    if t_len == 0 {
        return None;
    }
    let l = 2 * target.len() + 1;
    let mut ext = Vec::with_capacity(l);
    for &tok in target {
        ext.push(blank);
        ext.push(tok);
    }
    ext.push(blank);
    // skip transition s-2 -> s is allowed between two different non-blank labels
    let skip_ok = |s: usize| s >= 2 && ext[s] != blank && ext[s] != ext[s - 2];
    // forward variables `[t_len][l]` (they include the emission at their own time step)
    let mut alpha = vec![neg_inf; t_len * l];
    alpha[0] = lp(0, blank);
    if l > 1 {
        alpha[1] = lp(0, ext[1]);
    }
    for t in 1..t_len {
        let (done, rest) = alpha.split_at_mut(t * l);
        let (prev, cur) = (&done[(t - 1) * l..], &mut rest[..l]);
        for s in 0..l {
            let prev1 = if s > 0 { prev[s - 1] } else { neg_inf };
            let prev2 = if skip_ok(s) { prev[s - 2] } else { neg_inf };
            cur[s] = lse3(prev[s], prev1, prev2) + lp(t, ext[s]);
        }
    }
    let last = &alpha[(t_len - 1) * l..];
    let total = if l > 1 { lse2(last[l - 1], last[l - 2]) } else { last[0] };
    let nll = -total;
    if !nll.is_finite() {
        return None;
    }
    if !need_grad {
        return Some((nll, Vec::new()));
    }
    // backward variables (also including their own emission)
    let mut beta = vec![neg_inf; t_len * l];
    beta[t_len * l - 1] = lp(t_len - 1, ext[l - 1]);
    if l > 1 {
        beta[t_len * l - 2] = lp(t_len - 1, ext[l - 2]);
    }
    for t in (0..t_len - 1).rev() {
        let (head, tail) = beta.split_at_mut((t + 1) * l);
        let (cur, next) = (&mut head[t * l..], &tail[..l]);
        for s in 0..l {
            let next1 = if s + 1 < l { next[s + 1] } else { neg_inf };
            let next2 = if s + 2 < l && skip_ok(s + 2) { next[s + 2] } else { neg_inf };
            cur[s] = lse3(next[s], next1, next2) + lp(t, ext[s]);
        }
    }
    let mut grad = vec![0.0f64; t_len * c];
    let mut lab = vec![neg_inf; c];
    for t in 0..t_len {
        // log sum over the extended positions carrying each class of alpha * beta
        lab.iter_mut().for_each(|v| *v = neg_inf);
        for s in 0..l {
            lab[ext[s]] = lse2(lab[ext[s]], alpha[t * l + s] + beta[t * l + s]);
        }
        for k in 0..c {
            let v = lp(t, k);
            grad[t * c + k] = v.exp() - if lab[k] == neg_inf { 0.0 } else { (lab[k] - v + nll).exp() };
        }
    }
    Some((nll, grad))
}

/// Per-sample CTC negative log-likelihood with per-sample lengths, the reference library's `reduction="none"`.
/// `log_probs: [T, N, C]`; `targets` either `[N, S]` (padded; sample `b` uses its first `target_lengths[b]` labels) or 1-D
/// with the targets concatenated; sample `b` reads frames `0..input_lengths[b]`. Returns `[N]`. A sample with no possible
/// alignment gives `+inf`, or `0` with zero gradient when `zero_infinity`.
pub fn ctc_loss_per_sample(
    log_probs: &Tensor,
    targets: &Tensor,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
    zero_infinity: bool,
) -> Result<Tensor> {
    if log_probs.ndim() != 3 {
        return Err(Error::Msg("ctc_loss expects log_probs [T, N, C]".into()));
    }
    let (t_steps, n_batch, c) = (log_probs.shape()[0], log_probs.shape()[1], log_probs.shape()[2]);
    if blank >= c {
        return Err(Error::Msg(format!("ctc_loss: blank index {blank} >= classes {c}")));
    }
    if input_lengths.len() != n_batch || target_lengths.len() != n_batch {
        return Err(Error::Msg(format!(
            "ctc_loss: expected {n_batch} input and target lengths, got {} and {}",
            input_lengths.len(),
            target_lengths.len()
        )));
    }
    let tgt = targets.to_vec::<f64>()?;
    // start offset of each sample's labels in `tgt`
    let starts: Vec<usize> = match targets.ndim() {
        2 => {
            if targets.shape()[0] != n_batch {
                return Err(Error::Msg(format!("ctc_loss: targets have {} rows for a batch of {n_batch}", targets.shape()[0])));
            }
            let s_len = targets.shape()[1];
            if let Some(&bad) = target_lengths.iter().find(|&&l| l > s_len) {
                return Err(Error::Msg(format!("ctc_loss: target length {bad} exceeds the padded target width {s_len}")));
            }
            (0..n_batch).map(|b| b * s_len).collect()
        }
        1 => {
            let total: usize = target_lengths.iter().sum();
            if total != tgt.len() {
                return Err(Error::Msg(format!("ctc_loss: concatenated targets hold {} labels, target lengths sum to {total}", tgt.len())));
            }
            target_lengths
                .iter()
                .scan(0usize, |acc, &l| {
                    let s = *acc;
                    *acc += l;
                    Some(s)
                })
                .collect()
        }
        _ => return Err(Error::Msg("ctc_loss expects targets [N, S] or 1-D concatenated".into())),
    };
    let lp_vec = log_probs.to_vec::<f64>()?;
    let mut labels = Vec::with_capacity(n_batch);
    for b in 0..n_batch {
        let t_len = input_lengths[b];
        if t_len > t_steps {
            return Err(Error::Msg(format!("ctc_loss: input length {t_len} of sample {b} exceeds T = {t_steps}")));
        }
        let mut target = Vec::with_capacity(target_lengths[b]);
        for &v in &tgt[starts[b]..starts[b] + target_lengths[b]] {
            if !(v >= 0.0 && v.fract() == 0.0 && (v as usize) < c) {
                return Err(Error::Msg(format!("ctc_loss: label {v} of sample {b} is outside [0, {c})")));
            }
            if v as usize == blank {
                return Err(Error::Msg(format!("ctc_loss: target {b} contains the blank label {blank}")));
            }
            target.push(v as usize);
        }
        labels.push(target);
    }
    // the backward pass of the recursion only runs when somebody can ask for the gradient
    let need_grad = crate::tensor::is_grad_enabled() && log_probs.requires_grad();
    let one = |b: usize| {
        let lp = |t: usize, k: usize| lp_vec[(t * n_batch + b) * c + k];
        ctc_single(&lp, input_lengths[b], c, &labels[b], blank, need_grad)
    };
    // samples are independent
    #[cfg(feature = "rayon")]
    let results: Vec<_> = {
        use rayon::prelude::*;
        (0..n_batch).into_par_iter().map(one).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let results: Vec<_> = (0..n_batch).map(one).collect();
    let mut losses = vec![0.0f64; n_batch];
    let mut grad = vec![0.0f64; if need_grad { t_steps * n_batch * c } else { 0 }];
    for (b, result) in results.into_iter().enumerate() {
        match result {
            Some((nll, g)) => {
                losses[b] = nll;
                for (t, row) in g.chunks_exact(c).enumerate() {
                    grad[(t * n_batch + b) * c..(t * n_batch + b + 1) * c].copy_from_slice(row);
                }
            }
            None => losses[b] = if zero_infinity { 0.0 } else { f64::INFINITY },
        }
    }
    let out_layout = crate::layout::Layout::contiguous(vec![n_batch]);
    let out_storage = crate::backend::CpuStorage::F64(losses).to_dtype(&out_layout, log_probs.dtype())?;
    let storage = crate::backend::Storage::new_cpu(out_storage).to_device(&out_layout, &log_probs.device())?;
    let (lp_shape, lp_dtype, lp_device) = (log_probs.shape().to_vec(), log_probs.dtype(), log_probs.device());
    Ok(Tensor::from_op(storage, out_layout, "ctc_loss", vec![log_probs.clone()], move |grad_out| {
        let go = grad_out.to_vec::<f64>()?;
        let g: Vec<f64> = grad.iter().enumerate().map(|(i, v)| v * go[(i / c) % n_batch]).collect();
        Ok(vec![Some(Tensor::from_slice_on(&g, &lp_shape, &lp_device)?.to_dtype(lp_dtype)?)])
    }))
}

/// Connectionist Temporal Classification loss.
/// Performs dynamic-programming forward evaluation in log-space. Like `reduction="mean"` in the reference library, every sample's
/// loss is divided by its target length before averaging over the batch.
/// `log_probs: [T, N, C]`, `targets: [N, S]`, `blank: usize`, `zero_infinity: bool`.
pub fn ctc_loss(
    log_probs: &Tensor,
    targets: &Tensor,
    blank: usize,
    zero_infinity: bool,
) -> Result<Tensor> {
    if log_probs.ndim() != 3 {
        return Err(Error::Msg("ctc_loss expects log_probs [T, N, C]".into()));
    }
    let (t_steps, n_batch, c_classes) = (
        log_probs.shape()[0],
        log_probs.shape()[1],
        log_probs.shape()[2],
    );
    if blank >= c_classes {
        return Err(Error::Msg(format!(
            "blank index {blank} >= classes {c_classes}"
        )));
    }
    let (target_n, s_len) = if targets.ndim() == 2 {
        (targets.shape()[0], targets.shape()[1])
    } else {
        return Err(Error::Msg("ctc_loss expects targets [N, S]".into()));
    };
    if target_n != n_batch {
        return Err(Error::Msg(format!(
            "batch size mismatch in ctc_loss: {n_batch} vs {target_n}"
        )));
    }
    if t_steps == 0 {
        return Err(Error::Msg(
            "ctc_loss needs at least one input timestep".into(),
        ));
    }
    if n_batch == 0 {
        return Err(Error::Msg(
            "ctc_loss needs a non-empty batch (N == 0 would average over nothing)".into(),
        ));
    }

    let lp_vec = log_probs.to_vec::<f64>()?;
    let tgt_vec = targets.to_vec::<f64>()?;

    let mut batch_losses = Vec::with_capacity(n_batch);
    // d loss / d log_probs, already scaled by the 'mean' reduction (1 / (N * target length)); the reference library's convention
    // `exp(lp) - exp(log(alpha beta) - lp + nll)` is used so the result also matches when fed to log_softmax.
    let mut grad = vec![0.0f64; t_steps * n_batch * c_classes];

    for b in 0..n_batch {
        let mut sample_target = Vec::new();
        for s in 0..s_len {
            let val = tgt_vec[b * s_len + s] as isize;
            if val >= 0 && (val as usize) < c_classes {
                if val as usize == blank {
                    return Err(Error::Msg(format!(
                        "ctc_loss: target {b} contains the blank label {blank}"
                    )));
                }
                sample_target.push(val as usize);
            }
        }
        let u = sample_target.len();
        if t_steps < u {
            return Err(Error::Msg(format!(
                "ctc_loss: target {b} needs {u} frames but input has {t_steps}"
            )));
        }
        let lp = |t: usize, cls: usize| -> f64 { lp_vec[(t * n_batch + b) * c_classes + cls] };
        let Some((loss_b, g)) = ctc_single(&lp, t_steps, c_classes, &sample_target, blank, true) else {
            batch_losses.push(if zero_infinity { 0.0 } else { 1e6 });
            continue; // an impossible alignment has no meaningful gradient
        };
        let scale = 1.0 / ((u.max(1) * n_batch) as f64);
        batch_losses.push(loss_b / (u.max(1) as f64));
        for t in 0..t_steps {
            for k in 0..c_classes {
                grad[(t * n_batch + b) * c_classes + k] = g[t * c_classes + k] * scale;
            }
        }
    }

    let mean_loss = batch_losses.iter().sum::<f64>() / (n_batch as f64);
    let out_layout = crate::layout::Layout::contiguous(vec![]);
    let out_storage = crate::backend::CpuStorage::F64(vec![mean_loss]).to_dtype(&out_layout, log_probs.dtype())?;
    let storage = crate::backend::Storage::new_cpu(out_storage).to_device(&out_layout, &log_probs.device())?;
    let (lp_shape, lp_dtype, lp_device) = (log_probs.shape().to_vec(), log_probs.dtype(), log_probs.device());
    Ok(Tensor::from_op(storage, out_layout, "ctc_loss", vec![log_probs.clone()], move |grad_out| {
        let go = grad_out.to_vec::<f64>()?[0];
        let g: Vec<f64> = grad.iter().map(|v| v * go).collect();
        Ok(vec![Some(Tensor::from_slice_on(&g, &lp_shape, &lp_device)?.to_dtype(lp_dtype)?)])
    }))
}

/// CTC Loss module.
#[derive(Clone, Copy, Debug, Default)]
pub struct CTCLoss {
    pub blank: usize,
    pub zero_infinity: bool,
}
impl CTCLoss {
    pub fn new(blank: usize, zero_infinity: bool) -> Self {
        Self {
            blank,
            zero_infinity,
        }
    }
    pub fn forward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor> {
        ctc_loss(log_probs, targets, self.blank, self.zero_infinity)
    }
}

/// Viterbi CTC forced alignment: the highest-scoring frame path through the blank-interleaved target
/// `[blank, y1, blank, y2, ..., blank]`. `log_probs` is `[t, c]` row-major. Returns the extended-state index per
/// frame (state `2u + 1` is target `u`). Needs `t >= targets.len() + (adjacent repeats)`, the CTC minimum.
/// Ties keep the earlier candidate (stay, then step, then skip) and prefer ending on the final blank-free state.
pub fn ctc_forced_align(log_probs: &[f64], t: usize, c: usize, targets: &[usize], blank: usize) -> Result<Vec<usize>> {
    if t == 0 || c == 0 || log_probs.len() != t * c {
        return Err(Error::Msg(format!("ctc_forced_align: log_probs must be [t, c] = [{t}, {c}], got {} values", log_probs.len())));
    }
    if targets.is_empty() || blank >= c || targets.iter().any(|&v| v == blank || v >= c) {
        return Err(Error::Msg("ctc_forced_align: targets must be non-empty non-blank ids in [0, c)".into()));
    }
    if log_probs.iter().any(|v| !v.is_finite()) {
        return Err(Error::Msg("ctc_forced_align: log_probs must be finite".into()));
    }
    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if t < targets.len() + repeats {
        return Err(Error::Msg(format!(
            "ctc_forced_align: {} targets ({repeats} adjacent repeats) need at least {} frames, got {t}",
            targets.len(),
            targets.len() + repeats
        )));
    }
    let n_s = 2 * targets.len() + 1;
    let ext: Vec<usize> = (0..n_s).map(|s| if s % 2 == 0 { blank } else { targets[s / 2] }).collect();
    let mut prev = vec![f64::NEG_INFINITY; n_s];
    let mut cur = vec![f64::NEG_INFINITY; n_s];
    let mut back = vec![0u32; t * n_s];
    prev[0] = log_probs[ext[0]];
    prev[1] = log_probs[ext[1]];
    for ti in 1..t {
        let row = &log_probs[ti * c..(ti + 1) * c];
        for s in 0..n_s {
            let (mut best, mut arg) = (prev[s], s);
            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                arg = s - 1;
            }
            if s >= 2 && ext[s] != blank && ext[s] != ext[s - 2] && prev[s - 2] > best {
                best = prev[s - 2];
                arg = s - 2;
            }
            cur[s] = best + row[ext[s]];
            back[ti * n_s + s] = arg as u32;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut state = if prev[n_s - 1] >= prev[n_s - 2] { n_s - 1 } else { n_s - 2 };
    if prev[state] == f64::NEG_INFINITY {
        return Err(Error::Msg("ctc_forced_align: no valid alignment".into()));
    }
    let mut path = vec![0usize; t];
    for ti in (0..t).rev() {
        path[ti] = state;
        if ti > 0 {
            state = back[ti * n_s + state] as usize;
        }
    }
    Ok(path)
}

#[cfg(test)]
mod forced_align_tests {
    use super::ctc_forced_align;

    #[test]
    fn short_and_repeated_targets_align() {
        // 3 frames for 3 distinct targets (no blanks needed); the old 2U+1 rule refused this
        let mut lp = vec![-5.0; 3 * 4];
        lp[1] = 0.0;
        lp[4 + 2] = 0.0;
        lp[8 + 3] = 0.0;
        assert_eq!(ctc_forced_align(&lp, 3, 4, &[1, 2, 3], 0).unwrap(), vec![1, 3, 5]);
        // a repeated label needs a blank between: [1, 1] fits in 3 frames, not 2
        assert!(ctc_forced_align(&[-1.0; 2 * 3], 2, 3, &[1, 1], 0).is_err());
        assert_eq!(ctc_forced_align(&[-1.0; 3 * 3], 3, 3, &[1, 1], 0).unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn per_sample_ctc_honours_lengths() {
        use super::{ctc_loss, ctc_loss_per_sample};
        use crate::tensor::Tensor;
        let (t, n, c) = (6usize, 2usize, 4usize);
        let raw: Vec<f64> = (0..t * n * c).map(|i| ((i * 37 % 11) as f64) * 0.3 - 1.5).collect();
        let lp = Tensor::from_slice(&raw, &[t, n, c]).unwrap().log_softmax(2).unwrap();
        let tg = Tensor::from_slice(&[1.0, 2.0, 3.0, 1.0], &[2, 2]).unwrap();
        // full lengths: mean of nll / target length equals the batch-mean loss
        let per = ctc_loss_per_sample(&lp, &tg, &[t, t], &[2, 2], 0, false).unwrap().to_vec::<f64>().unwrap();
        let mean = ctc_loss(&lp, &tg, 0, false).unwrap().to_vec::<f64>().unwrap()[0];
        assert!(((per[0] + per[1]) / 4.0 - mean).abs() < 1e-9);
        // a shorter input reads only its first frames: same as slicing T
        let short = ctc_loss_per_sample(&lp, &tg, &[3, t], &[2, 2], 0, false).unwrap().to_vec::<f64>().unwrap();
        let sliced = ctc_loss_per_sample(&lp.narrow(0, 0, 3).unwrap(), &tg, &[3, 3], &[2, 2], 0, false).unwrap().to_vec::<f64>().unwrap();
        assert!((short[0] - sliced[0]).abs() < 1e-12 && (short[1] - per[1]).abs() < 1e-12);
        // concatenated 1-D targets with different lengths; [1, 1] in one frame is impossible -> inf, or 0
        let flat = Tensor::from_slice(&[1.0, 1.0, 3.0], &[3]).unwrap();
        let v = ctc_loss_per_sample(&lp, &flat, &[1, t], &[2, 1], 0, false).unwrap().to_vec::<f64>().unwrap();
        assert!(v[0].is_infinite() && v[1].is_finite());
        let z = ctc_loss_per_sample(&lp, &flat, &[1, t], &[2, 1], 0, true).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(z[0], 0.0);
        assert!(ctc_loss_per_sample(&lp, &tg, &[t + 1, t], &[2, 2], 0, false).is_err());
        assert!(ctc_loss_per_sample(&lp, &flat, &[t, t], &[2, 2], 0, false).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Central finite differences of a scalar loss of one tensor.
    fn numeric_grad(f: &dyn Fn(&Tensor) -> Tensor, x: &[f64], shape: &[usize]) -> Vec<f64> {
        let at = |v: &[f64]| f(&Tensor::from_slice(v, shape).unwrap()).to_vec::<f64>().unwrap()[0];
        (0..x.len())
            .map(|i| {
                let (mut hi, mut lo) = (x.to_vec(), x.to_vec());
                hi[i] += 1e-6;
                lo[i] -= 1e-6;
                (at(&hi) - at(&lo)) / 2e-6
            })
            .collect()
    }

    #[test]
    fn ctc_and_multilabel_margin_are_differentiable() {
        // CTC: gradient w.r.t. logits (through log_softmax) equals finite differences
        let raw: Vec<f64> = (0..5 * 2 * 4).map(|i| ((i * 7 % 11) as f64 - 5.0) / 3.0).collect();
        let tg = Tensor::from_slice(&[1i64, 2, 3, 2, 2, 1], &[2, 3]).unwrap();
        let f = |x: &Tensor| ctc_loss(&x.log_softmax(2).unwrap(), &tg, 0, false).unwrap();
        let x = Tensor::from_slice(&raw, &[5, 2, 4]).unwrap().requires_grad_(true);
        f(&x).backward().unwrap();
        assert_close(&x.grad().unwrap().to_vec::<f64>().unwrap(), &numeric_grad(&f, &raw, &[5, 2, 4]), 1e-6, "ctc grad");
        // multilabel margin: d loss / d x for a case with active hinge terms
        let xs = [0.3, -1.2, 2.5, 0.9, -0.4, 1.8];
        let ml = Tensor::from_slice(&[1.0f64, 2.0, -1.0, 0.0, 2.0, -1.0], &[2, 3]).unwrap();
        let g = |x: &Tensor| multilabel_margin_loss(x, &ml).unwrap();
        let x = Tensor::from_slice(&xs, &[2, 3]).unwrap().requires_grad_(true);
        g(&x).backward().unwrap();
        assert_close(&x.grad().unwrap().to_vec::<f64>().unwrap(), &numeric_grad(&g, &xs, &[2, 3]), 1e-6, "multilabel grad");
    }

    fn assert_close(got: &[f64], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() <= tol, "{what} element {i}: {g} vs {w}");
        }
    }

    #[test]
    fn multilabel_margin_and_ctc_follow_reference_conventions() {
        // multilabel_margin_loss: target classes are never the "negative" side
        let x = Tensor::from_slice(&[0.3f64, -1.2, 2.5, 0.9, -0.4, 1.8], &[2, 3]).unwrap();
        let y = Tensor::from_slice(&[1.0f64, 2.0, -1.0, 0.0, 2.0, -1.0], &[2, 3]).unwrap();
        let got = multilabel_margin_loss(&x, &y).unwrap().item::<f64>().unwrap();
        assert!((got - 0.416_666_666_666_666_7).abs() < 1e-12, "{got}");
        // the reference library ctc_loss(reduction="mean") divides each sample by its target length: 1.6509060634022887
        let raw: Vec<f64> = (0..48).map(|i| ((i * 7 % 11) as f64 - 5.0) / 3.0).collect();
        let lp = Tensor::from_slice(&raw, &[6, 2, 4]).unwrap().log_softmax(2).unwrap();
        let tg = Tensor::from_slice(&[1i64, 2, 3, 2, 2, 1], &[2, 3]).unwrap();
        let got = ctc_loss(&lp, &tg, 0, false).unwrap().item::<f64>().unwrap();
        assert!((got - 1.650_906_063_402_288_7).abs() < 1e-9, "{got}");
    }

    #[test]
    fn classification_losses_match_reference() {
        // all values and grads reference-verified (f64)
        let logits = Tensor::from_slice(&[1.0, 2.0, 3.0, 1.0, 1.0, 1.0], &[2, 3])
            .unwrap()
            .requires_grad_(true);
        let ce = cross_entropy(&logits, &[2, 0]).unwrap();
        assert!((ce.item::<f64>().unwrap() - 0.7531091265562451).abs() <= 1e-12);
        ce.backward().unwrap();
        assert_close(
            &logits.grad().unwrap().to_vec::<f64>().unwrap(),
            &[
                0.04501528658519022,
                0.12236423552739882,
                -0.1673795221125891,
                -0.33333333333333337,
                0.16666666666666666,
                0.16666666666666666,
            ],
            1e-12,
            "ce grad",
        );
        let sm = cross_entropy_with_smoothing(&logits, &[2, 0], 0.1).unwrap();
        assert!((sm.item::<f64>().unwrap() - 0.8031091265562451).abs() <= 1e-12);
        // no smoothing collapses exactly onto cross_entropy
        let hard = cross_entropy_with_smoothing(&logits, &[2, 0], 0.0).unwrap();
        assert!((hard.item::<f64>().unwrap() - 0.7531091265562451).abs() <= 1e-12);
        // extreme logits stay finite (stable formulation, reference-verified)
        let bl = Tensor::from_slice(&[50.0, -50.0, 0.0], &[3, 1]).unwrap();
        let bt = Tensor::from_slice(&[1.0, 0.0, 1.0], &[3, 1]).unwrap();
        let bce = binary_cross_entropy_with_logits(&bl, &bt).unwrap();
        assert!((bce.item::<f64>().unwrap() - 0.23104906018664842).abs() <= 1e-12);
        let fl = focal_loss(&logits, &[2, 0], 0.25, 2.0).unwrap();
        assert!((fl.item::<f64>().unwrap() - 0.06674374090810284).abs() <= 1e-12);
        // gamma = 0 reduces to alpha-weighted cross-entropy
        let fl0 = focal_loss(&logits, &[2, 0], 0.5, 0.0).unwrap();
        assert!((fl0.item::<f64>().unwrap() - 0.5 * 0.7531091265562451).abs() <= 1e-12);
        let lq = Tensor::from_slice(&[1.0, 2.0, 3.0, 1.0], &[2, 2])
            .unwrap()
            .log_softmax(1)
            .unwrap();
        let p = Tensor::from_slice(&[0.5, 0.5, 1.0, 0.0], &[2, 2]).unwrap();
        let kl = kl_div_loss(&lq, &p).unwrap();
        assert!((kl.item::<f64>().unwrap() - 0.12352125900062508).abs() <= 1e-12);
    }

    #[test]
    fn regression_and_metric_losses_match_hand_values() {
        let pred = Tensor::from_slice(&[1.0, 2.0], &[2]).unwrap();
        let tgt = Tensor::from_slice(&[0.0, 0.0], &[2]).unwrap();
        assert!((mse_loss(&pred, &tgt).unwrap().item::<f64>().unwrap() - 2.5).abs() <= 1e-12);
        assert!((l1_loss(&pred, &tgt).unwrap().item::<f64>().unwrap() - 1.5).abs() <= 1e-12);
        // huber: (0.125 + 1.0 + 2.5) / 3 (reference-verified)
        let ph = Tensor::from_slice(&[0.5, 1.5, 3.0], &[3]).unwrap();
        let th = Tensor::from_slice(&[0.0, 0.0, 0.0], &[3]).unwrap();
        let h = huber_loss(&ph, &th, 1.0).unwrap();
        assert!((h.item::<f64>().unwrap() - 1.2083333333333333).abs() <= 1e-12);
        assert!(huber_loss(&ph, &th, 0.0).is_err());
        assert!(huber_loss(&ph, &th, f64::INFINITY).is_err());
        // 1 - 1/sqrt(2) (reference-verified)
        let a = Tensor::from_slice(&[1.0, 0.0], &[1, 2]).unwrap();
        let b = Tensor::from_slice(&[1.0, 1.0], &[1, 2]).unwrap();
        let lab = Tensor::from_slice(&[1.0], &[1]).unwrap();
        let c = cosine_embedding_loss(&a, &b, &lab, 0.5).unwrap();
        assert!((c.item::<f64>().unwrap() - 0.2928932188139829).abs() <= 1e-12);
    }

    #[test]
    fn loss_validation_fails_closed() {
        let lp = Tensor::from_slice(&[0.0, 0.0, 0.0], &[1, 3]).unwrap();
        // empty batch errors (the reference library returns NaN here: deliberate divergence)
        let empty = Tensor::from_slice(&[] as &[f64], &[0, 3]).unwrap();
        assert!(nll_loss(&empty, &[]).is_err());
        assert!(focal_loss(&empty, &[], 0.25, 2.0).is_err());
        assert!(nll_loss(&lp, &[0, 1]).is_err());
        assert!(nll_loss(&lp, &[usize::MAX]).is_err());
        let bad_rank = Tensor::from_slice(&[0.0; 6], &[1, 3, 2]).unwrap();
        assert!(nll_loss(&bad_rank, &[0]).is_err());
        assert!(focal_loss(&bad_rank, &[0], 0.25, 2.0).is_err());
        let logits = Tensor::from_slice(&[1.0, 2.0, 3.0], &[1, 3]).unwrap();
        assert!(cross_entropy_with_smoothing(&logits, &[0], 1.0).is_err());
        assert!(cross_entropy_with_smoothing(&logits, &[0], -0.5).is_err());
        assert!(cross_entropy_with_smoothing(&logits, &[0], f64::NAN).is_err());
        let q = Tensor::from_slice(&[1.0, 0.0], &[1, 2]).unwrap();
        assert!(info_nce_loss(&q, &q, 0.0).is_err());
        assert!(info_nce_loss(&q, &q, f64::INFINITY).is_err());
        let k3 = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        assert!(info_nce_loss(&q, &k3, 1.0).is_err());
        assert!(compute_gae(&[1.0], &[0.0, 0.0], &[false], 0.0, 1.0, 1.0).is_err());
    }

    #[test]
    fn gae_and_policy_losses_match_hand_values() {
        // gamma = lambda = 1: A = [2, 1], R = [2, 1]
        let (a, r) = compute_gae(&[1.0, 1.0], &[0.0, 0.0], &[false, false], 0.0, 1.0, 1.0).unwrap();
        assert_close(&a, &[2.0, 1.0], 0.0, "gae adv");
        assert_close(&r, &[2.0, 1.0], 0.0, "gae ret");
        // terminal mask stops bootstrapping: A = [1, 1], R = [1, 1]
        let (a, _) = compute_gae(&[1.0, 1.0], &[0.0, 0.0], &[true, true], 9.0, 1.0, 1.0).unwrap();
        assert_close(&a, &[1.0, 1.0], 0.0, "gae terminal");
        // dpo: softplus(-1) = ln(1 + 1/e)
        let pc = Tensor::from_slice(&[1.0], &[1]).unwrap();
        let pr = Tensor::from_slice(&[0.0], &[1]).unwrap();
        let rc = Tensor::from_slice(&[0.0], &[1]).unwrap();
        let rr = Tensor::from_slice(&[0.0], &[1]).unwrap();
        let d = dpo_loss(&pc, &pr, &rc, &rr, 1.0).unwrap();
        assert!((d.item::<f64>().unwrap() - 0.3132616875182228).abs() <= 1e-9);
        // ppo with unit ratio: -mean([2, -1]) = -0.5; grads reach new_logps only
        let new = Tensor::from_slice(&[0.0, 0.0], &[2])
            .unwrap()
            .requires_grad_(true);
        let old = Tensor::from_slice(&[0.0, 0.0], &[2])
            .unwrap()
            .requires_grad_(true);
        let adv = Tensor::from_slice(&[2.0, -1.0], &[2])
            .unwrap()
            .requires_grad_(true);
        let p = ppo_clipped_loss(&new, &old, &adv, 0.2).unwrap();
        assert!((p.item::<f64>().unwrap() + 0.5).abs() <= 1e-12);
        p.backward().unwrap();
        assert!(new.grad().is_some() && old.grad().is_none() && adv.grad().is_none());
    }
}


/// exp of `src` into `dst` with the SIMD kernel (a scalar loop where it is unavailable).
fn exp_block(src: &[f32], dst: &mut [f32]) {
    if !crate::backend::simd_x86::exp_f32_slice(src, dst) {
        dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.exp());
    }
}

/// Cross-entropy of `[N, C]` `f32` host logits against integer class `targets` (`[N]`), rows equal to `ignore_index`
/// skipped, `reduction` "mean" (over the rows kept; no rows gives NaN), "sum" or "none" (`[N]`, zero for skipped rows).
/// One fused pass per row computes log-sum-exp and the loss, and the first-order backward is
/// `go * (softmax - one_hot)` in one more pass (a differentiable composite when the backward itself is recorded).
/// `Ok(None)` when the input does not qualify (another dtype or device, a strided view, a non-finite row), for the
/// caller's composed path. Targets outside `[0, C)` that are not `ignore_index` are an index error.
pub fn cross_entropy_indices_f32(logits: &Tensor, targets: &Tensor, ignore_index: i64, reduction: &str, weight: Option<&Tensor>) -> Result<Option<Tensor>> {
    use crate::backend::{CpuStorage, Storage};
    use crate::dtype::DType;
    use crate::layout::Layout;
    if logits.ndim() != 2
        || logits.dtype() != DType::F32
        || !logits.device().is_cpu()
        || targets.ndim() != 1
        || targets.dtype().is_floating_point()
        || targets.shape()[0] != logits.shape()[0]
        || !matches!(reduction, "mean" | "sum" | "none")
    {
        return Ok(None);
    }
    let (n, c) = (logits.shape()[0], logits.shape()[1]);
    if n == 0 || c == 0 {
        return Ok(None);
    }
    let tg = targets.to_vec::<i64>()?;
    for &t in &tg {
        if t != ignore_index && (t < 0 || t >= c as i64) {
            return Err(Error::IndexOutOfBounds { op: "cross_entropy", index: t as isize, dim_size: c });
        }
    }
    let keep = |i: usize| tg[i] != ignore_index;
    // class weights (`weight[target]` scales a row; `mean` divides by their sum). `None` here keeps the composed path,
    // which also owns the weight's own gradient
    let weight: Option<Vec<f32>> = match weight {
        Some(w) if w.shape() == [c] && w.dtype() == DType::F32 && w.device().is_cpu() && !w.requires_grad() => Some(w.to_vec::<f32>()?),
        Some(_) => return Ok(None),
        None => None,
    };
    let class_weight: Vec<f32> = (0..n).map(|i| if keep(i) { weight.as_ref().map_or(1.0, |w| w[tg[i] as usize]) } else { 0.0 }).collect();
    let denom: f64 = class_weight.iter().map(|&w| f64::from(w)).sum();
    let mut lse = vec![0.0f32; n];
    let mut loss = vec![0.0f64; n];
    {
        let guard = logits.storage().cpu_ref()?;
        let CpuStorage::F32(v) = &*guard else { return Ok(None) };
        let Some(range) = logits.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let x = &v[range];
        // per row: Some((log-sum-exp, loss)) or None for a non-finite row
        let row = |i: usize| -> Option<(f32, f64)> {
            let xr = &x[i * c..(i + 1) * c];
            // the vectorized max (a NaN anywhere gives NaN, which the finiteness test below sends to the fallback)
            let m = crate::backend::cpu::extremum_f32(xr, true);
            if !m.is_finite() {
                return None;
            }
            let (mut shifted, mut e) = ([0.0f32; 256], [0.0f32; 256]);
            let mut s = 0.0f64;
            for blk in xr.chunks(256) {
                let k = blk.len();
                shifted[..k].iter_mut().zip(blk).for_each(|(t, &v)| *t = v - m);
                exp_block(&shifted[..k], &mut e[..k]);
                s += crate::backend::cpu::sum_f64_of_f32(&e[..k]);
            }
            if !s.is_finite() {
                return None;
            }
            let l = m as f64 + s.ln();
            let li = if keep(i) { l - xr[tg[i] as usize] as f64 } else { 0.0 };
            Some((l as f32, li))
        };
        // rows in blocks of ~32K elements on the warm workers (a rayon task per row cost more than the row); a non-finite row
        // leaves a NaN loss (a finite row never has one), which sends the whole call to the composed fallback
        let mut rows = vec![(0.0f32, f64::NAN); n];
        let per = (32768 / c).max(1);
        if n * c >= 1 << 16 {
            crate::hot::for_chunks_mut(&mut rows, per, |ci, rs| {
                for (j, r) in rs.iter_mut().enumerate() {
                    *r = row(ci * per + j).unwrap_or((0.0, f64::NAN));
                }
            });
        } else {
            for (i, r) in rows.iter_mut().enumerate() {
                *r = row(i).unwrap_or((0.0, f64::NAN));
            }
        }
        for (i, &(l, li)) in rows.iter().enumerate() {
            if li.is_nan() {
                return Ok(None);
            }
            lse[i] = l;
            loss[i] = li;
        }
    }
    if weight.is_some() {
        loss.iter_mut().zip(&class_weight).for_each(|(l, &w)| *l *= f64::from(w));
    }
    let total: f64 = loss.iter().sum();
    let (out_vals, out_shape): (Vec<f32>, Vec<usize>) = match reduction {
        "none" => (loss.iter().map(|&v| v as f32).collect(), vec![n]),
        "sum" => (vec![total as f32], vec![]),
        _ => (vec![(total / denom) as f32], vec![]),
    };
    let out_storage = Storage::new_cpu(CpuStorage::F32(out_vals));
    let out_layout = Layout::contiguous(out_shape);
    if !(crate::tensor::is_grad_enabled() && logits.requires_grad()) {
        return Ok(Some(Tensor::from_storage(out_storage, out_layout)));
    }
    let xs = logits.clone();
    let red = reduction.to_string();
    Ok(Some(Tensor::from_op(out_storage, out_layout, "cross_entropy", vec![logits.clone()], move |g| {
        // weight of each row's gradient: the upstream gradient times the row's class weight, over the kept weight (mean), as
        // is (sum), or per row (none)
        let row_scale = |gv: &[f32], i: usize| -> f32 {
            if tg[i] == ignore_index {
                0.0
            } else {
                match red.as_str() {
                    "none" => gv[i] * class_weight[i],
                    "sum" => gv[0] * class_weight[i],
                    _ => (f64::from(gv[0]) * f64::from(class_weight[i]) / denom) as f32,
                }
            }
        };
        if crate::tensor::is_grad_enabled() {
            // recorded backward (create_graph): (softmax(x) - one_hot) * scale, built from differentiable operations
            let mut one_hot = vec![0.0f32; n * c];
            let mut keep_w = vec![0.0f32; n];
            for i in 0..n {
                if tg[i] != ignore_index {
                    one_hot[i * c + tg[i] as usize] = 1.0;
                    keep_w[i] = match red.as_str() {
                        "mean" => (f64::from(class_weight[i]) / denom) as f32,
                        _ => class_weight[i],
                    };
                }
            }
            let dev = xs.device();
            let oh = Tensor::from_slice_on(&one_hot, &[n, c], &dev)?;
            let kw = Tensor::from_slice_on(&keep_w, &[n, 1], &dev)?;
            let gcol = if red == "none" { g.reshape(&[n, 1])? } else { g.reshape(&[1, 1])? };
            let gx = xs.softmax(-1)?.sub(&oh)?.mul(&kw)?.mul(&gcol)?;
            return Ok(vec![Some(gx)]);
        }
        let gv = g.to_vec::<f32>()?;
        let guard = xs.storage().cpu_ref()?;
        let CpuStorage::F32(v) = &*guard else {
            return Err(Error::Msg("cross_entropy backward: logits storage changed".into()));
        };
        let Some(range) = xs.layout().contiguous_range_in(v.len()) else {
            return Err(Error::Msg("cross_entropy backward: logits layout changed".into()));
        };
        let x = &v[range];
        let mut out = crate::pool::take_f32(n * c).unwrap_or_else(|| vec![0.0; n * c]);
        let fill = |i: usize, o: &mut [f32]| {
            let go = row_scale(&gv, i);
            if go == 0.0 {
                o.iter_mut().for_each(|v| *v = 0.0);
                return;
            }
            let xr = &x[i * c..(i + 1) * c];
            let mut shifted = [0.0f32; 64];
            for (o_b, x_b) in o.chunks_mut(64).zip(xr.chunks(64)) {
                let k = x_b.len();
                shifted[..k].iter_mut().zip(x_b).for_each(|(t, &v)| *t = v - lse[i]);
                exp_block(&shifted[..k], o_b);
                o_b.iter_mut().for_each(|v| *v *= go);
            }
            o[tg[i] as usize] -= go;
        };
        // blocks of rows on the warm workers, from the size the forward uses (waking the rayon pool for 16K elements cost
        // more than the whole gradient)
        let per = (32768 / c).max(1);
        if n * c >= 1 << 16 {
            crate::hot::for_chunks_mut(&mut out, per * c, |b, rows| {
                for (j, o) in rows.chunks_mut(c).enumerate() {
                    fill(b * per + j, o);
                }
            });
        } else {
            out.chunks_mut(c).enumerate().for_each(|(i, o)| fill(i, o));
        }
        drop(guard);
        Ok(vec![Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(vec![n, c])))])
    })))
}
