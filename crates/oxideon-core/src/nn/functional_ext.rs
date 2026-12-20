//! Functional building blocks that `functional` offers and the layer set lacked:
//! [`scaled_dot_product_attention`], functional normalizations (`layer_norm`, `group_norm`, `instance_norm`,
//! `batch_norm`, `local_response_norm`), padding with reflect / replicate / circular modes, [`interpolate`] with
//! nearest / linear / bicubic / area resampling, `channel_shuffle` and `unflatten`, with module wrappers
//! ([`PadLayer`], [`Upsample`], [`ChannelShuffle`], [`Unflatten`], [`LocalResponseNorm`]).
//! Everything is composed from differentiable tensor ops.

use super::Module;
use crate::error::{Error, Result};
use crate::tensor::{Tensor, no_grad};

// ---------------------------------------------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------------------------------------------

/// `softmax(q k^T * scale + mask) v` over `[..., L, E]`, `[..., S, E]`, `[..., S, Ev]` tensors
/// (`scaled_dot_product_attention` without dropout).
///
/// `attn_mask` is either a boolean tensor (`true` = may attend) or an additive float mask, broadcastable to
/// `[..., L, S]`. `is_causal` applies a lower-triangular mask aligned at the top-left. `scale` defaults to
/// `1 / sqrt(E)`.
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    scale: Option<f64>,
) -> Result<Tensor> {
    if q.ndim() < 2 || k.ndim() < 2 || v.ndim() < 2 {
        return Err(Error::Msg("scaled_dot_product_attention: expects at least 2-D q, k and v".into()));
    }
    if is_causal && attn_mask.is_some() {
        return Err(Error::Msg("scaled_dot_product_attention: pass either attn_mask or is_causal".into()));
    }
    let (l, e) = (q.shape()[q.ndim() - 2], q.shape()[q.ndim() - 1]);
    let s = k.shape()[k.ndim() - 2];
    let scale = scale.unwrap_or_else(|| 1.0 / (e as f64).sqrt());
    if let Some(out) = attention_fused_cuda(q, k, v, attn_mask, is_causal, scale)? {
        return Ok(out);
    }
    if is_causal && attn_mask.is_none() && let Some(out) = attention_causal_cpu(q, k, v, scale)? {
        return Ok(out);
    }
    if !is_causal && attn_mask.is_none() && let Some(out) = attention_host_f32(q, k, v, scale)? {
        return Ok(out);
    }
    let mut scores = q.matmul(&k.transpose(-2, -1)?)?.mul_scalar(scale)?;
    if is_causal {
        let keep: Vec<bool> = (0..l * s).map(|ix| ix % s <= ix / s).collect();
        let keep = Tensor::from_slice_on(&keep, &[l, s], &q.device())?;
        scores = Tensor::where_cond(&keep, &scores, &scores.full_like(f64::NEG_INFINITY)?)?;
    }
    if let Some(m) = attn_mask {
        scores = if m.dtype() == crate::dtype::DType::Bool {
            Tensor::where_cond(&m.broadcast_to(scores.shape())?, &scores, &scores.full_like(f64::NEG_INFINITY)?)?
        } else {
            scores.add(&m.to_dtype(scores.dtype())?)?
        };
    }
    scores.softmax(-1)?.matmul(v)
}

/// Causal attention of host f32 tensors without gradients: the scaled query's scores, then the weights in one pass (the mask
/// is never built and the masked half is never exponentiated), then the weighted values. `None` for anything else (gradients
/// recorded, other dtypes and devices, a non-finite score), which the composed path handles.
pub fn attention_causal_cpu(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Option<Tensor>> {
    use crate::dtype::DType;
    if q.ndim() < 2 || k.ndim() < 2 || v.ndim() < 2 || [q, k, v].iter().any(|t| t.dtype() != DType::F32 || !t.device().is_cpu()) {
        return Ok(None);
    }
    if crate::tensor::is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad()) {
        return Ok(None);
    }
    let (l, s) = (q.shape()[q.ndim() - 2], k.shape()[k.ndim() - 2]);
    let scores = q.mul_scalar(scale)?.matmul(&k.transpose(-2, -1)?)?;
    match causal_weights_host(&scores, l, s, 1.0)? {
        Some(p) => Ok(Some(p.matmul(v)?)),
        None => Ok(None),
    }
}

/// Attention of host f32 tensors without gradients, mask or causal masking, by blocks of 64 query rows of one head on the warm
/// threads: the scaled queries' scores, their softmax and the weighted values, with the same matrix-product chains and
/// softmax rows as the composed path. Its `[.., L, S]` scores and weights each went through memory (64 heads x 512 x 512: 64
/// MB twice, 10.6 ms against the reference's 8.5); a block's stay in cache. Any strides `>= 0` (heads from a transposed `[B,
/// L, H, D]`). `None` for anything else, and when a score is not finite (the composed path's softmax handles those).
pub fn attention_host_f32(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Option<Tensor>> {
    use crate::backend::CpuStorage;
    use crate::dtype::DType;
    const RB: usize = 64;
    let nd = q.ndim();
    if nd < 2 || k.ndim() != nd || v.ndim() != nd || [q, k, v].iter().any(|t| t.dtype() != DType::F32 || !t.device().is_cpu()) {
        return Ok(None);
    }
    if crate::tensor::is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad()) {
        return Ok(None);
    }
    let lead = &q.shape()[..nd - 2];
    let (l, e, s, dv) = (q.shape()[nd - 2], q.shape()[nd - 1], k.shape()[nd - 2], v.shape()[nd - 1]);
    if k.shape()[..nd - 2] != *lead || v.shape()[..nd - 2] != *lead || k.shape()[nd - 1] != e || v.shape()[nd - 2] != s {
        return Ok(None);
    }
    let heads: usize = lead.iter().product();
    // small attention: the composed path's few calls cost less than the blocks' set-up
    if heads * l * s < 1 << 16 || e == 0 || dv == 0 || [q, k, v].iter().any(|t| t.layout().strides().iter().any(|&st| st < 0)) {
        return Ok(None);
    }
    // the element offset of head `h` (row-major over the leading dimensions), and the row / column strides of the matrices
    let base = |t: &Tensor, h: usize| -> usize {
        let (shape, strides) = (t.shape(), t.layout().strides());
        let (mut h, mut off) = (h, t.layout().offset());
        for d in (0..nd - 2).rev() {
            off += (h % shape[d]) * strides[d] as usize;
            h /= shape[d];
        }
        off
    };
    let rc = |t: &Tensor| (t.layout().strides()[nd - 2], t.layout().strides()[nd - 1]);
    // one read lock per storage: self-attention passes one tensor three times, and a second read lock on the same thread can
    // wait forever behind a queued writer
    let gq = q.storage().cpu_ref()?;
    let gk = (!k.shares_storage(q)).then(|| k.storage().cpu_ref()).transpose()?;
    let gv = (!v.shares_storage(q) && !v.shares_storage(k)).then(|| v.storage().cpu_ref()).transpose()?;
    let CpuStorage::F32(qs) = &*gq else { return Ok(None) };
    let qs: &[f32] = qs;
    let ks: &[f32] = match &gk {
        Some(g) => {
            let CpuStorage::F32(x) = &**g else { return Ok(None) };
            x
        }
        None => qs,
    };
    let vs: &[f32] = match &gv {
        Some(g) => {
            let CpuStorage::F32(x) = &**g else { return Ok(None) };
            x
        }
        None if v.shares_storage(q) => qs,
        None => ks,
    };
    let ((qr, qc), (kr, kc), (vr, vc)) = (rc(q), rc(k), rc(v));
    let total = heads * l * dv;
    let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
    let op = out.as_mut_ptr() as usize;
    let blocks = l.div_ceil(RB);
    let bad = std::sync::atomic::AtomicBool::new(false);
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    crate::hot::for_each(heads * blocks, |t| {
        let (h, r0) = (t / blocks, (t % blocks) * RB);
        let rows = RB.min(l - r0);
        SCRATCH.with_borrow_mut(|buf| {
            buf.resize(rows * e + 2 * rows * s, 0.0);
            let (qb, rest) = buf.split_at_mut(rows * e);
            let (sc, pw) = rest.split_at_mut(rows * s);
            // the scaled queries (the small operand), contiguous
            let q0 = base(q, h) as isize + r0 as isize * qr;
            for i in 0..rows {
                for j in 0..e {
                    qb[i * e + j] = qs[(q0 + i as isize * qr + j as isize * qc) as usize] * scale as f32;
                }
            }
            // SAFETY: `sc` holds rows x s; the reads of k and v lie inside their storage (checked by the callee); each task
            // writes its own rows of its own head of `out`.
            unsafe {
                crate::gemm::gemm_f32_seq_into(qb, 0, e as isize, 1, ks, base(k, h), kc, kr, sc.as_mut_ptr(), s, rows, e, s);
            }
            if sc.iter().fold(false, |b, x| b | (x.to_bits() & 0x7f80_0000 == 0x7f80_0000)) {
                bad.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            for (src, dst) in sc.chunks(s).zip(pw.chunks_mut(s)) {
                crate::backend::cpu::softmax_row_finite_f32(src, dst);
            }
            unsafe {
                crate::gemm::gemm_f32_seq_into(pw, 0, s as isize, 1, vs, base(v, h), vr, vc, (op as *mut f32).add((h * l + r0) * dv), dv, rows, s, dv);
            }
        });
    });
    drop((gq, gk, gv));
    if bad.into_inner() {
        crate::pool::give(out);
        return Ok(None);
    }
    let mut shape = lead.to_vec();
    shape.extend([l, dv]);
    Ok(Some(Tensor::from_vec(out, &shape)?))
}

/// Causal attention weights of host f32 raw `scores` `[.., l, s]` in one pass (scale, mask and softmax), `None` for other inputs.
fn causal_weights_host(scores: &Tensor, l: usize, s: usize, scale: f64) -> Result<Option<Tensor>> {
    use crate::backend::CpuStorage;
    if scores.dtype() != crate::dtype::DType::F32 || !scores.device().is_cpu() {
        return Ok(None);
    }
    let out = {
        let g = scores.storage().cpu_ref()?;
        let CpuStorage::F32(v) = &*g else { return Ok(None) };
        let Some(r) = scores.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        crate::backend::cpu::causal_scaled_softmax_f32(&v[r], l, s, scale as f32)
    };
    Ok(out.map(|data| Tensor::from_storage(crate::backend::Storage::new_cpu(CpuStorage::F32(data)), crate::layout::Layout::contiguous(scores.shape().to_vec()))))
}

/// The fused CUDA attention kernel (2-4 dimensional inputs with equal leading dimensions, head dimension up to 128). Without
/// gradients: any float type. With gradients (F32, a mask that needs none): a recorded op whose backward runs the fused
/// backward kernels, so neither direction stores the `[L, S]` scores (`create_graph` is not supported through it). `None`
/// sends the call down the composed path.
pub fn attention_fused_cuda(q: &Tensor, k: &Tensor, v: &Tensor, attn_mask: Option<&Tensor>, is_causal: bool, scale: f64) -> Result<Option<Tensor>> {
    use crate::backend::cuda_ops::AttnDims;
    use crate::dtype::DType;
    if !matches!(q.device(), crate::device::Device::Cuda(_)) || k.device() != q.device() || v.device() != q.device() {
        return Ok(None);
    }
    let needs_grad = crate::tensor::is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
    let nd = q.ndim();
    if (needs_grad && (q.dtype() != DType::F32 || attn_mask.is_some_and(|m| m.requires_grad()))) || nd > 4 || k.ndim() != nd || v.ndim() != nd || k.dtype() != q.dtype() || v.dtype() != q.dtype() || !matches!(q.dtype(), DType::F32 | DType::F64 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let lead = &q.shape()[..nd - 2];
    if k.shape()[..nd - 2] != *lead || v.shape()[..nd - 2] != *lead || k.shape()[nd - 2] != v.shape()[nd - 2] || k.shape()[nd - 1] != q.shape()[nd - 1] {
        return Ok(None);
    }
    let (l, d, s, dv) = (q.shape()[nd - 2], q.shape()[nd - 1], k.shape()[nd - 2], v.shape()[nd - 1]);
    let (bh, h) = match lead.len() {
        0 => (1, 1),
        1 => (lead[0], 1),
        _ => (lead[0] * lead[1], lead[1]),
    };
    // The kernel is a scalar one (no tensor cores): it wins when the queries are few (decoding, short prefill: one launch
    // instead of a matmul / softmax / matmul chain) or when the [L, S] scores per head would not fit in memory. A long
    // square attention is faster as the composed path, whose matrix products run on the matmul / tensor-core kernels.
    let score_bytes = bh.saturating_mul(l).saturating_mul(s).saturating_mul(q.dtype().size_in_bytes());
    // training: the stored scores, softmax and its saved input are the memory cost, so the fused path wins from smaller sizes
    let threshold = if needs_grad { 1usize << 24 } else { 1usize << 28 };
    if !(l <= 64 || score_bytes > threshold || crate::backend::cuda_ops::fused_attention_always()) {
        return Ok(None);
    }
    // an additive mask in the query dtype (a boolean one becomes 0 / -inf), broadcast to [lead.., L, S]
    let mut target = lead.to_vec();
    target.extend([l, s]);
    let mask = match attn_mask {
        None => None,
        Some(m) => {
            let additive = if m.dtype() == DType::Bool {
                let zeros = m.zeros_like()?.to_dtype(q.dtype())?;
                Tensor::where_cond(m, &zeros, &zeros.full_like(f64::NEG_INFINITY)?)?
            } else {
                m.to_dtype(q.dtype())?
            };
            match additive.broadcast_to(&target) {
                Ok(b) => Some(b),
                Err(_) => return Ok(None),
            }
        }
    };
    let (qc, kc, vc) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
    let dims = AttnDims { bh, h, l, s, d, dv };
    let mut out_shape = lead.to_vec();
    out_shape.extend([l, dv]);
    let ml = mask.as_ref().map(|m| (m.storage(), m.layout()));
    if !needs_grad {
        let storage = crate::backend::Storage::cuda_attention((qc.storage(), qc.layout()), (kc.storage(), kc.layout()), (vc.storage(), vc.layout()), ml, is_causal, scale, dims, None)?;
        return Ok(storage.map(|st| Tensor::from_storage(st, crate::layout::Layout::contiguous(out_shape))));
    }
    let lse = Tensor::zeros(&[bh * l], DType::F32, &q.device())?;
    let Some(st) = crate::backend::Storage::cuda_attention((qc.storage(), qc.layout()), (kc.storage(), kc.layout()), (vc.storage(), vc.layout()), ml, is_causal, scale, dims, Some(lse.storage()))? else {
        return Ok(None);
    };
    let out_layout = crate::layout::Layout::contiguous(out_shape.clone());
    let o_saved = Tensor::from_parts(st.clone(), out_layout.clone(), false, None);
    let (qs, ks, vs) = (qc.detach(), kc.detach(), vc.detach());
    let (q_shape, k_shape, v_shape) = (q.shape().to_vec(), k.shape().to_vec(), v.shape().to_vec());
    let backward: crate::tensor::BackwardFn = Box::new(move |g: &Tensor| {
        if crate::tensor::is_grad_enabled() {
            return Err(Error::Autograd("fused attention: create_graph (higher-order gradients) is not supported; call it without".into()));
        }
        let gc = g.contiguous()?;
        let r = crate::backend::Storage::cuda_attention_bwd(
            (qs.storage(), qs.layout()),
            (ks.storage(), ks.layout()),
            (vs.storage(), vs.layout()),
            (o_saved.storage(), o_saved.layout()),
            (gc.storage(), gc.layout()),
            lse.storage(),
            mask.as_ref().map(|m| (m.storage(), m.layout())),
            is_causal,
            scale,
            dims,
        )?
        .ok_or_else(|| Error::Msg("fused attention backward: operands left the CUDA device".into()))?;
        let mk = |st, shape: &[usize]| Tensor::from_parts(st, crate::layout::Layout::contiguous(shape), false, None);
        Ok(vec![Some(mk(r.0, &q_shape)), Some(mk(r.1, &k_shape)), Some(mk(r.2, &v_shape))])
    });
    Ok(Some(Tensor::from_parts(
        st,
        out_layout,
        true,
        Some(crate::tensor::Node { view: None, edits: crate::backend::edit_count(), op: "fused_attention", inputs: vec![q.clone(), k.clone(), v.clone()], backward }),
    )))
}

// ---------------------------------------------------------------------------------------------------------------
// Normalizations
// ---------------------------------------------------------------------------------------------------------------

fn affine(x: Tensor, weight: Option<&Tensor>, bias: Option<&Tensor>, shape: &[usize]) -> Result<Tensor> {
    let mut y = x;
    if let Some(w) = weight {
        y = y.mul(&w.reshape(shape)?)?;
    }
    if let Some(b) = bias {
        y = y.add(&b.reshape(shape)?)?;
    }
    Ok(y)
}

/// Layer normalization over the trailing `normalized_shape` dimensions.
pub fn layer_norm(
    x: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    let k = normalized_shape.len();
    if k == 0 || k > x.ndim() || x.shape()[x.ndim() - k..] != *normalized_shape {
        return Err(Error::Msg(format!(
            "layer_norm: normalized_shape {normalized_shape:?} does not match the trailing dims of {:?}",
            x.shape()
        )));
    }
    // autocast: normalization statistics are computed in float32 (and the result stays float32)
    if let Some(x32) = crate::amp::fp32_input(x)? {
        let w32 = weight.map(crate::amp::fp32_value).transpose()?;
        let b32 = bias.map(crate::amp::fp32_value).transpose()?;
        return layer_norm(&x32, normalized_shape, w32.as_ref(), b32.as_ref(), eps);
    }
    // half-width floats on the host: normalized in f32 (statistics and affine) and rounded once, through the fused row kernel (the composed
    // form rounded every intermediate and ran 5-7x the reference's time)
    if matches!(x.dtype(), crate::dtype::DType::F16 | crate::dtype::DType::BF16) && x.device().is_cpu() && x.numel() >= 4096 {
        let to32 = |t: &Tensor| -> Result<Tensor> { t.to_dtype(crate::dtype::DType::F32) };
        let (w32, b32) = (weight.map(to32).transpose()?, bias.map(to32).transpose()?);
        return layer_norm(&to32(x)?, normalized_shape, w32.as_ref(), b32.as_ref(), eps)?.to_dtype(x.dtype());
    }
    if k == 1
        && let Some(y) = layer_norm_last_f32(x, weight, bias, eps)?
    {
        return Ok(y);
    }
    if k == 1
        && let Some(y) = layer_norm_last_cuda(x, weight, bias, eps)?
    {
        return Ok(y);
    }
    layer_norm_composed(x, normalized_shape, weight, bias, eps)
}

/// Fused last-axis layer normalization of a CUDA tensor (one kernel; the composed form launched about twenty and ran slower than
/// the CPU), with the closed-form backward on the device: dx = rstd * (gy - mean(gy) - x_hat * mean(gy * x_hat)), gy = g * w.
/// `None` when the tensor is not on a CUDA device with the `.cu` kernels available, or weight / bias do not match.
fn layer_norm_last_cuda(x: &Tensor, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f64) -> Result<Option<Tensor>> {
    use crate::layout::Layout;
    let nd = x.ndim();
    let d = x.shape()[nd - 1];
    if !(x.device().is_cuda() || x.device().is_wgpu()) || d == 0 || x.numel() == 0 {
        return Ok(None);
    }
    let ok = |t: &Tensor| t.device() == x.device() && t.dtype() == x.dtype() && t.shape() == [d];
    if weight.is_some_and(|w| !ok(w)) || bias.is_some_and(|b| !ok(b)) {
        return Ok(None);
    }
    let needs_grad = crate::tensor::is_grad_enabled() && (x.requires_grad() || weight.is_some_and(Tensor::requires_grad) || bias.is_some_and(Tensor::requires_grad));
    let wc = weight.map(Tensor::contiguous).transpose()?;
    let bc = bias.map(Tensor::contiguous).transpose()?;
    let (ws, bs) = (wc.as_ref().map(Tensor::storage), bc.as_ref().map(Tensor::storage));
    // the same fused forward on wgpu (one dispatch instead of seven passes); the backward below is device-neutral
    let fused = if x.device().is_cuda() { x.storage().cuda_layer_norm(x.layout(), ws, bs, eps, needs_grad)? } else { x.storage().wgpu_layer_norm(x.layout(), ws, bs, eps, needs_grad)? };
    let Some((y, y_hat, rstd)) = fused else {
        return Ok(None);
    };
    let shape = x.shape().to_vec();
    if !needs_grad {
        return Ok(Some(Tensor::from_storage(y, Layout::contiguous(shape))));
    }
    let (Some(y_hat), Some(rstd)) = (y_hat, rstd) else { return Ok(None) };
    let mut stat_shape = shape.clone();
    stat_shape[nd - 1] = 1;
    let y_hat = Tensor::from_storage(y_hat, Layout::contiguous(shape.clone()));
    let rstd = Tensor::from_storage(rstd, Layout::contiguous(stat_shape)).to_dtype(x.dtype())?;
    let (xi, wi, bi) = (x.clone(), weight.cloned(), bias.cloned());
    let mut inputs = vec![x.clone()];
    inputs.extend(weight.cloned());
    inputs.extend(bias.cloned());
    let lead: Vec<isize> = (0..nd as isize - 1).collect();
    Ok(Some(Tensor::from_op(y, Layout::contiguous(shape), "layer_norm", inputs, move |g| {
        // only the gradients something will receive (a frozen weight skips its reduction)
        let want = (xi.requires_grad(), wi.as_ref().is_some_and(Tensor::requires_grad), bi.as_ref().is_some_and(Tensor::requires_grad));
        // create_graph: the statistics must be functions of x again
        let (yh, rs) = if crate::tensor::is_grad_enabled() {
            let c = xi.sub(&xi.mean_axis(-1, true)?)?;
            let rs = c.square()?.mean_axis(-1, true)?.add_scalar(eps)?.rsqrt()?;
            (c.mul(&rs)?, rs)
        } else {
            (y_hat.clone(), rstd.clone())
        };
        let mut grads = vec![None];
        if want.0 {
            // CUDA without create_graph: one fused kernel for dx (the composed form below is ~15 launches per LayerNorm)
            let fused = if g.device().is_cuda() && !crate::tensor::is_grad_enabled() && g.dtype() == yh.dtype() && rs.dtype() == yh.dtype() {
                let wc = wi.as_ref().map(Tensor::contiguous).transpose()?;
                g.storage()
                    .cuda_layer_norm_bwd_dx(g.layout(), yh.storage(), yh.layout(), rs.storage(), rs.layout(), wc.as_ref().map(Tensor::storage))?
                    .map(|s| Tensor::from_storage(s, Layout::contiguous(g.shape().to_vec())))
            } else {
                None
            };
            grads[0] = Some(match fused {
                Some(dx) => dx,
                None => {
                    let gy = match &wi {
                        Some(w) => g.mul(w)?,
                        None => g.clone(),
                    };
                    gy.sub(&gy.mean_axis(-1, true)?)?.sub(&yh.mul(&gy.mul(&yh)?.mean_axis(-1, true)?)?)?.mul(&rs)?
                }
            });
        }
        if wi.is_some() {
            grads.push(if want.1 {
                let gw = g.mul(&yh)?;
                Some(if lead.is_empty() { gw } else { gw.sum_axes(&lead, false)? })
            } else {
                None
            });
        }
        if bi.is_some() {
            grads.push(if want.2 { Some(if lead.is_empty() { g.clone() } else { g.sum_axes(&lead, false)? }) } else { None });
        }
        Ok(grads)
    })))
}

/// Layer normalization written as a chain of differentiable tensor operations (any dtype, device and
/// `normalized_shape`); the reference the fused kernel is tested against.
fn layer_norm_composed(x: &Tensor, normalized_shape: &[usize], weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    let k = normalized_shape.len();
    let axes: Vec<isize> = (x.ndim() - k..x.ndim()).map(|a| a as isize).collect();
    let (centered, _) = x.centered_by_mean(&axes)?;
    let var = centered.square()?.mean_axes(&axes, true)?;
    let y = centered.mul(&var.add_scalar(eps)?.rsqrt()?)?;
    affine(y, weight, bias, normalized_shape)
}

/// Fused layer normalization over the last dimension for contiguous `f32` host tensors: one pass per row computes the
/// statistics and the affine output (the composed form makes seven passes over the data and as many temporaries). `None`
/// when the input does not qualify.
///
/// Only the row statistics are kept for the backward pass (the mean as `hi + lo` and `1 / std`, as the reference library
/// keeps its mean and rstd): it recomputes the normalized rows from `x`, with the forward pass's bits, instead of holding a
/// second full-size tensor alive. Its first-order form is one more pass ([`layer_norm_bwd_f32`]); when the backward pass
/// itself is being recorded (`create_graph`) it is built from tensor operations with the statistics recomputed
/// differentiably, so higher-order gradients stay exact.
fn layer_norm_last_f32(x: &Tensor, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f64) -> Result<Option<Tensor>> {
    use crate::backend::{CpuStorage, Storage};
    use crate::dtype::DType;
    use crate::layout::Layout;
    let nd = x.ndim();
    let d = x.shape()[nd - 1];
    let host_f32 = |t: &Tensor| t.dtype() == DType::F32 && t.device().is_cpu();
    if d == 0 || x.numel() == 0 || !host_f32(x) || weight.is_some_and(|w| !host_f32(w) || w.shape() != [d]) || bias.is_some_and(|b| !host_f32(b) || b.shape() != [d]) {
        return Ok(None);
    }
    let needs_grad = crate::tensor::is_grad_enabled() && (x.requires_grad() || weight.is_some_and(Tensor::requires_grad) || bias.is_some_and(Tensor::requires_grad));
    let w = weight.map(|w| w.to_vec::<f32>()).transpose()?;
    let b = bias.map(|b| b.to_vec::<f32>()).transpose()?;
    let (n, rows) = (x.numel(), x.numel() / d);
    let mut out = crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n]);
    let mut stats = vec![[0.0f32; 3]; rows];
    {
        let guard = x.storage().cpu_ref()?;
        let CpuStorage::F32(v) = &*guard else { return Ok(None) };
        let Some(range) = x.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let src = &v[range];
        let (w, b, eps) = (w.as_deref(), b.as_deref(), eps as f32);
        // rows are grouped so each parallel task handles about 8K elements
        let group = (8192 / d).max(1);
        let mut blocks: Vec<_> = src.chunks(group * d).zip(out.chunks_mut(group * d)).zip(stats.chunks_mut(group)).collect();
        crate::hot::for_each_mut(&mut blocks, |_, ((xs, os), ss)| ln_fwd_block(xs, os, ss, w, b, eps));
    }
    let shape = x.shape().to_vec();
    let out_storage = Storage::new_cpu(CpuStorage::F32(out));
    if !needs_grad {
        return Ok(Some(Tensor::from_storage(out_storage, Layout::contiguous(shape))));
    }
    let (xi, wi, bi) = (x.clone(), weight.cloned(), bias.cloned());
    let mut inputs = vec![x.clone()];
    inputs.extend(weight.cloned());
    inputs.extend(bias.cloned());
    let lead: Vec<isize> = (0..nd as isize - 1).collect();
    Ok(Some(Tensor::from_op(out_storage, Layout::contiguous(shape), "layer_norm", inputs, move |g| {
        // only the gradients something will receive: a frozen weight, or a layer norm on a leaf input, skips those passes
        let want = (xi.requires_grad(), wi.as_ref().is_some_and(Tensor::requires_grad), bi.as_ref().is_some_and(Tensor::requires_grad));
        let (dx, gw, gb) = match layer_norm_bwd_f32(&xi, g, &stats, wi.as_ref(), want, true)? {
            Some(grads) => grads,
            // create_graph (gradient recording is on during this backward pass), or a gradient of another dtype or device:
            // tensor operations, with the statistics recomputed from x so they are functions of it again
            None => {
                let c = xi.sub(&xi.mean_axis(-1, true)?)?;
                let rs = c.square()?.mean_axis(-1, true)?.add_scalar(eps)?.rsqrt()?;
                let yh = c.mul(&rs)?;
                let col_sum = |t: Tensor| if lead.is_empty() { Ok(t) } else { t.sum_axes(&lead, false) };
                let dx = if want.0 {
                    let gy = match &wi {
                        Some(w) => g.mul(w)?,
                        None => g.clone(),
                    };
                    Some(gy.sub(&gy.mean_axis(-1, true)?)?.sub(&yh.mul(&gy.mul(&yh)?.mean_axis(-1, true)?)?)?.mul(&rs)?)
                } else {
                    None
                };
                (dx, if want.1 { Some(col_sum(g.mul(&yh)?)?) } else { None }, if want.2 { Some(col_sum(g.clone())?) } else { None })
            }
        };
        let mut grads = vec![dx];
        if wi.is_some() {
            grads.push(gw);
        }
        if bi.is_some() {
            grads.push(gb);
        }
        Ok(grads)
    })))
}

/// The gradients of a layer norm's input, weight and bias, each `None` when not computed.
type LayerNormGrads = (Option<Tensor>, Option<Tensor>, Option<Tensor>);

/// The first-order backward of [`layer_norm_last_f32`] on `f32` host rows, in one pass: `dx = rstd * (gy - mean(gy) - y_hat *
/// mean(gy * y_hat))` with `gy = g * w`, and the weight and bias gradients (the column sums of `g * y_hat` and of `g`), each
/// only when `want` asks for it. `y_hat` is recomputed from `x` and the forward pass's row statistics. The column sums
/// accumulate in `f64` per block of rows, and the blocks (their number depends only on the shape) are combined in order, so
/// the bits do not depend on the thread count. `None` while gradients are being recorded (`create_graph`) or for a gradient
/// that is not `f32` on the host. `centered: false` is the RMS norm's backward (row mean 0 in `stats`, no `mean(gy)` term).
fn layer_norm_bwd_f32(
    x: &Tensor,
    g: &Tensor,
    stats: &[[f32; 3]],
    w: Option<&Tensor>,
    want: (bool, bool, bool),
    centered: bool,
) -> Result<Option<LayerNormGrads>> {
    use crate::backend::{CpuStorage, Storage};
    use crate::dtype::DType;
    use crate::layout::Layout;
    if crate::tensor::is_grad_enabled() || g.dtype() != DType::F32 || !g.device().is_cpu() || g.shape() != x.shape() {
        return Ok(None);
    }
    let wv = w.map(|w| w.to_vec::<f32>()).transpose()?;
    // a view is copied once (the stride-0 gradient of a `.sum()` loss)
    let gc = if g.is_contiguous() { None } else { Some(g.contiguous()?) };
    let g = gc.as_ref().unwrap_or(g);
    let (xg, gg) = (x.storage().cpu_ref()?, g.storage().cpu_ref()?);
    let (CpuStorage::F32(xv), CpuStorage::F32(gv)) = (&*xg, &*gg) else { return Ok(None) };
    let (Some(xr), Some(gr)) = (x.layout().contiguous_range_in(xv.len()), g.layout().contiguous_range_in(gv.len())) else { return Ok(None) };
    let (xs, gs) = (&xv[xr], &gv[gr]);
    let (n, rows) = (xs.len(), stats.len());
    let d = n / rows;
    // at most 48 blocks, of at least ~8K elements and 4 rows (the f64 partial sums then stay below the input's size)
    let per = rows.div_ceil(48).max((8192 / d).max(4));
    let blocks = rows.div_ceil(per);
    let mut dx = if want.0 { crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n]) } else { Vec::new() };
    let dxs: Vec<&mut [f32]> = if want.0 { dx.chunks_mut(per * d).collect() } else { (0..blocks).map(|_| -> &mut [f32] { &mut [] }).collect() };
    let task = |i: usize, o: &mut [f32]| {
        let (r0, r1) = (i * per, ((i + 1) * per).min(rows));
        let mut pw = vec![0.0f64; if want.1 { d } else { 0 }];
        let mut pb = vec![0.0f64; if want.2 { d } else { 0 }];
        ln_bwd_block(&xs[r0 * d..r1 * d], &gs[r0 * d..r1 * d], &stats[r0..r1], wv.as_deref(), o, &mut pw, &mut pb, centered);
        (pw, pb)
    };
    let mut parts: Vec<(&mut [f32], (Vec<f64>, Vec<f64>))> = dxs.into_iter().map(|o| (o, Default::default())).collect();
    crate::hot::for_each_mut(&mut parts, |i, (o, part)| *part = task(i, o));
    let (mut tw, mut tb) = (vec![0.0f64; d], vec![0.0f64; d]);
    for (_, (pw, pb)) in &parts {
        tw.iter_mut().zip(pw).for_each(|(a, &v)| *a += v);
        tb.iter_mut().zip(pb).for_each(|(a, &v)| *a += v);
    }
    let host = |v: Vec<f32>, shape: &[usize]| Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(v)), Layout::contiguous(shape.to_vec()));
    let col = |t: &[f64]| host(t.iter().map(|&v| v as f32).collect(), &[d]);
    Ok(Some((want.0.then(|| host(dx, x.shape())), want.1.then(|| col(&tw)), want.2.then(|| col(&tb)))))
}

/// A block of rows of the [`layer_norm_last_f32`] forward pass, compiled with AVX2 where the CPU has it (the per-element loops
/// then vectorize 8 floats wide instead of 4).
fn ln_fwd_block(x: &[f32], out: &mut [f32], st: &mut [[f32; 3]], w: Option<&[f32]>, b: Option<&[f32]>, eps: f32) {
    #[cfg(target_arch = "x86_64")]
    if crate::backend::simd_x86::has_avx2_fma() {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(x: &[f32], out: &mut [f32], st: &mut [[f32; 3]], w: Option<&[f32]>, b: Option<&[f32]>, eps: f32) {
            ln_fwd_rows(x, out, st, w, b, eps);
        }
        // SAFETY: AVX2 was detected.
        return unsafe { avx2(x, out, st, w, b, eps) };
    }
    ln_fwd_rows(x, out, st, w, b, eps);
}

/// The rows of [`ln_fwd_block`]: each one normalized, scaled and shifted, its mean (as `hi + lo`) and `1 / std` kept.
#[inline(always)]
fn ln_fwd_rows(x: &[f32], out: &mut [f32], st: &mut [[f32; 3]], w: Option<&[f32]>, b: Option<&[f32]>, eps: f32) {
    let d = x.len() / st.len();
    for ((xr, o), s) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)).zip(st.iter_mut()) {
        // the mean as hi + lo, accumulated in f64, so a large common offset in the row does not eat the signal
        let (hi, lo) = crate::backend::cpu::center_split(xr);
        let var = crate::backend::cpu::centered_sumsq(xr, hi, lo) / d as f32;
        let r = 1.0 / (var + eps).sqrt();
        *s = [hi, lo, r];
        match (w, b) {
            (Some(w), Some(b)) => o.iter_mut().zip(xr).zip(w.iter().zip(b)).for_each(|((o, &v), (&w, &b))| *o = ((v - hi) - lo) * r * w + b),
            (Some(w), None) => o.iter_mut().zip(xr).zip(w).for_each(|((o, &v), &w)| *o = ((v - hi) - lo) * r * w),
            (None, Some(b)) => o.iter_mut().zip(xr).zip(b).for_each(|((o, &v), &b)| *o = ((v - hi) - lo) * r + b),
            (None, None) => o.iter_mut().zip(xr).for_each(|(o, &v)| *o = ((v - hi) - lo) * r),
        }
    }
}

/// A block of rows of [`layer_norm_bwd_f32`], compiled with AVX2 where the CPU has it: the rows of `dx` (unless `dx` is empty)
/// and the block's sums for the weight and bias gradients, added into `gw` and `gb` (unless those are empty).
#[allow(clippy::too_many_arguments)]
fn ln_bwd_block(x: &[f32], g: &[f32], st: &[[f32; 3]], w: Option<&[f32]>, dx: &mut [f32], gw: &mut [f64], gb: &mut [f64], centered: bool) {
    #[cfg(target_arch = "x86_64")]
    if crate::backend::simd_x86::has_avx2_fma() {
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn avx2(x: &[f32], g: &[f32], st: &[[f32; 3]], w: Option<&[f32]>, dx: &mut [f32], gw: &mut [f64], gb: &mut [f64], centered: bool) {
            ln_bwd_rows(x, g, st, w, dx, gw, gb, centered);
        }
        // SAFETY: AVX2 was detected.
        return unsafe { avx2(x, g, st, w, dx, gw, gb, centered) };
    }
    ln_bwd_rows(x, g, st, w, dx, gw, gb, centered);
}

/// The rows of [`ln_bwd_block`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ln_bwd_rows(x: &[f32], g: &[f32], st: &[[f32; 3]], w: Option<&[f32]>, dx: &mut [f32], gw: &mut [f64], gb: &mut [f64], centered: bool) {
    let d = x.len() / st.len();
    let inv = 1.0 / d as f64;
    let mut h = vec![0.0f32; d];
    let mut gy = vec![0.0f32; if w.is_some() && !dx.is_empty() { d } else { 0 }];
    let fold = |s: [f64; 8]| ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
    for (r, (&[hi, lo, rs], (xr, gr))) in st.iter().zip(x.chunks_exact(d).zip(g.chunks_exact(d))).enumerate() {
        // y_hat, with the bits the forward pass had
        h.iter_mut().zip(xr).for_each(|(h, &v)| *h = ((v - hi) - lo) * rs);
        if !gw.is_empty() {
            gw.iter_mut().zip(gr.iter().zip(&h)).for_each(|(a, (&u, &v))| *a += u as f64 * v as f64);
        }
        if !gb.is_empty() {
            gb.iter_mut().zip(gr).for_each(|(a, &u)| *a += u as f64);
        }
        if dx.is_empty() {
            continue;
        }
        let gyr: &[f32] = match w {
            Some(w) => {
                gy.iter_mut().zip(gr.iter().zip(w)).for_each(|(o, (&u, &v))| *o = u * v);
                &gy
            }
            None => gr,
        };
        // mean(gy) and mean(gy * y_hat) in f64, eight lanes each
        let (mut s1, mut s2) = ([0.0f64; 8], [0.0f64; 8]);
        let (mut ca, mut ch) = (gyr.chunks_exact(8), h.chunks_exact(8));
        for (a, v) in (&mut ca).zip(&mut ch) {
            for k in 0..8 {
                s1[k] += a[k] as f64;
                s2[k] += a[k] as f64 * v[k] as f64;
            }
        }
        let (mut m1, mut m2) = (fold(s1), fold(s2));
        for (&a, &v) in ca.remainder().iter().zip(ch.remainder()) {
            m1 += a as f64;
            m2 += a as f64 * v as f64;
        }
        let (m1, m2) = (if centered { (m1 * inv) as f32 } else { 0.0 }, (m2 * inv) as f32);
        dx[r * d..(r + 1) * d].iter_mut().zip(gyr.iter().zip(&h)).for_each(|(o, (&a, &v))| *o = rs * (a - m1 - v * m2));
    }
}

/// Root-mean-square normalization over the last axis, `x / sqrt(mean(x^2) + eps) * weight`: one fused pass on float32 host
/// rows, forward and backward (the composed form below took five passes and 5x the time of the fused layer norm).
pub fn rms_norm(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    if let Some(y) = rms_norm_last_f32(x, weight, eps)? {
        return Ok(y);
    }
    let y = x.mul(&x.square()?.mean_axis(-1, true)?.add_scalar(eps)?.rsqrt()?)?;
    match weight {
        Some(w) => y.mul(w),
        None => Ok(y),
    }
}

/// The fused [`rms_norm`] of a float32 host tensor: each row's `1 / rms` (its sum of squares in f64) kept as the layer norm's
/// row statistics with a zero mean, so the layer norm's one-pass backward serves with its `mean(gy)` term dropped.
fn rms_norm_last_f32(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Option<Tensor>> {
    use crate::backend::{CpuStorage, Storage};
    use crate::dtype::DType;
    use crate::layout::Layout;
    let nd = x.ndim();
    let host_f32 = |t: &Tensor| t.dtype() == DType::F32 && t.device().is_cpu();
    if nd == 0 || !host_f32(x) || weight.is_some_and(|w| !host_f32(w) || w.shape() != [x.shape()[nd - 1]]) {
        return Ok(None);
    }
    let d = x.shape()[nd - 1];
    if d == 0 || x.numel() == 0 {
        return Ok(None);
    }
    let needs_grad = crate::tensor::is_grad_enabled() && (x.requires_grad() || weight.is_some_and(Tensor::requires_grad));
    let w = weight.map(|w| w.to_vec::<f32>()).transpose()?;
    let (n, rows) = (x.numel(), x.numel() / d);
    let mut out = crate::pool::take_f32(n).unwrap_or_else(|| vec![0.0; n]);
    let mut stats = vec![[0.0f32; 3]; rows];
    {
        let guard = x.storage().cpu_ref()?;
        let CpuStorage::F32(v) = &*guard else { return Ok(None) };
        let Some(range) = x.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let src = &v[range];
        let w = w.as_deref();
        let group = (8192 / d).max(1);
        let mut blocks: Vec<_> = src.chunks(group * d).zip(out.chunks_mut(group * d)).zip(stats.chunks_mut(group)).collect();
        crate::hot::for_each_mut(&mut blocks, |_, ((xs, os), ss)| {
            for ((xr, o), s) in xs.chunks_exact(d).zip(os.chunks_exact_mut(d)).zip(ss.iter_mut()) {
                let r = (1.0 / (crate::backend::cpu::dot_f64_of_f32(xr, xr) / d as f64 + eps).sqrt()) as f32;
                *s = [0.0, 0.0, r];
                match w {
                    Some(w) => o.iter_mut().zip(xr).zip(w).for_each(|((o, &v), &w)| *o = v * r * w),
                    None => o.iter_mut().zip(xr).for_each(|(o, &v)| *o = v * r),
                }
            }
        });
    }
    let shape = x.shape().to_vec();
    let out_storage = Storage::new_cpu(CpuStorage::F32(out));
    if !needs_grad {
        return Ok(Some(Tensor::from_storage(out_storage, Layout::contiguous(shape))));
    }
    let (xi, wi) = (x.clone(), weight.cloned());
    let mut inputs = vec![x.clone()];
    inputs.extend(weight.cloned());
    let lead: Vec<isize> = (0..nd as isize - 1).collect();
    Ok(Some(Tensor::from_op(out_storage, Layout::contiguous(shape), "rms_norm", inputs, move |g| {
        let want = (xi.requires_grad(), wi.as_ref().is_some_and(Tensor::requires_grad), false);
        let (dx, gw, _) = match layer_norm_bwd_f32(&xi, g, &stats, wi.as_ref(), want, false)? {
            Some(grads) => grads,
            // create_graph, or a gradient of another dtype or device: tensor operations, the scale recomputed from x
            None => {
                let rs = xi.square()?.mean_axis(-1, true)?.add_scalar(eps)?.rsqrt()?;
                let yh = xi.mul(&rs)?;
                let dx = if want.0 {
                    let gy = match &wi {
                        Some(w) => g.mul(w)?,
                        None => g.clone(),
                    };
                    Some(gy.sub(&yh.mul(&gy.mul(&yh)?.mean_axis(-1, true)?)?)?.mul(&rs)?)
                } else {
                    None
                };
                let gw = if want.1 {
                    let t = g.mul(&yh)?;
                    Some(if lead.is_empty() { t } else { t.sum_axes(&lead, false)? })
                } else {
                    None
                };
                (dx, gw, None)
            }
        };
        let mut grads = vec![dx];
        if wi.is_some() {
            grads.push(gw);
        }
        Ok(grads)
    })))
}

/// Group normalization of `[N, C, ...]`.
pub fn group_norm(
    x: &Tensor,
    groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    if x.ndim() < 2 {
        return Err(Error::Msg("group_norm: expects [N, C, ...]".into()));
    }
    let c = x.shape()[1];
    if groups == 0 || c % groups != 0 {
        return Err(Error::Msg(format!("group_norm: {c} channels are not divisible by {groups} groups")));
    }
    if let Some(y) = group_norm_f32(x, groups, weight, bias, eps)? {
        return Ok(y);
    }
    group_norm_composed(x, groups, weight, bias, eps)
}

/// Group normalization as differentiable tensor operations (any dtype and device); the fused kernel's reference and its
/// `create_graph` backward.
fn group_norm_composed(x: &Tensor, groups: usize, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    let (n, c) = (x.shape()[0], x.shape()[1]);
    let grouped = x.reshape(&[n, groups, x.numel() / (n * groups).max(1)])?;
    let (centered, _) = grouped.centered_by_mean(&[-1])?;
    let var = centered.square()?.mean_axis(-1, true)?;
    let y = centered.mul(&var.add_scalar(eps)?.rsqrt()?)?.reshape(x.shape())?;
    let mut shape = vec![1; x.ndim()];
    shape[1] = c;
    affine(y, weight, bias, &shape)
}

/// Fused group normalization of contiguous `f32` host `[N, C, ...]` data: each (sample, group) row is normalized and the
/// per-channel affine applied in one pass, and only the row statistics are kept for a one-pass backward (the composed form
/// is about eight full-size passes forward and twice that backward). `None` when the input does not qualify.
fn group_norm_f32(x: &Tensor, groups: usize, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f64) -> Result<Option<Tensor>> {
    use crate::backend::{CpuStorage, Storage};
    use crate::dtype::DType;
    use crate::layout::Layout;
    let (n, c, numel) = (x.shape()[0], x.shape()[1], x.numel());
    let host_f32 = |t: &Tensor| t.dtype() == DType::F32 && t.device().is_cpu();
    if numel == 0 || !host_f32(x) || weight.is_some_and(|w| !host_f32(w) || w.shape() != [c]) || bias.is_some_and(|b| !host_f32(b) || b.shape() != [c]) {
        return Ok(None);
    }
    let needs_grad = crate::tensor::is_grad_enabled() && (x.requires_grad() || weight.is_some_and(Tensor::requires_grad) || bias.is_some_and(Tensor::requires_grad));
    let w = weight.map(|w| w.to_vec::<f32>()).transpose()?;
    let b = bias.map(|b| b.to_vec::<f32>()).transpose()?;
    let (rows, len) = (n * groups, numel / (n * groups));
    let mut out = crate::pool::take_f32(numel).unwrap_or_else(|| vec![0.0; numel]);
    let mut stats = vec![[0.0f32; 3]; rows];
    {
        let guard = x.storage().cpu_ref()?;
        let CpuStorage::F32(v) = &*guard else { return Ok(None) };
        let Some(range) = x.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let src = &v[range];
        let geo = GroupRows { w: w.as_deref(), b: b.as_deref(), groups, s: numel / (n * c), eps: eps as f32 };
        // rows are grouped so each parallel task handles about 8K elements
        let per = (8192 / len).max(1);
        let mut blocks: Vec<_> = src.chunks(per * len).zip(out.chunks_mut(per * len)).zip(stats.chunks_mut(per)).collect();
        crate::hot::for_each_mut(&mut blocks, |i, ((xs, os), ss)| gn_fwd_block(geo, i * per, xs, os, ss));
    }
    let shape = x.shape().to_vec();
    let out_storage = Storage::new_cpu(CpuStorage::F32(out));
    if !needs_grad {
        return Ok(Some(Tensor::from_storage(out_storage, Layout::contiguous(shape))));
    }
    let (xi, wi, bi) = (x.clone(), weight.cloned(), bias.cloned());
    let mut inputs = vec![x.clone()];
    inputs.extend(weight.cloned());
    inputs.extend(bias.cloned());
    Ok(Some(Tensor::from_op(out_storage, Layout::contiguous(shape), "group_norm", inputs, move |g| {
        if crate::tensor::is_grad_enabled() {
            // create_graph: differentiate the composed form, recorded so higher-order gradients stay exact
            let mut ins = vec![xi.clone()];
            ins.extend(wi.clone());
            ins.extend(bi.clone());
            let y = group_norm_composed(&xi, groups, wi.as_ref(), bi.as_ref(), eps)?;
            let wrt: Vec<usize> = (0..ins.len()).filter(|&i| ins[i].requires_grad()).collect();
            let gs = crate::tensor::grad(&[y], &wrt.iter().map(|&i| ins[i].clone()).collect::<Vec<_>>(), Some(std::slice::from_ref(g)), true)?;
            let mut res: Vec<Option<Tensor>> = vec![None; ins.len()];
            for (k, &i) in wrt.iter().enumerate() {
                res[i] = gs[k].clone();
            }
            return Ok(res);
        }
        // only the gradients something will receive
        let want = (xi.requires_grad(), wi.as_ref().is_some_and(Tensor::requires_grad), bi.as_ref().is_some_and(Tensor::requires_grad));
        let (dx, gw, gb) = group_norm_bwd_f32(&xi, g, groups, &stats, wi.as_ref(), want)?;
        let mut grads = vec![dx];
        if wi.is_some() {
            grads.push(gw);
        }
        if bi.is_some() {
            grads.push(gb);
        }
        Ok(grads)
    })))
}

/// The first-order backward of [`group_norm_f32`], one pass over `x` and `g`: per (sample, channel) the sums of `g` and of
/// `g * y_hat` (which are also the bias and weight gradients' terms), from them per row `mean(gy)` and `mean(gy * y_hat)` with
/// `gy = g * w`, then `dx = rstd * (gy - mean(gy) - y_hat * mean(gy * y_hat))` while the row is still in cache. The
/// per-channel sums are added over the samples in order, so the bits do not depend on the thread count.
fn group_norm_bwd_f32(x: &Tensor, g: &Tensor, groups: usize, stats: &[[f32; 3]], w: Option<&Tensor>, want: (bool, bool, bool)) -> Result<LayerNormGrads> {
    use crate::backend::{CpuStorage, Storage};
    use crate::dtype::DType;
    use crate::layout::Layout;
    let wv = w.map(|w| w.to_vec::<f32>()).transpose()?;
    // a view (the stride-0 gradient of a `.sum()` loss) or another dtype is copied once into contiguous f32
    let gc = if g.dtype() == DType::F32 && g.is_contiguous() { None } else { Some(g.to_dtype(DType::F32)?.contiguous()?) };
    let g = gc.as_ref().unwrap_or(g);
    let (xg, gg) = (x.storage().cpu_ref()?, g.storage().cpu_ref()?);
    let (CpuStorage::F32(xv), CpuStorage::F32(gv)) = (&*xg, &*gg) else { return Err(Error::Msg("group_norm backward: expects float32 host data".into())) };
    let (Some(xr), Some(gr)) = (x.layout().contiguous_range_in(xv.len()), g.layout().contiguous_range_in(gv.len())) else {
        return Err(Error::Msg("group_norm backward: expects contiguous data".into()));
    };
    let (xs, gs) = (&xv[xr], &gv[gr]);
    if gs.len() != xs.len() {
        return Err(Error::Msg(format!("group_norm backward: gradient of {} values for {}", gs.len(), xs.len())));
    }
    let (n, c, numel) = (x.shape()[0], x.shape()[1], xs.len());
    let (rows, len, cpg) = (stats.len(), numel / stats.len(), c / groups);
    let geo = GroupRows { w: wv.as_deref(), b: None, groups, s: numel / (n * c), eps: 0.0 };
    let mut dx = if want.0 { crate::pool::take_f32(numel).unwrap_or_else(|| vec![0.0; numel]) } else { Vec::new() };
    let mut sums = vec![[0.0f64; 2]; n * c];
    let per = (8192 / len).max(1);
    let tasks = rows.div_ceil(per);
    let dxs: Vec<&mut [f32]> = if want.0 { dx.chunks_mut(per * len).collect() } else { (0..tasks).map(|_| -> &mut [f32] { &mut [] }).collect() };
    let mut blocks: Vec<_> = xs.chunks(per * len).zip(gs.chunks(per * len)).zip(stats.chunks(per)).zip(sums.chunks_mut(per * cpg)).zip(dxs).collect();
    crate::hot::for_each_mut(&mut blocks, |i, ((((xb, gb), sb), mb), db)| gn_bwd_block(geo, i * per, xb, gb, sb, mb, db));
    drop(blocks);
    // the weight and bias gradients: the per-(sample, channel) sums added over the samples, in order
    let col = |k: usize| -> Vec<f32> { (0..c).map(|ch| (0..n).map(|s| sums[s * c + ch][k]).sum::<f64>() as f32).collect() };
    let host = |v: Vec<f32>, shape: &[usize]| Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(v)), Layout::contiguous(shape.to_vec()));
    Ok((want.0.then(|| host(dx, x.shape())), want.1.then(|| host(col(1), &[c])), want.2.then(|| host(col(0), &[c]))))
}

/// What a block of group-norm rows needs besides its data: the per-channel weight and bias, the group count, the size `s`
/// of one channel of one sample, and eps.
#[derive(Clone, Copy)]
struct GroupRows<'a> {
    w: Option<&'a [f32]>,
    b: Option<&'a [f32]>,
    groups: usize,
    s: usize,
    eps: f32,
}

/// A block of rows of the [`group_norm_f32`] forward pass, starting at row `row0`, compiled with AVX2 where the CPU has it.
fn gn_fwd_block(geo: GroupRows, row0: usize, x: &[f32], out: &mut [f32], st: &mut [[f32; 3]]) {
    #[cfg(target_arch = "x86_64")]
    if crate::backend::simd_x86::has_avx2_fma() {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(geo: GroupRows, row0: usize, x: &[f32], out: &mut [f32], st: &mut [[f32; 3]]) {
            gn_fwd_rows(geo, row0, x, out, st);
        }
        // SAFETY: AVX2 was detected.
        return unsafe { avx2(geo, row0, x, out, st) };
    }
    gn_fwd_rows(geo, row0, x, out, st);
}

/// The rows of [`gn_fwd_block`]: the statistics of each row (the mean as `hi + lo`, as in the layer norm, and `1 / std`),
/// then each of its channels normalized, scaled and shifted.
#[inline(always)]
fn gn_fwd_rows(geo: GroupRows, row0: usize, x: &[f32], out: &mut [f32], st: &mut [[f32; 3]]) {
    let len = x.len() / st.len();
    let cpg = len / geo.s;
    for (i, ((xr, o), stat)) in x.chunks_exact(len).zip(out.chunks_exact_mut(len)).zip(st.iter_mut()).enumerate() {
        let (hi, lo) = crate::backend::cpu::center_split(xr);
        let var = crate::backend::cpu::centered_sumsq(xr, hi, lo) / len as f32;
        let r = 1.0 / (var + geo.eps).sqrt();
        *stat = [hi, lo, r];
        let ch0 = (row0 + i) % geo.groups * cpg;
        for (k, (xc, oc)) in xr.chunks_exact(geo.s).zip(o.chunks_exact_mut(geo.s)).enumerate() {
            let (w, b) = (geo.w.map_or(1.0, |w| w[ch0 + k]), geo.b.map_or(0.0, |b| b[ch0 + k]));
            oc.iter_mut().zip(xc).for_each(|(o, &v)| *o = ((v - hi) - lo) * r * w + b);
        }
    }
}

/// A block of rows of [`group_norm_bwd_f32`], starting at row `row0`, compiled with AVX2 where the CPU has it: each row's
/// per-channel sums into `sums`, and its `dx` (unless `dx` is empty).
fn gn_bwd_block(geo: GroupRows, row0: usize, x: &[f32], g: &[f32], st: &[[f32; 3]], sums: &mut [[f64; 2]], dx: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::backend::simd_x86::has_avx2_fma() {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(geo: GroupRows, row0: usize, x: &[f32], g: &[f32], st: &[[f32; 3]], sums: &mut [[f64; 2]], dx: &mut [f32]) {
            gn_bwd_rows(geo, row0, x, g, st, sums, dx);
        }
        // SAFETY: AVX2 was detected.
        return unsafe { avx2(geo, row0, x, g, st, sums, dx) };
    }
    gn_bwd_rows(geo, row0, x, g, st, sums, dx);
}

/// The rows of [`gn_bwd_block`].
#[inline(always)]
fn gn_bwd_rows(geo: GroupRows, row0: usize, x: &[f32], g: &[f32], st: &[[f32; 3]], sums: &mut [[f64; 2]], dx: &mut [f32]) {
    let len = x.len() / st.len();
    let (s, cpg) = (geo.s, len / geo.s);
    let inv = 1.0 / len as f64;
    let fold = |v: [f64; 8]| ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
    for (i, ((&[hi, lo, r], (xr, gr)), sr)) in st.iter().zip(x.chunks_exact(len).zip(g.chunks_exact(len))).zip(sums.chunks_exact_mut(cpg)).enumerate() {
        let ch0 = (row0 + i) % geo.groups * cpg;
        let (mut m1, mut m2) = (0.0f64, 0.0f64);
        for (k, sk) in sr.iter_mut().enumerate() {
            // sum(g) and sum(g * y_hat) over the channel, eight lanes each; y_hat with the forward pass's bits
            let (xc, gc) = (&xr[k * s..(k + 1) * s], &gr[k * s..(k + 1) * s]);
            let (mut a, mut b) = ([0.0f64; 8], [0.0f64; 8]);
            let (mut cx, mut cg) = (xc.chunks_exact(8), gc.chunks_exact(8));
            for (xv, gv) in (&mut cx).zip(&mut cg) {
                for l in 0..8 {
                    let h = ((xv[l] - hi) - lo) * r;
                    a[l] += gv[l] as f64;
                    b[l] += gv[l] as f64 * h as f64;
                }
            }
            let (mut sa, mut sb) = (fold(a), fold(b));
            for (&xv, &gv) in cx.remainder().iter().zip(cg.remainder()) {
                let h = ((xv - hi) - lo) * r;
                sa += gv as f64;
                sb += gv as f64 * h as f64;
            }
            *sk = [sa, sb];
            let wk = geo.w.map_or(1.0, |w| w[ch0 + k]) as f64;
            m1 += wk * sa;
            m2 += wk * sb;
        }
        if dx.is_empty() {
            continue;
        }
        let (m1, m2) = ((m1 * inv) as f32, (m2 * inv) as f32);
        let dr = &mut dx[i * len..(i + 1) * len];
        for (k, ((dc, xc), gc)) in dr.chunks_exact_mut(s).zip(xr.chunks_exact(s)).zip(gr.chunks_exact(s)).enumerate() {
            let wk = geo.w.map_or(1.0, |w| w[ch0 + k]);
            dc.iter_mut().zip(xc.iter().zip(gc)).for_each(|(o, (&xv, &gv))| *o = r * (gv * wk - m1 - ((xv - hi) - lo) * r * m2));
        }
    }
}

/// Instance normalization of `[N, C, ...]` (each channel of each sample normalized separately).
pub fn instance_norm(x: &Tensor, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    if x.ndim() < 3 {
        return Err(Error::Msg("instance_norm: expects [N, C, spatial...]".into()));
    }
    group_norm(x, x.shape()[1], weight, bias, eps)
}

/// Batch normalization of `[N, C, ...]`. In training mode the batch statistics are used and the running
/// statistics are updated in place with `momentum` (unbiased variance); otherwise the running
/// statistics are used.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm(
    x: &Tensor,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> Result<Tensor> {
    if x.ndim() < 2 {
        return Err(Error::Msg("batch_norm: expects [N, C, ...]".into()));
    }
    let c = x.shape()[1];
    let mut shape = vec![1; x.ndim()];
    shape[1] = c;
    let axes: Vec<isize> = (0..x.ndim() as isize).filter(|&a| a != 1).collect();
    let stats = running_mean.zip(running_var);
    let mut batch_centered: Option<Tensor> = None;
    let (mean, var) = if let (false, Some((rm_, rv_))) = (training, stats) {
        (rm_.reshape(&shape)?, rv_.reshape(&shape)?)
    } else {
        let (centered, mean) = x.centered_by_mean(&axes)?;
        let var = centered.square()?.mean_axes(&axes, true)?;
        batch_centered = Some(centered);
        if training {
            let count = (x.numel() / c.max(1)) as f64;
            if count <= 1.0 {
                return Err(Error::Msg("batch_norm: expected more than one value per channel in training".into()));
            }
            no_grad(|| -> Result<()> {
                if let Some(rm) = running_mean {
                    let m = mean.detach().reshape(&[c])?;
                    rm.assign(&rm.mul_scalar(1.0 - momentum)?.add(&m.mul_scalar(momentum)?)?)?;
                }
                if let Some(rv) = running_var {
                    let unbiased = var.detach().reshape(&[c])?.mul_scalar(count / (count - 1.0))?;
                    rv.assign(&rv.mul_scalar(1.0 - momentum)?.add(&unbiased.mul_scalar(momentum)?)?)?;
                }
                Ok(())
            })?;
        }
        (mean, var)
    };
    let centered = match batch_centered {
        Some(c) => c,
        None => x.sub(&mean)?,
    };
    let y = centered.mul(&var.add_scalar(eps)?.rsqrt()?)?;
    affine(y, weight, bias, &shape)
}

/// Local response normalization across channels of `[N, C, ...]`.
pub fn local_response_norm(x: &Tensor, size: usize, alpha: f64, beta: f64, k: f64) -> Result<Tensor> {
    if x.ndim() < 3 || size == 0 {
        return Err(Error::Msg("local_response_norm: expects [N, C, spatial...] and size >= 1".into()));
    }
    let c = x.shape()[1];
    let sq = x.square()?;
    // zero-pad the channel axis by size/2 in front and (size - 1)/2 behind, then average windows of `size`
    let mut pads = vec![(0, 0); x.ndim()];
    pads[1] = (size / 2, (size - 1) / 2);
    let padded = sq.pad(&pads, 0.0)?;
    let mut acc = padded.narrow(1, 0, c)?;
    for i in 1..size {
        acc = acc.add(&padded.narrow(1, i, c)?)?;
    }
    let div = acc.mul_scalar(alpha / size as f64)?.add_scalar(k)?.powf(beta)?;
    x.div(&div)
}

// ---------------------------------------------------------------------------------------------------------------
// Padding
// ---------------------------------------------------------------------------------------------------------------

/// Padding mode of [`pad_mode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PadMode {
    Constant(f64),
    /// Mirror without repeating the edge value.
    Reflect,
    /// Repeat the edge value.
    Replicate,
    /// Wrap around.
    Circular,
}

/// Pads `x` like `pad`: `pads` lists `(before, after)` pairs starting from the **last**
/// dimension.
pub fn pad_mode(x: &Tensor, pads: &[(usize, usize)], mode: PadMode) -> Result<Tensor> {
    if pads.len() > x.ndim() {
        return Err(Error::Msg(format!("pad: {} pad pairs for a {}-d tensor", pads.len(), x.ndim())));
    }
    if let PadMode::Constant(v) = mode {
        let mut per_dim = vec![(0, 0); x.ndim()];
        for (i, &p) in pads.iter().enumerate() {
            per_dim[x.ndim() - 1 - i] = p;
        }
        return x.pad(&per_dim, v);
    }
    let mut out = x.clone();
    for (i, &(before, after)) in pads.iter().enumerate() {
        if before == 0 && after == 0 {
            continue;
        }
        let dim = x.ndim() - 1 - i;
        let n = x.shape()[dim] as i64;
        if n == 0 {
            return Err(Error::Msg("pad: cannot pad an empty dimension".into()));
        }
        if mode == PadMode::Reflect && (before as i64 >= n || after as i64 >= n) {
            return Err(Error::Msg(format!("pad: reflect padding ({before}, {after}) must be smaller than the size {n}")));
        }
        if mode == PadMode::Circular && (before as i64 > n || after as i64 > n) {
            return Err(Error::Msg(format!("pad: circular padding ({before}, {after}) must not exceed the size {n}")));
        }
        let idx: Vec<i64> = (-(before as i64)..n + after as i64)
            .map(|j| match mode {
                PadMode::Reflect => {
                    if j < 0 { -j } else if j >= n { 2 * (n - 1) - j } else { j }
                }
                PadMode::Replicate => j.clamp(0, n - 1),
                _ => j.rem_euclid(n),
            })
            .collect();
        let idx = Tensor::from_slice_on(&idx, &[idx.len()], &x.device())?;
        out = out.index_select(dim as isize, &idx)?;
    }
    Ok(out)
}

/// Padding layer for any rank; pairs start from the last dimension.
pub struct PadLayer {
    pub pads: Vec<(usize, usize)>,
    pub mode: PadMode,
}

impl PadLayer {
    /// Same amount on both sides of the last `dims` dimensions.
    pub fn uniform(amount: usize, dims: usize, mode: PadMode) -> Self {
        Self { pads: vec![(amount, amount); dims], mode }
    }
}

impl Module for PadLayer {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        pad_mode(input, &self.pads, self.mode)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Resampling
// ---------------------------------------------------------------------------------------------------------------

/// Resampling kernel of [`interpolate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpMode {
    Nearest,
    NearestExact,
    /// (Bi / tri)linear.
    Linear,
    Bicubic,
    /// Adaptive average pooling.
    Area,
}

fn cubic_weights(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let w = |x: f64| {
        let x = x.abs();
        if x <= 1.0 {
            ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
        } else {
            0.0
        }
    };
    [w(t + 1.0), w(t), w(1.0 - t), w(2.0 - t)]
}

/// Row-major `[out, inp]` resampling matrix of one dimension.
fn resample_matrix(inp: usize, out: usize, mode: InterpMode, align_corners: bool, scale_hint: Option<f64>) -> Vec<f64> {
    let mut m = vec![0.0; out * inp];
    let scale = if align_corners && out > 1 {
        (inp as f64 - 1.0) / (out as f64 - 1.0)
    } else if let Some(s) = scale_hint {
        1.0 / s
    } else {
        inp as f64 / out as f64
    };
    let last = inp as i64 - 1;
    for o in 0..out {
        match mode {
            InterpMode::Nearest => {
                let s = scale_hint.map_or(inp as f64 / out as f64, |s| 1.0 / s);
                let src = ((o as f64 * s).floor() as i64).min(last);
                m[o * inp + src.max(0) as usize] = 1.0;
            }
            InterpMode::NearestExact => {
                let s = scale_hint.map_or(inp as f64 / out as f64, |s| 1.0 / s);
                let src = (((o as f64 + 0.5) * s).floor() as i64).min(last);
                m[o * inp + src.max(0) as usize] = 1.0;
            }
            InterpMode::Linear => {
                let src = if align_corners { o as f64 * scale } else { ((o as f64 + 0.5) * scale - 0.5).max(0.0) };
                let i0 = (src.floor() as i64).min(last);
                let i1 = (i0 + 1).min(last);
                let frac = src - i0 as f64;
                m[o * inp + i0 as usize] += 1.0 - frac;
                m[o * inp + i1 as usize] += frac;
            }
            InterpMode::Bicubic => {
                let src = if align_corners { o as f64 * scale } else { (o as f64 + 0.5) * scale - 0.5 };
                let i0 = src.floor();
                let w = cubic_weights(src - i0);
                for (k, wk) in w.iter().enumerate() {
                    let idx = (i0 as i64 - 1 + k as i64).clamp(0, last) as usize;
                    m[o * inp + idx] += wk;
                }
            }
            InterpMode::Area => {
                let start = (o * inp) / out;
                let end = ((o + 1) * inp).div_ceil(out);
                let wgt = 1.0 / (end - start) as f64;
                for i in start..end {
                    m[o * inp + i] = wgt;
                }
            }
        }
    }
    m
}

/// Resizes the spatial dimensions of `[N, C, spatial...]`. Give either the
/// output `size` (one entry per spatial dim) or `scale_factor` (one entry per spatial dim). `align_corners` only
/// affects `Linear` and `Bicubic`.
pub fn interpolate(
    x: &Tensor,
    size: Option<&[usize]>,
    scale_factor: Option<&[f64]>,
    mode: InterpMode,
    align_corners: bool,
) -> Result<Tensor> {
    if x.ndim() < 3 {
        return Err(Error::Msg("interpolate: expects [N, C, spatial...]".into()));
    }
    let nsp = x.ndim() - 2;
    let in_sizes = &x.shape()[2..];
    let (out_sizes, hints): (Vec<usize>, Vec<Option<f64>>) = match (size, scale_factor) {
        (Some(s), None) if s.len() == nsp => (s.to_vec(), vec![None; nsp]),
        (None, Some(f)) if f.len() == nsp => (
            in_sizes.iter().zip(f).map(|(&i, &s)| (i as f64 * s).floor() as usize).collect(),
            f.iter().map(|&s| Some(s)).collect(),
        ),
        _ => return Err(Error::Msg(format!("interpolate: give exactly one of size / scale_factor with {nsp} entries"))),
    };
    if out_sizes.contains(&0) || in_sizes.contains(&0) {
        return Err(Error::Msg("interpolate: input and output sizes must be positive".into()));
    }
    // refuse outputs (and per-axis resampling matrices) that can never fit before reserving them: a huge size used
    // to abort the process on the allocation
    let mut out_shape = x.shape()[..2].to_vec();
    out_shape.extend_from_slice(&out_sizes);
    crate::limits::check_elements("interpolate", &out_sizes)?;
    crate::limits::check_elements("interpolate", &out_shape)?;
    for (&i, &o) in in_sizes.iter().zip(&out_sizes) {
        crate::limits::check_elements("interpolate", &[i.max(1), o])?;
    }
    if mode == InterpMode::Area && (1..=3).contains(&nsp) {
        // the reference's area mode is adaptive average pooling: exact windows (the resampling matmul summed every
        // input of a row with zero weights, so one inf or NaN turned the whole row into NaN)
        return super::conv_ext::adaptive_avg_pool_nd(x, &out_sizes);
    }
    // linear / bicubic keep the resampling matmul for finite data (one GEMM per axis, faster than tap gathers); an
    // inf or NaN anywhere would leak through its zero weights (0 * inf = NaN) into the whole row, so such inputs, and
    // every nearest mode, read their taps with index_select instead, the reference's own formula
    let taps_only = matches!(mode, InterpMode::Nearest | InterpMode::NearestExact)
        || !x.dtype().is_floating_point()
        || !no_grad(|| x.isfinite()?.all())?.item::<bool>()?;
    let mut y = x.clone();
    for d in 0..nsp {
        let axis = (d + 2) as isize;
        let (n_in, n_out) = (in_sizes[d], out_sizes[d]);
        if n_in == n_out && !matches!(mode, InterpMode::Bicubic | InterpMode::Linear) {
            continue;
        }
        // host f32 linear / bicubic: the 2 / 4 taps of every output as one fused gather (and a scatter backward), whatever the
        // values (an inf or NaN reaches only the outputs that read it, as in `resample_taps`); the dense `[out, in]` matrix of the
        // matmul form made 1-D resizing quadratic in the length
        if matches!(mode, InterpMode::Linear | InterpMode::Bicubic) && x.dtype() == crate::dtype::DType::F32 && x.device().is_cpu() {
            let taps = std::sync::Arc::new(build_taps(n_in, n_out, mode, align_corners, hints[d]));
            y = resample_axis_f32(&y, d + 2, &taps, false)?;
            continue;
        }
        let m = resample_matrix(n_in, n_out, mode, align_corners, hints[d]);
        if taps_only {
            y = resample_taps(&y, d + 2, &m, n_in, n_out, mode, align_corners, hints[d])?;
            continue;
        }
        // [in, out] so that (… , in) @ (in, out) resamples the last axis
        let wt = Tensor::from_slice_on(&m, &[n_out, n_in], &x.device())?.to_dtype(x.dtype())?.t()?;
        y = y.transpose(axis, -1)?.matmul(&wt)?.transpose(axis, -1)?;
    }
    Ok(y)
}

/// The clamped source positions and weights of every output of a linear (2 taps) or bicubic (4 taps) resampling of one axis.
struct Taps {
    n_in: usize,
    n_out: usize,
    k: usize,
    idx: Vec<u32>,
    w: Vec<f32>,
}

fn build_taps(n_in: usize, n_out: usize, mode: InterpMode, align_corners: bool, hint: Option<f64>) -> Taps {
    let scale = if align_corners && n_out > 1 {
        (n_in as f64 - 1.0) / (n_out as f64 - 1.0)
    } else if let Some(s) = hint {
        1.0 / s
    } else {
        n_in as f64 / n_out as f64
    };
    let last = n_in as i64 - 1;
    let k = if mode == InterpMode::Bicubic { 4 } else { 2 };
    let (mut idx, mut w) = (vec![0u32; n_out * k], vec![0.0f32; n_out * k]);
    for o in 0..n_out {
        if mode == InterpMode::Bicubic {
            let src = if align_corners { o as f64 * scale } else { (o as f64 + 0.5) * scale - 0.5 };
            let i0 = src.floor();
            let cw = cubic_weights(src - i0);
            for t in 0..4 {
                idx[o * 4 + t] = (i0 as i64 - 1 + t as i64).clamp(0, last) as u32;
                w[o * 4 + t] = cw[t] as f32;
            }
        } else {
            let src = if align_corners { o as f64 * scale } else { ((o as f64 + 0.5) * scale - 0.5).max(0.0) };
            let i0 = (src.floor() as i64).min(last);
            idx[o * 2] = i0 as u32;
            idx[o * 2 + 1] = (i0 + 1).min(last) as u32;
            w[o * 2] = (1.0 - (src - i0 as f64)) as f32;
            w[o * 2 + 1] = (src - i0 as f64) as f32;
        }
    }
    Taps { n_in, n_out, k, idx, w }
}

/// Shared mutable pointer for the disjoint blocks the resampling kernels write.
struct SendPtr(*mut f32);
// SAFETY: every task writes only its own rows / column blocks
unsafe impl Sync for SendPtr {}
unsafe impl Send for SendPtr {}
impl SendPtr {
    fn at(&self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

/// Applies `taps` along `axis` of a host f32 tensor (`transpose` false: `[.., n_in, ..] -> [.., n_out, ..]`, each output the
/// weighted sum of its taps; true: the adjoint, scattering each input row's weighted copies onto the taps). The two are each
/// other's backward, so gradients of any order stay on these kernels.
fn resample_axis_f32(y: &Tensor, axis: usize, taps: &std::sync::Arc<Taps>, transpose: bool) -> Result<Tensor> {
    use crate::backend::{CpuStorage, Storage};
    let y = y.contiguous()?;
    let (outer, inner): (usize, usize) = (y.shape()[..axis].iter().product(), y.shape()[axis + 1..].iter().product());
    let (src_n, dst_n) = if transpose { (taps.n_out, taps.n_in) } else { (taps.n_in, taps.n_out) };
    if y.shape()[axis] != src_n {
        return Err(Error::Msg(format!("resample: axis {axis} has {} entries, expected {src_n}", y.shape()[axis])));
    }
    let total = outer * dst_n * inner;
    let mut out: Vec<f32> = crate::pool::take::<f32>(total).unwrap_or_default();
    if out.len() != total {
        out = vec![0.0f32; total];
    }
    let k = taps.k;
    let ran = crate::ops::with_f32_host(&y, |x| {
        if inner == 1 {
            // the last axis: rows of scalars (whole outputs rows per task; a slice per element cost more than the arithmetic)
            let oc = (16384 / dst_n.max(1)).max(1);
            crate::hot::for_chunks_mut(&mut out, oc * dst_n, |ci, blk| {
                for (r, orow) in blk.chunks_mut(dst_n).enumerate() {
                    let o = ci * oc + r;
                    let xrow = &x[o * src_n..(o + 1) * src_n];
                    if !transpose {
                        for (j, d) in orow.iter_mut().enumerate() {
                            let (ti, tw) = (&taps.idx[j * k..j * k + k], &taps.w[j * k..j * k + k]);
                            let mut acc = xrow[ti[0] as usize] * tw[0];
                            for t in 1..k {
                                acc += xrow[ti[t] as usize] * tw[t];
                            }
                            *d = acc;
                        }
                    } else {
                        orow.fill(0.0);
                        for t in 0..k {
                            for (j, &v) in xrow.iter().enumerate() {
                                orow[taps.idx[j * k + t] as usize] += v * taps.w[j * k + t];
                            }
                        }
                    }
                }
            });
        } else if !transpose {
            // output rows in blocks of about 16K elements
            let rows_per = (16384 / inner.max(1)).max(1);
            crate::hot::for_chunks_mut(&mut out, rows_per * inner, |ci, blk| {
                for (r, row) in blk.chunks_mut(inner).enumerate() {
                    let g = ci * rows_per + r;
                    let (o, j) = (g / dst_n, g % dst_n);
                    let base = o * src_n * inner;
                    let (ti, tw) = (&taps.idx[j * k..j * k + k], &taps.w[j * k..j * k + k]);
                    let first = &x[base + ti[0] as usize * inner..][..inner];
                    for (d, &v) in row.iter_mut().zip(first) {
                        *d = v * tw[0];
                    }
                    for t in 1..k {
                        let srow = &x[base + ti[t] as usize * inner..][..inner];
                        for (d, &v) in row.iter_mut().zip(srow) {
                            *d += v * tw[t];
                        }
                    }
                }
            });
        } else {
            // tasks own an (outer block, column block) of the result, zero it, then scatter every tap in order
            let ib = inner.clamp(1, 4096);
            let nib = inner.div_ceil(ib);
            let oc = (16384 / (dst_n * ib).max(1)).max(1);
            let p = SendPtr(out.as_mut_ptr());
            crate::hot::for_each(outer.div_ceil(oc) * nib, |u| {
                let (ob, bi) = (u / nib, u % nib);
                let (i0, i1) = (bi * ib, ((bi + 1) * ib).min(inner));
                for o in ob * oc..((ob + 1) * oc).min(outer) {
                    for n in 0..dst_n {
                        // SAFETY: this task's (o, block) columns of row n; no other task writes them
                        unsafe { std::slice::from_raw_parts_mut(p.at((o * dst_n + n) * inner + i0), i1 - i0) }.fill(0.0);
                    }
                    for t in 0..k {
                        for j in 0..src_n {
                            let (dst_row, wt) = (taps.idx[j * k + t] as usize, taps.w[j * k + t]);
                            let srow = &x[(o * src_n + j) * inner + i0..(o * src_n + j) * inner + i1];
                            // SAFETY: as above
                            let drow = unsafe { std::slice::from_raw_parts_mut(p.at((o * dst_n + dst_row) * inner + i0), i1 - i0) };
                            for (d, &v) in drow.iter_mut().zip(srow) {
                                *d += v * wt;
                            }
                        }
                    }
                }
            });
        }
    })?;
    if ran.is_none() {
        return Err(Error::Msg("resample: expected host f32 data".into()));
    }
    let mut shape = y.shape().to_vec();
    shape[axis] = dst_n;
    let value = Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), crate::layout::Layout::contiguous(shape));
    if !(crate::tensor::is_grad_enabled() && y.requires_grad()) {
        return Ok(value);
    }
    let taps = taps.clone();
    Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "resample_axis", vec![y.clone()], move |g| {
        Ok(vec![Some(resample_axis_f32(g, axis, &taps, !transpose)?)])
    }))
}

/// Resamples one axis by its taps: nearest modes gather one index per output (no arithmetic, so values pass through
/// exactly); linear and bicubic sum their 2 / 4 clamped taps times the reference's weights, so an inf or NaN reaches
/// only the outputs that read it. `m` is the `[out, in]` resampling matrix (nearest reads its single 1 per row).
#[allow(clippy::too_many_arguments)]
fn resample_taps(
    y: &Tensor,
    axis: usize,
    m: &[f64],
    n_in: usize,
    n_out: usize,
    mode: InterpMode,
    align_corners: bool,
    hint: Option<f64>,
) -> Result<Tensor> {
    let dev = y.device();
    if matches!(mode, InterpMode::Nearest | InterpMode::NearestExact) {
        let idx: Vec<i64> = (0..n_out).map(|o| m[o * n_in..(o + 1) * n_in].iter().position(|&w| w != 0.0).unwrap_or(0) as i64).collect();
        return y.index_select(axis as isize, &Tensor::from_slice_on(&idx, &[n_out], &dev)?);
    }
    let scale = if align_corners && n_out > 1 {
        (n_in as f64 - 1.0) / (n_out as f64 - 1.0)
    } else if let Some(s) = hint {
        1.0 / s
    } else {
        n_in as f64 / n_out as f64
    };
    let last = n_in as i64 - 1;
    let k = if mode == InterpMode::Bicubic { 4 } else { 2 };
    let mut idx = vec![vec![0i64; n_out]; k];
    let mut wts = vec![vec![0.0f64; n_out]; k];
    for o in 0..n_out {
        if mode == InterpMode::Bicubic {
            let src = if align_corners { o as f64 * scale } else { (o as f64 + 0.5) * scale - 0.5 };
            let i0 = src.floor();
            let w = cubic_weights(src - i0);
            for t in 0..4 {
                idx[t][o] = (i0 as i64 - 1 + t as i64).clamp(0, last);
                wts[t][o] = w[t];
            }
        } else {
            let src = if align_corners { o as f64 * scale } else { ((o as f64 + 0.5) * scale - 0.5).max(0.0) };
            let i0 = (src.floor() as i64).min(last);
            idx[0][o] = i0;
            idx[1][o] = (i0 + 1).min(last);
            wts[0][o] = 1.0 - (src - i0 as f64);
            wts[1][o] = src - i0 as f64;
        }
    }
    let mut bshape = vec![1usize; y.ndim()];
    bshape[axis] = n_out;
    let mut out: Option<Tensor> = None;
    for t in 0..k {
        let g = y.index_select(axis as isize, &Tensor::from_slice_on(&idx[t], &[n_out], &dev)?)?;
        let w = Tensor::from_slice_on(&wts[t], &bshape, &dev)?.to_dtype(y.dtype())?;
        let term = g.mul(&w)?;
        out = Some(match out {
            None => term,
            Some(acc) => acc.add(&term)?,
        });
    }
    out.ok_or_else(|| Error::Msg("interpolate: no taps".into()))
}

/// Resizing layer around [`interpolate`].
pub struct Upsample {
    pub size: Option<Vec<usize>>,
    pub scale_factor: Option<Vec<f64>>,
    pub mode: InterpMode,
    pub align_corners: bool,
}

impl Module for Upsample {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        interpolate(input, self.size.as_deref(), self.scale_factor.as_deref(), self.mode, self.align_corners)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Shape layers
// ---------------------------------------------------------------------------------------------------------------

/// Interleaves the channels of `[N, C, ...]` across `groups`.
pub fn channel_shuffle(x: &Tensor, groups: usize) -> Result<Tensor> {
    if x.ndim() < 2 || groups == 0 || x.shape()[1] % groups != 0 {
        return Err(Error::Msg(format!("channel_shuffle: channels must be divisible by {groups}")));
    }
    let (n, c) = (x.shape()[0], x.shape()[1]);
    let mut split = vec![n, groups, c / groups];
    split.extend(&x.shape()[2..]);
    x.reshape(&split)?.transpose(1, 2)?.contiguous()?.reshape(x.shape())
}

/// Splits dimension `dim` into `sizes`; one entry may be `-1`.
pub fn unflatten(x: &Tensor, dim: isize, sizes: &[isize]) -> Result<Tensor> {
    let d = crate::layout::normalize_axis("unflatten", dim, x.ndim())?;
    let total = x.shape()[d];
    let known: usize = sizes.iter().filter(|&&s| s >= 0).map(|&s| s as usize).product();
    let infer = sizes.iter().filter(|&&s| s < 0).count();
    if infer > 1 || (infer == 0 && known != total) || (infer == 1 && (known == 0 || total % known != 0)) {
        return Err(Error::Msg(format!("unflatten: sizes {sizes:?} do not multiply to {total}")));
    }
    let mut shape: Vec<usize> = x.shape()[..d].to_vec();
    shape.extend(sizes.iter().map(|&s| if s < 0 { total / known } else { s as usize }));
    shape.extend(&x.shape()[d + 1..]);
    x.reshape(&shape)
}

pub struct ChannelShuffle(pub usize);

impl Module for ChannelShuffle {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        channel_shuffle(input, self.0)
    }
}

pub struct Unflatten {
    pub dim: isize,
    pub sizes: Vec<isize>,
}

impl Module for Unflatten {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        unflatten(input, self.dim, &self.sizes)
    }
}

pub struct LocalResponseNorm {
    pub size: usize,
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
}

impl Module for LocalResponseNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        local_response_norm(input, self.size, self.alpha, self.beta, self.k)
    }
}

/// Differentiable 2D col2im over `[N, C * kH * kW, L]` -> `[N, C, H_out, W_out]`.
pub fn fold_2d(
    input: &Tensor,
    output_size: (usize, usize),
    kernel_size: (usize, usize),
    dilation: (usize, usize),
    padding: (usize, usize),
    stride: (usize, usize),
) -> Result<Tensor> {
    if input.ndim() != 3 {
        return Err(Error::Msg(format!(
            "fold: expected 3D input [N, C*kH*kW, L], got {:?}",
            input.shape()
        )));
    }
    let (n, c_block, l) = (input.shape()[0], input.shape()[1], input.shape()[2]);
    let (kh, kw) = kernel_size;
    let (dh, dw) = dilation;
    let (ph, pw) = padding;
    let (sh, sw) = stride;
    let (h_out, w_out) = output_size;
    if sh == 0 || sw == 0 || dh == 0 || dw == 0 || kh == 0 || kw == 0 || h_out == 0 || w_out == 0 {
        return Err(Error::Msg("fold: output_size, kernel_size, stride, and dilation must be positive".into()));
    }
    if c_block % (kh * kw) != 0 {
        return Err(Error::Msg(format!(
            "fold: channel dim {c_block} not divisible by kH*kW ({})",
            kh * kw
        )));
    }
    let c = c_block / (kh * kw);
    let h_blocks = (h_out + 2 * ph).saturating_sub(dh * (kh - 1) + 1) / sh + 1;
    let w_blocks = (w_out + 2 * pw).saturating_sub(dw * (kw - 1) + 1) / sw + 1;
    if h_blocks * w_blocks != l {
        return Err(Error::Msg(format!(
            "fold: expected L={} for output_size={output_size:?}, got {l}",
            h_blocks * w_blocks
        )));
    }

    // the blocked, pooled scatter of `Tensor::fold2d` (this function's own f64 loop, with a serial backward, was 2-5x the
    // reference's time) for real floating inputs
    if input.dtype().is_floating_point() {
        return input.fold2d(output_size, kernel_size, stride, padding, dilation);
    }

    let in_vec = input.to_vec::<f64>()?;
    let mut out_vec = vec![0.0f64; n * c * h_out * w_out];
    for bi in 0..n {
        for ci in 0..c {
            let out_base = (bi * c + ci) * h_out * w_out;
            for khi in 0..kh {
                for kwi in 0..kw {
                    let row = ((bi * c + ci) * kh + khi) * kw + kwi;
                    let row_base = row * l;
                    for hb in 0..h_blocks {
                        let y = hb * sh + khi * dh;
                        if y < ph || y >= h_out + ph {
                            continue;
                        }
                        let oy = y - ph;
                        for wb in 0..w_blocks {
                            let x = wb * sw + kwi * dw;
                            if x < pw || x >= w_out + pw {
                                continue;
                            }
                            let ox = x - pw;
                            out_vec[out_base + oy * w_out + ox] += in_vec[row_base + hb * w_blocks + wb];
                        }
                    }
                }
            }
        }
    }

    let out_shape = vec![n, c, h_out, w_out];
    let cpu = crate::backend::CpuStorage::F64(out_vec)
        .to_dtype(&crate::layout::Layout::contiguous(out_shape.clone()), input.dtype())?;
    let storage = crate::backend::Storage::new_cpu(cpu)
        .to_device(&crate::layout::Layout::contiguous(out_shape.clone()), &input.device())?;

    let in_dtype = input.dtype();
    let in_dev = input.device();
    let in_shape = input.shape().to_vec();
    Ok(Tensor::from_op(
        storage,
        crate::layout::Layout::contiguous(out_shape),
        "fold_2d",
        vec![input.clone()],
        move |g| {
            let g_vec = g.to_vec::<f64>()?;
            let mut grad_in = vec![0.0f64; n * c_block * l];
            for bi in 0..n {
                for ci in 0..c {
                    let g_base = (bi * c + ci) * h_out * w_out;
                    for khi in 0..kh {
                        for kwi in 0..kw {
                            let row = ((bi * c + ci) * kh + khi) * kw + kwi;
                            let row_base = row * l;
                            for hb in 0..h_blocks {
                                let y = hb * sh + khi * dh;
                                if y < ph || y >= h_out + ph {
                                    continue;
                                }
                                let oy = y - ph;
                                for wb in 0..w_blocks {
                                    let x = wb * sw + kwi * dw;
                                    if x < pw || x >= w_out + pw {
                                        continue;
                                    }
                                    let ox = x - pw;
                                    grad_in[row_base + hb * w_blocks + wb] = g_vec[g_base + oy * w_out + ox];
                                }
                            }
                        }
                    }
                }
            }
            let gi_cpu = crate::backend::CpuStorage::F64(grad_in)
                .to_dtype(&crate::layout::Layout::contiguous(in_shape.clone()), in_dtype)?;
            let gi_storage = crate::backend::Storage::new_cpu(gi_cpu)
                .to_device(&crate::layout::Layout::contiguous(in_shape.clone()), &in_dev)?;
            Ok(vec![Some(Tensor::from_storage(
                gi_storage,
                crate::layout::Layout::contiguous(in_shape.clone()),
            ))])
        },
    ))
}

#[cfg(test)]
mod fused_layer_norm_tests {
    use super::*;

    fn t(n: usize, shape: &[usize], seed: f32) -> Tensor {
        Tensor::from_slice(&(0..n).map(|i| ((i as f32 + seed) * 0.713).sin() * 2.0 + 0.3).collect::<Vec<f32>>(), shape).unwrap()
    }

    fn close(a: &Tensor, b: &Tensor, tol: f32) {
        assert_eq!(a.shape(), b.shape());
        let (a, b) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() <= tol * (1.0 + y.abs()), "element {i}: {x} vs {y}");
        }
    }

    #[test]
    fn fused_kernel_matches_the_composed_form_in_value_and_gradients() {
        // 3 x 700 x 40: large enough for several parallel tasks and a ragged last group
        for (with_w, with_b) in [(true, true), (true, false), (false, true), (false, false)] {
            let x = t(3 * 700 * 40, &[3, 700, 40], 0.0).requires_grad_(true);
            let w = t(40, &[40], 1.0).requires_grad_(true);
            let b = t(40, &[40], 2.0).requires_grad_(true);
            let (wo, bo) = (with_w.then_some(&w), with_b.then_some(&b));
            let probe = t(3 * 700 * 40, &[3, 700, 40], 5.0);
            let fused = layer_norm(&x, &[40], wo, bo, 1e-5).unwrap();
            let reference = layer_norm_composed(&x, &[40], wo, bo, 1e-5).unwrap();
            close(&fused, &reference, 2e-5);
            let grads = |y: &Tensor| {
                for p in [&x, &w, &b] {
                    p.zero_grad();
                }
                y.mul(&probe).unwrap().sum().unwrap().backward().unwrap();
                [x.grad(), w.grad(), b.grad()]
            };
            let (gf, gr) = (grads(&fused), grads(&reference));
            for (f, r) in gf.iter().zip(&gr) {
                match (f, r) {
                    (Some(f), Some(r)) => close(f, r, 2e-3),
                    (None, None) => {}
                    _ => panic!("gradient presence differs"),
                }
            }
        }
        // no gradient requested: the plain kernel, same values
        let x = t(64 * 16, &[64, 16], 3.0);
        close(&layer_norm(&x, &[16], None, None, 1e-5).unwrap(), &layer_norm_composed(&x, &[16], None, None, 1e-5).unwrap(), 2e-5);
        // a strided view and a 2-D normalized shape fall back to the composed form
        let v = x.transpose(0, 1).unwrap();
        close(&layer_norm(&v, &[64], None, None, 1e-5).unwrap(), &layer_norm_composed(&v, &[64], None, None, 1e-5).unwrap(), 1e-6);
    }

    #[test]
    fn double_backward_through_the_fused_kernel_matches_the_composed_form() {
        let second = |f: &dyn Fn(&Tensor) -> Tensor| {
            let x = t(4 * 6, &[4, 6], 0.5).requires_grad_(true);
            let y = f(&x).mul(&t(24, &[4, 6], 7.0)).unwrap().sum().unwrap();
            let g = crate::tensor::grad(&[y], std::slice::from_ref(&x), None, true).unwrap()[0].clone().unwrap();
            let z = g.square().unwrap().sum().unwrap();
            crate::tensor::grad(&[z], &[x], None, false).unwrap()[0].clone().unwrap()
        };
        let fused = second(&|x| layer_norm(x, &[6], None, None, 1e-5).unwrap());
        let reference = second(&|x| layer_norm_composed(x, &[6], None, None, 1e-5).unwrap());
        close(&fused, &reference, 5e-3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(v: &[f64], shape: &[usize]) -> Tensor {
        Tensor::from_slice(v, shape).unwrap()
    }
    fn vals(t: &Tensor) -> Vec<f64> {
        t.to_vec::<f64>().unwrap()
    }
    fn near(t: &Tensor, want: &[f64]) {
        let got = vals(t);
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-9 * (1.0 + w.abs()), "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn attention() {
        let q = f(&[1.0, 0.0, 0.0, 1.0], &[1, 2, 2]);
        let k = q.clone();
        let v = f(&[10.0, 0.0, 0.0, 20.0], &[1, 2, 2]);
        let out = scaled_dot_product_attention(&q, &k, &v, None, false, Some(1.0)).unwrap();
        let e = 1f64.exp();
        let p = e / (e + 1.0);
        near(&out, &[10.0 * p, 20.0 * (1.0 - p), 10.0 * (1.0 - p), 20.0 * p]);
        // causal: the first query only sees the first key
        let c = scaled_dot_product_attention(&q, &k, &v, None, true, Some(1.0)).unwrap();
        near(&c.narrow(1, 0, 1).unwrap(), &[10.0, 0.0]);
        // boolean mask equals the causal mask
        let mask = Tensor::from_slice(&[true, false, true, true], &[2, 2]).unwrap();
        let m = scaled_dot_product_attention(&q, &k, &v, Some(&mask), false, Some(1.0)).unwrap();
        near(&m, &vals(&c));
        // additive float mask
        let add = f(&[0.0, f64::NEG_INFINITY, 0.0, 0.0], &[2, 2]);
        near(&scaled_dot_product_attention(&q, &k, &v, Some(&add), false, Some(1.0)).unwrap(), &vals(&c));
    }

    #[test]
    fn normalizations() {
        let x = f(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let ln = layer_norm(&x, &[3], None, None, 0.0).unwrap();
        let s = (2.0f64 / 3.0).sqrt();
        near(&ln, &[-1.0 / s, 0.0, 1.0 / s, -1.0 / s, 0.0, 1.0 / s]);
        let w = f(&[2.0, 1.0, 1.0], &[3]);
        let b = f(&[0.0, 1.0, 0.0], &[3]);
        near(&layer_norm(&x, &[3], Some(&w), Some(&b), 0.0).unwrap().narrow(1, 0, 2).unwrap().reshape(&[4]).unwrap(), &[-2.0 / s, 1.0, -2.0 / s, 1.0]);
        // group norm with one group per channel == instance norm
        let img = f(&(0..8).map(|v| (v * v) as f64).collect::<Vec<_>>(), &[1, 2, 2, 2]);
        let gn = group_norm(&img, 2, None, None, 1e-5).unwrap();
        let ch0: Vec<f64> = vec![0.0, 1.0, 4.0, 9.0];
        let (mu, var) = (3.5, ch0.iter().map(|v| (v - 3.5f64).powi(2)).sum::<f64>() / 4.0);
        near(&gn.narrow(1, 0, 1).unwrap().reshape(&[4]).unwrap(), &ch0.iter().map(|v| (v - mu) / (var + 1e-5).sqrt()).collect::<Vec<_>>());
        near(&gn, &vals(&instance_norm(&img, None, None, 1e-5).unwrap()));
        // batch norm: training updates the running statistics
        let rm = f(&[0.0, 0.0], &[2]);
        let rv = f(&[1.0, 1.0], &[2]);
        let bx = f(&[1.0, 10.0, 3.0, 30.0], &[2, 2]);
        let y = batch_norm(&bx, Some(&rm), Some(&rv), None, None, true, 0.1, 0.0).unwrap();
        near(&y, &[-1.0, -1.0, 1.0, 1.0]);
        near(&rm, &[0.2, 2.0]);
        near(&rv, &[0.9 + 0.1 * 2.0, 0.9 + 0.1 * 200.0]);
        near(&batch_norm(&bx, Some(&rm), Some(&rv), None, None, false, 0.1, 0.0).unwrap().narrow(0, 0, 1).unwrap(), &[(1.0 - 0.2) / 1.1f64.sqrt(), (10.0 - 2.0) / 20.9f64.sqrt()]);
        // local response norm with size 3 on a single position
        let lrn = local_response_norm(&f(&[1.0, 2.0, 3.0], &[1, 3, 1]), 3, 1.0, 1.0, 1.0).unwrap();
        near(&lrn, &[1.0 / (1.0 + (1.0 + 4.0) / 3.0), 2.0 / (1.0 + (1.0 + 4.0 + 9.0) / 3.0), 3.0 / (1.0 + (4.0 + 9.0) / 3.0)]);
    }

    #[test]
    fn padding_modes() {
        let x = f(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
        near(&pad_mode(&x, &[(2, 1)], PadMode::Reflect).unwrap(), &[3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0]);
        near(&pad_mode(&x, &[(2, 1)], PadMode::Replicate).unwrap(), &[1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0]);
        near(&pad_mode(&x, &[(2, 1)], PadMode::Circular).unwrap(), &[3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0]);
        near(&pad_mode(&x, &[(1, 1)], PadMode::Constant(9.0)).unwrap(), &[9.0, 1.0, 2.0, 3.0, 4.0, 9.0]);
        // two dims, pairs from the last dim
        let m = f(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        near(&pad_mode(&m, &[(1, 0), (0, 1)], PadMode::Replicate).unwrap(), &[1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 3.0, 3.0, 4.0]);
        assert!(pad_mode(&x, &[(4, 0)], PadMode::Reflect).is_err());
        // gradient of a reflect pad accumulates onto the mirrored source elements
        let p = f(&[1.0, 2.0, 3.0], &[3]).requires_grad_(true);
        pad_mode(&p, &[(2, 0)], PadMode::Reflect).unwrap().sum().unwrap().backward().unwrap();
        near(&p.grad().unwrap(), &[1.0, 2.0, 2.0]); // padded [3, 2, 1, 2, 3]
    }

    #[test]
    fn resampling() {
        let x = f(&[0.0, 1.0, 2.0, 3.0], &[1, 1, 4]);
        near(&interpolate(&x, Some(&[7]), None, InterpMode::Linear, true).unwrap(), &[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);
        near(&interpolate(&x, Some(&[8]), None, InterpMode::Linear, false).unwrap(), &[0.0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.0]);
        near(&interpolate(&x, Some(&[8]), None, InterpMode::Nearest, false).unwrap(), &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        near(&interpolate(&x, None, Some(&[2.0]), InterpMode::Nearest, false).unwrap(), &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        near(&interpolate(&x, Some(&[2]), None, InterpMode::Area, false).unwrap(), &[0.5, 2.5]);
        // bicubic reproduces an affine ramp in the interior and keeps align_corners endpoints
        let bc = vals(&interpolate(&x, Some(&[7]), None, InterpMode::Bicubic, true).unwrap());
        assert!((bc[0] - 0.0).abs() < 1e-12 && (bc[6] - 3.0).abs() < 1e-12);
        assert!((bc[3] - 1.5).abs() < 1e-9, "{bc:?}");
        // 2-D bilinear 2x2 -> 3x3 (align_corners)
        let img = f(&[0.0, 1.0, 2.0, 3.0], &[1, 1, 2, 2]);
        near(&interpolate(&img, Some(&[3, 3]), None, InterpMode::Linear, true).unwrap(), &[0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0]);
        // gradients flow through the resampling matrices
        let g = f(&[0.0, 1.0], &[1, 1, 2]).requires_grad_(true);
        interpolate(&g, Some(&[4]), None, InterpMode::Linear, false).unwrap().sum().unwrap().backward().unwrap();
        near(&g.grad().unwrap(), &[2.0, 2.0]);
    }

    #[test]
    fn shape_layers() {
        let x = f(&(0..8).map(f64::from).collect::<Vec<_>>(), &[1, 4, 2]);
        near(&channel_shuffle(&x, 2).unwrap().reshape(&[8]).unwrap(), &[0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
        let u = unflatten(&f(&[0.0; 12], &[2, 6]), 1, &[3, -1]).unwrap();
        assert_eq!(u.shape(), [2, 3, 2]);
        assert!(unflatten(&f(&[0.0; 12], &[2, 6]), 1, &[4, -1]).is_err());
    }
}
