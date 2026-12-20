//! Fused training-mode batch normalisation for float32 host tensors. The composed form (transpose, mean, subtract, square, mean,
//! add, rsqrt, multiply, scale, shift) is about forty graph nodes of full-size passes; here the forward is two reads and one
//! write of the activations, and the backward is one reduction pass and one write, per the closed form
//! `dx = w * rstd * (dy - mean(dy) - xhat * mean(dy * xhat))`. Under `create_graph` the backward replays the differentiable
//! composite instead, so higher-order gradients still work.

use crate::backend::{CpuStorage, Storage};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::tensor::{is_grad_enabled, Tensor};
use std::sync::Arc;

/// Sum of a slice with eight independent f32 lanes (vectorises), widened to f64 across slices.
fn sum32(v: &[f32]) -> f64 {
    let mut acc = [0.0f32; 8];
    let chunks = v.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        for k in 0..8 {
            acc[k] += c[k];
        }
    }
    acc.iter().map(|&a| a as f64).sum::<f64>() + rem.iter().map(|&a| a as f64).sum::<f64>()
}

/// `sum((v - m)^2)` over a slice.
fn sumsq_centered32(v: &[f32], m: f32) -> f64 {
    let mut acc = [0.0f32; 8];
    let chunks = v.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        for k in 0..8 {
            let d = c[k] - m;
            acc[k] += d * d;
        }
    }
    acc.iter().map(|&a| a as f64).sum::<f64>() + rem.iter().map(|&a| ((a - m) as f64) * ((a - m) as f64)).sum::<f64>()
}

/// `sum(dy)` and `sum(dy * (x - m))` over two equally long slices.
fn sum_dy_dyx32(dy: &[f32], x: &[f32], m: f32) -> (f64, f64) {
    let (mut a, mut b) = ([0.0f32; 8], [0.0f32; 8]);
    let (dc, xc) = (dy.chunks_exact(8), x.chunks_exact(8));
    let (dr, xr) = (dc.remainder(), xc.remainder());
    for (d, x) in dc.zip(xc) {
        for k in 0..8 {
            a[k] += d[k];
            b[k] += d[k] * (x[k] - m);
        }
    }
    let mut sa: f64 = a.iter().map(|&v| v as f64).sum();
    let mut sb: f64 = b.iter().map(|&v| v as f64).sum();
    for (d, x) in dr.iter().zip(xr) {
        sa += *d as f64;
        sb += (*d as f64) * ((*x - m) as f64);
    }
    (sa, sb)
}

/// Borrows the float32 host data of a (made-contiguous) tensor without copying it.
fn with_f32<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
    let t = t.contiguous()?;
    let guard = t.storage().cpu_ref()?;
    let CpuStorage::F32(v) = &*guard else { return Err(Error::Msg("batch_norm_train: expects float32 host data".into())) };
    let range = t.layout().contiguous_range_in(v.len()).ok_or_else(|| Error::Msg("batch_norm_train: input is not contiguous".into()))?;
    Ok(f(&v[range]))
}

/// Channels handled by one task: a few dozen tasks, each reading a contiguous run of every row (a task per channel walked
/// `[N, C]` data with a stride of `C`, a cache miss per value).
fn channel_block(c: usize) -> usize {
    (c / 64).clamp(1, 256)
}

/// `f(k, &mut acc[k], values)` for channel `lo + k` of every row, row after row, so memory is read in order.
fn per_channel_rows(x: &[f32], n: usize, c: usize, s: usize, lo: usize, acc: &mut [f64], f: impl Fn(usize, &mut f64, &[f32])) {
    for i in 0..n {
        let row = &x[(i * c + lo) * s..(i * c + lo + acc.len()) * s];
        for (k, (t, v)) in acc.iter_mut().zip(row.chunks_exact(s)).enumerate() {
            f(k, t, v);
        }
    }
}

/// A float32 buffer of `len` elements with arbitrary contents (pooled when a warm one exists).
fn scratch(len: usize) -> Vec<f32> {
    crate::pool::take_f32(len).unwrap_or_else(|| vec![0.0f32; len])
}

fn tensor_from_vec(v: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(v)), Layout::contiguous(shape))
}

impl Tensor {
    /// Training-mode batch norm of `[N, C, ...]` float32 CPU data with the batch statistics. Returns `(y, mean, var)` where
    /// `mean` and `var` (biased) are per-channel `[C]` tensors without gradient, for the caller's running statistics.
    /// `weight` / `bias` are `[C]` or absent. Needs more than one value per channel.
    pub fn batch_norm_train(x: &Tensor, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f64) -> Result<(Tensor, Tensor, Tensor)> {
        if x.ndim() < 2 {
            return Err(Error::Msg("batch_norm_train: expects [N, C, ...]".into()));
        }
        let (n, c) = (x.shape()[0], x.shape()[1]);
        let numel = x.numel();
        if n == 0 || c == 0 || numel / c <= 1 {
            return Err(Error::Msg("batch_norm_train: expected more than one value per channel".into()));
        }
        let s = numel / (n * c);
        if !x.device().is_cpu() || x.dtype() != DType::F32 {
            return Err(Error::Msg("batch_norm_train: expects a float32 CPU tensor".into()));
        }
        for (t, what) in [(weight, "weight"), (bias, "bias")] {
            if let Some(t) = t {
                if t.shape() != [c] || t.dtype() != DType::F32 || !t.device().is_cpu() {
                    return Err(Error::Msg(format!("batch_norm_train: {what} must be a float32 CPU tensor of shape [{c}]")));
                }
            }
        }
        let m = (n * s) as f64;
        let wv: Option<Arc<Vec<f32>>> = match weight {
            Some(w) => Some(Arc::new(w.detach().to_vec::<f32>()?)),
            None => None,
        };
        let bv: Option<Vec<f32>> = match bias {
            Some(b) => Some(b.detach().to_vec::<f32>()?),
            None => None,
        };
        let xd = x.detach().contiguous()?;
        let mut out = scratch(numel);
        // per channel: mean, biased variance (two passes, so no cancellation), then the normalised output
        let block = channel_block(c);
        let stats: Vec<(f32, f32)> = with_f32(&xd, |xv| {
            let mut stats = vec![(0.0f32, 0.0f32); c];
            crate::hot::for_chunks_mut(&mut stats, block, |b, st| {
                let lo = b * block;
                let mut tot = vec![0.0f64; st.len()];
                per_channel_rows(xv, n, c, s, lo, &mut tot, |_, t, v| *t += sum32(v));
                let mean: Vec<f32> = tot.iter().map(|&t| (t / m) as f32).collect();
                let mut ss = vec![0.0f64; st.len()];
                per_channel_rows(xv, n, c, s, lo, &mut ss, |k, t, v| *t += sumsq_centered32(v, mean[k]));
                for ((o, &mu), &q) in st.iter_mut().zip(&mean).zip(&ss) {
                    *o = (mu, (q / m) as f32);
                }
            });
            let rstd: Vec<f32> = stats.iter().map(|&(_, v)| 1.0 / (v + eps as f32).sqrt()).collect();
            let scale: Vec<f32> = (0..c).map(|ch| rstd[ch] * wv.as_ref().map_or(1.0, |w| w[ch])).collect();
            let shift: Vec<f32> = bv.clone().unwrap_or_else(|| vec![0.0; c]);
            let mu: Vec<f32> = stats.iter().map(|&(mu, _)| mu).collect();
            crate::hot::for_chunks_mut(&mut out, c * s, |i, o| {
                let xi = &xv[i * c * s..][..o.len()];
                if s == 1 {
                    // one value per channel: straight down the row (a per-channel sub-slice each cost more than the math)
                    for ((((d, &v), &m), &k), &b) in o.iter_mut().zip(xi).zip(&mu).zip(&scale).zip(&shift) {
                        *d = (v - m) * k + b;
                    }
                    return;
                }
                for ch in 0..c {
                    for (d, &v) in o[ch * s..(ch + 1) * s].iter_mut().zip(&xi[ch * s..(ch + 1) * s]) {
                        *d = (v - mu[ch]) * scale[ch] + shift[ch];
                    }
                }
            });
            stats
        })?;
        let rstd: Arc<Vec<f32>> = Arc::new(stats.iter().map(|&(_, v)| 1.0 / (v + eps as f32).sqrt()).collect());
        let mean: Arc<Vec<f32>> = Arc::new(stats.iter().map(|&(m, _)| m).collect());
        let dev = x.device();
        let value = tensor_from_vec(out, x.shape());
        let mean_t = Tensor::from_slice_on(&mean, &[c], &dev)?;
        let var_t = Tensor::from_slice_on(&stats.iter().map(|&(_, v)| v).collect::<Vec<f32>>(), &[c], &dev)?;

        let mut inputs = vec![x.clone()];
        if let Some(w) = weight {
            inputs.push(w.clone());
        }
        if let Some(b) = bias {
            inputs.push(b.clone());
        }
        let (x_c, w_c, b_c) = (x.clone(), weight.cloned(), bias.cloned());
        let shape = x.shape().to_vec();
        let y = Tensor::from_op(value.storage().clone(), value.layout().clone(), "batch_norm_train", inputs, move |up| {
            if is_grad_enabled() {
                // higher-order gradient: differentiate the composite form
                let mut ins = vec![x_c.clone()];
                if let Some(w) = &w_c {
                    ins.push(w.clone());
                }
                if let Some(b) = &b_c {
                    ins.push(b.clone());
                }
                let y2 = crate::nn::functional_ext::batch_norm(&x_c, None, None, w_c.as_ref(), b_c.as_ref(), true, 0.0, eps)?;
                let wrt: Vec<usize> = (0..ins.len()).filter(|&i| ins[i].requires_grad()).collect();
                let wrt_t: Vec<Tensor> = wrt.iter().map(|&i| ins[i].clone()).collect();
                let gs = crate::tensor::grad(&[y2], &wrt_t, Some(std::slice::from_ref(up)), true)?;
                let mut res: Vec<Option<Tensor>> = vec![None; ins.len()];
                for (k, &i) in wrt.iter().enumerate() {
                    res[i] = gs[k].clone();
                }
                return Ok(res);
            }
            let xd = x_c.detach().contiguous()?;
            let mut dx = scratch(numel);
            let sums: Vec<(f64, f64)> = with_f32(&xd, |xv| {
                with_f32(up, |dy| {
                    let mut sums = vec![(0.0f64, 0.0f64); c];
                    crate::hot::for_chunks_mut(&mut sums, block, |bk, t| {
                        let lo = bk * block;
                        for i in 0..n {
                            for (k, t) in t.iter_mut().enumerate() {
                                let ch = lo + k;
                                let r = (i * c + ch) * s..(i * c + ch + 1) * s;
                                let (a, b) = if s == 1 {
                                    let g = dy[r.start] as f64;
                                    (g, g * ((xv[r.start] - mean[ch]) as f64))
                                } else {
                                    sum_dy_dyx32(&dy[r.clone()], &xv[r], mean[ch])
                                };
                                t.0 += a;
                                t.1 += b;
                            }
                        }
                    });
                    // per channel: mean(dy) and mean(dy * xhat), with xhat = (x - mean) * rstd
                    let (mdy, mdyx): (Vec<f32>, Vec<f32>) =
                        sums.iter().enumerate().map(|(ch, &(a, b))| ((a / m) as f32, (b * rstd[ch] as f64 / m) as f32)).unzip();
                    crate::hot::for_chunks_mut(&mut dx, c * s, |i, o| {
                        let (xi, di) = (&xv[i * c * s..][..o.len()], &dy[i * c * s..][..o.len()]);
                        for ch in 0..c {
                            let k = rstd[ch] * wv.as_ref().map_or(1.0, |w| w[ch]);
                            let (mu, r, a, b) = (mean[ch], rstd[ch], mdy[ch], mdyx[ch]);
                            for ((d, &v), &g) in o[ch * s..(ch + 1) * s].iter_mut().zip(&xi[ch * s..(ch + 1) * s]).zip(&di[ch * s..(ch + 1) * s]) {
                                *d = k * (g - a - (v - mu) * r * b);
                            }
                        }
                    });
                    sums
                })
            })??;
            let dev = x_c.device();
            let mut res = vec![Some(tensor_from_vec(dx, &shape))];
            if w_c.is_some() {
                let dw: Vec<f32> = sums.iter().enumerate().map(|(ch, &(_, b))| (b * rstd[ch] as f64) as f32).collect();
                res.push(Some(Tensor::from_slice_on(&dw, &[c], &dev)?));
            }
            if b_c.is_some() {
                let db: Vec<f32> = sums.iter().map(|&(a, _)| a as f32).collect();
                res.push(Some(Tensor::from_slice_on(&db, &[c], &dev)?));
            }
            Ok(res)
        });
        Ok((y, mean_t, var_t))
    }
}
