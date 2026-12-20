//! Element-wise update kernels for the optimizers whose Python classes keep their state as tensors
//! (`oxideon.optim.RMSprop`, `Adagrad`, `Adadelta`, `Adamax`, `NAdam`, `RAdam`, `ASGD`, `Lion`, `Lamb`, `Adafactor`,
//! `Rprop`). Python keeps the per-parameter scalars (step counts, schedules) and calls [`optim_step`] once per
//! parameter; all per-element arithmetic happens here, in `f64`, with the results returned in the parameter's dtype.
//! The formulas follow `optim` where the reference library has the optimizer.

use std::collections::HashMap;

use crate::backend::CpuStorage;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::Tensor;

fn get(h: &HashMap<String, f64>, k: &str) -> Result<f64> {
    h.get(k).copied().ok_or_else(|| Error::Msg(format!("optim_step: missing hyper-parameter '{k}'")))
}

fn opt(h: &HashMap<String, f64>, k: &str, default: f64) -> f64 {
    h.get(k).copied().unwrap_or(default)
}

fn l2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Element types of the host loops: the arithmetic is always `f64`, rounded once when stored.
trait Real: Copy + Send + Sync {
    fn up(self) -> f64;
    fn down(v: f64) -> Self;
}

impl Real for f32 {
    fn up(self) -> f64 {
        f64::from(self)
    }
    fn down(v: f64) -> Self {
        v as f32
    }
}

impl Real for f64 {
    fn up(self) -> f64 {
        self
    }
    fn down(v: f64) -> Self {
        v
    }
}

/// Elements per task of a per-element update.
const OPT_CHUNK: usize = 1 << 13;

/// `f(param, grad, states)` on every element, on the warm workers, from the input slices into the output slices.
fn elementwise<T: Real, const K: usize>(
    p: &[T],
    g: &[T],
    s: [&[T]; K],
    po: &mut [T],
    so: [&mut [T]; K],
    couple: f64,
    f: &(impl Fn(&mut f64, f64, &mut [f64; K]) + Sync),
) {
    let mut states = so.map(|v| v.chunks_mut(OPT_CHUNK));
    let mut pieces: Vec<(&mut [T], [&mut [T]; K])> = po
        .chunks_mut(OPT_CHUNK)
        .map(|c| (c, std::array::from_fn(|k| states[k].next().expect("states have the parameter's length"))))
        .collect();
    crate::hot::for_each_mut(&mut pieces, |i, (po, so)| {
        let start = i * OPT_CHUNK;
        for j in 0..po.len() {
            let mut pv = p[start + j].up();
            let mut gv = g[start + j].up();
            if couple != 0.0 {
                gv += couple * pv;
            }
            let mut sv: [f64; K] = std::array::from_fn(|k| s[k][start + j].up());
            f(&mut pv, gv, &mut sv);
            po[j] = T::down(pv);
            for k in 0..K {
                so[k][j] = T::down(sv[k]);
            }
        }
    });
}

/// A per-element optimizer step with `K` state tensors. Host `f32` runs straight from the storages into pooled outputs;
/// every other dtype goes through `f64` copies. (Every dtype used to: three or more fresh multi-megabyte `f64` buffers
/// and a serial loop made RMSprop and friends 10-20x slower than they are.) States past `K` are returned unchanged.
fn run<const K: usize>(
    kind: &str,
    param: &Tensor,
    grad: &Tensor,
    states: &[Tensor],
    couple: f64,
    f: impl Fn(&mut f64, f64, &mut [f64; K]) + Sync,
) -> Result<(Tensor, Vec<Tensor>)> {
    if states.len() < K {
        return Err(Error::Msg(format!("optim_step({kind}): expected {K} state tensors, got {}", states.len())));
    }
    let n = param.numel();
    if let Some(bad) = states[..K].iter().find(|t| t.numel() != n) {
        return Err(Error::Msg(format!("optim_step({kind}): state shape {:?} does not match param shape {:?}", bad.shape(), param.shape())));
    }
    let shape = param.shape();
    let inputs = [param, grad].into_iter().chain(&states[..K]);
    if inputs.clone().all(|t| t.device().is_cpu() && t.dtype() == DType::F32) {
        let ts = inputs.map(Tensor::contiguous).collect::<Result<Vec<_>>>()?;
        let guards = ts.iter().map(|t| t.storage().cpu_ref()).collect::<Result<Vec<_>>>()?;
        let slices: Option<Vec<&[f32]>> = guards
            .iter()
            .zip(&ts)
            .map(|(g, t)| match &**g {
                CpuStorage::F32(v) => t.layout().contiguous_range_in(v.len()).map(|r| &v[r]),
                _ => None,
            })
            .collect();
        if let Some(sl) = slices {
            let buffer = || crate::pool::take::<f32>(n).filter(|v| v.len() == n).unwrap_or_else(|| vec![0.0; n]);
            let mut po = buffer();
            let mut so: [Vec<f32>; K] = std::array::from_fn(|_| buffer());
            elementwise(sl[0], sl[1], std::array::from_fn(|k| sl[2 + k]), &mut po, so.each_mut().map(Vec::as_mut_slice), couple, &f);
            let new_p = Tensor::from_vec(po, shape)?;
            let mut new_states = Vec::with_capacity(states.len());
            for (v, old) in so.into_iter().zip(states) {
                new_states.push(Tensor::from_vec(v, old.shape())?);
            }
            new_states.extend(states[K..].iter().cloned());
            return Ok((new_p, new_states));
        }
    }
    let p = param.to_vec::<f64>()?;
    let g = grad.to_vec::<f64>()?;
    let s = states[..K].iter().map(|t| t.to_vec::<f64>()).collect::<Result<Vec<_>>>()?;
    let mut po = vec![0.0f64; n];
    let mut so: [Vec<f64>; K] = std::array::from_fn(|_| vec![0.0; n]);
    elementwise(&p, &g, std::array::from_fn(|k| s[k].as_slice()), &mut po, so.each_mut().map(Vec::as_mut_slice), couple, &f);
    let dev = param.device();
    let new_p = Tensor::from_slice_on(&po, shape, &dev)?.to_dtype(param.dtype())?;
    let mut new_states = Vec::with_capacity(states.len());
    for (v, old) in so.iter().zip(states) {
        new_states.push(Tensor::from_slice_on(v, old.shape(), &dev)?.to_dtype(old.dtype())?);
    }
    new_states.extend(states[K..].iter().cloned());
    Ok((new_p, new_states))
}

/// One optimizer step for one parameter. `states` are the algorithm's state tensors (see each arm), `h` its
/// hyper-parameters and the scalars Python tracks. Returns the new parameter and the new states, in order.
pub fn optim_step(
    kind: &str,
    param: &Tensor,
    grad: &Tensor,
    states: &[Tensor],
    h: &HashMap<String, f64>,
) -> Result<(Tensor, Vec<Tensor>)> {
    let shape = param.shape().to_vec();
    if grad.shape() != shape.as_slice() {
        return Err(Error::Msg(format!("optim_step: grad shape {:?} != param shape {shape:?}", grad.shape())));
    }
    if let Some(out) = cuda_step(kind, param, grad, states, h)? {
        return Ok(out);
    }
    let wd = opt(h, "weight_decay", 0.0);
    // Per-element algorithms: `wd` as the first argument of `run` is L2 weight decay added to the gradient (as the
    // reference library does), 0 where the algorithm decays on its own or not at all.
    match kind {
        // states: square_avg, momentum_buffer, grad_avg
        "rmsprop" => {
            let (lr, alpha, eps, momentum) = (get(h, "lr")?, get(h, "alpha")?, get(h, "eps")?, opt(h, "momentum", 0.0));
            let centered = opt(h, "centered", 0.0) != 0.0;
            if !centered && momentum <= 0.0 {
                // the plain form touches `square_avg` alone: the two unused buffers are handed back as they are
                return run(kind, param, grad, states, wd, |p, g, [sq]: &mut [f64; 1]| {
                    *sq = alpha * *sq + (1.0 - alpha) * g * g;
                    *p -= lr * g / (sq.sqrt() + eps);
                });
            }
            return run(kind, param, grad, states, wd, |p, g, [sq, buf, ga]: &mut [f64; 3]| {
                *sq = alpha * *sq + (1.0 - alpha) * g * g;
                let avg = if centered {
                    *ga = alpha * *ga + (1.0 - alpha) * g;
                    (*sq - *ga * *ga).sqrt() + eps
                } else {
                    sq.sqrt() + eps
                };
                if momentum > 0.0 {
                    *buf = momentum * *buf + g / avg;
                    *p -= lr * *buf;
                } else {
                    *p -= lr * g / avg;
                }
            });
        }
        // states: sum; h: clr (the decayed learning rate)
        "adagrad" => {
            let (clr, eps) = (get(h, "clr")?, get(h, "eps")?);
            return run(kind, param, grad, states, wd, |p, g, [sum]: &mut [f64; 1]| {
                *sum += g * g;
                *p -= clr * g / (sum.sqrt() + eps);
            });
        }
        // states: square_avg, acc_delta
        "adadelta" => {
            let (lr, rho, eps) = (get(h, "lr")?, get(h, "rho")?, get(h, "eps")?);
            return run(kind, param, grad, states, wd, |p, g, [sq, acc]: &mut [f64; 2]| {
                *sq = rho * *sq + (1.0 - rho) * g * g;
                let delta = (*acc + eps).sqrt() / (*sq + eps).sqrt() * g;
                *acc = rho * *acc + (1.0 - rho) * delta * delta;
                *p -= lr * delta;
            });
        }
        // states: exp_avg, exp_inf; h: step
        "adamax" => {
            let (lr, b1, b2, eps, step) = (get(h, "lr")?, get(h, "beta1")?, get(h, "beta2")?, get(h, "eps")?, get(h, "step")?);
            let clr = lr / (1.0 - b1.powf(step));
            return run(kind, param, grad, states, wd, |p, g, [m, u]: &mut [f64; 2]| {
                *m = b1 * *m + (1.0 - b1) * g;
                *u = (b2 * *u).max(g.abs() + eps);
                *p -= clr * *m / *u;
            });
        }
        // states: exp_avg, exp_avg_sq; h: step, mu, mu_next, mu_product (already including mu)
        "nadam" => {
            let (lr, b1, b2, eps, step) = (get(h, "lr")?, get(h, "beta1")?, get(h, "beta2")?, get(h, "eps")?, get(h, "step")?);
            let (mu, mu_next, prod) = (get(h, "mu")?, get(h, "mu_next")?, get(h, "mu_product")?);
            let bc2 = 1.0 - b2.powf(step);
            let (cg, cm) = (lr * (1.0 - mu) / (1.0 - prod), lr * mu_next / (1.0 - prod * mu_next));
            return run(kind, param, grad, states, wd, |p, g, [m, v]: &mut [f64; 2]| {
                *m = b1 * *m + (1.0 - b1) * g;
                *v = b2 * *v + (1.0 - b2) * g * g;
                let denom = (*v / bc2).sqrt() + eps;
                *p -= cg * g / denom;
                *p -= cm * *m / denom;
            });
        }
        // states: exp_avg, exp_avg_sq; h: step
        "radam" => {
            let (lr, b1, b2, eps, step) = (get(h, "lr")?, get(h, "beta1")?, get(h, "beta2")?, get(h, "eps")?, get(h, "step")?);
            let (bc1, bc2) = (1.0 - b1.powf(step), 1.0 - b2.powf(step));
            let rho_inf = 2.0 / (1.0 - b2) - 1.0;
            let rho_t = rho_inf - 2.0 * step * b2.powf(step) / bc2;
            let rect = if rho_t > 5.0 {
                Some(((rho_t - 4.0) * (rho_t - 2.0) * rho_inf / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t)).sqrt())
            } else {
                None
            };
            let root = bc2.sqrt();
            return run(kind, param, grad, states, wd, |p, g, [m, v]: &mut [f64; 2]| {
                *m = b1 * *m + (1.0 - b1) * g;
                *v = b2 * *v + (1.0 - b2) * g * g;
                let m_hat = *m / bc1;
                *p -= match rect {
                    Some(r) => m_hat * lr * (root / (v.sqrt() + eps)) * r,
                    None => m_hat * lr,
                };
            });
        }
        // states: ax; h: eta, mu, lambd (the step's eta / mu, before their update)
        "asgd" => {
            let (eta, mu, lambd) = (get(h, "eta")?, get(h, "mu")?, get(h, "lambd")?);
            return run(kind, param, grad, states, wd, |p, g, [ax]: &mut [f64; 1]| {
                *p *= 1.0 - lambd * eta;
                *p -= eta * g;
                if mu != 1.0 {
                    *ax += (*p - *ax) * mu;
                } else {
                    *ax = *p;
                }
            });
        }
        // states: exp_avg (decoupled weight decay, sign update)
        "lion" => {
            let (lr, b1, b2) = (get(h, "lr")?, get(h, "beta1")?, get(h, "beta2")?);
            return run(kind, param, grad, states, 0.0, |p, g, [m]: &mut [f64; 1]| {
                if wd != 0.0 {
                    *p -= lr * wd * *p;
                }
                let c = b1 * *m + (1.0 - b1) * g;
                let sgn = if c > 0.0 { 1.0 } else if c < 0.0 { -1.0 } else { 0.0 };
                *p -= lr * sgn;
                *m = b2 * *m + (1.0 - b2) * g;
            });
        }
        // states: prev, step_size
        "rprop" => {
            let (eta_minus, eta_plus) = (get(h, "eta_minus")?, get(h, "eta_plus")?);
            let (smin, smax) = (get(h, "step_size_min")?, get(h, "step_size_max")?);
            if smin > smax || smin.is_nan() || smax.is_nan() {
                return Err(Error::Msg(format!("optim_step(rprop): invalid step sizes ({smin}, {smax})")));
            }
            return run(kind, param, grad, states, 0.0, |p, g, [prev, size]: &mut [f64; 2]| {
                let prod = g * *prev;
                let factor = if prod > 0.0 { eta_plus } else if prod < 0.0 { eta_minus } else { 1.0 };
                *size = (*size * factor).clamp(smin, smax);
                let gi = if prod < 0.0 { 0.0 } else { g };
                let sgn = if gi > 0.0 { 1.0 } else if gi < 0.0 { -1.0 } else { 0.0 };
                *p -= sgn * *size;
                *prev = gi;
            });
        }
        // states: accumulator (sum of squared gradients), linear; h: lr, lr_power (<= 0), l1, l2, l2_shrinkage.
        // FTRL-Proximal (McMahan et al. 2013): the weight is the closed-form minimiser of the regularised linear model.
        "ftrl" => {
            let (lr, pw) = (get(h, "lr")?, get(h, "lr_power")?);
            let (l1, l2, shrink) = (opt(h, "l1", 0.0), opt(h, "l2", 0.0), opt(h, "l2_shrinkage", 0.0));
            if l1 < 0.0 || l1.is_nan() {
                return Err(Error::Msg(format!("optim_step(ftrl): invalid l1 {l1}")));
            }
            return run(kind, param, grad, states, 0.0, |p, g, [acc, lin]: &mut [f64; 2]| {
                let gs = g + 2.0 * shrink * *p; // the shrinkage gradient feeds the linear term only
                let new_acc = *acc + g * g;
                let sigma = (new_acc.powf(-pw) - acc.powf(-pw)) / lr;
                *lin += gs - sigma * *p;
                let quad = new_acc.powf(-pw) / lr + 2.0 * l2;
                *p = if lin.abs() > l1 { (lin.clamp(-l1, l1) - *lin) / quad } else { 0.0 };
                *acc = new_acc;
            });
        }
        _ => {}
    }
    // Lamb and Adafactor use whole-tensor norms
    let mut p = param.to_vec::<f64>()?;
    let g = grad.to_vec::<f64>()?;
    let mut s: Vec<Vec<f64>> = states.iter().map(|t| t.to_vec::<f64>()).collect::<Result<_>>()?;
    let n = p.len();
    let need = |count: usize| -> Result<()> {
        if states.len() < count {
            return Err(Error::Msg(format!("optim_step({kind}): expected {count} state tensors, got {}", states.len())));
        }
        Ok(())
    };
    match kind {
        // states: exp_avg, exp_avg_sq; h: step (layer-wise trust ratio)
        "lamb" => {
            need(2)?;
            let (lr, b1, b2, eps, step) = (get(h, "lr")?, get(h, "beta1")?, get(h, "beta2")?, get(h, "eps")?, get(h, "step")?);
            let (bc1, bc2) = (1.0 - b1.powf(step), 1.0 - b2.powf(step));
            let (a, b) = s.split_at_mut(1);
            let (m, v) = (&mut a[0], &mut b[0]);
            let mut upd = vec![0.0; n];
            for i in 0..n {
                m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                upd[i] = (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                if wd > 0.0 {
                    upd[i] += wd * p[i];
                }
            }
            let (wn, rn) = (l2(&p), l2(&upd));
            let trust = if wn > 0.0 && rn > 0.0 { wn / rn } else { 1.0 };
            for i in 0..n {
                p[i] -= lr * trust * upd[i];
            }
        }
        // states: (exp_avg_sq_row, exp_avg_sq_col) for >= 2-D parameters or (exp_avg_sq) for vectors, then exp_avg
        // when beta1 >= 0; h: beta2 (this step's), beta1 (< 0 for none), eps1, eps2, clip_threshold
        "adafactor" => {
            let (lr, beta2, eps1, eps2, clip) = (get(h, "lr")?, get(h, "beta2")?, get(h, "eps1")?, get(h, "eps2")?, get(h, "clip_threshold")?);
            let beta1 = opt(h, "beta1", -1.0);
            let factored = shape.len() > 1;
            let base = if factored { 2 } else { 1 };
            need(base + usize::from(beta1 >= 0.0))?;
            let gsq: Vec<f64> = g.iter().map(|x| x * x + eps1).collect();
            let mut v = vec![0.0; n];
            if factored {
                let c = shape[shape.len() - 1];
                let r = shape[shape.len() - 2];
                let batches = n / (r * c).max(1);
                let (rows, cols) = s.split_at_mut(1);
                let (row, col) = (&mut rows[0], &mut cols[0]);
                for bi in 0..batches {
                    let off = bi * r * c;
                    for ri in 0..r {
                        let mean: f64 = gsq[off + ri * c..off + (ri + 1) * c].iter().sum::<f64>() / c as f64;
                        row[bi * r + ri] = beta2 * row[bi * r + ri] + (1.0 - beta2) * mean;
                    }
                    for ci in 0..c {
                        let mean: f64 = (0..r).map(|ri| gsq[off + ri * c + ci]).sum::<f64>() / r as f64;
                        col[bi * c + ci] = beta2 * col[bi * c + ci] + (1.0 - beta2) * mean;
                    }
                    let row_mean = (row[bi * r..(bi + 1) * r].iter().sum::<f64>() / r as f64).max(1e-12);
                    for ri in 0..r {
                        for ci in 0..c {
                            v[off + ri * c + ci] = row[bi * r + ri] / row_mean * col[bi * c + ci];
                        }
                    }
                }
            } else {
                let sq = &mut s[0];
                for i in 0..n {
                    sq[i] = beta2 * sq[i] + (1.0 - beta2) * gsq[i];
                    v[i] = sq[i];
                }
            }
            // the reference algorithm (Shazeer & Stern; transformers' Adafactor): u = g / sqrt(v) (v >= eps1 > 0, so no
            // epsilon in the denominator; eps2 only floors the parameter scale, which the caller folds into `lr`), clipped
            // by its RMS (u / max(1, RMS(u) / d)), scaled by the step size, then averaged by the momentum. This used an
            // L2-norm clip (a whole tensor's update shrank to norm 1), added eps2 to sqrt(v) and applied momentum before `lr`.
            let _ = eps2;
            let mut u: Vec<f64> = (0..n).map(|i| g[i] / v[i].sqrt()).collect();
            if clip > 0.0 && n > 0 {
                let rms = l2(&u) / (n as f64).sqrt();
                let div = (rms / clip).max(1.0);
                u.iter_mut().for_each(|x| *x /= div);
            }
            u.iter_mut().for_each(|x| *x *= lr);
            if beta1 >= 0.0 {
                let m = &mut s[base];
                for i in 0..n {
                    m[i] = beta1 * m[i] + (1.0 - beta1) * u[i];
                    u[i] = m[i];
                }
            }
            for i in 0..n {
                if wd > 0.0 {
                    p[i] -= lr * wd * p[i];
                }
                p[i] -= u[i];
            }
        }
        other => return Err(Error::Msg(format!("optim_step: unknown optimizer '{other}'"))),
    }
    let dev = param.device();
    let dt = param.dtype();
    let new_p = Tensor::from_slice_on(&p, &shape, &dev)?.to_dtype(dt)?;
    let new_states = states
        .iter()
        .zip(&s)
        .map(|(t, v)| Tensor::from_slice_on(v, t.shape(), &dev)?.to_dtype(t.dtype()))
        .collect::<Result<_>>()?;
    Ok((new_p, new_states))
}

/// RMSprop, Adagrad and Lion on CUDA: one fused kernel per parameter (`optim.cu`) instead of copying the parameter,
/// gradient and states to the host and back, which made these optimizers ~20x slower on CUDA than on the CPU for small
/// layers. Same f64 arithmetic as the host loop. `None` (host path) for other devices, kinds, dtypes or layouts.
fn cuda_step(kind: &str, param: &Tensor, grad: &Tensor, states: &[Tensor], h: &HashMap<String, f64>) -> Result<Option<(Tensor, Vec<Tensor>)>> {
    if !param.device().is_cuda() || grad.device() != param.device() || states.iter().any(|t| t.device() != param.device() || t.dtype() != param.dtype()) {
        return Ok(None);
    }
    let wd = opt(h, "weight_decay", 0.0);
    let (kernel, n_states, f64s, i32s): (&str, usize, Vec<f64>, Vec<i32>) = match kind {
        "rmsprop" => ("rmsprop_step", 3, vec![get(h, "lr")?, get(h, "alpha")?, get(h, "eps")?, opt(h, "momentum", 0.0), wd], vec![i32::from(opt(h, "centered", 0.0) != 0.0)]),
        "adagrad" => ("adagrad_step", 1, vec![get(h, "clr")?, get(h, "eps")?, wd], vec![]),
        "lion" => ("lion_step", 1, vec![get(h, "lr")?, get(h, "beta1")?, get(h, "beta2")?, wd], vec![]),
        _ => return Ok(None),
    };
    if states.len() < n_states {
        return Ok(None); // the host path reports the missing state
    }
    let (pc, gc) = (param.contiguous()?, grad.contiguous()?);
    let sc = states[..n_states].iter().map(Tensor::contiguous).collect::<Result<Vec<_>>>()?;
    let mut ins = vec![(pc.storage(), pc.layout()), (gc.storage(), gc.layout())];
    ins.extend(sc.iter().map(|t| (t.storage(), t.layout())));
    let Some(outs) = crate::backend::Storage::cuda_optim_elementwise(kernel, &ins, 1 + n_states, &f64s, &i32s)? else {
        return Ok(None);
    };
    let mut it = outs.into_iter().map(|s| Tensor::from_storage(s, crate::layout::Layout::contiguous(param.shape().to_vec())));
    let new_p = it.next().expect("one output per tensor");
    let mut new_states: Vec<Tensor> = it.zip(&states[..n_states]).map(|(t, old)| t.reshape(old.shape())).collect::<Result<_>>()?;
    new_states.extend(states[n_states..].iter().cloned());
    Ok(Some((new_p, new_states)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn rmsprop_matches_the_formula_and_errors_are_reported() {
        let p = Tensor::from_slice(&[1.0f64, -2.0], &[2]).unwrap();
        let g = Tensor::from_slice(&[0.5f64, 0.25], &[2]).unwrap();
        let z = p.zeros_like().unwrap();
        let (np, st) = optim_step("rmsprop", &p, &g, &[z.clone(), z.clone(), z.clone()], &h(&[("lr", 0.1), ("alpha", 0.9), ("eps", 1e-8)])).unwrap();
        let sq: Vec<f64> = st[0].to_vec().unwrap();
        assert!((sq[0] - 0.025).abs() < 1e-15);
        let want = 1.0 - 0.1 * 0.5 / (0.025f64.sqrt() + 1e-8);
        assert!((np.to_vec::<f64>().unwrap()[0] - want).abs() < 1e-12);
        assert!(optim_step("rmsprop", &p, &g, std::slice::from_ref(&z), &h(&[("lr", 0.1)])).is_err());
        assert!(optim_step("nope", &p, &g, &[], &h(&[])).is_err());
    }

    #[test]
    fn f32_host_path_matches_the_f64_path_across_chunks() {
        let n = OPT_CHUNK * 2 + 17;
        let wave = |k: usize| (0..n).map(|i| ((i * k + 1) as f32 * 0.37).sin()).collect::<Vec<f32>>();
        let (p, g) = (Tensor::from_slice(&wave(1), &[n]).unwrap(), Tensor::from_slice(&wave(2), &[n]).unwrap());
        let st: Vec<Tensor> = (3..6).map(|k| Tensor::from_slice(&wave(k), &[n]).unwrap().abs().unwrap()).collect();
        let hp = h(&[("lr", 0.1), ("alpha", 0.9), ("eps", 1e-8), ("momentum", 0.5), ("centered", 1.0), ("weight_decay", 0.1)]);
        let wide = |t: &Tensor| t.to_dtype(DType::F64).unwrap();
        let (np, ns) = optim_step("rmsprop", &p, &g, &st, &hp).unwrap();
        let (wp, ws) = optim_step("rmsprop", &wide(&p), &wide(&g), &st.iter().map(wide).collect::<Vec<_>>(), &hp).unwrap();
        for (a, b) in std::iter::once((&np, &wp)).chain(ns.iter().zip(&ws)) {
            let narrow: Vec<f32> = b.to_vec::<f64>().unwrap().iter().map(|&v| v as f32).collect();
            let got = a.to_vec::<f32>().unwrap();
            assert!(got.iter().zip(&narrow).all(|(x, y)| x == y || (x.is_nan() && y.is_nan())));
        }
    }

    #[test]
    fn rprop_clamps_and_zeroes_sign_flips() {
        let p = Tensor::from_slice(&[0.0f64, 0.0], &[2]).unwrap();
        let prev = Tensor::from_slice(&[1.0f64, 1.0], &[2]).unwrap();
        let size = Tensor::from_slice(&[0.1f64, 0.1], &[2]).unwrap();
        let g = Tensor::from_slice(&[2.0f64, -3.0], &[2]).unwrap();
        let hp = h(&[("eta_minus", 0.5), ("eta_plus", 1.2), ("step_size_min", 1e-6), ("step_size_max", 50.0)]);
        let (np, st) = optim_step("rprop", &p, &g, &[prev, size], &hp).unwrap();
        let v = np.to_vec::<f64>().unwrap();
        assert!((v[0] + 0.12).abs() < 1e-12 && v[1] == 0.0);
        assert_eq!(st[0].to_vec::<f64>().unwrap(), vec![2.0, 0.0]);
    }
}
