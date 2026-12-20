//! Fused recurrent cells. An LSTM or GRU step written from tensor ops is about twenty graph nodes (the gate slices alone
//! each scatter into a full-size zero tensor on the way back); a time loop of 100+ steps spent 4x more time in the backward
//! pass than in the forward. Here one step is one forward kernel and one fused backward, computed in f64 on host data.
//! Under `create_graph` the backward is written with differentiable tensor ops instead, so higher-order gradients still work.

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::{is_grad_enabled, Tensor};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn check(op: &str, a: &Tensor, rows_cols: (usize, usize), what: &str) -> Result<()> {
    if a.ndim() != 2 || a.shape()[0] != rows_cols.0 || a.shape()[1] != rows_cols.1 {
        return Err(Error::Msg(format!("{op}: {what} must have shape [{}, {}], got {:?}", rows_cols.0, rows_cols.1, a.shape())));
    }
    if !a.device().is_cpu() || !matches!(a.dtype(), DType::F32 | DType::F64) {
        return Err(Error::Msg(format!("{op}: expects float32 / float64 CPU tensors")));
    }
    Ok(())
}

/// Raw LSTM backward: `dg` [B, 4H] and `dc_prev` [B, H] from the pre-activation gates `g` = [i | f | g | o], the previous cell
/// state `c`, and the gradients of the new hidden state (`gh`) and the new cell state (`gc`), either of which may be absent.
fn lstm_backward_raw(g: &[f64], c: &[f64], gh: Option<&[f64]>, gc: Option<&[f64]>, b: usize, h: usize) -> (Vec<f64>, Vec<f64>) {
    let mut dg = vec![0.0f64; b * 4 * h];
    let mut dc = vec![0.0f64; b * h];
    for r in 0..b {
        for j in 0..h {
            let (gi, gf, gg, go) = (g[r * 4 * h + j], g[r * 4 * h + h + j], g[r * 4 * h + 2 * h + j], g[r * 4 * h + 3 * h + j]);
            let (i, f, gt, o) = (sigmoid(gi), sigmoid(gf), gg.tanh(), sigmoid(go));
            let cp = c[r * h + j];
            let cn = f * cp + i * gt;
            let tc = cn.tanh();
            let gh_ = gh.map_or(0.0, |v| v[r * h + j]);
            let dcn = gc.map_or(0.0, |v| v[r * h + j]) + gh_ * o * (1.0 - tc * tc);
            dg[r * 4 * h + j] = dcn * gt * i * (1.0 - i);
            dg[r * 4 * h + h + j] = dcn * cp * f * (1.0 - f);
            dg[r * 4 * h + 2 * h + j] = dcn * i * (1.0 - gt * gt);
            dg[r * 4 * h + 3 * h + j] = gh_ * tc * o * (1.0 - o);
            dc[r * h + j] = dcn * f;
        }
    }
    (dg, dc)
}

/// The same backward from differentiable tensor ops (used while a graph is being recorded).
fn lstm_backward_ops(g: &Tensor, c: &Tensor, gh: Option<&Tensor>, gc: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
    let h = c.shape()[1];
    let (i, f) = (g.narrow(1, 0, h)?.sigmoid()?, g.narrow(1, h, h)?.sigmoid()?);
    let (gt, o) = (g.narrow(1, 2 * h, h)?.tanh()?, g.narrow(1, 3 * h, h)?.sigmoid()?);
    let cn = f.mul(c)?.add(&i.mul(&gt)?)?;
    let tc = cn.tanh()?;
    let one = |t: &Tensor| t.ones_like();
    let mut dcn = match gc {
        Some(v) => v.clone(),
        None => c.zeros_like()?,
    };
    let mut do_ = c.zeros_like()?;
    if let Some(gh) = gh {
        dcn = dcn.add(&gh.mul(&o)?.mul(&one(&tc)?.sub(&tc.mul(&tc)?)?)?)?;
        do_ = gh.mul(&tc)?;
    }
    let sg = |x: &Tensor| -> Result<Tensor> { x.mul(&one(x)?.sub(x)?) }; // x (1 - x) for a sigmoid output
    let dgi = dcn.mul(&gt)?.mul(&sg(&i)?)?;
    let dgf = dcn.mul(c)?.mul(&sg(&f)?)?;
    let dgg = dcn.mul(&i)?.mul(&one(&gt)?.sub(&gt.mul(&gt)?)?)?;
    let dgo = do_.mul(&sg(&o)?)?;
    Ok((Tensor::cat(&[dgi, dgf, dgg, dgo], 1)?, dcn.mul(&f)?))
}

impl Tensor {
    /// One LSTM step from the summed gate pre-activations `g` [B, 4H] (order i, f, g, o) and the previous cell state `c`
    /// [B, H]: returns `(h_new, c_new)`. Both outputs are differentiable with respect to `g` and `c`.
    pub fn lstm_cell(g: &Tensor, c: &Tensor) -> Result<(Tensor, Tensor)> {
        if g.ndim() != 2 || g.shape()[1] % 4 != 0 {
            return Err(Error::Msg(format!("lstm_cell: gates must be [B, 4H], got {:?}", g.shape())));
        }
        let (b, h) = (g.shape()[0], g.shape()[1] / 4);
        check("lstm_cell", g, (b, 4 * h), "gates")?;
        check("lstm_cell", c, (b, h), "cell state")?;
        if g.dtype() != c.dtype() {
            return Err(Error::Msg("lstm_cell: gates and cell state must share a dtype".into()));
        }
        let (gd, cd) = (g.to_vec::<f64>()?, c.to_vec::<f64>()?);
        let (mut hn, mut cn) = (vec![0.0f64; b * h], vec![0.0f64; b * h]);
        for r in 0..b {
            for j in 0..h {
                let i = sigmoid(gd[r * 4 * h + j]);
                let f = sigmoid(gd[r * 4 * h + h + j]);
                let gt = gd[r * 4 * h + 2 * h + j].tanh();
                let o = sigmoid(gd[r * 4 * h + 3 * h + j]);
                let cv = f * cd[r * h + j] + i * gt;
                cn[r * h + j] = cv;
                hn[r * h + j] = o * cv.tanh();
            }
        }
        let dev = g.device();
        let dtype = g.dtype();
        let h_val = Tensor::from_slice_on(&hn, &[b, h], &dev)?.to_dtype(dtype)?;
        let c_val = Tensor::from_slice_on(&cn, &[b, h], &dev)?.to_dtype(dtype)?;
        // each output is its own node: the gradient is linear in (gh, gc), so the two contributions simply add
        let node = |value: &Tensor, from_h: bool| {
            let (g_in, c_in) = (g.clone(), c.clone());
            Tensor::from_op(value.storage().clone(), value.layout().clone(), "lstm_cell", vec![g.clone(), c.clone()], move |up| {
                let (dg, dc) = if is_grad_enabled() {
                    if from_h { lstm_backward_ops(&g_in, &c_in, Some(up), None)? } else { lstm_backward_ops(&g_in, &c_in, None, Some(up))? }
                } else {
                    let (gd, cd, ud) = (g_in.to_vec::<f64>()?, c_in.to_vec::<f64>()?, up.to_vec::<f64>()?);
                    let (dg, dc) = if from_h { lstm_backward_raw(&gd, &cd, Some(&ud), None, b, h) } else { lstm_backward_raw(&gd, &cd, None, Some(&ud), b, h) };
                    let d = g_in.device();
                    let t = g_in.dtype();
                    (Tensor::from_slice_on(&dg, &[b, 4 * h], &d)?.to_dtype(t)?, Tensor::from_slice_on(&dc, &[b, h], &d)?.to_dtype(t)?)
                };
                Ok(vec![Some(dg), Some(dc)])
            })
        };
        Ok((node(&h_val, true), node(&c_val, false)))
    }

    /// One GRU step from the input projection `gi` [B, 3H], the hidden projection `gh` [B, 3H] (both ordered r, z, n; `gh`
    /// already includes the hidden bias) and the previous hidden state `h` [B, H]: `h_new = (1 - z) n + z h` with
    /// `n = tanh(gi_n + r gh_n)`.
    pub fn gru_cell(gi: &Tensor, gh: &Tensor, h: &Tensor) -> Result<Tensor> {
        if gi.ndim() != 2 || gi.shape()[1] % 3 != 0 {
            return Err(Error::Msg(format!("gru_cell: input projection must be [B, 3H], got {:?}", gi.shape())));
        }
        let (b, hd) = (gi.shape()[0], gi.shape()[1] / 3);
        check("gru_cell", gi, (b, 3 * hd), "input projection")?;
        check("gru_cell", gh, (b, 3 * hd), "hidden projection")?;
        check("gru_cell", h, (b, hd), "hidden state")?;
        if gi.dtype() != gh.dtype() || gi.dtype() != h.dtype() {
            return Err(Error::Msg("gru_cell: operands must share a dtype".into()));
        }
        let (a, bb, hv) = (gi.to_vec::<f64>()?, gh.to_vec::<f64>()?, h.to_vec::<f64>()?);
        let mut out = vec![0.0f64; b * hd];
        for r in 0..b {
            for j in 0..hd {
                let (ir, iz, inn) = (a[r * 3 * hd + j], a[r * 3 * hd + hd + j], a[r * 3 * hd + 2 * hd + j]);
                let (hr, hz, hn) = (bb[r * 3 * hd + j], bb[r * 3 * hd + hd + j], bb[r * 3 * hd + 2 * hd + j]);
                let rg = sigmoid(ir + hr);
                let z = sigmoid(iz + hz);
                let n = (inn + rg * hn).tanh();
                out[r * hd + j] = (1.0 - z) * n + z * hv[r * hd + j];
            }
        }
        let (dev, dtype) = (gi.device(), gi.dtype());
        let value = Tensor::from_slice_on(&out, &[b, hd], &dev)?.to_dtype(dtype)?;
        let (gi_in, gh_in, h_in) = (gi.clone(), gh.clone(), h.clone());
        Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "gru_cell", vec![gi.clone(), gh.clone(), h.clone()], move |up| {
            if is_grad_enabled() {
                let hh = hd;
                let (ir, iz, inn) = (gi_in.narrow(1, 0, hh)?, gi_in.narrow(1, hh, hh)?, gi_in.narrow(1, 2 * hh, hh)?);
                let (hr, hz, hn) = (gh_in.narrow(1, 0, hh)?, gh_in.narrow(1, hh, hh)?, gh_in.narrow(1, 2 * hh, hh)?);
                let rg = ir.add(&hr)?.sigmoid()?;
                let z = iz.add(&hz)?.sigmoid()?;
                let n = inn.add(&rg.mul(&hn)?)?.tanh()?;
                let one = z.ones_like()?;
                let dn = up.mul(&one.sub(&z)?)?;
                let dz = up.mul(&h_in.sub(&n)?)?;
                let dh = up.mul(&z)?;
                let dn_pre = dn.mul(&one.sub(&n.mul(&n)?)?)?;
                let dr_pre = dn_pre.mul(&hn)?.mul(&rg.mul(&one.sub(&rg)?)?)?;
                let dz_pre = dz.mul(&z.mul(&one.sub(&z)?)?)?;
                let dgh_n = dn_pre.mul(&rg)?;
                let dgi = Tensor::cat(&[dr_pre.clone(), dz_pre.clone(), dn_pre], 1)?;
                let dgh = Tensor::cat(&[dr_pre, dz_pre, dgh_n], 1)?;
                return Ok(vec![Some(dgi), Some(dgh), Some(dh)]);
            }
            let (a, bb, hv, u) = (gi_in.to_vec::<f64>()?, gh_in.to_vec::<f64>()?, h_in.to_vec::<f64>()?, up.to_vec::<f64>()?);
            let (mut dgi, mut dgh, mut dh) = (vec![0.0f64; b * 3 * hd], vec![0.0f64; b * 3 * hd], vec![0.0f64; b * hd]);
            for r in 0..b {
                for j in 0..hd {
                    let (ir, iz, inn) = (a[r * 3 * hd + j], a[r * 3 * hd + hd + j], a[r * 3 * hd + 2 * hd + j]);
                    let (hr, hz, hn) = (bb[r * 3 * hd + j], bb[r * 3 * hd + hd + j], bb[r * 3 * hd + 2 * hd + j]);
                    let rg = sigmoid(ir + hr);
                    let z = sigmoid(iz + hz);
                    let n = (inn + rg * hn).tanh();
                    let g = u[r * hd + j];
                    let hp = hv[r * hd + j];
                    let dn_pre = g * (1.0 - z) * (1.0 - n * n);
                    let dr_pre = dn_pre * hn * rg * (1.0 - rg);
                    let dz_pre = g * (hp - n) * z * (1.0 - z);
                    dgi[r * 3 * hd + j] = dr_pre;
                    dgi[r * 3 * hd + hd + j] = dz_pre;
                    dgi[r * 3 * hd + 2 * hd + j] = dn_pre;
                    dgh[r * 3 * hd + j] = dr_pre;
                    dgh[r * 3 * hd + hd + j] = dz_pre;
                    dgh[r * 3 * hd + 2 * hd + j] = dn_pre * rg;
                    dh[r * hd + j] = g * z;
                }
            }
            let (d, t) = (gi_in.device(), gi_in.dtype());
            let mk = |v: &[f64], cols: usize| -> Result<Tensor> { Tensor::from_slice_on(v, &[b, cols], &d)?.to_dtype(t) };
            Ok(vec![Some(mk(&dgi, 3 * hd)?), Some(mk(&dgh, 3 * hd)?), Some(mk(&dh, hd)?)])
        }))
    }
}

/// Per-step values the LSTM layer's backward needs (indexed by processing step, not by time).
struct LstmSaved {
    g: Vec<Vec<f64>>,      // gate pre-activations [B, 4H]
    c_prev: Vec<Vec<f64>>, // cell state before the step [B, H]
    h_prev: Vec<Vec<f64>>, // hidden state before the step [B, H]
}

fn tensor_of(v: &[f64], shape: &[usize], like: &Tensor) -> Result<Tensor> {
    Tensor::from_slice_on(v, shape, &like.device())?.to_dtype(like.dtype())
}

/// Full backpropagation through time for one LSTM layer: gradients for (gi, w_hh, b_hh, h0, c0) from the gradient of the
/// outputs (`gout`, [T, B, H], or absent) and of the final cell state (`gct`, or absent).
#[allow(clippy::too_many_arguments)]
fn lstm_layer_backward(
    saved: &LstmSaved, w_hh: &Tensor, gout: Option<&[f64]>, gct: Option<&[f64]>, reverse: bool, t_len: usize, b: usize, h: usize, like: &Tensor,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
    let mut dh_rec = vec![0.0f64; b * h];
    let mut dc_rec: Vec<f64> = gct.map_or_else(|| vec![0.0f64; b * h], <[f64]>::to_vec);
    let mut dg_steps: Vec<Vec<f64>> = vec![Vec::new(); t_len];
    let zero_row = vec![0.0f64; b * h];
    for s in (0..t_len).rev() {
        let t = if reverse { t_len - 1 - s } else { s };
        let go = gout.map_or(&zero_row[..], |g| &g[t * b * h..(t + 1) * b * h]);
        let gh_total: Vec<f64> = go.iter().zip(&dh_rec).map(|(a, c)| a + c).collect();
        let (dg, dc_prev) = lstm_backward_raw(&saved.g[s], &saved.c_prev[s], Some(&gh_total), Some(&dc_rec), b, h);
        dc_rec = dc_prev;
        dh_rec = tensor_of(&dg, &[b, 4 * h], like)?.matmul(w_hh)?.to_vec::<f64>()?;
        dg_steps[s] = dg;
    }
    // stack in processing order for the weight gradient, in time order for the input-projection gradient
    let dg_all: Vec<f64> = dg_steps.iter().flatten().copied().collect();
    let hp_all: Vec<f64> = saved.h_prev.iter().flatten().copied().collect();
    let dg_t = tensor_of(&dg_all, &[t_len * b, 4 * h], like)?;
    let dw = dg_t.t()?.matmul(&tensor_of(&hp_all, &[t_len * b, h], like)?)?;
    let db = dg_t.sum_axes(&[0], false)?;
    let mut dgi = vec![0.0f64; t_len * b * 4 * h];
    for (s, dg) in dg_steps.iter().enumerate() {
        let t = if reverse { t_len - 1 - s } else { s };
        dgi[t * b * 4 * h..(t + 1) * b * 4 * h].copy_from_slice(dg);
    }
    Ok((tensor_of(&dgi, &[t_len, b, 4 * h], like)?, dw, db, tensor_of(&dh_rec, &[b, h], like)?, tensor_of(&dc_rec, &[b, h], like)?))
}

// ---- float32 path: vectorised activations, activations saved for the backward ---------------------------------------------------

fn sigmoid_slice32(src: &[f32], dst: &mut [f32]) {
    if !crate::backend::simd_x86::sigmoid_f32_slice(src, dst) {
        for (d, &x) in dst.iter_mut().zip(src) {
            *d = 1.0 / (1.0 + (-x).exp());
        }
    }
}

fn tanh_slice32(src: &[f32], dst: &mut [f32]) {
    if !crate::backend::simd_x86::tanh_f32_slice(src, dst) {
        for (d, &x) in dst.iter_mut().zip(src) {
            *d = x.tanh();
        }
    }
}

/// One step's saved values in float32: gate activations `[i | f | tanh(g) | o]` ([B, 4H]), `tanh(c_new)`, and the states before.
/// With [`lstm_step32`] and [`lstm_step32_backward`] the plain single-threaded step the team kernels are tested against.
#[cfg_attr(not(test), allow(dead_code))]
struct Lstm32Step {
    act: Vec<f32>,
    tc: Vec<f32>,
    c_prev: Vec<f32>,
    h_prev: Vec<f32>,
}

/// One float32 LSTM step on `g` ([B, 4H] pre-activations): returns the saved step and updates `h`, `c` in place.
#[cfg_attr(not(test), allow(dead_code))]
fn lstm_step32(g: &[f32], h: &mut [f32], c: &mut [f32], b: usize, hd: usize) -> Lstm32Step {
    let mut act = vec![0.0f32; b * 4 * hd];
    sigmoid_slice32(g, &mut act);
    // the candidate gate is a tanh, not a sigmoid: gather it, transform, put it back
    let mut cand = vec![0.0f32; b * hd];
    for r in 0..b {
        cand[r * hd..(r + 1) * hd].copy_from_slice(&g[r * 4 * hd + 2 * hd..r * 4 * hd + 3 * hd]);
    }
    let mut tg = vec![0.0f32; b * hd];
    tanh_slice32(&cand, &mut tg);
    let step_c_prev = c.to_vec();
    let step_h_prev = h.to_vec();
    for r in 0..b {
        act[r * 4 * hd + 2 * hd..r * 4 * hd + 3 * hd].copy_from_slice(&tg[r * hd..(r + 1) * hd]);
        let (i, rest) = act[r * 4 * hd..(r + 1) * 4 * hd].split_at(hd);
        let (f, rest) = rest.split_at(hd);
        let (gt, _) = rest.split_at(hd);
        let cr = &mut c[r * hd..(r + 1) * hd];
        for j in 0..hd {
            cr[j] = f[j] * cr[j] + i[j] * gt[j];
        }
    }
    let mut tc = vec![0.0f32; b * hd];
    tanh_slice32(c, &mut tc);
    for r in 0..b {
        let o = &act[r * 4 * hd + 3 * hd..(r + 1) * 4 * hd];
        for j in 0..hd {
            h[r * hd + j] = o[j] * tc[r * hd + j];
        }
    }
    Lstm32Step { act, tc, c_prev: step_c_prev, h_prev: step_h_prev }
}

/// Backward of one float32 step from the saved activations: fills `dg` ([B, 4H]) and returns the cell-state gradient to
/// carry back (`dc_rec` is replaced by it); `gh_total` is the full gradient of this step's hidden state.
#[cfg_attr(not(test), allow(dead_code))]
fn lstm_step32_backward(st: &Lstm32Step, gh_total: &[f32], dc_rec: &mut [f32], dg: &mut [f32], b: usize, hd: usize) {
    for r in 0..b {
        let a = &st.act[r * 4 * hd..(r + 1) * 4 * hd];
        for j in 0..hd {
            let (i, f, gt, o) = (a[j], a[hd + j], a[2 * hd + j], a[3 * hd + j]);
            let tc = st.tc[r * hd + j];
            let gh = gh_total[r * hd + j];
            let cp = st.c_prev[r * hd + j];
            let dcn = dc_rec[r * hd + j] + gh * o * (1.0 - tc * tc);
            dg[r * 4 * hd + j] = dcn * gt * i * (1.0 - i);
            dg[r * 4 * hd + hd + j] = dcn * cp * f * (1.0 - f);
            dg[r * 4 * hd + 2 * hd + j] = dcn * i * (1.0 - gt * gt);
            dg[r * 4 * hd + 3 * hd + j] = gh * tc * o * (1.0 - o);
            dc_rec[r * hd + j] = dcn * f;
        }
    }
}

/// `c[m, n] = a[m, k] @ b[k, n]` on contiguous row-major slices, for one recurrent step. The threaded GEMM spends more on
/// dispatch than it gains at the small batch sizes of a time loop, so those run the single-threaded kernel.
#[cfg_attr(not(test), allow(dead_code))]
fn step_gemm(a: &[f32], bm: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m * k * n <= 1 << 24 {
        crate::gemm::gemm_f32_strided_seq(a, 0, k as isize, 1, bm, 0, n as isize, 1, c, m, k, n);
    } else {
        crate::gemm::gemm_f32_strided(a, 0, k as isize, 1, bm, 0, n as isize, 1, c, m, k, n);
    }
}

// ---- the per-step product of a recurrent layer -------------------------------------------------------------------------------
//
// `h_prev [B, H] @ W [H, n]` with a small B (the batch) and a weight that is the same on every step: the weight is packed once
// per layer call into panels of 8 columns, and each step streams through it with one AVX2 accumulator per (row, panel). The
// general GEMM re-packed the whole weight on every step, which cost more than the arithmetic at these sizes.

/// `b` ([k, n] read with row stride `ldb` from column `col0`) packed as panels of 8 columns, each `k x 8` contiguous (the last
/// panel zero-padded).
fn pack_panels8(b: &[f32], ldb: usize, col0: usize, k: usize, n: usize) -> Vec<f32> {
    let np = n.div_ceil(8);
    let mut out = buf32(np * k * 8);
    for p in 0..np {
        let (c0, w) = (col0 + p * 8, (n - p * 8).min(8));
        for kk in 0..k {
            let dst = &mut out[(p * k + kk) * 8..(p * k + kk + 1) * 8];
            dst[..w].copy_from_slice(&b[kk * ldb + c0..kk * ldb + c0 + w]);
            dst[w..].fill(0.0);
        }
    }
    out
}

/// Like [`pack_panels8`] for `B[k, n]` given by its columns: column `c` is row `row(c)` of `w` ([*, k] row-major), so a
/// weight stored as `[out, in]` is packed for `x @ W^T` without materialising the transpose.
fn pack_rows_panels8(w: &[f32], k: usize, n: usize, row: impl Fn(usize) -> usize) -> Vec<f32> {
    let np = n.div_ceil(8);
    let mut out = buf32(np * k * 8);
    for p in 0..np {
        let blk = &mut out[p * k * 8..(p + 1) * k * 8];
        for jj in 0..8 {
            let c = p * 8 + jj;
            if c < n {
                let r = row(c);
                for (kk, &x) in w[r * k..(r + 1) * k].iter().enumerate() {
                    blk[kk * 8 + jj] = x;
                }
            } else {
                for kk in 0..k {
                    blk[kk * 8 + jj] = 0.0;
                }
            }
        }
    }
    out
}

/// A float32 buffer of `len` elements with arbitrary contents, warm from the pool when one is there.
fn buf32(len: usize) -> Vec<f32> {
    crate::pool::take_f32(len).unwrap_or_else(|| vec![0.0f32; len])
}

/// Borrows the float32 host data of `t` (made contiguous first) for `f`.
fn with_host32<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
    let t = t.contiguous()?;
    crate::ops::with_f32_host(&t, f)?.ok_or_else(|| Error::Msg("recurrent layer: expects float32 host data".into()))
}

/// `c[m, n]` (row stride `ldc`) `= a[m, k]` (row stride `lda`) `@ B`, B packed by [`pack_panels8`].
#[allow(clippy::too_many_arguments)]
fn panel_gemm(a: &[f32], lda: usize, m: usize, k: usize, bp: &[f32], n: usize, c: &mut [f32], ldc: usize) {
    debug_assert!(m == 0 || a.len() >= (m - 1) * lda + k);
    debug_assert!(bp.len() >= n.div_ceil(8) * k * 8);
    debug_assert!(m == 0 || c.len() >= (m - 1) * ldc + n);
    #[cfg(target_arch = "x86_64")]
    if crate::backend::simd_x86::has_avx2_fma() {
        let mut i0 = 0;
        while i0 < m {
            let rows = (m - i0).min(8);
            // SAFETY: AVX2 + FMA were detected; the bounds are checked above
            unsafe {
                match rows {
                    8 => panel_rows_avx2::<8>(a, lda, i0, k, bp, n, c, ldc),
                    7 => panel_rows_avx2::<7>(a, lda, i0, k, bp, n, c, ldc),
                    6 => panel_rows_avx2::<6>(a, lda, i0, k, bp, n, c, ldc),
                    5 => panel_rows_avx2::<5>(a, lda, i0, k, bp, n, c, ldc),
                    4 => panel_rows_avx2::<4>(a, lda, i0, k, bp, n, c, ldc),
                    3 => panel_rows_avx2::<3>(a, lda, i0, k, bp, n, c, ldc),
                    2 => panel_rows_avx2::<2>(a, lda, i0, k, bp, n, c, ldc),
                    _ => panel_rows_avx2::<1>(a, lda, i0, k, bp, n, c, ldc),
                }
            }
            i0 += rows;
        }
        return;
    }
    for i in 0..m {
        for j in 0..n {
            let (p, jj) = (j / 8, j % 8);
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * lda + kk] * bp[(p * k + kk) * 8 + jj];
            }
            c[i * ldc + j] = acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn panel_rows_avx2<const R: usize>(a: &[f32], lda: usize, i0: usize, k: usize, bp: &[f32], n: usize, c: &mut [f32], ldc: usize) {
    use std::arch::x86_64::*;
    let np = n.div_ceil(8);
    let ap = unsafe { a.as_ptr().add(i0 * lda) };
    for p in 0..np {
        let bpp = unsafe { bp.as_ptr().add(p * k * 8) };
        let mut acc = [_mm256_setzero_ps(); R];
        for kk in 0..k {
            let bv = unsafe { _mm256_loadu_ps(bpp.add(kk * 8)) };
            for r in 0..R {
                acc[r] = _mm256_fmadd_ps(unsafe { _mm256_broadcast_ss(&*ap.add(r * lda + kk)) }, bv, acc[r]);
            }
        }
        let w = (n - p * 8).min(8);
        for r in 0..R {
            let dst = unsafe { c.as_mut_ptr().add((i0 + r) * ldc + p * 8) };
            if w == 8 {
                unsafe { _mm256_storeu_ps(dst, acc[r]) };
            } else {
                let mut tmp = [0.0f32; 8];
                unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc[r]) };
                unsafe { std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, w) };
            }
        }
    }
}

// ---- a fork-join team for the per-step work of a recurrent layer ------------------------------------------------------------
//
// A time step of a layer is a small product (B x H by H x 4H) and a few thousand activations, and the next step needs all
// of it: per-step work too small for the general thread pool, whose wake-up costs about as much as the step (~20 us here).
// A team lives for one layer call: each member owns a block of hidden units, a step is one fork-join (`run`), and between
// steps members spin briefly, then park (so a busy machine does not lose cores to spinning).

struct SyncPtr(*mut f32);
// SAFETY: team members write disjoint ranges (their own hidden units) of the buffers these point into
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

impl SyncPtr {
    // a method (not the field) inside the closures: they then capture the whole `Sync` wrapper, not the raw pointer
    #[inline(always)]
    fn get(&self) -> *mut f32 {
        self.0
    }
}

struct ConstPtr(*const f32);
unsafe impl Send for ConstPtr {}
unsafe impl Sync for ConstPtr {}

impl ConstPtr {
    #[inline(always)]
    fn get(&self) -> *const f32 {
        self.0
    }
}

type TeamJob = *const (dyn Fn(usize) + Sync);

const TEAM_SPIN: u32 = 2000;

struct StepTeam {
    epoch: std::sync::atomic::AtomicUsize,
    done: std::sync::atomic::AtomicUsize,
    quit: std::sync::atomic::AtomicBool,
    failed: std::sync::atomic::AtomicBool,
    job: std::cell::UnsafeCell<Option<TeamJob>>,
    parked: Vec<std::sync::atomic::AtomicBool>,
    threads: std::sync::Mutex<Vec<std::thread::Thread>>,
    workers: usize,
}

// SAFETY: `job` is written only by the leader while every worker is waiting (between `done == workers` and the next epoch)
unsafe impl Sync for StepTeam {}

impl StepTeam {
    fn new(workers: usize) -> Self {
        Self {
            epoch: std::sync::atomic::AtomicUsize::new(0),
            done: std::sync::atomic::AtomicUsize::new(0),
            quit: std::sync::atomic::AtomicBool::new(false),
            failed: std::sync::atomic::AtomicBool::new(false),
            job: std::cell::UnsafeCell::new(None),
            parked: (0..workers).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            threads: std::sync::Mutex::new(Vec::with_capacity(workers)),
            workers,
        }
    }

    /// Runs `f(0)` here and `f(1..=workers)` on the members, and returns when all are done.
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, SeqCst};
        if self.workers == 0 {
            f(0);
            return;
        }
        // SAFETY: the reference is used by the members only until they report done, which happens before this returns
        let job: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
        unsafe { *self.job.get() = Some(job as TeamJob) };
        self.done.store(0, Relaxed);
        self.epoch.fetch_add(1, SeqCst);
        for (j, p) in self.parked.iter().enumerate() {
            if p.swap(false, SeqCst) {
                if let Some(t) = self.threads.lock().unwrap_or_else(|e| e.into_inner()).get(j) {
                    t.unpark();
                }
            }
        }
        f(0);
        let mut spins = 0u32;
        while self.done.load(Acquire) < self.workers {
            spins = spins.saturating_add(1);
            if spins < TEAM_SPIN { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
        if self.failed.load(Acquire) {
            panic!("recurrent layer: a team member panicked");
        }
    }

    fn worker(&self, j: usize) {
        use std::sync::atomic::Ordering::{Acquire, Release, SeqCst};
        let mut seen = 0usize;
        loop {
            let mut spins = 0u32;
            loop {
                let e = self.epoch.load(Acquire);
                if e != seen {
                    seen = e;
                    break;
                }
                if self.quit.load(Acquire) {
                    return;
                }
                spins = spins.saturating_add(1);
                if spins < TEAM_SPIN {
                    std::hint::spin_loop();
                } else {
                    // announce, re-check (a leader that bumped the epoch before seeing the flag does not unpark), then sleep.
                    // SeqCst on both sides (here and the leader's epoch bump and flag swap): with release / acquire the CPU
                    // may let this load pass the store above, so the leader could miss the flag while this thread misses the
                    // new epoch, and the step would wait out the 1 ms timeout.
                    self.parked[j - 1].store(true, SeqCst);
                    if self.epoch.load(SeqCst) != seen || self.quit.load(Acquire) {
                        self.parked[j - 1].store(false, Release);
                        continue;
                    }
                    std::thread::park_timeout(std::time::Duration::from_millis(1));
                }
            }
            // SAFETY: set by the leader before the epoch it just observed
            let f = unsafe { (*self.job.get()).expect("team job") };
            let f = unsafe { &*f };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(j))).is_err() {
                self.failed.store(true, Release);
            }
            self.done.fetch_add(1, Release);
        }
    }
}

/// Members for a recurrent layer of batch `b` and hidden size `h`: one for small layers; for larger ones up to 4 (enough
/// for the per-step product, and they fit on the performance cores of hybrid CPUs), each owning at least 16 units.
/// `OXIDEON_RNN_THREADS` overrides the count.
fn rnn_team_size(b: usize, h: usize, gates: usize) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let over = *OVERRIDE.get_or_init(|| std::env::var("OXIDEON_RNN_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n >= 1));
    let cap = (h / 16).max(1);
    if let Some(n) = over {
        return n.min(cap);
    }
    if b * h * gates * h < 1 << 18 {
        return 1;
    }
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    (avail / 2).clamp(1, 4).min(cap)
}

/// Runs `f` with a team of `size` members (the calling thread included).
fn with_step_team<R>(size: usize, f: impl FnOnce(&StepTeam) -> R) -> R {
    if size <= 1 {
        return f(&StepTeam::new(0));
    }
    let team = StepTeam::new(size - 1);
    // the team spins between steps: the pool's warm workers would compete with it for the cores
    crate::hot::cool_down();
    std::thread::scope(|sc| {
        for j in 1..size {
            let t = &team;
            let handle = sc.spawn(move || t.worker(j));
            team.threads.lock().unwrap_or_else(|e| e.into_inner()).push(handle.thread().clone());
        }
        struct Stop<'a>(&'a StepTeam);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                // also when `f` panics: the members must leave their loops or the scope would wait for them forever
                self.0.quit.store(true, std::sync::atomic::Ordering::Release);
                for t in self.0.threads.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    t.unpark();
                }
            }
        }
        let _stop = Stop(&team);
        f(&team)
    })
}

thread_local! {
    static RNN_TMP: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// The float32 values an LSTM layer's forward keeps for its backward, as flat arrays in time order `t`: gate activations
/// `[i | f | tanh(g) | o]` ([T, B, 4H]), `tanh(c_new)` and the cell state before the step ([T, B, H]). Pooled buffers,
/// returned to the pool when the graph lets go of them.
struct Lstm32Saved {
    act: Vec<f32>,
    tc: Vec<f32>,
    c_prev: Vec<f32>,
}

impl Drop for Lstm32Saved {
    fn drop(&mut self) {
        for v in [&mut self.act, &mut self.tc, &mut self.c_prev] {
            crate::pool::give(std::mem::take(v));
        }
    }
}

/// Forward of a float32 LSTM layer, the hidden units split over the team (`bounds[j]..bounds[j + 1]` per member). `w` is
/// `W_hh` ([4H, H]). Returns the outputs ([T, B, H]), the final `c`, the `h` before each step ([T, B, H]) and the saved
/// values, all time-indexed.
#[allow(clippy::too_many_arguments)]
fn lstm_forward32(team: &StepTeam, bounds: &[usize], gi_all: &[f32], w: &[f32], bias: Option<&[f32]>, h0: &[f32], c0: &[f32],
                  t_len: usize, b: usize, h: usize, reverse: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>, Lstm32Saved) {
    let parts = bounds.len() - 1;
    // each member's gate columns (i, f, g, o of its units) packed contiguously straight from the rows of W_hh, so its
    // product is one GEMM
    let packs: Vec<Vec<f32>> = (0..parts)
        .map(|j| {
            let (u0, ub) = (bounds[j], bounds[j + 1] - bounds[j]);
            pack_rows_panels8(w, h, 4 * ub, |c| (c / ub.max(1)) * h + u0 + c % ub.max(1))
        })
        .collect();
    let mut saved = Lstm32Saved { act: buf32(t_len * b * 4 * h), tc: buf32(t_len * b * h), c_prev: buf32(t_len * b * h) };
    let mut h_prev = buf32(t_len * b * h);
    let mut out = buf32(t_len * b * h);
    let mut c = c0.to_vec();
    let mut hb = [h0.to_vec(), vec![0.0f32; b * h]];
    let (act_p, tc_p, cp_p, hp_p, out_p, c_p) = (
        SyncPtr(saved.act.as_mut_ptr()), SyncPtr(saved.tc.as_mut_ptr()), SyncPtr(saved.c_prev.as_mut_ptr()),
        SyncPtr(h_prev.as_mut_ptr()), SyncPtr(out.as_mut_ptr()), SyncPtr(c.as_mut_ptr()),
    );
    let hb_p = [SyncPtr(hb[0].as_mut_ptr()), SyncPtr(hb[1].as_mut_ptr())];
    for s in 0..t_len {
        let t = if reverse { t_len - 1 - s } else { s };
        let (cur, nxt) = (s % 2, (s + 1) % 2);
        let gi_t = &gi_all[t * b * 4 * h..(t + 1) * b * 4 * h];
        let step = |j: usize| {
            let (u0, u1) = (bounds[j], bounds[j + 1]);
            let ub = u1 - u0;
            if ub == 0 {
                return;
            }
            // SAFETY: every member reads the whole previous h (written in the previous step, before the join) and writes only
            // its own units of the outputs
            let hprev = unsafe { std::slice::from_raw_parts(hb_p[cur].get() as *const f32, b * h) };
            RNN_TMP.with(|tmp| {
                let mut tmp = tmp.borrow_mut();
                let (gl, al, _) = &mut *tmp;
                gl.resize(b * 4 * ub, 0.0);
                al.resize(b * 4 * ub, 0.0);
                panel_gemm(hprev, h, b, h, &packs[j], 4 * ub, gl, 4 * ub);
                for r in 0..b {
                    let row = r * 4 * ub;
                    for g in 0..4 {
                        let src = &gi_t[r * 4 * h + g * h + u0..r * 4 * h + g * h + u1];
                        let dst = &mut gl[row + g * ub..row + (g + 1) * ub];
                        match bias {
                            Some(bv) => {
                                for ((x, y), z) in dst.iter_mut().zip(src).zip(&bv[g * h + u0..g * h + u1]) {
                                    *x += y + z;
                                }
                            }
                            None => {
                                for (x, y) in dst.iter_mut().zip(src) {
                                    *x += y;
                                }
                            }
                        }
                    }
                    // sigmoid for i, f and o, tanh for the candidate
                    sigmoid_slice32(&gl[row..row + 2 * ub], &mut al[row..row + 2 * ub]);
                    tanh_slice32(&gl[row + 2 * ub..row + 3 * ub], &mut al[row + 2 * ub..row + 3 * ub]);
                    sigmoid_slice32(&gl[row + 3 * ub..row + 4 * ub], &mut al[row + 3 * ub..row + 4 * ub]);
                    let (i, f, gt, o) = (&al[row..row + ub], &al[row + ub..row + 2 * ub], &al[row + 2 * ub..row + 3 * ub], &al[row + 3 * ub..row + 4 * ub]);
                    let base = t * b * h + r * h + u0; // this row's units in the [T, B, H] arrays
                    unsafe {
                        let c_row = std::slice::from_raw_parts_mut(c_p.get().add(r * h + u0), ub);
                        std::slice::from_raw_parts_mut(cp_p.get().add(base), ub).copy_from_slice(c_row);
                        std::slice::from_raw_parts_mut(hp_p.get().add(base), ub).copy_from_slice(&hprev[r * h + u0..r * h + u1]);
                        for ui in 0..ub {
                            c_row[ui] = f[ui] * c_row[ui] + i[ui] * gt[ui];
                        }
                        let tc_row = std::slice::from_raw_parts_mut(tc_p.get().add(base), ub);
                        tanh_slice32(c_row, tc_row);
                        let h_row = std::slice::from_raw_parts_mut(hb_p[nxt].get().add(r * h + u0), ub);
                        for ui in 0..ub {
                            h_row[ui] = o[ui] * tc_row[ui];
                        }
                        std::slice::from_raw_parts_mut(out_p.get().add(base), ub).copy_from_slice(h_row);
                        for g in 0..4 {
                            std::slice::from_raw_parts_mut(act_p.get().add(t * b * 4 * h + r * 4 * h + g * h + u0), ub)
                                .copy_from_slice(&al[row + g * ub..row + (g + 1) * ub]);
                        }
                    }
                }
            });
        };
        team.run(&step);
    }
    for p in packs {
        crate::pool::give(p);
    }
    (out, c, h_prev, saved)
}

/// Backward-through-time of a float32 LSTM layer on the team: per step one join for the gate gradients of each member's
/// units, one for its columns of `dh_prev = dG W_hh`. `w` is `W_hh` ([4H, H]); `ud` the upstream gradient of the outputs
/// (`from_out`) or of the final cell state. Returns the gate gradients ([T, B, 4H], time order), `dh0` and `dc0`.
#[allow(clippy::too_many_arguments)]
fn lstm_backward32(team: &StepTeam, bounds: &[usize], saved: &Lstm32Saved, w: &[f32], from_out: bool, ud: &[f32],
                   t_len: usize, b: usize, h: usize, reverse: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let parts = bounds.len() - 1;
    // each member's columns of W_hh ([4H, its units]) packed once for the per-step products
    let wpacks: Vec<Vec<f32>> = (0..parts).map(|j| pack_panels8(w, h, bounds[j], 4 * h, bounds[j + 1] - bounds[j])).collect();
    let mut dg_all = buf32(t_len * b * 4 * h); // every element is written below
    let mut dh = [vec![0.0f32; b * h], vec![0.0f32; b * h]];
    let mut dc: Vec<f32> = if from_out { vec![0.0f32; b * h] } else { ud.to_vec() };
    let (dg_p, dc_p) = (SyncPtr(dg_all.as_mut_ptr()), SyncPtr(dc.as_mut_ptr()));
    let dh_p = [SyncPtr(dh[0].as_mut_ptr()), SyncPtr(dh[1].as_mut_ptr())];
    let mut cur = 0usize;
    for s in (0..t_len).rev() {
        let t = if reverse { t_len - 1 - s } else { s };
        let nxt = 1 - cur;
        let gates = |j: usize| {
            let (u0, u1) = (bounds[j], bounds[j + 1]);
            let ub = u1 - u0;
            if ub == 0 {
                return;
            }
            RNN_TMP.with(|tmp| {
                let mut tmp = tmp.borrow_mut();
                let gh = &mut tmp.2;
                gh.resize(ub, 0.0);
                for r in 0..b {
                    let (a, k0) = (t * b * 4 * h + r * 4 * h, r * h + u0);
                    let sv = t * b * h + k0;
                    let (i, f) = (&saved.act[a + u0..a + u1], &saved.act[a + h + u0..a + h + u1]);
                    let (gt, o) = (&saved.act[a + 2 * h + u0..a + 2 * h + u1], &saved.act[a + 3 * h + u0..a + 3 * h + u1]);
                    let (tc, cp) = (&saved.tc[sv..sv + ub], &saved.c_prev[sv..sv + ub]);
                    // SAFETY: a member reads and writes only its own units of these rows
                    let (dhr, dcr, dgi, dgf, dgg, dgo) = unsafe {
                        (
                            std::slice::from_raw_parts(dh_p[cur].get().add(k0) as *const f32, ub),
                            std::slice::from_raw_parts_mut(dc_p.get().add(k0), ub),
                            std::slice::from_raw_parts_mut(dg_p.get().add(a + u0), ub),
                            std::slice::from_raw_parts_mut(dg_p.get().add(a + h + u0), ub),
                            std::slice::from_raw_parts_mut(dg_p.get().add(a + 2 * h + u0), ub),
                            std::slice::from_raw_parts_mut(dg_p.get().add(a + 3 * h + u0), ub),
                        )
                    };
                    if from_out {
                        for ((g, x), y) in gh.iter_mut().zip(dhr).zip(&ud[sv..sv + ub]) {
                            *g = x + y;
                        }
                    } else {
                        gh.copy_from_slice(dhr);
                    }
                    for ui in 0..ub {
                        let dcn = dcr[ui] + gh[ui] * o[ui] * (1.0 - tc[ui] * tc[ui]);
                        dgi[ui] = dcn * gt[ui] * i[ui] * (1.0 - i[ui]);
                        dgf[ui] = dcn * cp[ui] * f[ui] * (1.0 - f[ui]);
                        dgg[ui] = dcn * i[ui] * (1.0 - gt[ui] * gt[ui]);
                        dgo[ui] = gh[ui] * tc[ui] * o[ui] * (1.0 - o[ui]);
                        dcr[ui] = dcn * f[ui];
                    }
                }
            });
        };
        team.run(&gates);
        let dg_s = ConstPtr(unsafe { dg_p.get().add(t * b * 4 * h) } as *const f32);
        let rec = |j: usize| {
            let (u0, u1) = (bounds[j], bounds[j + 1]);
            let ub = u1 - u0;
            if ub == 0 {
                return;
            }
            let dg = unsafe { std::slice::from_raw_parts(dg_s.get(), b * 4 * h) };
            RNN_TMP.with(|tmp| {
                let mut tmp = tmp.borrow_mut();
                let gl = &mut tmp.0;
                gl.resize(b * ub, 0.0);
                panel_gemm(dg, 4 * h, b, 4 * h, &wpacks[j], ub, gl, ub);
                for r in 0..b {
                    unsafe { std::ptr::copy_nonoverlapping(gl.as_ptr().add(r * ub), dh_p[nxt].get().add(r * h + u0), ub) };
                }
            });
        };
        team.run(&rec);
        cur = nxt;
    }
    for p in wpacks {
        crate::pool::give(p);
    }
    let dh0 = std::mem::take(&mut dh[cur]);
    (dg_all, dh0, dc)
}

type Bptt = dyn Fn(bool, &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> + Send + Sync;

impl Tensor {
    /// A whole LSTM layer over a sequence. `gi` [T, B, 4H] holds the input projection of every step (`x W_ih^T + b_ih`),
    /// `w_hh` is [4H, H], `b_hh` [4H] or absent, `h0` / `c0` [B, H]. `reverse` walks the sequence from the last step. Returns
    /// the hidden states `out` [T, B, H] (time-indexed in both directions) and the final cell state. The forward is one pass
    /// of fused steps; the backward is a single BPTT loop with one matmul for the whole-sequence weight gradient, in place of
    /// two hundred autograd nodes and as many small gradient accumulations. float32 runs vectorised f32 activations and
    /// keeps them for the backward; other dtypes compute in f64.
    pub fn lstm_layer(gi: &Tensor, w_hh: &Tensor, b_hh: Option<&Tensor>, h0: &Tensor, c0: &Tensor, reverse: bool) -> Result<(Tensor, Tensor)> {
        if gi.ndim() != 3 || gi.shape()[2] % 4 != 0 || gi.shape()[0] == 0 {
            return Err(Error::Msg(format!("lstm_layer: gi must be [T, B, 4H] with T > 0, got {:?}", gi.shape())));
        }
        let (t_len, b, h) = (gi.shape()[0], gi.shape()[1], gi.shape()[2] / 4);
        check("lstm_layer", w_hh, (4 * h, h), "w_hh")?;
        check("lstm_layer", h0, (b, h), "h0")?;
        check("lstm_layer", c0, (b, h), "c0")?;
        if let Some(bias) = b_hh {
            if bias.shape() != [4 * h] {
                return Err(Error::Msg("lstm_layer: b_hh must be [4H]".into()));
            }
        }
        if !gi.device().is_cpu() || gi.dtype() != w_hh.dtype() || gi.dtype() != h0.dtype() || !matches!(gi.dtype(), DType::F32 | DType::F64) {
            return Err(Error::Msg("lstm_layer: expects float32 / float64 CPU tensors of one dtype".into()));
        }
        let like = gi.detach();
        let bias_d = b_hh.map(|x| x.detach());
        let w_det = w_hh.detach();
        let (out_t, c_last, bptt): (Tensor, Tensor, std::sync::Arc<Bptt>) = if gi.dtype() == DType::F32 {
            // gi and W_hh are read in place (no copies of the sequence or of the weight); the results are pooled buffers
            // handed to their tensors as they are
            let (hv, cv) = (h0.to_vec::<f32>()?, c0.to_vec::<f32>()?);
            let bias_v = match &bias_d {
                Some(bd) => Some(bd.to_vec::<f32>()?),
                None => None,
            };
            let parts = rnn_team_size(b, h, 4);
            let bounds: Vec<usize> = (0..=parts).map(|j| h * j / parts).collect();
            let (out, c_fin, h_prev, saved) = with_host32(&like, |gi_all| {
                with_host32(&w_det, |w| {
                    with_step_team(parts, |team| lstm_forward32(team, &bounds, gi_all, w, bias_v.as_deref(), &hv, &cv, t_len, b, h, reverse))
                })
            })??;
            let out_t = Tensor::from_vec(out, &[t_len, b, h])?;
            let c_last = Tensor::from_vec(c_fin, &[b, h])?;
            let h_prev_t = Tensor::from_vec(h_prev, &[t_len * b, h])?;
            let w_keep = w_det.clone();
            let bptt = move |from_out: bool, up: &Tensor| -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
                let (dg_all, dh_rec, dc_rec) = with_host32(&up.to_dtype(DType::F32)?, |ud| {
                    with_host32(&w_keep, |w| with_step_team(parts, |team| lstm_backward32(team, &bounds, &saved, w, from_out, ud, t_len, b, h, reverse)))
                })??;
                // the gate gradients are time-ordered: they are the gradient of gi as they are, and one matmul with the saved
                // h (same order) gives the whole-sequence weight gradient
                let dgi = Tensor::from_vec(dg_all, &[t_len, b, 4 * h])?;
                let dg_t = dgi.reshape(&[t_len * b, 4 * h])?;
                let dw = dg_t.t()?.matmul(&h_prev_t)?;
                let db = dg_t.sum_axes(&[0], false)?;
                Ok((dgi, dw, db, Tensor::from_vec(dh_rec, &[b, h])?, Tensor::from_vec(dc_rec, &[b, h])?))
            };
            (out_t, c_last, std::sync::Arc::new(bptt))
        } else {
            let wt = w_hh.detach().t()?.contiguous()?;
            let gi_all = gi.detach().contiguous()?.to_vec::<f64>()?;
            let mut hv = h0.to_vec::<f64>()?;
            let mut cv = c0.to_vec::<f64>()?;
            let mut saved = LstmSaved { g: Vec::with_capacity(t_len), c_prev: Vec::with_capacity(t_len), h_prev: Vec::with_capacity(t_len) };
            let mut out = vec![0.0f64; t_len * b * h];
            for s in 0..t_len {
                let t = if reverse { t_len - 1 - s } else { s };
                let mut g = tensor_of(&hv, &[b, h], &like)?.matmul(&wt)?;
                if let Some(bd) = &bias_d {
                    g = g.add(bd)?;
                }
                let mut gv = g.to_vec::<f64>()?;
                for (x, y) in gv.iter_mut().zip(&gi_all[t * b * 4 * h..(t + 1) * b * 4 * h]) {
                    *x += y;
                }
                saved.h_prev.push(hv.clone());
                saved.c_prev.push(cv.clone());
                for r in 0..b {
                    for j in 0..h {
                        let i = sigmoid(gv[r * 4 * h + j]);
                        let f = sigmoid(gv[r * 4 * h + h + j]);
                        let gt = gv[r * 4 * h + 2 * h + j].tanh();
                        let o = sigmoid(gv[r * 4 * h + 3 * h + j]);
                        let c_new = f * cv[r * h + j] + i * gt;
                        cv[r * h + j] = c_new;
                        hv[r * h + j] = o * c_new.tanh();
                    }
                }
                out[t * b * h..(t + 1) * b * h].copy_from_slice(&hv);
                saved.g.push(gv);
            }
            let (w_c, like_c) = (w_det.clone(), like.clone());
            let bptt = move |from_out: bool, up: &Tensor| -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
                let ud = up.to_vec::<f64>()?;
                if from_out {
                    lstm_layer_backward(&saved, &w_c, Some(&ud), None, reverse, t_len, b, h, &like_c)
                } else {
                    lstm_layer_backward(&saved, &w_c, None, Some(&ud), reverse, t_len, b, h, &like_c)
                }
            };
            (tensor_of(&out, &[t_len, b, h], &like)?, tensor_of(&cv, &[b, h], &like)?, std::sync::Arc::new(bptt))
        };
        let mut inputs = vec![gi.clone(), w_hh.clone()];
        if let Some(bias) = b_hh {
            inputs.push(bias.clone());
        }
        inputs.extend([h0.clone(), c0.clone()]);
        let has_bias = b_hh.is_some();
        let (gi_c, w_c, b_c, h0_c, c0_c) = (gi.clone(), w_hh.clone(), b_hh.cloned(), h0.clone(), c0.clone());
        let node = |value: &Tensor, from_out: bool| {
            let (bptt, inputs_for_graph) = (bptt.clone(), inputs.clone());
            let (gi_c, w_c, b_c, h0_c, c0_c) = (gi_c.clone(), w_c.clone(), b_c.clone(), h0_c.clone(), c0_c.clone());
            Tensor::from_op(value.storage().clone(), value.layout().clone(), "lstm_layer", inputs_for_graph, move |up| {
                if is_grad_enabled() {
                    // a higher-order gradient is being recorded: replay the layer from differentiable fused steps and
                    // differentiate that (the raw BPTT is not itself differentiable)
                    let ins: Vec<Tensor> = {
                        let mut v = vec![gi_c.clone(), w_c.clone()];
                        if let Some(bb) = &b_c {
                            v.push(bb.clone());
                        }
                        v.extend([h0_c.clone(), c0_c.clone()]);
                        v
                    };
                    let wt = w_c.t()?;
                    let (mut hh, mut cc) = (h0_c.clone(), c0_c.clone());
                    let mut hs: Vec<Option<Tensor>> = vec![None; t_len];
                    for s in 0..t_len {
                        let t = if reverse { t_len - 1 - s } else { s };
                        let mut g = gi_c.select(0, t as isize)?.add(&hh.matmul(&wt)?)?;
                        if let Some(bb) = &b_c {
                            g = g.add(bb)?;
                        }
                        let (hn, cn) = Tensor::lstm_cell(&g, &cc)?;
                        hh = hn;
                        cc = cn;
                        hs[t] = Some(hh.clone());
                    }
                    let out_re = Tensor::stack(&hs.into_iter().map(|x| x.unwrap()).collect::<Vec<_>>(), 0)?;
                    let target = if from_out { out_re } else { cc };
                    let wrt: Vec<usize> = (0..ins.len()).filter(|&i| ins[i].requires_grad()).collect();
                    let wrt_t: Vec<Tensor> = wrt.iter().map(|&i| ins[i].clone()).collect();
                    let gs = crate::tensor::grad(&[target], &wrt_t, Some(std::slice::from_ref(up)), true)?;
                    let mut res: Vec<Option<Tensor>> = vec![None; ins.len()];
                    for (k, &i) in wrt.iter().enumerate() {
                        res[i] = gs[k].clone();
                    }
                    return Ok(res);
                }
                let (dgi, dw, db, dh0, dc0) = bptt(from_out, up)?;
                let mut v = vec![Some(dgi), Some(dw)];
                if has_bias {
                    v.push(Some(db));
                }
                v.extend([Some(dh0), Some(dc0)]);
                Ok(v)
            })
        };
        Ok((node(&out_t, true), node(&c_last, false)))
    }
}

// ---- GRU layer (float32) ---------------------------------------------------------------------------------------------------------

/// One GRU step's saved values: gate activations `[r | z | n]` ([B, 3H]), the hidden-side candidate term `gh_n`, and `h` before.
/// With [`gru_step32`] the plain single-threaded step the team kernels are tested against.
#[cfg_attr(not(test), allow(dead_code))]
struct Gru32Step {
    act: Vec<f32>,
    ghn: Vec<f32>,
    h_prev: Vec<f32>,
}

/// One float32 GRU step from the input projection of this step `gi` and the hidden projection `gh` (bias included), both
/// [B, 3H]; updates `h` in place.
#[cfg_attr(not(test), allow(dead_code))]
fn gru_step32(gi: &[f32], gh: &[f32], h: &mut [f32], b: usize, hd: usize) -> Gru32Step {
    let pre: Vec<f32> = gi.iter().zip(gh).map(|(a, c)| a + c).collect();
    let mut act = vec![0.0f32; b * 3 * hd];
    sigmoid_slice32(&pre, &mut act); // the n columns are overwritten below
    let mut cand = vec![0.0f32; b * hd];
    let mut ghn = vec![0.0f32; b * hd];
    for r in 0..b {
        let (row, g_row, h_row) = (r * 3 * hd, r * 3 * hd + 2 * hd, r * hd);
        for j in 0..hd {
            ghn[h_row + j] = gh[g_row + j];
            cand[h_row + j] = gi[g_row + j] + act[row + j] * gh[g_row + j];
        }
    }
    let mut n = vec![0.0f32; b * hd];
    tanh_slice32(&cand, &mut n);
    let h_prev = h.to_vec();
    for r in 0..b {
        for j in 0..hd {
            let z = act[r * 3 * hd + hd + j];
            act[r * 3 * hd + 2 * hd + j] = n[r * hd + j];
            h[r * hd + j] = (1.0 - z) * n[r * hd + j] + z * h_prev[r * hd + j];
        }
    }
    Gru32Step { act, ghn, h_prev }
}

/// The float32 values a GRU layer's forward keeps for its backward, time-ordered: gate activations `[r | z | n]`
/// ([T, B, 3H]) and the hidden-side candidate term `gh_n` with its bias ([T, B, H]). Pooled buffers, returned to the pool
/// when the graph lets go of them.
struct Gru32Saved {
    act: Vec<f32>,
    ghn: Vec<f32>,
}

impl Drop for Gru32Saved {
    fn drop(&mut self) {
        crate::pool::give(std::mem::take(&mut self.act));
        crate::pool::give(std::mem::take(&mut self.ghn));
    }
}

/// Forward of a float32 GRU layer on the team (the counterpart of [`lstm_forward32`]); `w` is `W_hh` ([3H, H]). Returns the
/// outputs, the `h` before each step (both [T, B, H]) and the saved values, all time-indexed.
#[allow(clippy::too_many_arguments)]
fn gru_forward32(team: &StepTeam, bounds: &[usize], gi_all: &[f32], w: &[f32], bias: Option<&[f32]>, h0: &[f32], t_len: usize,
                 b: usize, h: usize, reverse: bool) -> (Vec<f32>, Vec<f32>, Gru32Saved) {
    let parts = bounds.len() - 1;
    let packs: Vec<Vec<f32>> = (0..parts)
        .map(|j| {
            let (u0, ub) = (bounds[j], bounds[j + 1] - bounds[j]);
            pack_rows_panels8(w, h, 3 * ub, |c| (c / ub.max(1)) * h + u0 + c % ub.max(1))
        })
        .collect();
    let mut saved = Gru32Saved { act: buf32(t_len * b * 3 * h), ghn: buf32(t_len * b * h) };
    let mut h_prev = buf32(t_len * b * h);
    let mut out = buf32(t_len * b * h);
    let mut hb = [h0.to_vec(), vec![0.0f32; b * h]];
    let (act_p, ghn_p, hp_p, out_p) =
        (SyncPtr(saved.act.as_mut_ptr()), SyncPtr(saved.ghn.as_mut_ptr()), SyncPtr(h_prev.as_mut_ptr()), SyncPtr(out.as_mut_ptr()));
    let hb_p = [SyncPtr(hb[0].as_mut_ptr()), SyncPtr(hb[1].as_mut_ptr())];
    for s in 0..t_len {
        let t = if reverse { t_len - 1 - s } else { s };
        let (cur, nxt) = (s % 2, (s + 1) % 2);
        let gi_t = &gi_all[t * b * 3 * h..(t + 1) * b * 3 * h];
        let step = |j: usize| {
            let (u0, u1) = (bounds[j], bounds[j + 1]);
            let ub = u1 - u0;
            if ub == 0 {
                return;
            }
            // SAFETY: every member reads the whole previous h and writes only its own units of the outputs
            let hprev = unsafe { std::slice::from_raw_parts(hb_p[cur].get() as *const f32, b * h) };
            RNN_TMP.with(|tmp| {
                let mut tmp = tmp.borrow_mut();
                let (gl, al, npre) = &mut *tmp;
                gl.resize(b * 3 * ub, 0.0);
                al.resize(b * 3 * ub, 0.0);
                npre.resize(ub, 0.0);
                panel_gemm(hprev, h, b, h, &packs[j], 3 * ub, gl, 3 * ub);
                for r in 0..b {
                    let row = r * 3 * ub;
                    if let Some(bv) = bias {
                        for g in 0..3 {
                            for (x, y) in gl[row + g * ub..row + (g + 1) * ub].iter_mut().zip(&bv[g * h + u0..g * h + u1]) {
                                *x += y;
                            }
                        }
                    }
                    for g in 0..2 {
                        for (x, y) in gl[row + g * ub..row + (g + 1) * ub].iter_mut().zip(&gi_t[r * 3 * h + g * h + u0..r * 3 * h + g * h + u1]) {
                            *x += y;
                        }
                    }
                    sigmoid_slice32(&gl[row..row + 2 * ub], &mut al[row..row + 2 * ub]);
                    // n = tanh(gi_n + r * gh_n)
                    let ghn = &gl[row + 2 * ub..row + 3 * ub];
                    let gin = &gi_t[r * 3 * h + 2 * h + u0..r * 3 * h + 2 * h + u1];
                    for ui in 0..ub {
                        npre[ui] = gin[ui] + al[row + ui] * ghn[ui];
                    }
                    tanh_slice32(npre, &mut al[row + 2 * ub..row + 3 * ub]);
                    let base = t * b * h + r * h + u0; // this row's units in the [T, B, H] arrays
                    let hp = &hprev[r * h + u0..r * h + u1];
                    let (z, n) = (&al[row + ub..row + 2 * ub], &al[row + 2 * ub..row + 3 * ub]);
                    unsafe {
                        std::slice::from_raw_parts_mut(ghn_p.get().add(base), ub).copy_from_slice(ghn);
                        std::slice::from_raw_parts_mut(hp_p.get().add(base), ub).copy_from_slice(hp);
                        let h_row = std::slice::from_raw_parts_mut(hb_p[nxt].get().add(r * h + u0), ub);
                        for ui in 0..ub {
                            h_row[ui] = (1.0 - z[ui]) * n[ui] + z[ui] * hp[ui];
                        }
                        std::slice::from_raw_parts_mut(out_p.get().add(base), ub).copy_from_slice(h_row);
                        for g in 0..3 {
                            std::slice::from_raw_parts_mut(act_p.get().add(t * b * 3 * h + r * 3 * h + g * h + u0), ub)
                                .copy_from_slice(&al[row + g * ub..row + (g + 1) * ub]);
                        }
                    }
                }
            });
        };
        team.run(&step);
    }
    for p in packs {
        crate::pool::give(p);
    }
    (out, h_prev, saved)
}

/// Backward-through-time of a float32 GRU layer on the team, from the upstream gradient of the outputs `ud` ([T, B, H]).
/// `hp` is the `h` before each step and `w` is `W_hh` ([3H, H]). Returns the gradients of the input projection and of the
/// hidden projection (both [T, B, 3H], time order) and `dh0`.
#[allow(clippy::too_many_arguments)]
fn gru_backward32(team: &StepTeam, bounds: &[usize], saved: &Gru32Saved, hp_all: &[f32], w: &[f32], ud: &[f32], t_len: usize, b: usize,
                  h: usize, reverse: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let parts = bounds.len() - 1;
    let wpacks: Vec<Vec<f32>> = (0..parts).map(|j| pack_panels8(w, h, bounds[j], 3 * h, bounds[j + 1] - bounds[j])).collect();
    let mut dgi_all = buf32(t_len * b * 3 * h); // every element is written below
    let mut dgh_all = buf32(t_len * b * 3 * h);
    let mut dh = [vec![0.0f32; b * h], vec![0.0f32; b * h]];
    let mut direct = vec![0.0f32; b * h];
    let (dgi_p, dgh_p, dir_p) = (SyncPtr(dgi_all.as_mut_ptr()), SyncPtr(dgh_all.as_mut_ptr()), SyncPtr(direct.as_mut_ptr()));
    let dh_p = [SyncPtr(dh[0].as_mut_ptr()), SyncPtr(dh[1].as_mut_ptr())];
    let mut cur = 0usize;
    for s in (0..t_len).rev() {
        let t = if reverse { t_len - 1 - s } else { s };
        let nxt = 1 - cur;
        let gates = |j: usize| {
            let (u0, u1) = (bounds[j], bounds[j + 1]);
            let ub = u1 - u0;
            for r in 0..b {
                let (a, k0) = (t * b * 3 * h + r * 3 * h, r * h + u0);
                let sv = t * b * h + k0;
                let (rg, z, n) = (&saved.act[a + u0..a + u1], &saved.act[a + h + u0..a + h + u1], &saved.act[a + 2 * h + u0..a + 2 * h + u1]);
                let (ghn, hp, up) = (&saved.ghn[sv..sv + ub], &hp_all[sv..sv + ub], &ud[sv..sv + ub]);
                // SAFETY: a member reads and writes only its own units of these rows
                let (dhr, dir, di, dh_) = unsafe {
                    (
                        std::slice::from_raw_parts(dh_p[cur].get().add(k0) as *const f32, ub),
                        std::slice::from_raw_parts_mut(dir_p.get().add(k0), ub),
                        [0, 1, 2].map(|g| std::slice::from_raw_parts_mut(dgi_p.get().add(a + g * h + u0), ub)),
                        [0, 1, 2].map(|g| std::slice::from_raw_parts_mut(dgh_p.get().add(a + g * h + u0), ub)),
                    )
                };
                let [dir_, diz, din] = di;
                let [dhr_, dhz, dhn] = dh_;
                for ui in 0..ub {
                    let g = dhr[ui] + up[ui];
                    let dn_pre = g * (1.0 - z[ui]) * (1.0 - n[ui] * n[ui]);
                    let dr_pre = dn_pre * ghn[ui] * rg[ui] * (1.0 - rg[ui]);
                    let dz_pre = g * (hp[ui] - n[ui]) * z[ui] * (1.0 - z[ui]);
                    dir_[ui] = dr_pre;
                    diz[ui] = dz_pre;
                    din[ui] = dn_pre;
                    dhr_[ui] = dr_pre;
                    dhz[ui] = dz_pre;
                    dhn[ui] = dn_pre * rg[ui];
                    dir[ui] = g * z[ui];
                }
            }
        };
        team.run(&gates);
        let dgh_s = ConstPtr(unsafe { dgh_p.get().add(t * b * 3 * h) } as *const f32);
        let rec = |j: usize| {
            let (u0, u1) = (bounds[j], bounds[j + 1]);
            let ub = u1 - u0;
            if ub == 0 {
                return;
            }
            let dg = unsafe { std::slice::from_raw_parts(dgh_s.get(), b * 3 * h) };
            RNN_TMP.with(|tmp| {
                let mut tmp = tmp.borrow_mut();
                let gl = &mut tmp.0;
                gl.resize(b * ub, 0.0);
                panel_gemm(dg, 3 * h, b, 3 * h, &wpacks[j], ub, gl, ub);
                for r in 0..b {
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(dh_p[nxt].get().add(r * h + u0), ub);
                        let dir = std::slice::from_raw_parts(dir_p.get().add(r * h + u0) as *const f32, ub);
                        for ((d, x), y) in dst.iter_mut().zip(&gl[r * ub..(r + 1) * ub]).zip(dir) {
                            *d = x + y;
                        }
                    }
                }
            });
        };
        team.run(&rec);
        cur = nxt;
    }
    for p in wpacks {
        crate::pool::give(p);
    }
    let dh0 = std::mem::take(&mut dh[cur]);
    (dgi_all, dgh_all, dh0)
}

type Bptt1 = dyn Fn(&Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> + Send + Sync;

impl Tensor {
    /// A whole GRU layer over a sequence (float32, CPU), the counterpart of [`Tensor::lstm_layer`]. `gi` [T, B, 3H] is the input
    /// projection of every step (gate order r, z, n), `w_hh` [3H, H], `b_hh` [3H] or absent (added to the hidden projection
    /// before the reset gate multiplies its candidate part, as PyTorch does), `h0` [B, H]. Returns `out` [T, B, H].
    pub fn gru_layer(gi: &Tensor, w_hh: &Tensor, b_hh: Option<&Tensor>, h0: &Tensor, reverse: bool) -> Result<Tensor> {
        if gi.ndim() != 3 || gi.shape()[2] % 3 != 0 || gi.shape()[0] == 0 {
            return Err(Error::Msg(format!("gru_layer: gi must be [T, B, 3H] with T > 0, got {:?}", gi.shape())));
        }
        let (t_len, b, h) = (gi.shape()[0], gi.shape()[1], gi.shape()[2] / 3);
        check("gru_layer", w_hh, (3 * h, h), "w_hh")?;
        check("gru_layer", h0, (b, h), "h0")?;
        if let Some(bias) = b_hh {
            if bias.shape() != [3 * h] {
                return Err(Error::Msg("gru_layer: b_hh must be [3H]".into()));
            }
        }
        if !gi.device().is_cpu() || gi.dtype() != DType::F32 || w_hh.dtype() != DType::F32 || h0.dtype() != DType::F32 {
            return Err(Error::Msg("gru_layer: expects float32 CPU tensors".into()));
        }
        let like = gi.detach();
        let w_det = w_hh.detach();
        let bias_v = match b_hh {
            Some(bd) => Some(bd.detach().to_vec::<f32>()?),
            None => None,
        };
        let hv = h0.to_vec::<f32>()?;
        let parts = rnn_team_size(b, h, 3);
        let bounds: Vec<usize> = (0..=parts).map(|j| h * j / parts).collect();
        let (out, h_prev, saved) = with_host32(&like, |gi_all| {
            with_host32(&w_det, |w| with_step_team(parts, |team| gru_forward32(team, &bounds, gi_all, w, bias_v.as_deref(), &hv, t_len, b, h, reverse)))
        })??;
        let value = Tensor::from_vec(out, &[t_len, b, h])?;
        let h_prev_t = Tensor::from_vec(h_prev, &[t_len * b, h])?;
        let bptt = move |up: &Tensor| -> Result<(Tensor, Tensor, Tensor, Tensor)> {
            let (dgi_all, dgh_all, dh0) = with_host32(&up.to_dtype(DType::F32)?, |ud| {
                with_host32(&h_prev_t, |hp| {
                    with_host32(&w_det, |w| with_step_team(parts, |team| gru_backward32(team, &bounds, &saved, hp, w, ud, t_len, b, h, reverse)))
                })
            })???;
            let dgh_t = Tensor::from_vec(dgh_all, &[t_len * b, 3 * h])?;
            let dw = dgh_t.t()?.matmul(&h_prev_t)?;
            let db = dgh_t.sum_axes(&[0], false)?;
            Ok((Tensor::from_vec(dgi_all, &[t_len, b, 3 * h])?, dw, db, Tensor::from_vec(dh0, &[b, h])?))
        };
        let bptt: std::sync::Arc<Bptt1> = std::sync::Arc::new(bptt);
        let mut inputs = vec![gi.clone(), w_hh.clone()];
        if let Some(bias) = b_hh {
            inputs.push(bias.clone());
        }
        inputs.push(h0.clone());
        let has_bias = b_hh.is_some();
        let (gi_c, w_c, b_c, h0_c) = (gi.clone(), w_hh.clone(), b_hh.cloned(), h0.clone());
        Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "gru_layer", inputs, move |up| {
            if is_grad_enabled() {
                // higher-order gradient: replay the layer from differentiable fused steps and differentiate that
                let mut ins = vec![gi_c.clone(), w_c.clone()];
                if let Some(bb) = &b_c {
                    ins.push(bb.clone());
                }
                ins.push(h0_c.clone());
                let wt = w_c.t()?;
                let mut hh = h0_c.clone();
                let mut hs: Vec<Option<Tensor>> = vec![None; t_len];
                for s in 0..t_len {
                    let t = if reverse { t_len - 1 - s } else { s };
                    let mut ghh = hh.matmul(&wt)?;
                    if let Some(bb) = &b_c {
                        ghh = ghh.add(bb)?;
                    }
                    hh = Tensor::gru_cell(&gi_c.select(0, t as isize)?, &ghh, &hh)?;
                    hs[t] = Some(hh.clone());
                }
                let out_re = Tensor::stack(&hs.into_iter().map(|x| x.unwrap()).collect::<Vec<_>>(), 0)?;
                let wrt: Vec<usize> = (0..ins.len()).filter(|&i| ins[i].requires_grad()).collect();
                let wrt_t: Vec<Tensor> = wrt.iter().map(|&i| ins[i].clone()).collect();
                let gs = crate::tensor::grad(&[out_re], &wrt_t, Some(std::slice::from_ref(up)), true)?;
                let mut res: Vec<Option<Tensor>> = vec![None; ins.len()];
                for (k, &i) in wrt.iter().enumerate() {
                    res[i] = gs[k].clone();
                }
                return Ok(res);
            }
            let (dgi, dw, db, dh0) = bptt(up)?;
            let mut v = vec![Some(dgi), Some(dw)];
            if has_bias {
                v.push(Some(db));
            }
            v.push(Some(dh0));
            Ok(v)
        }))
    }
}

impl Tensor {
    /// A whole Elman layer over a sequence (float32, CPU): `h_t = act(gi_t + h_{t-1} W_hh^T + b_hh)`, `act` tanh or ReLU.
    /// `gi` [T, B, H] is the input projection, `w_hh` [H, H], `h0` [B, H]. Returns `out` [T, B, H]. One graph node with one
    /// backprop-through-time loop (a graph of the separate steps took 3x the reference's time).
    pub fn rnn_layer(gi: &Tensor, w_hh: &Tensor, b_hh: Option<&Tensor>, h0: &Tensor, reverse: bool, relu: bool) -> Result<Tensor> {
        if gi.ndim() != 3 || gi.shape()[0] == 0 {
            return Err(Error::Msg(format!("rnn_layer: gi must be [T, B, H] with T > 0, got {:?}", gi.shape())));
        }
        let (t_len, b, h) = (gi.shape()[0], gi.shape()[1], gi.shape()[2]);
        check("rnn_layer", w_hh, (h, h), "w_hh")?;
        check("rnn_layer", h0, (b, h), "h0")?;
        if b_hh.is_some_and(|bias| bias.shape() != [h]) {
            return Err(Error::Msg("rnn_layer: b_hh must be [H]".into()));
        }
        if !gi.device().is_cpu() || gi.dtype() != DType::F32 || w_hh.dtype() != DType::F32 || h0.dtype() != DType::F32 {
            return Err(Error::Msg("rnn_layer: expects float32 CPU tensors".into()));
        }
        let w_det = w_hh.detach();
        let bias_v = b_hh.map(|bd| bd.detach().to_vec::<f32>()).transpose()?;
        let step = b * h;
        // the time index of loop step `s`
        let time = move |s: usize| if reverse { t_len - 1 - s } else { s };
        let mut out = buf32(t_len * step);
        let mut h_prev = buf32(t_len * step);
        let hv = h0.to_vec::<f32>()?;
        with_host32(&gi.detach(), |gi_all| {
            with_host32(&w_det, |w| {
                // `h @ W^T`: the weight packed once for every step
                let pack = pack_rows_panels8(w, h, h, |c| c);
                let mut prev = hv.clone();
                let mut cur = vec![0.0f32; step];
                for s in 0..t_len {
                    let t = time(s);
                    h_prev[t * step..(t + 1) * step].copy_from_slice(&prev);
                    panel_gemm(&prev, h, b, h, &pack, h, &mut cur, h);
                    for (row, g) in cur.chunks_mut(h.max(1)).zip(gi_all[t * step..(t + 1) * step].chunks(h.max(1))) {
                        for (j, v) in row.iter_mut().enumerate() {
                            *v += g[j] + bias_v.as_ref().map_or(0.0, |bv| bv[j]);
                        }
                    }
                    let dst = &mut out[t * step..(t + 1) * step];
                    if relu {
                        for (d, &v) in dst.iter_mut().zip(&cur) {
                            *d = if v < 0.0 { 0.0 } else { v };
                        }
                    } else if !crate::backend::simd_x86::tanh_f32_slice(&cur, dst) {
                        for (d, &v) in dst.iter_mut().zip(&cur) {
                            *d = v.tanh();
                        }
                    }
                    prev.copy_from_slice(dst);
                }
            })
        })??;
        let saved = out.clone();
        let value = Tensor::from_vec(out, &[t_len, b, h])?;
        let h_prev_t = Tensor::from_vec(h_prev, &[t_len * b, h])?;
        let mut inputs = vec![gi.clone(), w_hh.clone()];
        if let Some(bias) = b_hh {
            inputs.push(bias.clone());
        }
        inputs.push(h0.clone());
        let has_bias = b_hh.is_some();
        let (gi_c, w_c, b_c, h0_c) = (gi.clone(), w_hh.clone(), b_hh.cloned(), h0.clone());
        Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "rnn_layer", inputs, move |up| {
            if is_grad_enabled() {
                // higher-order gradient: replay the layer from differentiable operations and differentiate that
                let mut ins = vec![gi_c.clone(), w_c.clone()];
                if let Some(bb) = &b_c {
                    ins.push(bb.clone());
                }
                ins.push(h0_c.clone());
                let wt = w_c.t()?;
                let mut hh = h0_c.clone();
                let mut hs: Vec<Option<Tensor>> = vec![None; t_len];
                for s in 0..t_len {
                    let t = time(s);
                    let mut a = gi_c.select(0, t as isize)?.add(&hh.matmul(&wt)?)?;
                    if let Some(bb) = &b_c {
                        a = a.add(bb)?;
                    }
                    hh = if relu { a.relu()? } else { a.tanh()? };
                    hs[t] = Some(hh.clone());
                }
                let out_re = Tensor::stack(&hs.into_iter().flatten().collect::<Vec<_>>(), 0)?;
                let wrt: Vec<usize> = (0..ins.len()).filter(|&i| ins[i].requires_grad()).collect();
                let wrt_t: Vec<Tensor> = wrt.iter().map(|&i| ins[i].clone()).collect();
                let gs = crate::tensor::grad(&[out_re], &wrt_t, Some(std::slice::from_ref(up)), true)?;
                let mut res: Vec<Option<Tensor>> = vec![None; ins.len()];
                for (k, &i) in wrt.iter().enumerate() {
                    res[i] = gs[k].clone();
                }
                return Ok(res);
            }
            let mut da_all = buf32(t_len * step);
            let mut dh = vec![0.0f32; step];
            let mut db = vec![0.0f32; h];
            with_host32(&up.to_dtype(DType::F32)?, |ud| {
                with_host32(&w_det, |w| {
                    // `da @ W`
                    let pack = pack_panels8(w, h, 0, h, h);
                    for s in (0..t_len).rev() {
                        let t = time(s);
                        let at = t * step..(t + 1) * step;
                        let da = &mut da_all[at.clone()];
                        for (((d, &g), &later), &o) in da.iter_mut().zip(&ud[at.clone()]).zip(&dh).zip(&saved[at.clone()]) {
                            let slope = if relu { f32::from(u8::from(o > 0.0)) } else { 1.0 - o * o };
                            *d = (g + later) * slope;
                        }
                        for row in da.chunks(h.max(1)) {
                            for (acc, &v) in db.iter_mut().zip(row) {
                                *acc += v;
                            }
                        }
                        panel_gemm(da, h, b, h, &pack, h, &mut dh, h);
                    }
                })
            })??;
            let dgi = Tensor::from_vec(da_all, &[t_len, b, h])?;
            let dw = dgi.reshape(&[t_len * b, h])?.t()?.matmul(&h_prev_t)?;
            let mut v = vec![Some(dgi), Some(dw)];
            if has_bias {
                v.push(Some(Tensor::from_vec(db, &[h])?));
            }
            v.push(Some(Tensor::from_vec(dh, &[b, h])?));
            Ok(v)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "{what}: max abs difference {worst}");
    }

    #[test]
    fn team_lstm_matches_the_reference_steps() {
        let (t_len, b, h) = (5, 3, 37);
        let mut seed = 7u64;
        let gi = noise(t_len * b * 4 * h, &mut seed);
        let w = noise(4 * h * h, &mut seed); // W_hh [4H, H]
        let bias = noise(4 * h, &mut seed);
        let (h0, c0) = (noise(b * h, &mut seed), noise(b * h, &mut seed));
        let (ud_out, ud_c) = (noise(t_len * b * h, &mut seed), noise(b * h, &mut seed));
        for reverse in [false, true] {
            // reference: per step g = gi_t + h W^T + bias, then the plain step; BPTT with the plain step backward
            let (mut hv, mut cv) = (h0.clone(), c0.clone());
            let mut steps = Vec::new();
            let mut out_ref = vec![0.0f32; t_len * b * h];
            for s in 0..t_len {
                let t = if reverse { t_len - 1 - s } else { s };
                let mut g = vec![0.0f32; b * 4 * h];
                for r in 0..b {
                    for n in 0..4 * h {
                        g[r * 4 * h + n] = gi[t * b * 4 * h + r * 4 * h + n] + bias[n] + (0..h).map(|k| hv[r * h + k] * w[n * h + k]).sum::<f32>();
                    }
                }
                steps.push(lstm_step32(&g, &mut hv, &mut cv, b, h));
                out_ref[t * b * h..(t + 1) * b * h].copy_from_slice(&hv);
            }
            for from_out in [true, false] {
                let ud: &[f32] = if from_out { &ud_out } else { &ud_c };
                let mut dg_ref = vec![0.0f32; t_len * b * 4 * h];
                let mut dh = vec![0.0f32; b * h];
                let mut dc = if from_out { vec![0.0f32; b * h] } else { ud_c.clone() };
                for s in (0..t_len).rev() {
                    let t = if reverse { t_len - 1 - s } else { s };
                    let gh: Vec<f32> = (0..b * h).map(|k| dh[k] + if from_out { ud[t * b * h + k] } else { 0.0 }).collect();
                    let dg = &mut dg_ref[t * b * 4 * h..(t + 1) * b * 4 * h];
                    lstm_step32_backward(&steps[s], &gh, &mut dc, dg, b, h);
                    for r in 0..b {
                        for k in 0..h {
                            dh[r * h + k] = (0..4 * h).map(|n| dg[r * 4 * h + n] * w[n * h + k]).sum();
                        }
                    }
                }
                for parts in [1usize, 3] {
                    let bounds: Vec<usize> = (0..=parts).map(|j| h * j / parts).collect();
                    let (out, c_fin, h_prev, saved) =
                        with_step_team(parts, |team| lstm_forward32(team, &bounds, &gi, &w, Some(&bias), &h0, &c0, t_len, b, h, reverse));
                    assert_close(&out, &out_ref, "outputs");
                    assert_close(&c_fin, &cv, "final c");
                    for s in 0..t_len {
                        let t = if reverse { t_len - 1 - s } else { s };
                        assert_close(&h_prev[t * b * h..(t + 1) * b * h], &steps[s].h_prev, "saved h");
                    }
                    let (dg_all, dh0, dc0) = with_step_team(parts, |team| lstm_backward32(team, &bounds, &saved, &w, from_out, ud, t_len, b, h, reverse));
                    assert_close(&dg_all, &dg_ref, "gate gradients");
                    assert_close(&dh0, &dh, "dh0");
                    assert_close(&dc0, &dc, "dc0");
                }
            }
        }
    }

    #[test]
    fn team_gru_matches_the_reference_steps() {
        let (t_len, b, h) = (5, 3, 37);
        let mut seed = 11u64;
        let gi = noise(t_len * b * 3 * h, &mut seed);
        let w = noise(3 * h * h, &mut seed); // W_hh [3H, H]
        let wt: Vec<f32> = (0..h * 3 * h).map(|i| w[(i % (3 * h)) * h + i / (3 * h)]).collect(); // W_hh^T [H, 3H]
        let bias = noise(3 * h, &mut seed);
        let h0 = noise(b * h, &mut seed);
        let ud = noise(t_len * b * h, &mut seed);
        for reverse in [false, true] {
            let mut hv = h0.clone();
            let mut steps = Vec::new();
            let mut out_ref = vec![0.0f32; t_len * b * h];
            for s in 0..t_len {
                let t = if reverse { t_len - 1 - s } else { s };
                let mut gh = vec![0.0f32; b * 3 * h];
                step_gemm(&hv, &wt, &mut gh, b, h, 3 * h);
                for row in gh.chunks_mut(3 * h) {
                    for (x, y) in row.iter_mut().zip(&bias) {
                        *x += y;
                    }
                }
                steps.push(gru_step32(&gi[t * b * 3 * h..(t + 1) * b * 3 * h], &gh, &mut hv, b, h));
                out_ref[t * b * h..(t + 1) * b * h].copy_from_slice(&hv);
            }
            let (mut dgi_ref, mut dgh_ref) = (vec![0.0f32; t_len * b * 3 * h], vec![0.0f32; t_len * b * 3 * h]);
            let mut dh = vec![0.0f32; b * h];
            for s in (0..t_len).rev() {
                let t = if reverse { t_len - 1 - s } else { s };
                let st = &steps[s];
                let mut direct = vec![0.0f32; b * h];
                for r in 0..b {
                    for j in 0..h {
                        let (k, a) = (r * h + j, t * b * 3 * h + r * 3 * h);
                        let g = dh[k] + ud[t * b * h + k];
                        let (rg, z, n) = (st.act[r * 3 * h + j], st.act[r * 3 * h + h + j], st.act[r * 3 * h + 2 * h + j]);
                        let dn = g * (1.0 - z) * (1.0 - n * n);
                        let dr = dn * st.ghn[k] * rg * (1.0 - rg);
                        let dz = g * (st.h_prev[k] - n) * z * (1.0 - z);
                        (dgi_ref[a + j], dgi_ref[a + h + j], dgi_ref[a + 2 * h + j]) = (dr, dz, dn);
                        (dgh_ref[a + j], dgh_ref[a + h + j], dgh_ref[a + 2 * h + j]) = (dr, dz, dn * rg);
                        direct[k] = g * z;
                    }
                }
                let dgh = &dgh_ref[t * b * 3 * h..(t + 1) * b * 3 * h];
                step_gemm(dgh, &w, &mut dh, b, 3 * h, h);
                for (x, y) in dh.iter_mut().zip(&direct) {
                    *x += y;
                }
            }
            for parts in [1usize, 3] {
                let bounds: Vec<usize> = (0..=parts).map(|j| h * j / parts).collect();
                let (out, h_prev, saved) = with_step_team(parts, |team| gru_forward32(team, &bounds, &gi, &w, Some(&bias), &h0, t_len, b, h, reverse));
                assert_close(&out, &out_ref, "outputs");
                let (dgi, dgh, dh0) = with_step_team(parts, |team| gru_backward32(team, &bounds, &saved, &h_prev, &w, &ud, t_len, b, h, reverse));
                assert_close(&dgi, &dgi_ref, "input-side gate gradients");
                assert_close(&dgh, &dgh_ref, "hidden-side gate gradients");
                assert_close(&dh0, &dh, "dh0");
            }
        }
    }
}
