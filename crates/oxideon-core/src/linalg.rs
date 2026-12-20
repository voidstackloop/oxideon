//! Advanced differentiable linear algebra: norms, pairwise distances (`cdist`),
//! `cholesky`, `triangular_solve`, `solve`, `inv`, `det`, `slogdet`, and `qr`.

use crate::backend::{CpuStorage, Storage};
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::tensor::{Tensor, no_grad};

/// One-sided (Hestenes) Jacobi SVD of a row-major `[m, n]` matrix with `m >= n`. Returns `(u [m, n], s [n],
/// v [n, n])` row-major with singular values descending; every singular value has full relative accuracy. Columns
/// of `u` for exactly zero singular values complete an orthonormal basis. NaN input gives NaN singular values.
pub(crate) fn one_sided_jacobi_svd(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if jacobi_on_r(m, n) {
        // A = Q R: the rotations on R's columns are A's (Q keeps every inner product of columns) and U = Q U_R
        let (q, r) = crate::lapack::householder_qr(a, m, n, false);
        let (ur, s, v) = one_sided_jacobi_svd(&r, n, n);
        let u = crate::gemm::batched_gemm_f64(&q, n as isize, 1, &ur, n as isize, 1, &[(0, 0)], m, n, n);
        return (u, s, v);
    }
    let mut cols: Vec<Vec<f64>> = (0..n).map(|j| (0..m).map(|i| a[i * n + j]).collect()).collect();
    let mut vcols: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            e
        })
        .collect();
    if a.iter().any(|x| x.is_nan()) {
        let u = vec![f64::NAN; m * n];
        return (u, vec![f64::NAN; n], vec![f64::NAN; n * n]);
    }
    use crate::vecf64::dot;
    jacobi_sweeps(&mut cols, &mut vcols, m, n);
    let norms: Vec<f64> = cols.iter().map(|c| dot(c, c).sqrt()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| norms[q].total_cmp(&norms[p]));
    let mut u = vec![0.0f64; m * n];
    let mut s = vec![0.0f64; n];
    let mut v = vec![0.0f64; n * n];
    let mut ucols: Vec<Vec<f64>> = Vec::with_capacity(n);
    for (dst, &src) in order.iter().enumerate() {
        s[dst] = norms[src];
        for r in 0..n {
            v[r * n + dst] = vcols[src][r];
        }
        if norms[src] > 0.0 {
            ucols.push(cols[src].iter().map(|x| x / norms[src]).collect());
        } else {
            ucols.push(Vec::new()); // filled below
        }
    }
    // complete the basis for zero singular values (Gram-Schmidt over the unit vectors)
    let mut e = 0usize;
    for dst in 0..n {
        if !ucols[dst].is_empty() {
            continue;
        }
        while e < m {
            let mut cand = vec![0.0f64; m];
            cand[e] = 1.0;
            e += 1;
            for _ in 0..2 {
                for other in ucols.iter().filter(|c| !c.is_empty()) {
                    let p = dot(&cand, other);
                    cand.iter_mut().zip(other).for_each(|(x, o)| *x -= p * o);
                }
            }
            let nrm = dot(&cand, &cand).sqrt();
            if nrm > 1e-8 {
                ucols[dst] = cand.iter().map(|x| x / nrm).collect();
                break;
            }
        }
    }
    for (c, col) in ucols.iter().enumerate() {
        for r in 0..m {
            u[r * n + c] = col[r];
        }
    }
    (u, s, v)
}


/// The singular values of [`one_sided_jacobi_svd`] alone, the same to the last bit: the rotations never read `v`, so it is
/// not carried along.
fn jacobi_singular_values(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    if a.iter().any(|x| x.is_nan()) {
        return vec![f64::NAN; n];
    }
    if jacobi_on_r(m, n) {
        return jacobi_singular_values(&crate::lapack::householder_qr(a, m, n, false).1, n, n);
    }
    let mut cols: Vec<Vec<f64>> = (0..n).map(|j| (0..m).map(|i| a[i * n + j]).collect()).collect();
    jacobi_sweeps(&mut cols, &mut vec![Vec::new(); n], m, n);
    let mut s: Vec<f64> = cols.iter().map(|c| crate::vecf64::dot(c, c).sqrt()).collect();
    s.sort_by(|p, q| q.total_cmp(p));
    s
}

/// Whether the Jacobi SVD of an `m x n` matrix first takes its QR factorization and rotates the `n x n` `R` instead: the same
/// rotations (the columns of `R` have the inner products of `A`'s), on vectors `n` long instead of `m`, for one QR. Householder
/// QR is backward stable column by column, so the singular values keep their relative accuracy (Demmel-Veselic). For
/// 1024 x 256 the sweeps cost 4x less.
fn jacobi_on_r(m: usize, n: usize) -> bool {
    n >= 8 && m >= 2 * n
}

/// Rotates the `n` columns (length `m`) until they are orthogonal, and `vcols` (any one length, also 0) along with them.
fn jacobi_sweeps(cols: &mut [Vec<f64>], vcols: &mut [Vec<f64>], m: usize, n: usize) {
    use crate::vecf64::dot;
    if n >= 32 && m * n >= 8192 {
        return jacobi_sweeps_parallel(cols, vcols, m, n);
    }
    for _sweep in 0..80 {
        let mut rotated = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let alpha = dot(&cols[i], &cols[i]);
                let beta = dot(&cols[j], &cols[j]);
                let gamma = dot(&cols[i], &cols[j]);
                if gamma == 0.0 || gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = c * t;
                let (ci, cj) = {
                    let (lo, hi) = cols.split_at_mut(j);
                    (&mut lo[i], &mut hi[0])
                };
                crate::vecf64::rot(ci, cj, c, sn);
                let (vi, vj) = {
                    let (lo, hi) = vcols.split_at_mut(j);
                    (&mut lo[i], &mut hi[0])
                };
                crate::vecf64::rot(vi, vj, c, sn);
            }
        }
        if !rotated {
            break;
        }
    }
}

/// Raw pointer that may cross threads: the sweeps below only ever touch disjoint columns from different tasks.
#[derive(Clone, Copy)]
struct SendPtr(*mut f64);
// SAFETY: every task of a round owns two distinct column indices (the pairs of a round-robin round are disjoint), so no two
// tasks read or write the same memory.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    fn get(self) -> *mut f64 {
        self.0
    }
}

/// Hestenes sweeps for large matrices, by blocks of columns: a sweep first rotates the pairs inside every block, then the
/// pairs across two blocks in round-robin rounds of disjoint block pairs, the tasks of a round in parallel. (Single column
/// pairs per task meant a thread hand-off every few microseconds: 255 rounds a sweep for n = 256, against about 32.) The
/// squared column norms are carried through the rotations (`alpha - t gamma`, `beta + t gamma`) and recomputed at the
/// start of every sweep, so a pair costs one dot product instead of three. Converges to the same decomposition as the
/// cyclic order (up to the sign / order of equal singular values).
fn jacobi_sweeps_parallel(cols: &mut [Vec<f64>], vcols: &mut [Vec<f64>], m: usize, n: usize) {
    use crate::rayon::prelude::*;
    let mut cflat: Vec<f64> = Vec::with_capacity(n * m);
    for c in cols.iter() {
        cflat.extend_from_slice(c);
    }
    let vn = vcols[0].len();
    let mut vflat: Vec<f64> = Vec::with_capacity(n * vn);
    for c in vcols.iter() {
        vflat.extend_from_slice(c);
    }
    let mut nrm2 = vec![0.0f64; n];
    // two blocks per thread (a round runs half as many tasks as there are blocks)
    let width = n.div_ceil((2 * crate::rayon::current_num_threads()).clamp(2, n / 2));
    let blocks = n.div_ceil(width);
    let slots = blocks + blocks % 2;
    let columns = |b: usize| b * width..n.min((b + 1) * width);
    let mut arr: Vec<usize> = (0..slots).collect();
    for _sweep in 0..80 {
        cflat.par_chunks(m).zip(nrm2.par_iter_mut()).for_each(|(c, o)| *o = crate::vecf64::dot(c, c));
        let (cp, vp, np) = (SendPtr(cflat.as_mut_ptr()), SendPtr(vflat.as_mut_ptr()), SendPtr(nrm2.as_mut_ptr()));
        let any = std::sync::atomic::AtomicBool::new(false);
        // rotates columns i < j; the caller's task must own both
        let pair = |i: usize, j: usize| {
            // SAFETY: i != j, both below n, and no other task of this round touches them (the blocks of a round are disjoint).
            unsafe {
                let (ci, cj) = (std::slice::from_raw_parts_mut(cp.get().add(i * m), m), std::slice::from_raw_parts_mut(cp.get().add(j * m), m));
                let (alpha, beta) = (*np.get().add(i), *np.get().add(j));
                let gamma = crate::vecf64::dot(ci, cj);
                if gamma == 0.0 || gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt() {
                    return;
                }
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = c * t;
                crate::vecf64::rot(ci, cj, c, sn);
                let (vi, vj) = (std::slice::from_raw_parts_mut(vp.get().add(i * vn), vn), std::slice::from_raw_parts_mut(vp.get().add(j * vn), vn));
                crate::vecf64::rot(vi, vj, c, sn);
                *np.get().add(i) = (alpha - t * gamma).max(0.0);
                *np.get().add(j) = (beta + t * gamma).max(0.0);
                any.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        crate::hot::for_each(blocks, |b| {
            for i in columns(b) {
                for j in i + 1..columns(b).end {
                    pair(i, j);
                }
            }
        });
        for _round in 0..slots - 1 {
            let round: Vec<(usize, usize)> = (0..slots / 2)
                .map(|k| (arr[k], arr[slots - 1 - k]))
                .filter(|&(a, b)| a < blocks && b < blocks)
                .map(|(a, b)| (a.min(b), a.max(b)))
                .collect();
            crate::hot::for_each(round.len(), |k| {
                for i in columns(round[k].0) {
                    for j in columns(round[k].1) {
                        pair(i, j);
                    }
                }
            });
            arr[1..].rotate_right(1);
        }
        if !any.into_inner() {
            break;
        }
    }
    for (j, c) in cols.iter_mut().enumerate() {
        c.copy_from_slice(&cflat[j * m..(j + 1) * m]);
    }
    for (j, c) in vcols.iter_mut().enumerate() {
        c.copy_from_slice(&vflat[j * vn..(j + 1) * vn]);
    }
}

#[cfg(test)]
mod jacobi_svd_tests {
    use super::one_sided_jacobi_svd;

    #[test]
    fn rank_deficient_values_and_orthonormal_factors() {
        // rank-2 4x3 matrix: the third singular value must be ~1e-16, not ~1e-8
        let x = [1.0, 2.0, 0.5, -1.0, 0.3, 4.0, 2.0, -0.7];
        let y = [0.4, -1.1, 2.0, 1.5, 0.2, -0.3];
        let mut a = vec![0.0f64; 12];
        for i in 0..4 {
            for j in 0..3 {
                a[i * 3 + j] = x[2 * i] * y[j] + x[2 * i + 1] * y[3 + j];
            }
        }
        let (u, s, v) = one_sided_jacobi_svd(&a, 4, 3);
        assert!(s[0] >= s[1] && s[1] >= s[2]);
        assert!(s[2] < 1e-14 * s[0], "{s:?}");
        for p in 0..3 {
            for q in 0..3 {
                let uu: f64 = (0..4).map(|r| u[r * 3 + p] * u[r * 3 + q]).sum();
                let vv: f64 = (0..3).map(|r| v[r * 3 + p] * v[r * 3 + q]).sum();
                let want = if p == q { 1.0 } else { 0.0 };
                assert!((uu - want).abs() < 1e-12 && (vv - want).abs() < 1e-12, "{p} {q} {uu} {vv}");
            }
        }
        for i in 0..4 {
            for j in 0..3 {
                let rec: f64 = (0..3).map(|c| u[i * 3 + c] * s[c] * v[j * 3 + c]).sum();
                assert!((rec - a[i * 3 + j]).abs() < 1e-12);
            }
        }
    }
}

impl Tensor {
    /// $L_p$ vector/tensor norm along `axes` (Frobenius norm when $p = 2$).
    pub fn norm_p(&self, p: f64, axes: &[isize], keepdim: bool) -> Result<Tensor> {
        if p.is_nan() {
            return Err(Error::Msg("norm_p: p must not be NaN".into()));
        }
        if p == 0.0 {
            // Zero-"norm": count of nonzero elements (reference behaviour).
            let zero = self.zeros_like()?;
            return self
                .abs()?
                .gt(&zero)?
                .to_dtype(self.dtype())?
                .sum_axes(axes, keepdim);
        }
        if p == 2.0 && !keepdim && axes.len() == self.ndim() && self.numel() > 0 {
            // the whole tensor, no gradient needed: square and sum in f64, round once
            let host_f32 = self.dtype() == crate::dtype::DType::F32 && self.device().is_cpu();
            if host_f32 && !(crate::tensor::is_grad_enabled() && self.requires_grad()) {
                let guard = self.storage().cpu_ref()?;
                if let CpuStorage::F32(v) = &*guard
                    && let Some(r) = self.layout().contiguous_range_in(v.len())
                {
                    let s = &v[r];
                    let norm = crate::backend::cpu::dot_f64_of_f32(s, s).sqrt() as f32;
                    return Tensor::from_slice(&[norm], &[]);
                }
            }
        }
        if p == 2.0
            && axes.len() == 1
            && self.ndim() > 0
            && (axes[0] == -1 || axes[0] == self.ndim() as isize - 1)
            && let Some(t) = self.l2_norm_last_host(keepdim)?
        {
            return Ok(t);
        }
        if p == 2.0 {
            // No epsilon floor: the norm of a zero vector is exactly 0, and its gradient there is 0 (the reference
            // subgradient; sqrt'(0) * 0 made it NaN)
            Self::root_where_nonzero(&self.square()?.sum_axes(axes, keepdim)?, 0.5)
        } else if p == 1.0 {
            self.abs()?.sum_axes(axes, keepdim)
        } else if p.is_infinite() && p > 0.0 {
            if axes.len() == 1 {
                self.abs()?.amax(&[axes[0]], keepdim) // ties share the gradient
            } else {
                Err(Error::Msg(
                    "inf-norm currently supports a single axis".into(),
                ))
            }
        } else {
            // |x|^p with x = 0 pinned to its limit (0 for p > 0, inf for p < 0) so the gradient there is 0, not NaN
            let a = self.abs()?;
            let nz = a.ne_tensor(&a.zeros_like()?)?;
            let limit = a.full_like(if p > 0.0 { 0.0 } else { f64::INFINITY })?;
            let ap = Tensor::where_cond(&nz, &Tensor::where_cond(&nz, &a, &a.ones_like()?)?.powf(p)?, &limit)?;
            Self::root_where_nonzero(&ap.sum_axes(axes, keepdim)?, 1.0 / p)
        }
    }

    /// L2 norm of each row of contiguous f32 / f64 host data over the last dim, one pass per row (the composite
    /// squared into a full-size tensor, summed it, then ran a compare, two `where`s and a sqrt: 6x the reference). f32
    /// squares stay f32 (so they overflow / underflow exactly as before) and add up in f64, rounded once; the backward is
    /// `g * x / norm`, 0 where the norm is 0, the composite's gradient. Under a recorded graph the backward runs through
    /// the composite. `None` when the fast path does not apply.
    fn l2_norm_last_host(&self, keepdim: bool) -> Result<Option<Tensor>> {
        if !self.device().is_cpu() || self.numel() == 0 {
            return Ok(None);
        }
        let n = self.shape()[self.ndim() - 1];
        let rows = self.numel() / n;
        let par = rows >= 16 && rows * n >= 1 << 15;
        fn row_f32(r: &[f32]) -> f32 {
            if r.len() == 1 {
                return r[0].abs(); // a one-element row is its magnitude (the reference does not square it: no overflow)
            }
            // squares and sum in f64 (AVX2 where available): one rounding of the result
            (crate::backend::cpu::dot_f64_of_f32(r, r) as f32).sqrt()
        }
        fn row_f64(r: &[f64]) -> f64 {
            if r.len() == 1 {
                return r[0].abs();
            }
            let mut acc = [0.0f64; 4];
            let mut c = r.chunks_exact(4);
            for x in &mut c {
                for k in 0..4 {
                    acc[k] += x[k] * x[k];
                }
            }
            let tail: f64 = c.remainder().iter().map(|&x| x * x).sum();
            (((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail).sqrt()
        }
        let g = self.storage().cpu_ref()?;
        macro_rules! rows_of {
            ($v:expr, $t:ty, $f:expr, $variant:ident) => {{
                let Some(r) = self.layout().contiguous_range_in($v.len()) else { return Ok(None) };
                let src = &$v[r];
                let mut out = vec![<$t>::default(); rows];
                #[cfg(feature = "rayon")]
                if par {
                    let rows_per = (16384 / n.max(1)).max(1);
                    crate::hot::for_chunks_mut(&mut out, rows_per, |ci, os| {
                        for (j, o) in os.iter_mut().enumerate() {
                            let i = ci * rows_per + j;
                            *o = $f(&src[i * n..(i + 1) * n]);
                        }
                    });
                    CpuStorage::$variant(out)
                } else {
                    out.iter_mut().enumerate().for_each(|(i, o)| *o = $f(&src[i * n..(i + 1) * n]));
                    CpuStorage::$variant(out)
                }
                #[cfg(not(feature = "rayon"))]
                {
                    let _ = par;
                    out.iter_mut().enumerate().for_each(|(i, o)| *o = $f(&src[i * n..(i + 1) * n]));
                    CpuStorage::$variant(out)
                }
            }};
        }
        let cpu = match &*g {
            CpuStorage::F32(v) => rows_of!(v, f32, row_f32, F32),
            CpuStorage::F64(v) => rows_of!(v, f64, row_f64, F64),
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
        let (xs, nrm) = (self.clone(), value.clone());
        Ok(Some(Tensor::from_op(value.storage().clone(), value.layout().clone(), "vector_norm", vec![self.clone()], move |g| {
            let axis = xs.ndim() as isize - 1;
            if crate::tensor::is_grad_enabled() {
                let y = Self::root_where_nonzero(&xs.square()?.sum_axes(&[axis], keepdim)?, 0.5)?;
                return crate::tensor::grad(&[y], std::slice::from_ref(&xs), Some(std::slice::from_ref(g)), true);
            }
            let (gk, nk) = if keepdim { (g.clone(), nrm.clone()) } else { (g.unsqueeze(-1)?, nrm.unsqueeze(-1)?) };
            let zero = nk.zeros_like()?;
            let pos = nk.ne_tensor(&zero)?;
            let safe = Tensor::where_cond(&pos, &nk, &nk.ones_like()?)?;
            let scale = Tensor::where_cond(&pos, &gk.div(&safe)?, &zero)?;
            Ok(vec![Some(xs.detach().mul(&scale)?)])
        })))
    }

    /// `s^e` that is 0 where `s == 0`, with a zero (not NaN) gradient there: the root never sees a zero.
    pub(crate) fn root_where_nonzero(s: &Tensor, e: f64) -> Result<Tensor> {
        let zero = s.zeros_like()?;
        let pos = s.ne_tensor(&zero)?; // s >= 0 or NaN: NaN and inf pass through
        let safe = Tensor::where_cond(&pos, s, &s.ones_like()?)?;
        let root = if e == 0.5 { safe.sqrt()? } else { safe.powf(e)? };
        Tensor::where_cond(&pos, &root, &zero)
    }

    /// Global Frobenius / L2 norm of all elements.
    pub fn norm(&self) -> Result<Tensor> {
        let axes: Vec<isize> = (0..self.ndim() as isize).collect();
        self.norm_p(2.0, &axes, false)
    }

    /// Normalizes `self` along `axis` to unit $L_p$ norm: `x / max(||x||_p, eps)`.
    pub fn normalize(&self, p: f64, axis: isize, eps: f64) -> Result<Tensor> {
        if let Some(r) = self.normalize_l2_host(p, axis, eps)? {
            return Ok(r);
        }
        let denom = self.norm_p(p, &[axis], true)?.clamp(eps, f64::INFINITY)?;
        self.div(&denom)
    }

    /// [`Tensor::normalize`] for `p = 2` along the last axis of a contiguous host `f32` tensor when no gradient is recorded: the norm
    /// and the scaling are carried out in `f64` (each row times the reciprocal of its norm), so each element is rounded to `f32`
    /// once instead of after the sum of squares, after the square root and after the division. `None` when the tensor does not
    /// qualify.
    fn normalize_l2_host(&self, p: f64, axis: isize, eps: f64) -> Result<Option<Tensor>> {
        let nd = self.ndim() as isize;
        let needs_grad = crate::tensor::is_grad_enabled() && self.requires_grad();
        if p != 2.0 || needs_grad || nd == 0 || (axis != -1 && axis != nd - 1) || self.dtype() != crate::dtype::DType::F32 || !self.device().is_cpu() {
            return Ok(None);
        }
        let d = *self.shape().last().unwrap();
        if d == 0 {
            return Ok(None);
        }
        let guard = self.storage().cpu_ref()?;
        let CpuStorage::F32(v) = &*guard else { return Ok(None) };
        let Some(range) = self.layout().contiguous_range_in(v.len()) else { return Ok(None) };
        let src = &v[range];
        let mut out: Vec<f32> = crate::pool::take::<f32>(src.len()).unwrap_or_default();
        if out.len() != src.len() {
            out = vec![0.0f32; src.len()];
        }
        // blocks of whole rows (about 16K elements) on the warm workers, each row scaled by the reciprocal of its norm: a task per
        // row on the rayon pool with a division per element took 14x the composite's time (4096 x 128: 654 us against 46)
        let block = d * (16384 / d).max(1);
        let body = |i: usize, o: &mut [f32]| {
            for (o, x) in o.chunks_mut(d).zip(src[i * block..].chunks(d)) {
                let inv = 1.0 / crate::backend::cpu::dot_f64_of_f32(x, x).sqrt().max(eps);
                for (o, &v) in o.iter_mut().zip(x) {
                    *o = (v as f64 * inv) as f32;
                }
            }
        };
        if src.len() >= 1 << 16 {
            crate::hot::for_chunks_mut(&mut out, block, body);
        } else {
            out.chunks_mut(block).enumerate().for_each(|(i, o)| body(i, o));
        }
        drop(guard);
        Ok(Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), crate::layout::Layout::contiguous(self.shape().to_vec()))))
    }

    /// Pairwise Euclidean distance matrix between `[..., n, d]` and `[..., m, d]` -> `[..., n, m]`.
    pub fn cdist(&self, other: &Tensor) -> Result<Tensor> {
        self.cdist_p(other, 2.0)
    }

    /// Lower-triangular Cholesky decomposition $A = L L^T$ for symmetric positive-definite
    /// matrix (or batch of matrices) `[..., n, n]`.
    ///
    /// Differentiable! Backward uses the closed-form SPD Cholesky adjoint:
    /// $\nabla A = L^{-T} \Phi(L^T \nabla L) L^{-1}$, where $\Phi(M) = \text{tril}(M) - \frac{1}{2}\text{diag}(M)$.
    pub fn cholesky(&self) -> Result<Tensor> {
        if self.dtype().is_complex() {
            return self.cholesky_complex();
        }
        let (batch, n) = check_square_batch("cholesky", self.shape())?;
        let data = self.to_vec::<f64>()?;
        let mut out = vec![0.0f64; batch * n * n];

        for b in 0..batch {
            let a = &data[b * n * n..(b + 1) * n * n];
            let l = &mut out[b * n * n..(b + 1) * n * n];
            if let Err((i, sum)) = cholesky_factor(a, l, n) {
                return Err(Error::Msg(format!("cholesky: matrix at batch {b} is not positive definite (pivot {i} = {sum})")));
            }
        }

        let shape = self.shape().to_vec();
        // float64 keeps the buffer (`to_dtype` to its own dtype copies it)
        let cpu = CpuStorage::F64(out);
        let cpu = if self.dtype() == crate::dtype::DType::F64 { cpu } else { cpu.to_dtype(&Layout::contiguous(shape.clone()), self.dtype())? };
        let storage =
            Storage::new_cpu(cpu).to_device(&Layout::contiguous(shape.clone()), &self.device())?;
        let l_saved = Tensor::from_storage(storage.clone(), Layout::contiguous(shape.clone()));
        let a_in = self.clone();

        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(shape),
            "cholesky",
            vec![self.clone()],
            move |g| {
                // under create_graph L is recomputed with a recorded op (the saved copy is detached, which
                // silently dropped the dL terms of second derivatives)
                let l_tensor = if crate::tensor::is_grad_enabled() { a_in.cholesky()? } else { l_saved.clone() };
                // Phi(M) = tril(M, -1) + 0.5 * diag(M) = tril(M, 0) - 0.5 * diag(M)
                let lt_g = l_tensor.t()?.matmul(g)?;
                let strict_lower = lt_g.tril(-1)?;
                let diag_only = lt_g.tril(0)?.triu(0)?.mul_scalar(0.5)?;
                let phi = strict_lower.add(&diag_only)?;
                // Solve L^T X = phi  => X = L^{-T} phi, then solve L^T Y = X^T => grad_A = 0.5 * (Y + Y^T)
                let x = l_tensor.triangular_solve(&phi, true, true)?;
                let y = l_tensor.triangular_solve(&x.t()?, true, true)?;
                let sym = y.add(&y.t()?)?.mul_scalar(0.5)?;
                Ok(vec![Some(sym)])
            },
        ))
    }

    /// Solves $op(L) X = B$ where $L$ (`self`) is `[..., n, n]` triangular (`lower = true` or
    /// `false`) and optionally transposed (`transpose_a = true` solves $L^T X = B$).
    /// Differentiable with respect to both `self` and `rhs`!
    pub fn triangular_solve(&self, rhs: &Tensor, lower: bool, transpose_a: bool) -> Result<Tensor> {
        if self.dtype().is_complex() {
            return Err(Error::Msg("triangular_solve: complex matrices are not supported".into()));
        }
        let (batch, n) = check_square_batch("triangular_solve", self.shape())?;
        if rhs.ndim() < 2 || rhs.shape()[rhs.ndim() - 2] != n {
            return Err(Error::ShapeMismatch {
                op: "triangular_solve",
                expected: self.shape().to_vec(),
                got: rhs.shape().to_vec(),
            });
        }
        let rhs_batch: usize = rhs.shape()[..rhs.ndim() - 2].iter().product();
        if rhs_batch != batch {
            return Err(Error::ShapeMismatch {
                op: "triangular_solve",
                expected: self.shape().to_vec(),
                got: rhs.shape().to_vec(),
            });
        }
        let k_cols = rhs.shape()[rhs.ndim() - 1];
        // solved in place, by the blocked row substitution: the element-wise version walked a column of the right-hand side
        // per term (a stride of k_cols), 1.1 s for 1024 x 1024 against the reference's 4 ms
        let mut x_data = rhs.to_vec::<f64>()?;
        let effective_lower = lower ^ transpose_a;
        // a contiguous host matrix is read in place (float64) or through a pooled float64 copy (float32): a fresh copy of
        // A faulted in every page, which was most of a few-column solve (512 x 512 with 4 columns: 0.43 ms, the reference 0.05)
        let len = batch * n * n;
        let host = self.device().is_cpu() && self.is_contiguous();
        let owned = if host && matches!(self.dtype(), crate::dtype::DType::F64 | crate::dtype::DType::F32) { None } else { Some(self.to_vec::<f64>()?) };
        let guard = if owned.is_none() { Some(self.storage().cpu_ref()?) } else { None };
        let mut pooled = None;
        let a_data: &[f64] = match (&owned, guard.as_deref()) {
            (Some(o), _) => o,
            (None, Some(CpuStorage::F64(v))) => &v[self.layout().contiguous_range_in(v.len()).ok_or_else(|| Error::Msg("triangular_solve: bad layout".into()))?],
            (None, Some(CpuStorage::F32(v))) => {
                let src = &v[self.layout().contiguous_range_in(v.len()).ok_or_else(|| Error::Msg("triangular_solve: bad layout".into()))?];
                let mut buf = crate::pool::take::<f64>(len).unwrap_or_else(|| vec![0.0; len]);
                buf.iter_mut().zip(src).for_each(|(d, &s)| *d = s as f64);
                pooled.insert(buf)
            }
            _ => return Err(Error::Msg("triangular_solve: unexpected storage".into())),
        };
        let mut at = if transpose_a { crate::pool::take::<f64>(n * n).unwrap_or_else(|| vec![0.0; n * n]) } else { Vec::new() };
        for b in 0..batch {
            let mut a = &a_data[b * n * n..(b + 1) * n * n];
            if transpose_a {
                for (idx, d) in at.iter_mut().enumerate() {
                    *d = a[(idx % n) * n + idx / n];
                }
                a = &at;
            }
            if let Some(i) = (0..n).find(|&i| a[i * n + i] == 0.0) {
                return Err(Error::Msg(format!("triangular_solve: singular matrix (zero diagonal at row {i} of batch {b})")));
            }
            trsm_rows(a, n, &mut x_data[b * n * k_cols..(b + 1) * n * k_cols], k_cols, effective_lower, false);
        }
        drop(guard);
        crate::pool::give_typed(at);
        if let Some(buf) = pooled {
            crate::pool::give_typed(buf);
        }

        let out_shape = rhs.shape().to_vec();
        // float64 keeps the buffer (`to_dtype` to its own dtype copies it: the whole n x n of `inv`)
        let cpu = CpuStorage::F64(x_data);
        let cpu = if self.dtype() == crate::dtype::DType::F64 { cpu } else { cpu.to_dtype(&Layout::contiguous(out_shape.clone()), self.dtype())? };
        let storage = Storage::new_cpu(cpu)
            .to_device(&Layout::contiguous(out_shape.clone()), &self.device())?;
        let x_tensor = Tensor::from_storage(storage.clone(), Layout::contiguous(out_shape.clone()));
        let a_in = self.clone();
        let b_in = rhs.clone();

        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(out_shape),
            "triangular_solve",
            vec![self.clone(), rhs.clone()],
            move |g| {
                // grad_B = op(A)^{-T} g
                let grad_b = a_in.triangular_solve(g, lower, !transpose_a)?;
                let gb = if b_in.requires_grad() {
                    Some(grad_b.clone())
                } else {
                    None
                };
                let ga = if a_in.requires_grad() {
                    let raw = if transpose_a {
                        x_tensor.matmul(&grad_b.t()?)?.neg()?
                    } else {
                        grad_b.matmul(&x_tensor.t()?)?.neg()?
                    };
                    let masked = if lower { raw.tril(0)? } else { raw.triu(0)? };
                    Some(masked)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    /// Solves a general linear system $A X = B$ for square (or batched square) $A: [..., n, n]$
    /// and $B: [..., n, k]$ using Gaussian elimination with partial pivoting.
    /// Differentiable with respect to both $A$ and $B$:
    /// $\nabla B = A^{-T} \nabla X$, $\nabla A = -(\nabla B) X^T$.
    pub fn solve(&self, rhs: &Tensor) -> Result<Tensor> {
        if self.dtype().is_complex() || rhs.dtype().is_complex() {
            return self.solve_complex(rhs);
        }
        let (batch, n) = check_square_batch("solve", self.shape())?;
        if rhs.ndim() < 2 || rhs.shape()[rhs.ndim() - 2] != n {
            return Err(Error::ShapeMismatch {
                op: "solve",
                expected: self.shape().to_vec(),
                got: rhs.shape().to_vec(),
            });
        }
        let rhs_batch: usize = rhs.shape()[..rhs.ndim() - 2].iter().product();
        if rhs_batch != batch {
            return Err(Error::ShapeMismatch {
                op: "solve",
                expected: self.shape().to_vec(),
                got: rhs.shape().to_vec(),
            });
        }
        let k_cols = rhs.shape()[rhs.ndim() - 1];
        let a_data = self.to_vec::<f64>()?;
        let b_data = rhs.to_vec::<f64>()?;
        let per = n * k_cols;
        let mut x_data = vec![0.0f64; if batch == 1 { 0 } else { batch * per }];

        let one = |b: usize, x: &mut [f64]| -> Result<()> {
            let sol = lu_solve_single(a_data[b * n * n..(b + 1) * n * n].to_vec(), b_data[b * per..(b + 1) * per].to_vec(), n, k_cols)?;
            x.copy_from_slice(&sol);
            Ok(())
        };
        if batch > 1 && per > 0 && batch * n * n * (n + k_cols) >= 1 << 16 && !crate::hot::in_parallel() {
            // the systems of a batch are independent (a 64 x 32 x 32 `inv` was 5.5x the reference's time one at a time)
            use crate::rayon::prelude::*;
            x_data.par_chunks_mut(per).enumerate().try_for_each(|(b, x)| one(b, x))?;
        } else if per > 0 {
            for (b, x) in x_data.chunks_mut(per).enumerate() {
                one(b, x)?;
            }
        }
        if batch == 1 && per > 0 {
            x_data = lu_solve_single(a_data, b_data, n, k_cols)?;
        }

        let out_shape = rhs.shape().to_vec();
        // float64 keeps the buffer (`to_dtype` to its own dtype copies it: the whole n x n of `inv`)
        let cpu = CpuStorage::F64(x_data);
        let cpu = if self.dtype() == crate::dtype::DType::F64 { cpu } else { cpu.to_dtype(&Layout::contiguous(out_shape.clone()), self.dtype())? };
        let storage = Storage::new_cpu(cpu)
            .to_device(&Layout::contiguous(out_shape.clone()), &self.device())?;
        let x_tensor = Tensor::from_storage(storage.clone(), Layout::contiguous(out_shape.clone()));
        let a_in = self.clone();
        let b_in = rhs.clone();

        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(out_shape),
            "solve",
            vec![self.clone(), rhs.clone()],
            move |g| {
                // under create_graph X is recomputed with a recorded op (the saved copy is detached)
                let x_tensor = if crate::tensor::is_grad_enabled() { a_in.solve(&b_in)? } else { x_tensor.clone() };
                let grad_b = a_in.t()?.solve(g)?;
                let gb = if b_in.requires_grad() {
                    Some(grad_b.clone())
                } else {
                    None
                };
                let ga = if a_in.requires_grad() {
                    Some(grad_b.matmul(&x_tensor.t()?)?.neg()?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            },
        ))
    }

    /// Singular values (descending) or, with `symmetric`, eigenvalues (ascending) without their vectors. `None` when the
    /// gradient needs the vectors, or for input the full decomposition handles (complex, empty, not square).
    pub(crate) fn spectrum_only(&self, symmetric: bool) -> Result<Option<Tensor>> {
        let nd = self.ndim();
        if nd < 2 || self.numel() == 0 || self.dtype().is_complex() || (self.requires_grad() && crate::tensor::is_grad_enabled()) {
            return Ok(None);
        }
        let (m, n) = (self.shape()[nd - 2], self.shape()[nd - 1]);
        if symmetric && m != n {
            return Ok(None);
        }
        let data = if m >= n { self.to_vec::<f64>()? } else { self.t()?.to_vec::<f64>()? };
        let (tall, k) = (m.max(n), m.min(n));
        let one = |(a, out): (&[f64], &mut [f64])| {
            out.copy_from_slice(&if symmetric { jacobi_eigh(a, n, false).0 } else { jacobi_singular_values(a, tall, k) });
        };
        let batch = data.len() / (m * n);
        let mut vals = vec![0.0f64; batch * k];
        if batch > 1 && !crate::hot::in_parallel() {
            use crate::rayon::prelude::*;
            data.par_chunks(m * n).zip(vals.par_chunks_mut(k)).for_each(one);
        } else {
            data.chunks(m * n).zip(vals.chunks_mut(k)).for_each(one);
        }
        let mut shape = self.shape()[..nd - 2].to_vec();
        shape.push(k);
        let layout = Layout::contiguous(shape);
        let cpu = CpuStorage::F64(vals).to_dtype(&layout, self.dtype())?;
        Ok(Some(Tensor::from_storage(Storage::new_cpu(cpu).to_device(&layout, &self.device())?, layout)))
    }

    /// Matrix inverse $A^{-1}$ for square (or batched square) $A: [..., n, n]$.
    /// Differentiable ($\nabla A = -A^{-T} (\nabla A^{-1}) A^{-T}$ via [`Tensor::solve`])!
    pub fn inv(&self) -> Result<Tensor> {
        if self.dtype().is_complex() {
            return self.inv_complex();
        }
        let (_, n) = check_square_batch("inv", self.shape())?;
        let eye = Tensor::eye(n, self.dtype(), &self.device())?.broadcast_to(self.shape())?;
        self.solve(&eye)
    }

    /// Sign and natural log of absolute determinant `(sign, logabsdet)` of `[..., n, n]`.
    /// `logabsdet` is differentiable ($\nabla_A \ln|\det A| = A^{-T}$)!
    pub fn slogdet(&self) -> Result<(Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.slogdet_complex();
        }
        let (batch, n) = check_square_batch("slogdet", self.shape())?;
        // factored in place: a second copy of each matrix faulted in fresh pages (8 MB for 1024 x 1024)
        let mut a_data = self.to_vec::<f64>()?;
        // an empty matrix has determinant 1 (and no chunks below)
        let mut signs = vec![1.0f64; batch];
        let mut logdets = vec![0.0f64; batch];
        if batch > 1 && batch * n * n * n >= 1 << 16 && !crate::hot::in_parallel() {
            use crate::rayon::prelude::*;
            a_data.par_chunks_mut(n * n).zip(signs.par_iter_mut().zip(logdets.par_iter_mut())).for_each(|(a, (s, ld))| (*s, *ld) = lu_slogdet_single(a, n));
        } else {
            let mats = a_data.chunks_mut((n * n).max(1)).zip(signs.iter_mut().zip(logdets.iter_mut()));
            mats.for_each(|(a, (s, ld))| (*s, *ld) = lu_slogdet_single(a, n));
        }
        crate::pool::give_typed(a_data);

        let batch_shape = self.shape()[..self.ndim() - 2].to_vec();
        let sign_cpu = CpuStorage::F64(signs)
            .to_dtype(&Layout::contiguous(batch_shape.clone()), self.dtype())?;
        let ld_cpu = CpuStorage::F64(logdets)
            .to_dtype(&Layout::contiguous(batch_shape.clone()), self.dtype())?;

        let sign_t = Tensor::from_storage(
            Storage::new_cpu(sign_cpu)
                .to_device(&Layout::contiguous(batch_shape.clone()), &self.device())?,
            Layout::contiguous(batch_shape.clone()),
        );
        let ld_storage = Storage::new_cpu(ld_cpu)
            .to_device(&Layout::contiguous(batch_shape.clone()), &self.device())?;
        let a_in = self.clone();

        let logdet_t = Tensor::from_op(
            ld_storage,
            Layout::contiguous(batch_shape),
            "slogdet",
            vec![self.clone()],
            move |g| {
                let mut g_expanded_shape = a_in.shape().to_vec();
                let r = g_expanded_shape.len();
                g_expanded_shape[r - 2] = 1;
                g_expanded_shape[r - 1] = 1;
                let g_exp = g.reshape(&g_expanded_shape)?;
                let inv_t = a_in.inv()?.t()?;
                Ok(vec![Some(inv_t.mul(&g_exp)?)])
            },
        );
        Ok((sign_t, logdet_t))
    }

    /// Determinant $\det(A)$ of a square (or batched square) matrix `[..., n, n]`.
    /// Differentiable ($\nabla_A \det(A) = \det(A) A^{-T}$)!
    pub fn det(&self) -> Result<Tensor> {
        if self.dtype().is_complex() {
            return self.det_complex();
        }
        let (sign, logabsdet) = no_grad(|| self.slogdet())?;
        let det_val = sign.mul(&logabsdet.exp()?)?;
        let a_in = self.clone();
        let det_for_bwd = det_val.clone();
        Ok(Tensor::from_op(
            det_val.storage().clone(),
            det_val.layout().clone(),
            "det",
            vec![self.clone()],
            move |g| {
                let mut exp_shape = a_in.shape().to_vec();
                let r = exp_shape.len();
                exp_shape[r - 2] = 1;
                exp_shape[r - 1] = 1;
                // under create_graph det(A) is recomputed with a recorded op (the saved copy is detached)
                let det_now = if crate::tensor::is_grad_enabled() { a_in.det()? } else { det_for_bwd.clone() };
                match a_in.inv() {
                    Ok(inv) => {
                        let scale = g.mul(&det_now)?.reshape(&exp_shape)?;
                        Ok(vec![Some(inv.t()?.mul(&scale)?)])
                    }
                    // singular: det(A) * A^-T does not exist, but the cofactor matrix it equals elsewhere does
                    Err(_) => Ok(vec![Some(a_in.det_cofactor()?.mul(&g.reshape(&exp_shape)?)?)]),
                }
            },
        ))
    }

    /// Cofactor matrix $C_{ij} = (-1)^{i+j} \det(\text{minor}_{ij})$, the gradient of `det`; unlike $\det(A) A^{-T}$ it also
    /// exists for a singular matrix. One determinant per entry, so this is only the fallback when `inv` fails.
    fn det_cofactor(&self) -> Result<Tensor> {
        no_grad(|| {
            let a = self.detach();
            let n = a.shape()[a.ndim() - 1];
            let batch: usize = a.shape()[..a.ndim() - 2].iter().product();
            if n == 1 {
                return Tensor::ones(a.shape(), a.dtype(), &a.device());
            }
            let rows_ex = |skip: usize| -> Result<Tensor> {
                let keep: Vec<i64> = (0..n as i64).filter(|&k| k != skip as i64).collect();
                Tensor::from_slice_on(&keep, &[keep.len()], &a.device())
            };
            let mut out = vec![0.0f64; batch * n * n];
            for i in 0..n {
                let rows = a.index_select(-2, &rows_ex(i)?)?;
                for j in 0..n {
                    let minor = rows.index_select(-1, &rows_ex(j)?)?;
                    let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                    for (bi, d) in minor.det()?.to_vec::<f64>()?.into_iter().enumerate() {
                        out[bi * n * n + i * n + j] = sign * d;
                    }
                }
            }
            Tensor::from_slice_on(&out, a.shape(), &a.device())?.to_dtype(a.dtype())
        })
    }

    /// Reduced QR decomposition $A = Q R$ of a 2D matrix `[m, n]` ($m \ge n$), returning
    /// `(Q: [m, n], R: [n, n])` via Householder reflections. `Q` is orthonormal
    /// to machine precision, including for rank-deficient inputs (whose `R`
    /// diagonal entries come out ~0 there).
    pub fn qr(&self) -> Result<(Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.qr_complex(false);
        }
        if self.ndim() > 2 {
            let mut v = self.batched_mats(|m| {
                let (q, r) = m.qr()?;
                Ok(vec![q, r])
            })?;
            let r = v.remove(1);
            return Ok((v.remove(0), r));
        }
        if self.ndim() != 2 {
            return Err(Error::Msg("qr requires a 2D matrix [m, n]".into()));
        }
        let (m, n) = (self.shape()[0], self.shape()[1]);
        if m < n {
            return Err(Error::Msg("qr reduced mode requires m >= n".into()));
        }
        let a = self.to_vec::<f64>()?;
        // the same reflections as the gradient-free `qr_householder`, so the signs (LAPACK's) do not depend on whether the
        // input requires grad
        let (q, r_top) = crate::lapack::householder_qr(&a, m, n, false);
        let q_leaf = Tensor::from_slice_on(&q, &[m, n], &self.device())?.to_dtype(self.dtype())?;
        let r_leaf =
            Tensor::from_slice_on(&r_top, &[n, n], &self.device())?.to_dtype(self.dtype())?;
        // Differentiable via Giles (2008): dA = (dQ + Q @ E) @ R^{-T} with
        // E = tril(M) + tril(M,-1)^T (diagonal kept) and M = R dR^T - dQ^T Q.
        // Each output carries the branch with the other cotangent zeroed.
        let q_for_q = q_leaf.clone();
        let r_for_q = r_leaf.clone();
        let a_q = self.clone();
        let qt = Tensor::from_op(
            q_leaf.storage().clone(),
            q_leaf.layout().clone(),
            "qr_Q",
            vec![self.clone()],
            move |gq| {
                // under create_graph Q and R come from a recorded qr (the saved copies are detached)
                let (q_for_q, r_for_q) = if crate::tensor::is_grad_enabled() { a_q.qr()? } else { (q_for_q.clone(), r_for_q.clone()) };
                let c = gq.t()?.matmul(&q_for_q)?.neg()?;
                let e = c.tril(0)?.add(&c.tril(-1)?.t()?)?;
                let d = gq.add(&q_for_q.matmul(&e)?)?;
                let z = r_for_q.triangular_solve(&d.t()?, false, false)?;
                Ok(vec![Some(z.t()?)])
            },
        );
        let q_for_r = q_leaf.clone();
        let r_for_r = r_leaf.clone();
        let a_r = self.clone();
        let rt = Tensor::from_op(
            r_leaf.storage().clone(),
            r_leaf.layout().clone(),
            "qr_R",
            vec![self.clone()],
            move |gr| {
                let (q_for_r, r_for_r) = if crate::tensor::is_grad_enabled() { a_r.qr()? } else { (q_for_r.clone(), r_for_r.clone()) };
                // Giles (2008): dA = Q E R^{-T} with E = tril(C) + tril(C,-1)^T
                // and C = R Gr^T (the Q cotangent is zero on this branch).
                let c = r_for_r.matmul(&gr.t()?)?;
                let e = c.tril(0)?.add(&c.tril(-1)?.t()?)?;
                let d = q_for_r.matmul(&e)?;
                let z = r_for_r.triangular_solve(&d.t()?, false, false)?;
                Ok(vec![Some(z.t()?)])
            },
        );
        Ok((qt, rt))
    }

    /// Symmetric eigenvalue decomposition $A = V \operatorname{diag}(\lambda) V^T$ for a 2D
    /// symmetric matrix `[n, n]`, returning `(eigenvalues: [n], eigenvectors: [n, n])` sorted
    /// in ascending order of eigenvalues.
    ///
    /// `eigenvalues` are differentiable ($\nabla_A \lambda_k = v_k v_k^T$, i.e.
    /// $\nabla A = V \operatorname{diag}(\nabla \lambda) V^T$)!
    pub fn eigh(&self) -> Result<(Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.eigh_complex();
        }
        if self.ndim() > 2 {
            let mut v = self.batched_mats(|m| {
                let (w, q) = m.eigh()?;
                Ok(vec![w, q])
            })?;
            let q = v.remove(1);
            return Ok((v.remove(0), q));
        }
        if self.ndim() != 2 || self.shape()[0] != self.shape()[1] {
            return Err(Error::Msg(
                "eigh requires a 2D square symmetric matrix [n, n]".into(),
            ));
        }
        let n = self.shape()[0];
        let a = self.to_vec::<f64>()?;
        let (vals, vecs) = jacobi_eigh(&a, n, true);

        let val_cpu =
            CpuStorage::F64(vals.clone()).to_dtype(&Layout::contiguous(vec![n]), self.dtype())?;
        let vec_cpu =
            CpuStorage::F64(vecs).to_dtype(&Layout::contiguous(vec![n, n]), self.dtype())?;

        // Build F_{ij} = 1 / (lambda_j - lambda_i) for i != j, 0 on diagonal
        let mut f_mat = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let diff = vals[j] - vals[i];
                    if diff.abs() > 1e-12 {
                        f_mat[i * n + j] = 1.0 / diff;
                    }
                }
            }
        }
        let f_tensor =
            Tensor::from_slice_on(&f_mat, &[n, n], &self.device())?.to_dtype(self.dtype())?;

        let v_storage =
            Storage::new_cpu(vec_cpu).to_device(&Layout::contiguous(vec![n, n]), &self.device())?;
        let v_detached = Tensor::from_storage(v_storage.clone(), Layout::contiguous(vec![n, n]));
        let v_saved_vec = v_detached.clone();
        let a_vec = self.clone();
        let v_tensor = Tensor::from_op(
            v_storage,
            Layout::contiguous(vec![n, n]),
            "eigh_vectors",
            vec![self.clone()],
            move |gv| {
                // under create_graph V and F come from a recorded eigh (the saved copies are detached)
                let (v_for_vec_bwd, f_tensor) = if crate::tensor::is_grad_enabled() {
                    let (w, v) = a_vec.eigh()?;
                    let diff = w.unsqueeze(0)?.sub(&w.unsqueeze(1)?)?; // [i, j] = w_j - w_i
                    let dv = diff.to_vec::<f64>()?;
                    let keep: Vec<f64> = dv.iter().enumerate()
                        .map(|(idx, &d)| if idx / n != idx % n && d.abs() > 1e-12 { 1.0 } else { 0.0 }).collect();
                    let keep = Tensor::from_slice_on(&keep, &[n, n], &diff.device())?;
                    let keep = keep.gt(&keep.zeros_like()?)?;
                    let safe = Tensor::where_cond(&keep, &diff, &diff.ones_like()?)?;
                    let f = Tensor::where_cond(&keep, &safe.ones_like()?.div(&safe)?, &diff.zeros_like()?)?;
                    (v, f)
                } else {
                    (v_saved_vec.clone(), f_tensor.clone())
                };
                // grad_A = 0.5 * V @ (F * (V^T @ gv) + (F * (V^T @ gv))^T) @ V^T
                let vt_gv = v_for_vec_bwd.t()?.matmul(gv)?;
                let m = f_tensor.mul(&vt_gv)?;
                let m_sym = m.add(&m.t()?)?.mul_scalar(0.5)?;
                let grad_a = v_for_vec_bwd.matmul(&m_sym)?.matmul(&v_for_vec_bwd.t()?)?;
                Ok(vec![Some(grad_a)])
            },
        );
        let val_storage =
            Storage::new_cpu(val_cpu).to_device(&Layout::contiguous(vec![n]), &self.device())?;
        let v_saved_val = v_detached;
        let a_val = self.clone();

        let val_tensor = Tensor::from_op(
            val_storage,
            Layout::contiguous(vec![n]),
            "eigh_values",
            vec![self.clone()],
            move |g| {
                let v_for_bwd = if crate::tensor::is_grad_enabled() { a_val.eigh()?.1 } else { v_saved_val.clone() };
                // grad_A = V @ diag(g) @ V^T = (V * g.unsqueeze(0)) @ V^T
                let scaled_v = v_for_bwd.mul(&g.unsqueeze(0)?)?;
                Ok(vec![Some(scaled_v.matmul(&v_for_bwd.t()?)?)])
            },
        );
        Ok((val_tensor, v_tensor))
    }

    /// Reduced Singular Value Decomposition $A = U \operatorname{diag}(S) V^T$ of a 2D matrix
    /// `[m, n]`, returning `(U: [m, k], S: [k], Vt: [k, n])` where $k = \min(m, n)$ and singular
    /// values $S$ are sorted in descending order.
    ///
    /// All three outputs are differentiable: $\nabla_A S = U \operatorname{diag}(\nabla S) V^T$, and `U` / `Vt` use the
    /// standard (Townsend 2016) backward, valid for distinct nonzero singular values.
    /// NaN entries propagate into the outputs (the reference library raises on non-finite input instead).
    pub fn svd(&self) -> Result<(Tensor, Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.svd_complex();
        }
        if self.ndim() > 2 {
            let mut v = self.batched_mats(|m| {
                let (u, s, vt) = m.svd()?;
                Ok(vec![u, s, vt])
            })?;
            let vt = v.remove(2);
            let s = v.remove(1);
            return Ok((v.remove(0), s, vt));
        }
        if self.ndim() != 2 {
            return Err(Error::Msg("svd requires a 2D matrix [m, n]".into()));
        }
        let (m, n) = (self.shape()[0], self.shape()[1]);
        let k = m.min(n);
        let a_f64 = self.to_dtype(crate::dtype::DType::F64)?.detach();

        let (u_f64, s_vec, vt_f64) = if m >= n {
            // One-sided Jacobi on A itself. The previous route through eig(A^T A) squared the condition number:
            // singular values below about sqrt(eps) * s_max came out near 1e-8 instead of 1e-16 (so matrix_rank
            // over-counted and pinv inverted noise), and U columns for s < 1e-12 were left as zeros.
            let (u_data, s, v_data) = one_sided_jacobi_svd(&a_f64.to_vec::<f64>()?, m, n);
            let u_mat = Tensor::from_slice_on(&u_data, &[m, k], &self.device())?;
            let v_mat = Tensor::from_slice_on(&v_data, &[n, k], &self.device())?;
            (u_mat, s, v_mat.t()?)
        } else {
            // Transposed case: m < n
            let (u_t, s_t, vt_t) = self.t()?.svd()?;
            return Ok((vt_t.t()?, s_t, u_t.t()?));
        };

        let u_out = u_f64.to_dtype(self.dtype())?.detach();
        let vt_out = vt_f64.to_dtype(self.dtype())?.detach();
        let dev = self.device();
        let s_cpu = CpuStorage::F64(s_vec.clone()).to_dtype(&Layout::contiguous(vec![k]), self.dtype())?;
        let s_storage = Storage::new_cpu(s_cpu).to_device(&Layout::contiguous(vec![k]), &dev)?;

        // Backward (Townsend 2016): the gradient is linear in (gU, gS, gV), so each output is its own graph node.
        //   gA = U [ (F o (U^T gU - gU^T U)) S + S (F o (V^T gV - gV^T V)) + diag(gS) ] V^T
        //        + (I - U U^T) gU S^-1 V^T + U S^-1 gV^T (I - V V^T),   F_ij = 1 / (s_j^2 - s_i^2)
        let mut f_mat = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                let d = s_vec[j] * s_vec[j] - s_vec[i] * s_vec[i];
                if i != j {
                    // repeated singular values give inf here, so the U / Vt gradient becomes NaN
                    // instead of a silently wrong finite value
                    f_mat[i * k + j] = 1.0 / d;
                }
            }
        }
        let f_t = Tensor::from_slice_on(&f_mat, &[k, k], &dev)?.to_dtype(self.dtype())?;
        let s_t = Tensor::from_slice_on(&s_vec, &[k], &dev)?.to_dtype(self.dtype())?;
        let sinv_t = Tensor::from_slice_on(&s_vec.iter().map(|&v| 1.0 / v).collect::<Vec<_>>(), &[k], &dev)?
            .to_dtype(self.dtype())?;

        // under create_graph every saved factor (U, S, Vt, F, 1/S) is recomputed from a recorded svd: the saved
        // copies are detached, which silently dropped terms of second derivatives through singular values/vectors
        let recorded = {
            let a_in = self.clone();
            move || -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
                let (u, s, vt) = a_in.svd()?;
                let s2 = s.mul(&s)?;
                let d = s2.unsqueeze(0)?.sub(&s2.unsqueeze(1)?)?; // [i, j] = s_j^2 - s_i^2
                let kk = s.shape()[0];
                let off: Vec<f64> = (0..kk * kk).map(|idx| if idx / kk != idx % kk { 1.0 } else { 0.0 }).collect();
                let off = Tensor::from_slice_on(&off, &[kk, kk], &d.device())?;
                let off = off.gt(&off.zeros_like()?)?;
                let safe = Tensor::where_cond(&off, &d, &d.ones_like()?)?;
                let f = Tensor::where_cond(&off, &safe.ones_like()?.div(&safe)?, &d.zeros_like()?)?;
                let sinv = s.ones_like()?.div(&s)?;
                Ok((u, s, vt, f, sinv))
            }
        };
        let u_bwd = u_out.clone();
        let vt_bwd = vt_out.clone();
        let rec_s = recorded.clone();
        let s_tensor = Tensor::from_op(
            s_storage,
            Layout::contiguous(vec![k]),
            "svd_s",
            vec![self.clone()],
            move |g| {
                let (u_bwd, vt_bwd) = if crate::tensor::is_grad_enabled() { let r = rec_s()?; (r.0, r.2) } else { (u_bwd.clone(), vt_bwd.clone()) };
                // grad_A = U @ diag(g) @ Vt
                let scaled_u = u_bwd.mul(&g.unsqueeze(0)?)?;
                Ok(vec![Some(scaled_u.matmul(&vt_bwd)?)])
            },
        );

        let (u_c, vt_c, f_c, s_c, sinv_c) = (u_out.clone(), vt_out.clone(), f_t.clone(), s_t.clone(), sinv_t.clone());
        let rec_u = recorded.clone();
        let u_tensor = Tensor::from_op(
            u_out.storage().clone(),
            u_out.layout().clone(),
            "svd_u",
            vec![self.clone()],
            move |gu| {
                let (u_c, s_c, vt_c, f_c, sinv_c) = if crate::tensor::is_grad_enabled() { rec_u()? } else {
                    (u_c.clone(), s_c.clone(), vt_c.clone(), f_c.clone(), sinv_c.clone())
                };
                let utgu = u_c.t()?.matmul(gu)?;
                let j = f_c.mul(&utgu)?;
                let sym = j.add(&j.t()?)?.mul(&s_c.unsqueeze(0)?)?; // (J + J^T) S
                let t1 = u_c.matmul(&sym)?.matmul(&vt_c)?;
                let proj = gu.sub(&u_c.matmul(&utgu)?)?; // (I - U U^T) gU
                let t3 = proj.mul(&sinv_c.unsqueeze(0)?)?.matmul(&vt_c)?;
                Ok(vec![Some(t1.add(&t3)?)])
            },
        );

        let (u_c, vt_c, f_c, s_c, sinv_c) = (u_out.clone(), vt_out.clone(), f_t, s_t, sinv_t);
        let rec_vt = recorded;
        let vt_tensor = Tensor::from_op(
            vt_out.storage().clone(),
            vt_out.layout().clone(),
            "svd_vt",
            vec![self.clone()],
            move |gvt| {
                let (u_c, s_c, vt_c, f_c, sinv_c) = if crate::tensor::is_grad_enabled() { rec_vt()? } else {
                    (u_c.clone(), s_c.clone(), vt_c.clone(), f_c.clone(), sinv_c.clone())
                };
                // gvt: [k, n]; with V = Vt^T, gV = gvt^T and V^T gV = Vt gvt^T
                let vtgv = vt_c.matmul(&gvt.t()?)?;
                let kmat = f_c.mul(&vtgv)?;
                let sym = kmat.add(&kmat.t()?)?.mul(&s_c.unsqueeze(1)?)?; // S (K + K^T)
                let t2 = u_c.matmul(&sym)?.matmul(&vt_c)?;
                let proj = gvt.sub(&gvt.matmul(&vt_c.t()?)?.matmul(&vt_c)?)?; // gV^T (I - V V^T)
                let t4 = u_c.matmul(&proj.mul(&sinv_c.unsqueeze(1)?)?)?;
                Ok(vec![Some(t2.add(&t4)?)])
            },
        );
        Ok((u_tensor, s_tensor, vt_tensor))
    }

    /// Moore-Penrose pseudoinverse `A^+` via SVD with relative cutoff `rcond`,
    /// equipped with the exact Golub-Pereyra analytical backward pass.
    /// NaN entries propagate into the outputs (the reference library raises on non-finite input instead).
    pub fn pinv(&self, rcond: f64) -> Result<Tensor> {
        if self.dtype().is_complex() {
            return self.pinv_complex(rcond);
        }
        if self.ndim() > 2 {
            return Ok(self.batched_mats(|m| Ok(vec![m.pinv(rcond)?]))?.remove(0));
        }
        if self.ndim() != 2 {
            return Err(Error::Msg("pinv requires a 2D matrix".into()));
        }
        let m = self.shape()[0];
        let n = self.shape()[1];
        let (u, s, vt) = self.svd()?;
        let s_vals = s.to_vec::<f64>()?;
        let max_s = s_vals.iter().copied().fold(0.0f64, f64::max);
        let cutoff = rcond * max_s;
        let s_inv: Vec<f64> = s_vals
            .iter()
            .map(|&sv| if sv > cutoff { 1.0 / sv } else { 0.0 })
            .collect();
        let k = s_inv.len();
        let s_inv_t =
            Tensor::from_slice_on(&s_inv, &[k], &self.device())?.to_dtype(self.dtype())?;
        // A^+ = V @ diag(s_inv) @ U^T, where V = Vt^T [n, k] and U^T = [k, m]
        let v = vt.t()?;
        let v_scaled = v.mul(&s_inv_t.unsqueeze(0)?)?;
        let pinv_primal = v_scaled.matmul(&u.t()?)?;
        let storage = pinv_primal.storage().clone();
        let layout = pinv_primal.layout().clone();

        let a_saved = self.detach();
        let pinv_saved = pinv_primal.detach();
        let a_rec = self.clone();
        Ok(Tensor::from_op(
            storage,
            layout,
            "pinv",
            vec![self.clone()],
            move |g| {
                // under create_graph A and A^+ are the recorded ones (the saved copies are detached)
                let (a_saved, pinv_saved) = if crate::tensor::is_grad_enabled() { (a_rec.clone(), a_rec.pinv(rcond)?) } else {
                    (a_saved.clone(), pinv_saved.clone())
                };
                // Golub & Pereyra (1973):
                // dA = -(A^+)^T G (A^+)^T
                //      + (I_m - A A^+) G^T A^+ (A^+)^T
                //      + (A^+)^T A^+ G^T (I_n - A^+ A)
                let pinv_t = pinv_saved.t()?;
                let gt = g.t()?;
                let term1 = pinv_t.matmul(g)?.matmul(&pinv_t)?.neg()?;

                let eye_m = Tensor::eye(m, a_saved.dtype(), &a_saved.device())?;
                let proj_m = eye_m.sub(&a_saved.matmul(&pinv_saved)?)?;
                let term2 = proj_m.matmul(&gt)?.matmul(&pinv_saved)?.matmul(&pinv_t)?;

                let eye_n = Tensor::eye(n, a_saved.dtype(), &a_saved.device())?;
                let proj_n = eye_n.sub(&pinv_saved.matmul(&a_saved)?)?;
                let term3 = pinv_t.matmul(&pinv_saved)?.matmul(&gt)?.matmul(&proj_n)?;

                Ok(vec![Some(term1.add(&term2)?.add(&term3)?)])
            },
        ))
    }

    /// Differentiable minimum-norm least squares solver `min_X ||A X - B||_F`.
    /// Supports both 1D (`[m]`) and 2D (`[m, k]`) right-hand sides `b`.
    pub fn lstsq(&self, b: &Tensor, rcond: f64) -> Result<Tensor> {
        let a_pinv = self.pinv(rcond)?;
        if b.ndim() == 1 {
            a_pinv.matmul(&b.unsqueeze(1)?)?.squeeze_axis(1)
        } else {
            a_pinv.matmul(b)
        }
    }

    /// Differentiable matrix exponential `exp(A)` via
    /// scaling-and-squaring with a 10th-order Taylor approximation.
    pub fn matrix_exp(&self) -> Result<Tensor> {
        if self.dtype().is_complex() {
            return self.matrix_exp_complex();
        }
        if self.ndim() > 2 {
            return Ok(self.batched_mats(|m| Ok(vec![m.matrix_exp()?]))?.remove(0));
        }
        if self.ndim() != 2 || self.shape()[0] != self.shape()[1] {
            return Err(Error::Msg("matrix_exp requires a 2D square matrix".into()));
        }
        let n = self.shape()[0];
        let vals = self.to_vec::<f64>()?;
        let inf_norm = (0..n)
            .map(|i| (0..n).map(|j| vals[i * n + j].abs()).sum::<f64>())
            .fold(0.0f64, f64::max);
        let s = if inf_norm > 0.5 {
            (inf_norm * 2.0).log2().ceil().max(0.0) as usize
        } else {
            0
        };
        let scale = (1u64 << s.min(30)) as f64;
        let a_scaled = self.div_scalar(scale)?;

        let mut result = Tensor::eye(n, self.dtype(), &self.device())?;
        let mut term = Tensor::eye(n, self.dtype(), &self.device())?;
        for k in 1..=10 {
            term = term.matmul(&a_scaled)?.div_scalar(k as f64)?;
            result = result.add(&term)?;
        }
        for _ in 0..s.min(30) {
            result = result.matmul(&result)?;
        }
        Ok(result)
    }

    /// Differentiable integer matrix power `A^p`.
    /// Supports `p == 0` (`I`), `p > 0` (binary exponentiation), and `p < 0` (`(A^-1)^|p|`).
    pub fn matrix_power(&self, p: isize) -> Result<Tensor> {
        if self.ndim() > 2 {
            return Ok(self.batched_mats(|m| Ok(vec![m.matrix_power(p)?]))?.remove(0));
        }
        if self.ndim() != 2 || self.shape()[0] != self.shape()[1] {
            return Err(Error::Msg(
                "matrix_power requires a 2D square matrix".into(),
            ));
        }
        let n = self.shape()[0];
        if p == 0 {
            // constant in `self`, but still part of its graph (zero gradient rather than none)
            let zero = self.masked_fill(&Tensor::ones(&[n, n], crate::dtype::DType::Bool, &self.device())?, 0.0)?;
            return Tensor::eye(n, self.dtype(), &self.device())?.add(&zero);
        }
        let mut base = if p > 0 { self.clone() } else { self.inv()? };
        let mut exp = p.unsigned_abs();
        let mut acc: Option<Tensor> = None;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = Some(match acc {
                    None => base.clone(),
                    Some(prev) => prev.matmul(&base)?,
                });
            }
            exp >>= 1;
            if exp > 0 {
                base = base.matmul(&base)?;
            }
        }
        acc.ok_or_else(|| Error::Msg("matrix_power failed".into()))
    }

    /// 2-norm condition number `sigma_max / sigma_min`.
    pub fn cond(&self) -> Result<Tensor> {
        let (_u, s, _vt) = self.svd()?;
        let k = s.shape()[0];
        if k == 0 {
            return Err(Error::Msg(
                "cond: empty matrix has no condition number".into(),
            ));
        }
        let s_max = s.narrow(0, 0, 1)?;
        let s_min = s.narrow(0, k - 1, 1)?;
        s_max.div(&s_min)
    }

    /// Numerical rank of a 2D matrix counting singular values strictly above `tol`.
    pub fn matrix_rank(&self, tol: f64) -> Result<usize> {
        let (_u, s, _vt) = self.svd()?;
        let s_vals = s.to_vec::<f64>()?;
        let max_s = s_vals.iter().copied().fold(0.0f64, f64::max);
        let threshold = if tol > 0.0 { tol } else { max_s * 1e-6 };
        Ok(s_vals.iter().filter(|&&v| v > threshold).count())
    }

    /// Differentiable Kronecker product of two tensors.
    pub fn kron(&self, other: &Tensor) -> Result<Tensor> {
        let max_ndim = self.ndim().max(other.ndim());
        let float = matches!(self.dtype(), crate::dtype::DType::F32 | crate::dtype::DType::F64);
        let recorded = crate::tensor::is_grad_enabled() && (self.requires_grad() || other.requires_grad());
        if float && self.dtype() == other.dtype() && recorded {
            // every product a_i * b_j as one outer product (a matmul with k = 1, the same single rounding), so each gradient is a
            // matrix-vector product; the broadcast multiplication below reduced over two interleaved axes, 3x slower (without a
            // gradient that multiplication is the faster forward)
            let pad = |t: &Tensor| [vec![1; max_ndim - t.ndim()], t.shape().to_vec()].concat();
            let (sa, sb) = (pad(self), pad(other));
            let outer = self.reshape(&[self.numel(), 1])?.matmul(&other.reshape(&[1, other.numel()])?)?;
            let perm: Vec<usize> = (0..max_ndim).flat_map(|d| [d, max_ndim + d]).collect();
            let out_shape: Vec<usize> = sa.iter().zip(&sb).map(|(x, y)| x * y).collect();
            return outer.reshape(&[sa, sb].concat())?.permute(&perm)?.reshape(&out_shape);
        }
        let a = if self.ndim() < max_ndim {
            let mut new_shape = vec![1usize; max_ndim - self.ndim()];
            new_shape.extend_from_slice(self.shape());
            self.reshape(&new_shape)?
        } else {
            self.clone()
        };
        let b = if other.ndim() < max_ndim {
            let mut new_shape = vec![1usize; max_ndim - other.ndim()];
            new_shape.extend_from_slice(other.shape());
            other.reshape(&new_shape)?
        } else {
            other.clone()
        };

        let mut a_expand_shape = Vec::with_capacity(max_ndim * 2);
        let mut b_expand_shape = Vec::with_capacity(max_ndim * 2);
        let mut out_shape = Vec::with_capacity(max_ndim);

        for (&da, &db) in a.shape().iter().zip(b.shape()) {
            a_expand_shape.push(da);
            a_expand_shape.push(1);
            b_expand_shape.push(1);
            b_expand_shape.push(db);
            out_shape.push(da * db);
        }

        let a_expanded = a.reshape(&a_expand_shape)?;
        let b_expanded = b.reshape(&b_expand_shape)?;
        let prod = a_expanded.mul(&b_expanded)?;
        prod.reshape(&out_shape)
    }

    /// Differentiable Cholesky linear solver:
    /// solves $A X = B$ (`self` = $B$) given Cholesky factor $L$ ($A = L L^T$, `upper = false`)
    /// or $U$ ($A = U^T U$, `upper = true`) via two chained differentiable triangular solves.
    pub fn cholesky_solve(&self, factor: &Tensor, upper: bool) -> Result<Tensor> {
        if self.dtype().is_complex() {
            return Err(Error::Msg("cholesky_solve: complex matrices are not supported".into()));
        }
        if upper {
            // U^T (U X) = B -> solve U^T Y = B, then U X = Y
            let y = factor.triangular_solve(self, false, true)?;
            factor.triangular_solve(&y, false, false)
        } else {
            // L (L^T X) = B -> solve L Y = B, then L^T X = Y
            let y = factor.triangular_solve(self, true, false)?;
            factor.triangular_solve(&y, true, true)
        }
    }

    /// Computes the $P, L, U$ decomposition with partial pivoting such that $A = P L U$.
    pub fn lu(&self) -> Result<(Tensor, Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return Err(Error::Msg("lu: complex matrices are not supported".into()));
        }
        if self.ndim() > 2 {
            let mut v = self.batched_mats(|m| {
                let (p, l, u) = m.lu()?;
                Ok(vec![p, l, u])
            })?;
            let u = v.remove(2);
            let l = v.remove(1);
            return Ok((v.remove(0), l, u));
        }
        if self.ndim() != 2 || self.shape()[0] != self.shape()[1] {
            return Err(Error::Msg(format!(
                "lu expects a square 2D matrix, got {:?}",
                self.shape()
            )));
        }
        let n = self.shape()[0];
        let mut u = self.to_vec::<f64>()?;
        let mut l = vec![0.0f64; n * n];
        let mut perm: Vec<usize> = (0..n).collect();

        for k in 0..n {
            let mut max_row = k;
            let mut max_val = u[k * n + k].abs();
            for i in (k + 1)..n {
                let v = u[i * n + k].abs();
                if v > max_val {
                    max_val = v;
                    max_row = i;
                }
            }
            if max_row != k {
                perm.swap(k, max_row);
                for j in 0..n {
                    u.swap(k * n + j, max_row * n + j);
                }
                for j in 0..k {
                    l.swap(k * n + j, max_row * n + j);
                }
            }
            l[k * n + k] = 1.0;
            let pivot = u[k * n + k];
            if pivot.abs() > 1e-15 {
                for i in (k + 1)..n {
                    let factor = u[i * n + k] / pivot;
                    l[i * n + k] = factor;
                    u[i * n + k] = 0.0;
                    for j in (k + 1)..n {
                        u[i * n + j] -= factor * u[k * n + j];
                    }
                }
            }
        }
        // A = P @ L @ U -> P[perm[i], i] = 1
        let mut p_mat = vec![0.0f64; n * n];
        for (col, &row) in perm.iter().enumerate() {
            p_mat[row * n + col] = 1.0;
        }
        let dt = self.dtype();
        let dev = self.device();
        let p_t = Tensor::from_slice_on(&p_mat, &[n, n], &dev)?.to_dtype(dt)?;
        let l_t = Tensor::from_slice_on(&l, &[n, n], &dev)?.to_dtype(dt)?;
        let u_t = Tensor::from_slice_on(&u, &[n, n], &dev)?.to_dtype(dt)?;
        Ok((p_t, l_t, u_t))
    }

    /// Computes the Polar decomposition $A = U P$ where $U = W V^T$ is orthogonal/isometric
    /// and $P = V \Sigma V^T$ is symmetric positive semi-definite.
    pub fn polar(&self) -> Result<(Tensor, Tensor)> {
        let (w, s, vt) = self.svd()?;
        let v = vt.t()?;
        let u_pol = w.matmul(&vt)?;
        let s_diag = s.diag_embed()?;
        let p_pol = v.matmul(&s_diag)?.matmul(&vt)?;
        Ok((u_pol, p_pol))
    }

    /// Generalized differentiable $L_p$ pairwise distance matrix between `[..., N, D]` and `[..., M, D]`.
    pub fn cdist_p(&self, other: &Tensor, p: f64) -> Result<Tensor> {
        if self.ndim() < 2 || other.ndim() < 2 {
            return Err(Error::Msg("cdist_p requires rank >= 2".into()));
        }
        let d1 = self.shape()[self.ndim() - 1];
        let d2 = other.shape()[other.ndim() - 1];
        if d1 != d2 {
            return Err(Error::Msg(format!(
                "cdist_p: feature dimension mismatch ({} vs {})",
                d1, d2
            )));
        }
        // p = 2 with more than 25 rows on either side: the reference's matrix-product form ||x||^2 + ||y||^2 - 2 x.y, so no
        // [..., N, M, D] difference tensor is built (39x the reference's time for 512 x 512 x 64)
        let nd = self.ndim();
        let (n1, n2) = (self.shape()[nd - 2], other.shape()[other.ndim() - 2]);
        if p == 2.0
            && (n1 > 25 || n2 > 25)
            && nd == other.ndim()
            && self.shape()[..nd - 2] == other.shape()[..nd - 2]
            && self.dtype() == other.dtype()
            && self.dtype().is_floating_point()
        {
            return self.cdist_euclid_mm(other);
        }
        // norm_p gives a zero distance a zero gradient (the reference subgradient; sqrt of the summed squares made it NaN)
        self.unsqueeze(-2)?.sub(&other.unsqueeze(-3)?)?.norm_p(p, &[-1], false)
    }

    /// `sqrt(max(||x_i||^2 + ||y_j||^2 - 2 x_i . y_j, 0))` for `[..., N, D]` and `[..., M, D]` with equal batch dims.
    fn euclid_mm_dist(x: &Tensor, y: &Tensor) -> Result<Tensor> {
        let xn = x.square()?.sum_axis(-1, true)?;
        let yn_col = y.square()?.sum_axis(-1, true)?;
        let dot = x.matmul(&y.transpose(-2, -1)?)?;
        if !(crate::tensor::is_grad_enabled() && (x.requires_grad() || y.requires_grad() || dot.requires_grad()))
            && let Some(d) = Self::euclid_epilogue_f32(&dot, &xn, &yn_col)?
        {
            return Ok(d);
        }
        let yn = yn_col.transpose(-2, -1)?;
        let d2 = dot.mul_scalar(-2.0)?.add(&xn)?.add(&yn)?;
        Self::root_where_nonzero(&d2.clamp(0.0, f64::INFINITY)?, 0.5)
    }

    /// `sqrt(max(dot * -2 + xn + yn, 0))` (0 stays 0) of host `f32` tensors in one pass, the same operations in the same order as the
    /// composed form; `dot` is `[..., N, M]`, `xn` `[..., N, 1]`, `yn_col` `[..., M, 1]`. `None` for any other input.
    fn euclid_epilogue_f32(dot: &Tensor, xn: &Tensor, yn_col: &Tensor) -> Result<Option<Tensor>> {
        use crate::dtype::DType;
        let nd = dot.ndim();
        if nd < 2 || dot.dtype() != DType::F32 || !dot.device().is_cpu() || xn.dtype() != DType::F32 || yn_col.dtype() != DType::F32 || dot.numel() == 0 {
            return Ok(None);
        }
        let (n1, n2) = (dot.shape()[nd - 2], dot.shape()[nd - 1]);
        if xn.numel() * n2 != dot.numel() || yn_col.numel() * n1 != dot.numel() || !xn.device().is_cpu() || !yn_col.device().is_cpu() {
            return Ok(None);
        }
        let (gd, gx, gy) = (dot.storage().cpu_ref()?, xn.storage().cpu_ref()?, yn_col.storage().cpu_ref()?);
        let (CpuStorage::F32(dv), CpuStorage::F32(xv), CpuStorage::F32(yv)) = (&*gd, &*gx, &*gy) else { return Ok(None) };
        let (Some(rd), Some(rx), Some(ry)) =
            (dot.layout().contiguous_range_in(dv.len()), xn.layout().contiguous_range_in(xv.len()), yn_col.layout().contiguous_range_in(yv.len()))
        else {
            return Ok(None);
        };
        let (dv, xv, yv) = (&dv[rd], &xv[rx], &yv[ry]);
        let total = dv.len();
        let mut out = crate::pool::take::<f32>(total).unwrap_or_else(|| vec![0.0; total]);
        let row = |r: usize, o: &mut [f32]| {
            let (xr, yr) = (xv[r], &yv[(r / n1) * n2..][..n2]);
            for ((o, &d), &y) in o.iter_mut().zip(&dv[r * n2..][..n2]).zip(yr) {
                let v = (d * -2.0 + xr) + y;
                let v = if v < 0.0 { 0.0 } else { v }; // a NaN stays NaN, like `clamp`
                *o = if v == 0.0 { 0.0 } else { v.sqrt() };
            }
        };
        let per = (32768 / n2.max(1)).max(1);
        if total >= 1 << 16 {
            crate::hot::for_chunks_mut(&mut out, per * n2, |ci, blk| blk.chunks_mut(n2).enumerate().for_each(|(k, o)| row(ci * per + k, o)));
        } else {
            out.chunks_mut(n2).enumerate().for_each(|(r, o)| row(r, o));
        }
        drop((gd, gx, gy));
        Ok(Some(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(dot.shape().to_vec()))))
    }

    /// Euclidean `cdist` through the matrix product, with the exact backward `dx_i = sum_j G_ij (x_i - y_j)` and
    /// `dy_j = sum_i G_ij (y_j - x_i)`, `G = g / d` (0 where `d = 0`, the reference subgradient), as two matrix products.
    /// While a graph is recorded (a higher-order gradient) the backward recomputes the distances from the inputs so it
    /// stays differentiable.
    fn cdist_euclid_mm(&self, other: &Tensor) -> Result<Tensor> {
        let d = crate::tensor::no_grad(|| Self::euclid_mm_dist(&self.detach(), &other.detach()))?;
        let (xs, ys, dd) = (self.clone(), other.clone(), d.clone());
        let (rx, ry) = (self.requires_grad(), other.requires_grad());
        Ok(Tensor::from_op(d.storage().clone(), d.layout().clone(), "cdist", vec![self.clone(), other.clone()], move |g| {
            let (x, y, dist) = if crate::tensor::is_grad_enabled() {
                (xs.clone(), ys.clone(), Self::euclid_mm_dist(&xs, &ys)?)
            } else {
                (xs.detach(), ys.detach(), dd.clone())
            };
            let zero = dist.zeros_like()?;
            let pos = dist.gt(&zero)?;
            let safe = Tensor::where_cond(&pos, &dist, &dist.ones_like()?)?;
            let g2 = Tensor::where_cond(&pos, &g.div(&safe)?, &zero)?;
            let dx = if rx { Some(x.mul(&g2.sum_axis(-1, true)?)?.sub(&g2.matmul(&y)?)?) } else { None };
            let dy = if ry {
                Some(y.mul(&g2.sum_axis(-2, true)?.transpose(-2, -1)?)?.sub(&g2.transpose(-2, -1)?.matmul(&x)?)?)
            } else {
                None
            };
            Ok(vec![dx, dy])
        }))
    }

    /// Differentiable sample covariance matrix of a 1D or 2D `[variables, observations]` tensor.
    pub fn cov(&self, correction: usize) -> Result<Tensor> {
        let x = if self.ndim() == 1 {
            self.unsqueeze(0)?
        } else if self.ndim() == 2 {
            self.clone()
        } else {
            return Err(Error::Msg(format!(
                "cov expects a 1D or 2D tensor, got {:?}",
                self.shape()
            )));
        };
        let n_obs = x.shape()[1];
        if n_obs <= correction {
            return Err(Error::Msg(format!(
                "cov: degrees of freedom <= 0 (n_obs={n_obs}, correction={correction})"
            )));
        }
        let mean = x.mean_axis(1, true)?.broadcast_to(x.shape())?;
        let centered = x.sub(&mean)?;
        let denom = (n_obs - correction) as f64;
        centered.matmul(&centered.t()?)?.div_scalar(denom)
    }

    /// Differentiable Pearson product-moment correlation coefficient matrix.
    pub fn corrcoef(&self) -> Result<Tensor> {
        let c = self.cov(1)?;
        let diag = c.diagonal(0, 0, 1)?.clamp(1e-12, f64::INFINITY)?.sqrt()?;
        let denom = diag.unsqueeze(1)?.matmul(&diag.unsqueeze(0)?)?;
        c.div(&denom)?.clamp(-1.0, 1.0)
    }
}

/// Eigenvalues (ascending) and eigenvectors (the columns of the row-major `[n, n]` result) of a symmetric matrix:
/// Householder reduction to tridiagonal form and the implicit QL iteration (EISPACK `tred2` / `tql2`, as in JAMA), in
/// f64. The orthogonal factor is kept transposed (`w[j * n + k]` is its entry `(k, j)`), so the inner loops of both
/// phases, the QL rotations included, run over contiguous rows. (Cyclic Jacobi, used before, took 80 sweeps of strided
/// rotations: 708 ms for 256 x 256, against 1.9 ms in the reference library.)
/// The row-by-row Cholesky factor of one `n x n` matrix into `l` (lower triangle; `Err((pivot, value))` when a pivot is not
/// positive). The crate is built for baseline x86-64, so the dot products compile for AVX2 behind runtime detection (the
/// same additions and multiplications in the same order, only wider).
fn cholesky_factor(a: &[f64], l: &mut [f64], n: usize) -> std::result::Result<(), (usize, f64)> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just detected
        return unsafe { cholesky_factor_avx2(a, l, n) };
    }
    cholesky_factor_impl(a, l, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cholesky_factor_avx2(a: &[f64], l: &mut [f64], n: usize) -> std::result::Result<(), (usize, f64)> {
    cholesky_factor_impl(a, l, n)
}

#[inline(always)]
fn cholesky_factor_impl(a: &[f64], l: &mut [f64], n: usize) -> std::result::Result<(), (usize, f64)> {
    #[cfg(feature = "fast-gemm")]
    if n >= 2 * CHOL_BLOCK {
        return cholesky_factor_blocked(a, l, n);
    }
    for i in 0..n {
        for j in 0..=i {
            let sum = a[i * n + j] - dot_lanes(&l[i * n..i * n + j], &l[j * n..j * n + j]);
            if i == j {
                if sum <= 0.0 {
                    return Err((i, sum));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(())
}

#[cfg(feature = "fast-gemm")]
const CHOL_BLOCK: usize = 64;

/// Left-looking Cholesky by blocks of columns: each block takes the columns already done in one matrix product, factors
/// its diagonal block, then solves the rows below (independent of each other). Row by row on one thread, 1024 x 1024
/// took 24x the reference library's time.
#[cfg(feature = "fast-gemm")]
fn cholesky_factor_blocked(a: &[f64], l: &mut [f64], n: usize) -> std::result::Result<(), (usize, f64)> {
    for i in 0..n {
        l[i * n..i * n + i + 1].copy_from_slice(&a[i * n..i * n + i + 1]);
        l[i * n + i + 1..(i + 1) * n].fill(0.0);
    }
    let mut diag = vec![0.0f64; CHOL_BLOCK * CHOL_BLOCK];
    for j0 in (0..n).step_by(CHOL_BLOCK) {
        let j1 = (j0 + CHOL_BLOCK).min(n);
        let nb = j1 - j0;
        if j0 > 0 {
            // l[j0.., j0..j1] -= l[j0.., ..j0] l[j0..j1, ..j0]^T. Below 4M products (where this ran on one thread) in bands of
            // rows on the warm threads, as `lu_update` (256 x 256: 299 -> 211 us); from there one product on the library's own
            // threads, which split it better than bands that each pack the whole right operand (1024 x 1024 ran 10-25% slower)
            let m = n - j0;
            let big = !crate::hot::in_parallel() && m * nb * j0 >= 1 << 22;
            let tasks = if crate::hot::in_parallel() || big { 1 } else { crate::rayon::current_num_threads().min((m * nb * j0) >> 18).min(m.div_ceil(16)).max(1) };
            let band = m.div_ceil(tasks);
            let p = SendPtr(l.as_mut_ptr());
            let one = |t: usize| {
                let (r0, r1) = (j0 + t * band, n.min(j0 + (t + 1) * band));
                // SAFETY: the block written (columns j0..j1 of rows r0..r1) and the two read (columns ..j0) are disjoint, the
                // bands of the tasks are disjoint rows, all in bounds
                unsafe {
                    let p = p.get();
                    ::gemm::gemm(
                        r1 - r0, nb, j0,
                        p.add(r0 * n + j0), 1, n as isize, true,
                        p.add(r0 * n) as *const f64, 1, n as isize,
                        p.add(j0 * n) as *const f64, n as isize, 1,
                        1.0f64, -1.0f64, false, false, false,
                        if big { crate::gemm::parallelism() } else { ::gemm::Parallelism::None },
                    );
                }
            };
            if tasks > 1 {
                crate::hot::for_each(m.div_ceil(band), one);
            } else {
                one(0);
            }
            // the product also filled the part of the block above the diagonal
            for i in j0..j1 {
                l[i * n + i + 1..i * n + j1].fill(0.0);
            }
        }
        for i in 0..nb {
            for j in 0..=i {
                let (ri, rj) = ((j0 + i) * n + j0, (j0 + j) * n + j0);
                let sum = l[ri + j] - dot_lanes(&l[ri..ri + j], &l[rj..rj + j]);
                if i == j {
                    if sum <= 0.0 {
                        return Err((j0 + i, sum));
                    }
                    l[ri + j] = sum.sqrt();
                } else {
                    l[ri + j] = sum / l[rj + j];
                }
            }
        }
        if j1 == n {
            break;
        }
        for i in 0..nb {
            diag[i * nb..(i + 1) * nb].copy_from_slice(&l[(j0 + i) * n + j0..(j0 + i) * n + j1]);
        }
        let diag = &diag[..nb * nb];
        // the rows below, independent of each other: bands on the warm threads from 64K multiply-adds each
        let rows = n - j1;
        let tasks = if crate::hot::in_parallel() { 1 } else { crate::rayon::current_num_threads().min((rows * nb * nb) >> 16).min(rows.div_ceil(8)).max(1) };
        let band = rows.div_ceil(tasks);
        let p = SendPtr(l.as_mut_ptr());
        let one = |t: usize| {
            for r in j1 + t * band..n.min(j1 + (t + 1) * band) {
                // SAFETY: each task owns rows of its band only, inside `l`
                cholesky_row(unsafe { std::slice::from_raw_parts_mut(p.get().add(r * n + j0), nb) }, diag);
            }
        };
        if tasks > 1 {
            crate::hot::for_each(rows.div_ceil(band), one);
        } else {
            one(0);
        }
    }
    Ok(())
}

/// Solves `x L^T = x` in place for the lower triangular `nb x nb` block `diag`, `nb = x.len()`.
#[cfg(feature = "fast-gemm")]
fn cholesky_row(x: &mut [f64], diag: &[f64]) {
    #[inline(always)]
    fn solve(x: &mut [f64], diag: &[f64]) {
        let nb = x.len();
        for c in 0..nb {
            x[c] = (x[c] - dot_lanes(&x[..c], &diag[c * nb..c * nb + c])) / diag[c * nb + c];
        }
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(x: &mut [f64], diag: &[f64]) {
            solve(x, diag)
        }
        // SAFETY: AVX2 support was just detected
        return unsafe { wide(x, diag) };
    }
    solve(x, diag)
}

/// `a . b` in eight interleaved partial sums, added pairwise at the end: the compiler vectorizes it (a single running
/// sum is a chain of dependent additions it must keep in order; cholesky of 256 x 256 spent 1.6 ms there, 23x the
/// reference). The grouping is fixed by the length alone, so results do not vary between runs.
#[inline(always)]
fn dot_lanes(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut tail = 0.0;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// Without `vectors` the second result is empty, and the values are the same to the last bit.
fn jacobi_eigh(a_in: &[f64], n: usize, vectors: bool) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    // symmetrized; the matrix equals its transpose, so it is also the transposed working copy
    let mut w = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            w[i * n + j] = 0.5 * (a_in[i * n + j] + a_in[j * n + i]);
        }
    }
    // a NaN or infinity that couples to other entries gives NaN, not plausible numbers; a diagonal matrix needs no
    // iteration and keeps its finite entries (k % (n + 1) == 0 is the diagonal)
    if w.iter().any(|v| !v.is_finite()) && w.iter().enumerate().any(|(k, &v)| k % (n + 1) != 0 && v != 0.0) {
        return (vec![f64::NAN; n], vec![f64::NAN; if vectors { n * n } else { 0 }]);
    }
    let (mut d, mut e) = (vec![0.0f64; n], vec![0.0f64; n]);
    tred2(&mut w, n, &mut d, &mut e, vectors);
    tql2(&mut w, n, &mut d, &mut e, vectors);
    if !vectors {
        d.sort_by(f64::total_cmp);
        return (d, Vec::new());
    }

    let mut order: Vec<usize> = (0..n).collect();
    // `total_cmp` keeps the ordering deterministic, with NaN sorting last.
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let mut vals = Vec::with_capacity(n);
    let mut vecs = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        vals.push(d[old_col]);
        for r in 0..n {
            vecs[r * n + new_col] = w[old_col * n + r];
        }
    }
    (vals, vecs)
}

/// Householder tridiagonalization of the symmetric matrix in `w` (stored transposed, see [`jacobi_eigh`]): diagonal in
/// `d`, subdiagonal in `e[1..]`, the accumulated orthogonal transform left in `w` (transposed).
fn tred2(w: &mut [f64], n: usize, d: &mut [f64], e: &mut [f64], vectors: bool) {
    // V(a, b) of the reference formulation is w[b * n + a]
    for j in 0..n {
        d[j] = w[j * n + n - 1];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = w[j * n + i - 1];
                w[j * n + i] = 0.0;
                w[i * n + j] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                f = d[j];
                w[i * n + j] = f;
                g = e[j] + w[j * n + j] * f;
                if j + 1 < i {
                    let col = &w[j * n + j + 1..j * n + i];
                    g += crate::vecf64::dot(col, &d[j + 1..i]);
                    crate::vecf64::axpy(&mut e[j + 1..i], f, col);
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            // the rank-2 update of each row reads `d` and `e` only from that row's index on, so the rows are independent
            {
                let (d, e) = (&*d, &*e);
                let update = |j: usize, row: &mut [f64]| crate::vecf64::sub2(&mut row[j..i], d[j], &e[j..i], e[j], &d[j..i]);
                if i >= 256 {
                    crate::hot::for_chunks_mut(&mut w[..i * n], n, update);
                } else {
                    w[..i * n].chunks_mut(n).enumerate().for_each(|(j, row)| update(j, row));
                }
            }
            for j in 0..i {
                d[j] = w[j * n + i - 1];
                w[j * n + i] = 0.0;
            }
        }
        d[i] = h;
    }
    if !vectors {
        for j in 0..n {
            d[j] = w[j * n + j];
        }
        e[0] = 0.0;
        return;
    }
    // accumulate the transformations
    for i in 0..n - 1 {
        w[i * n + n - 1] = w[i * n + i];
        w[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = w[(i + 1) * n + k] / h;
            }
            let (head, tail) = w.split_at_mut((i + 1) * n);
            let (next, d) = (&tail[..=i], &d[..=i]);
            let reflect = |_: usize, row: &mut [f64]| {
                let col = &mut row[..=i];
                let g = crate::vecf64::dot(next, col);
                crate::vecf64::axpy(col, -g, d);
            };
            if i >= 128 {
                crate::hot::for_chunks_mut(head, n, reflect);
            } else {
                head.chunks_mut(n).enumerate().for_each(|(j, row)| reflect(j, row));
            }
        }
        w[(i + 1) * n..(i + 1) * n + i + 1].fill(0.0);
    }
    for j in 0..n {
        d[j] = w[j * n + n - 1];
        w[j * n + n - 1] = 0.0;
    }
    w[(n - 1) * n + n - 1] = 1.0;
    e[0] = 0.0;
}

/// Implicit QL iteration on the tridiagonal matrix (`d`, `e` from [`tred2`]), rotating the rows of `w`: eigenvalues in
/// `d` (unsorted), eigenvectors in the rows of `w`. The rotations depend on `d` and `e` alone, so they are recorded and
/// applied at the end, every column slice of `w` on its own task (applied one at a time, they were most of a 256 x 256
/// `eigh`: 6 n^3 flops in row pairs).
fn tql2(w: &mut [f64], n: usize, d: &mut [f64], e: &mut [f64], vectors: bool) {
    let mut rots: Vec<(u32, f64, f64)> = Vec::new();
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0f64;
    // negligible against the norm of the whole tridiagonal matrix: measured against the rows seen so far, the denormal
    // entries of a rank-deficient matrix survived and gave rotations far from orthogonal (`eigh` of a matrix of ones)
    let tol = f64::EPSILON * d.iter().zip(e.iter()).fold(0.0f64, |a, (&x, &y)| a.max(x.abs() + y.abs()));
    for l in 0..n {
        // a cap on the sweeps: NaN or Inf input must not spin forever (30 per eigenvalue is far past what QL needs)
        for _ in 0..30 * n {
            // the unreduced block starting at `l`, found again after every sweep; e[n - 1] is 0, so it ends by n - 1
            let mut m = l;
            while m < n - 1 && e[m].abs() > tol {
                m += 1;
            }
            if m == l {
                break;
            }
            let mut g = d[l];
            let mut p = (d[l + 1] - g) / (2.0 * e[l]);
            let mut r = p.hypot(1.0);
            if p < 0.0 {
                r = -r;
            }
            d[l] = e[l] / (p + r);
            d[l + 1] = e[l] * (p + r);
            let dl1 = d[l + 1];
            let mut h = g - d[l];
            for di in d[l + 2..n].iter_mut() {
                *di -= h;
            }
            f += h;
            p = d[m];
            let (mut c, mut c2, mut c3) = (1.0f64, 1.0f64, 1.0f64);
            let el1 = e[l + 1];
            let (mut s, mut s2) = (0.0f64, 0.0f64);
            for i in (l..m).rev() {
                c3 = c2;
                c2 = c;
                s2 = s;
                g = c * e[i];
                h = c * p;
                r = p.hypot(e[i]);
                e[i + 1] = s * r;
                s = e[i] / r;
                c = p / r;
                p = c * d[i] - s * g;
                d[i + 1] = h + s * (c * g + s * d[i]);
                if vectors {
                    rots.push((i as u32, c, s));
                }
            }
            p = -s * s2 * c3 * el1 * (e[l] / dl1); // this order: `el1 * e[l]` underflows for tiny matrices
            e[l] = s * p;
            d[l] = c * p;
        }
        d[l] += f;
        e[l] = 0.0;
    }
    if !vectors {
        return;
    }
    // rotate eigenvector rows i and i + 1, in order, one column slice per task
    // below 128 the whole matrix is one slice: four warm-thread slices made a 64 x 64 `eigh` 2x slower
    let width = if n < 128 { n } else { n.div_ceil(16).next_multiple_of(8) };
    let wp = SendPtr(w.as_mut_ptr());
    let apply = |q: usize| {
        let k0 = q * width;
        let len = width.min(n - k0);
        for &(i, c, s) in &rots {
            let i = i as usize;
            // SAFETY: rows i, i + 1 < n; columns k0..k0 + len belong to this task alone (slices of different q are disjoint).
            let (vi, vi1) = unsafe {
                (std::slice::from_raw_parts_mut(wp.get().add(i * n + k0), len), std::slice::from_raw_parts_mut(wp.get().add((i + 1) * n + k0), len))
            };
            crate::vecf64::rot(vi, vi1, c, s);
        }
    };
    let slices = n.div_ceil(width);
    if slices > 1 {
        crate::hot::for_each(slices, apply);
    } else {
        apply(0);
    }
}

fn check_square_batch(op: &'static str, shape: &[usize]) -> Result<(usize, usize)> {
    let r = shape.len();
    if r < 2 {
        return Err(Error::Msg(format!(
            "{op}: expected a batch of square matrices ([..., n, n]), got rank-{r} shape {shape:?}"
        )));
    }
    if shape[r - 2] != shape[r - 1] {
        let mut expected = shape.to_vec();
        expected[r - 1] = expected[r - 2];
        return Err(Error::ShapeMismatch {
            op,
            expected,
            got: shape.to_vec(),
        });
    }
    let n = shape[r - 1];
    let batch: usize = shape[..r - 2].iter().product();
    Ok((batch, n))
}

/// [`lu_solve_single_impl`] compiled for AVX2 when the processor has it (the crate is built for baseline x86-64; the same
/// multiplications and subtractions in the same order, only wider).
fn lu_solve_single(a: Vec<f64>, b: Vec<f64>, n: usize, k_cols: usize) -> Result<Vec<f64>> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(a: Vec<f64>, b: Vec<f64>, n: usize, k_cols: usize) -> Result<Vec<f64>> {
            lu_solve_single_impl(a, b, n, k_cols)
        }
        // SAFETY: AVX2 support was just detected
        return unsafe { wide(a, b, n, k_cols) };
    }
    lu_solve_single_impl(a, b, n, k_cols)
}

#[inline(always)]
fn lu_solve_single_impl(mut lu: Vec<f64>, b: Vec<f64>, n: usize, k_cols: usize) -> Result<Vec<f64>> {
    // PA = LU with partial pivoting (whole rows are swapped, so the stored L is the final one), then the right-hand side is
    // permuted, forward-substituted with the unit L and back-substituted with U. The two substitutions work on contiguous
    // rows, and a wide right-hand side (the identity of `inv`) is cut into column tiles solved in parallel.
    let piv_rows = lu_factor_partial(&mut lu, n, n, 1e-14).map_err(|_| Error::Msg("solve: singular matrix encountered".into()))?;
    // blocked for a narrow right-hand side too: row by row, 16 columns of a 1024 x 1024 system took 3.8 ms (the
    // factorization 6.6 ms), the blocked substitution 0.7 ms
    #[cfg(feature = "fast-gemm")]
    if n >= 128 {
        let x = lu_substitute_blocked(&lu, &piv_rows, b, n, k_cols);
        // back to the pool, warm for the next call (a fresh 8 MB copy for 1024 x 1024 faulted in every page)
        crate::pool::give_typed(lu);
        return Ok(x);
    }

    // solves the `w` right-hand-side columns held row-major in `x` (n rows of width w)
    let solve_tile = |x: &mut [f64], w: usize| {
        for i in 0..n {
            if piv_rows[i] != i {
                for c in 0..w {
                    x.swap(i * w + c, piv_rows[i] * w + c);
                }
            }
        }
        for i in 0..n {
            let (head, tail) = x.split_at_mut((i + 1) * w);
            let row_i = &head[i * w..];
            for r in (i + 1)..n {
                let l = lu[r * n + i];
                if l != 0.0 {
                    for (xr, &xi) in tail[(r - i - 1) * w..(r - i) * w].iter_mut().zip(row_i) {
                        *xr -= l * xi;
                    }
                }
            }
        }
        for i in (0..n).rev() {
            let (head, tail) = x.split_at_mut((i + 1) * w);
            let row_i = &mut head[i * w..];
            for j in (i + 1)..n {
                let u = lu[i * n + j];
                if u != 0.0 {
                    for (xi, &xj) in row_i.iter_mut().zip(&tail[(j - i - 1) * w..(j - i) * w]) {
                        *xi -= u * xj;
                    }
                }
            }
            let piv = lu[i * n + i];
            for xi in row_i.iter_mut() {
                *xi /= piv;
            }
        }
    };

    const TILE: usize = 32;
    if k_cols >= 2 * TILE && n >= 64 {
        use crate::rayon::prelude::*;
        let tiles: Vec<(usize, usize)> = (0..k_cols).step_by(TILE).map(|c0| (c0, (c0 + TILE).min(k_cols))).collect();
        let solved: Vec<Vec<f64>> = tiles
            .par_iter()
            .map(|&(c0, c1)| {
                let w = c1 - c0;
                let mut tile = vec![0.0f64; n * w];
                for r in 0..n {
                    tile[r * w..(r + 1) * w].copy_from_slice(&b[r * k_cols + c0..r * k_cols + c1]);
                }
                solve_tile(&mut tile, w);
                tile
            })
            .collect();
        let mut x = vec![0.0f64; n * k_cols];
        for (&(c0, c1), tile) in tiles.iter().zip(&solved) {
            let w = c1 - c0;
            for r in 0..n {
                x[r * k_cols + c0..r * k_cols + c1].copy_from_slice(&tile[r * w..(r + 1) * w]);
            }
        }
        crate::pool::give_typed(lu);
        return Ok(x);
    }
    let mut x = b;
    solve_tile(&mut x, k_cols);
    crate::pool::give_typed(lu);
    Ok(x)
}

/// The two substitutions of `lu_solve_single` for a wide right-hand side: the unit lower factor forwards, the upper one back.
#[cfg(feature = "fast-gemm")]
fn lu_substitute_blocked(lu: &[f64], piv_rows: &[usize], mut x: Vec<f64>, n: usize, k: usize) -> Vec<f64> {
    for (i, &p) in piv_rows.iter().enumerate() {
        if p != i {
            for c in 0..k {
                x.swap(i * k + c, p * k + c);
            }
        }
    }
    trsm_rows(lu, n, &mut x, k, true, true);
    trsm_rows(lu, n, &mut x, k, false, false);
    x
}

/// Solves `T X = B` in place for the `k` right-hand-side columns held row-major in `x` (`n` rows of width `k`), with `T` the
/// lower (`lower`) or upper triangle of the row-major `n x n` matrix `t` (unit diagonal when `unit`; the other triangle is not
/// read). The columns are independent, so each tile of 64 runs on its own thread, by blocks of 32 rows: the diagonal block
/// row by row (whole contiguous rows, so the inner loop vectorizes), then the rows past it in one matrix product.
pub(crate) fn trsm_rows(t: &[f64], n: usize, x: &mut [f64], k: usize, lower: bool, unit: bool) {
    const NB: usize = 32;
    const TILE: usize = 64;
    struct Ptr(*mut f64);
    // SAFETY: each tile takes its own columns (below)
    unsafe impl Sync for Ptr {}
    unsafe impl Send for Ptr {}
    if n == 0 || k == 0 {
        return;
    }
    let ptr = Ptr(x.as_mut_ptr());
    crate::hot::for_each(k.div_ceil(TILE), |tile| {
        let ptr = &ptr;
        let (c0, w) = (tile * TILE, TILE.min(k - tile * TILE));
        // SAFETY: columns c0..c0 + w belong to this tile alone, and distinct rows do not overlap
        let row = |r: usize| unsafe { std::slice::from_raw_parts_mut(ptr.0.add(r * k + c0), w) };
        // rows i0..i1 against their own triangle
        let diagonal = |i0: usize, i1: usize| {
            for step in 0..i1 - i0 {
                let i = if lower { i0 + step } else { i1 - 1 - step };
                let ri = row(i);
                for j in if lower { i0..i } else { i + 1..i1 } {
                    let f = t[i * n + j];
                    if f != 0.0 {
                        for (v, &u) in ri.iter_mut().zip(row(j).iter()) {
                            *v -= f * u;
                        }
                    }
                }
                if !unit {
                    let pivot = t[i * n + i];
                    ri.iter_mut().for_each(|v| *v /= pivot);
                }
            }
        };
        // x[rows] -= t[rows, i0..i1] x[i0..i1]
        let update = |rows: std::ops::Range<usize>, i0: usize, i1: usize| {
            if rows.is_empty() {
                return;
            }
            #[cfg(feature = "fast-gemm")]
            // SAFETY: the rows written are outside i0..i1, the rows of `x` read, and everything is in bounds
            unsafe {
                ::gemm::gemm(
                    rows.len(), w, i1 - i0,
                    ptr.0.add(rows.start * k + c0), 1, k as isize, true,
                    t.as_ptr().add(rows.start * n + i0), 1, n as isize,
                    ptr.0.add(i0 * k + c0) as *const f64, 1, k as isize,
                    1.0f64, -1.0f64, false, false, false,
                    ::gemm::Parallelism::None,
                );
            }
            #[cfg(not(feature = "fast-gemm"))]
            for r in rows {
                let rr = row(r);
                for j in i0..i1 {
                    let f = t[r * n + j];
                    if f != 0.0 {
                        for (v, &u) in rr.iter_mut().zip(row(j).iter()) {
                            *v -= f * u;
                        }
                    }
                }
            }
        };
        if lower {
            for i0 in (0..n).step_by(NB) {
                let i1 = (i0 + NB).min(n);
                diagonal(i0, i1);
                update(i1..n, i0, i1);
            }
        } else {
            for i0 in (0..n).step_by(NB).rev() {
                let i1 = (i0 + NB).min(n);
                diagonal(i0, i1);
                update(0..i0, i0, i1);
            }
        }
    });
}

/// Factors `lu` in place (the caller's own copy).
fn lu_slogdet_single(lu: &mut [f64], n: usize) -> (f64, f64) {
    let Ok(piv_rows) = lu_factor_partial(lu, n, n, 1e-15) else {
        return (0.0, f64::NEG_INFINITY);
    };
    let mut sign = 1.0f64;
    let mut logabsdet = 0.0f64;
    for (i, &p) in piv_rows.iter().enumerate() {
        if p != i {
            sign = -sign;
        }
        let piv = lu[i * n + i];
        if piv < 0.0 {
            sign = -sign;
        }
        logabsdet += piv.abs().ln();
    }
    (sign, logabsdet)
}

/// `PA = LU` with partial pivoting, in place in the row-major `[m, n]` `lu` (whole rows are swapped, so the stored unit
/// `L` is the final one): the pivot row of every step, or `Err(i)` when column `i` has no pivot of magnitude `tol`.
/// With `tol = 0` no column fails (an exactly zero pivot column is left as it is, as LAPACK's `getrf` does).
/// From min(m, n) = 64 it splits the columns in halves recursively, so nearly all the work is in matrix products of growing
/// size (fixed 32-column panels spent most of a 256 x 256 factorization outside them).
pub(crate) fn lu_factor_partial(lu: &mut [f64], m: usize, n: usize, tol: f64) -> std::result::Result<Vec<usize>, usize> {
    let steps = m.min(n);
    let mut piv = vec![0usize; steps];
    if steps < 64 {
        lu_unblocked(lu, m, n, tol, &mut piv)?;
        return Ok(piv);
    }
    lu_columns(lu, m, n, 0, steps, tol, &mut piv, &mut Vec::new())?;
    if n > steps {
        lu_swap_rows(lu, n, &piv, 0, steps, n);
        lu_solve_unit_lower(lu, n, 0, steps, steps, n);
    }
    Ok(piv)
}

/// The widest block of columns (or rows) handled by plain loops.
const LU_BASE: usize = 16;

/// Factors columns `c0..c1` from row `c0` down; the columns before `c0` are done and applied.
#[allow(clippy::too_many_arguments)]
fn lu_columns(lu: &mut [f64], m: usize, n: usize, c0: usize, c1: usize, tol: f64, piv: &mut [usize], pc: &mut Vec<f64>) -> std::result::Result<(), usize> {
    if c1 - c0 <= LU_BASE {
        return lu_panel(lu, m, n, c0, c1, tol, piv, pc);
    }
    let mid = c0 + ((c1 - c0) / 2).next_multiple_of(LU_BASE);
    lu_columns(lu, m, n, c0, mid, tol, piv, pc)?;
    lu_swap_rows(lu, n, &piv[c0..mid], c0, mid, c1);
    lu_solve_unit_lower(lu, n, c0, mid, mid, c1);
    lu_update(lu, n, mid..m, mid..c1, c0..mid);
    lu_columns(lu, m, n, mid, c1, tol, piv, pc)?;
    lu_swap_rows(lu, n, &piv[mid..c1], mid, c0, mid);
    Ok(())
}

/// Swaps rows `first + i` and `piv[i]` in turn, on columns `j0..j1`.
fn lu_swap_rows(lu: &mut [f64], n: usize, piv: &[usize], first: usize, j0: usize, j1: usize) {
    for (i, &p) in (first..).zip(piv) {
        if p != i {
            let (head, tail) = lu.split_at_mut(p * n);
            head[i * n + j0..i * n + j1].swap_with_slice(&mut tail[j0..j1]);
        }
    }
}

/// Rows `i0..i1` of columns `j0..j1` solved against the unit lower triangle in columns `i0..i1` of those rows.
fn lu_solve_unit_lower(lu: &mut [f64], n: usize, i0: usize, i1: usize, j0: usize, j1: usize) {
    if i1 - i0 > LU_BASE {
        let mid = i0 + ((i1 - i0) / 2).next_multiple_of(LU_BASE);
        lu_solve_unit_lower(lu, n, i0, mid, j0, j1);
        lu_update(lu, n, mid..i1, j0..j1, i0..mid);
        return lu_solve_unit_lower(lu, n, mid, i1, j0, j1);
    }
    for i in i0 + 1..i1 {
        let (head, tail) = lu.split_at_mut(i * n);
        for k in i0..i {
            let l = tail[k];
            if l != 0.0 {
                crate::vecf64::axpy(&mut tail[j0..j1], -l, &head[k * n + j0..k * n + j1]);
            }
        }
    }
}

/// `lu[rows, cols] -= lu[rows, mid] lu[mid, cols]`, `mid` outside both `rows` and `cols`.
fn lu_update(lu: &mut [f64], n: usize, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>, mid: std::ops::Range<usize>) {
    let (mr, nc, k) = (rows.len(), cols.len(), mid.len());
    if mr == 0 || nc == 0 || k == 0 {
        return;
    }
    #[cfg(feature = "fast-gemm")]
    {
        // bands of rows on the threads, at least 256K products each, every band one serial product: the library's own threads
        // were no faster than one at these sizes (512 x 512 spent 640 of 1400 us here)
        let tasks = if crate::hot::in_parallel() { 1 } else { crate::rayon::current_num_threads().min((mr * nc * k) >> 18).min(mr.div_ceil(16)).max(1) };
        let band = mr.div_ceil(tasks);
        let p = SendPtr(lu.as_mut_ptr());
        let one = |t: usize| {
            let (r0, r1) = (rows.start + t * band, rows.end.min(rows.start + (t + 1) * band));
            // SAFETY: `mid` is disjoint from `rows` and from `cols`, so the block written overlaps neither block read; the bands
            // of the tasks are disjoint rows; all in bounds.
            unsafe {
                let p = p.get();
                ::gemm::gemm(
                    r1 - r0, nc, k,
                    p.add(r0 * n + cols.start), 1, n as isize, true,
                    p.add(r0 * n + mid.start) as *const f64, 1, n as isize,
                    p.add(mid.start * n + cols.start) as *const f64, 1, n as isize,
                    1.0f64, -1.0f64, false, false, false,
                    ::gemm::Parallelism::None,
                );
            }
        };
        if tasks > 1 {
            crate::hot::for_each(mr.div_ceil(band), one);
        } else {
            one(0);
        }
    }
    #[cfg(not(feature = "fast-gemm"))]
    {
        let prod = crate::gemm::batched_gemm_f64(lu, n as isize, 1, lu, n as isize, 1, &[(rows.start * n + mid.start, mid.start * n + cols.start)], mr, k, nc);
        for (r, row) in rows.zip(prod.chunks_exact(nc)) {
            crate::vecf64::axpy(&mut lu[r * n + cols.start..r * n + cols.end], -1.0, row);
        }
    }
}

/// Columns `c0..c1` factored by plain loops in a column-major copy (rows `c0..m`): the pivot search and the updates run down
/// contiguous columns. Rows are swapped inside these columns only.
#[allow(clippy::too_many_arguments)]
fn lu_panel(lu: &mut [f64], m: usize, n: usize, c0: usize, c1: usize, tol: f64, piv: &mut [usize], pc: &mut Vec<f64>) -> std::result::Result<(), usize> {
    let (mp, kb) = (m - c0, c1 - c0);
    pc.clear();
    pc.resize(mp * kb, 0.0);
    for r in 0..mp {
        for (c, &v) in lu[(c0 + r) * n + c0..(c0 + r) * n + c1].iter().enumerate() {
            pc[c * mp + r] = v;
        }
    }
    for jj in 0..kb {
        let col = &pc[jj * mp + jj..(jj + 1) * mp];
        // the largest magnitude (in lanes, so that it vectorizes), then the first row that has it; a NaN on the diagonal stays
        let mut lanes = [0.0f64; 8];
        let chunks = col.chunks_exact(8);
        let rest = chunks.remainder().iter().fold(0.0f64, |a, v| if v.abs() > a { v.abs() } else { a });
        for c in chunks {
            for (a, v) in lanes.iter_mut().zip(c) {
                *a = if v.abs() > *a { v.abs() } else { *a };
            }
        }
        let max = lanes.iter().fold(rest, |a, &v| if v > a { v } else { a });
        let (p, max) = if col[0].is_nan() { (0, f64::NAN) } else { (col.iter().position(|v| v.abs() == max).unwrap_or(0), max) };
        if max < tol {
            return Err(c0 + jj);
        }
        let p = jj + p;
        piv[c0 + jj] = c0 + p;
        if p != jj {
            for c in 0..kb {
                pc.swap(c * mp + jj, c * mp + p);
            }
        }
        let (left, right) = pc.split_at_mut((jj + 1) * mp);
        let lcol = &mut left[jj * mp + jj..];
        let pivot = lcol[0];
        if pivot != 0.0 {
            lcol[1..].iter_mut().for_each(|x| *x /= pivot);
        }
        for dst in right.chunks_exact_mut(mp) {
            let u = dst[jj];
            if u != 0.0 {
                crate::vecf64::axpy(&mut dst[jj + 1..], -u, &lcol[1..]);
            }
        }
    }
    for r in 0..mp {
        for (c, v) in lu[(c0 + r) * n + c0..(c0 + r) * n + c1].iter_mut().enumerate() {
            *v = pc[c * mp + r];
        }
    }
    Ok(())
}

/// The small case of [`lu_factor_partial`], one column at a time.
fn lu_unblocked(lu: &mut [f64], m: usize, n: usize, tol: f64, piv: &mut [usize]) -> std::result::Result<(), usize> {
    #[inline(always)]
    fn body(lu: &mut [f64], m: usize, n: usize, tol: f64, piv: &mut [usize]) -> std::result::Result<(), usize> {
        for i in 0..piv.len() {
            let mut pivot_row = i;
            let mut max_val = lu[i * n + i].abs();
            for r in (i + 1)..m {
                let v = lu[r * n + i].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = r;
                }
            }
            if max_val < tol {
                return Err(i);
            }
            piv[i] = pivot_row;
            if pivot_row != i {
                for col in 0..n {
                    lu.swap(i * n + col, pivot_row * n + col);
                }
            }
            let pivot = lu[i * n + i];
            let (head, tail) = lu.split_at_mut((i + 1) * n);
            let row_i = &head[i * n..];
            for r in (i + 1)..m {
                let row_r = &mut tail[(r - i - 1) * n..(r - i) * n];
                let factor = if pivot != 0.0 { row_r[i] / pivot } else { row_r[i] };
                row_r[i] = factor;
                if factor != 0.0 {
                    for (x, &u) in row_r[i + 1..n].iter_mut().zip(&row_i[i + 1..n]) {
                        *x -= factor * u;
                    }
                }
            }
        }
        Ok(())
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(lu: &mut [f64], m: usize, n: usize, tol: f64, piv: &mut [usize]) -> std::result::Result<(), usize> {
            body(lu, m, n, tol, piv)
        }
        // SAFETY: AVX2 support was just detected
        return unsafe { wide(lu, m, n, tol, piv) };
    }
    body(lu, m, n, tol, piv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svd_vector_gradient_is_nan_for_repeated_singular_values() {
        // identity: all singular values equal, so the U / Vt gradient is undefined; it must not look valid
        let x = Tensor::eye(3, crate::dtype::DType::F64, &crate::device::Device::Cpu).unwrap().requires_grad_(true);
        let (u, _s, _vt) = x.svd().unwrap();
        let w = Tensor::from_slice(&[0.3f64, -1.0, 0.7, 0.2, 0.9, -0.4, 1.1, 0.5, -0.8], &[3, 3]).unwrap();
        u.mul(&w).unwrap().sum().unwrap().backward().unwrap();
        assert!(x.grad().unwrap().to_vec::<f64>().unwrap().iter().any(|v| !v.is_finite()));
    }

    #[test]
    fn svd_singular_vectors_are_differentiable() {
        // sign-invariant function of U, S, V^T: U sqrt(S) V^T; check the gradient by central differences (tall and wide)
        for (rows, cols) in [(5usize, 3usize), (3, 5)] {
            let a: Vec<f64> = (0..rows * cols).map(|k| (0.83 * k as f64 + 0.3).sin() + if k / cols == k % cols { 2.0 } else { 0.0 }).collect();
            let w: Vec<f64> = (0..rows * cols).map(|k| (1.3 * k as f64).cos()).collect();
            let wt = Tensor::from_slice(&w, &[rows, cols]).unwrap();
            let f = |t: &Tensor| {
                let (u, s, vt) = t.svd().unwrap();
                let sq = s.sqrt().unwrap().reshape(&[1, rows.min(cols)]).unwrap();
                u.mul(&sq).unwrap().matmul(&vt).unwrap().mul(&wt).unwrap().sum().unwrap()
            };
            let x = Tensor::from_slice(&a, &[rows, cols]).unwrap().requires_grad_(true);
            f(&x).backward().unwrap();
            let got = x.grad().unwrap().to_vec::<f64>().unwrap();
            for i in 0..a.len() {
                let (mut hi, mut lo) = (a.clone(), a.clone());
                hi[i] += 1e-6;
                lo[i] -= 1e-6;
                let at = |v: &[f64]| f(&Tensor::from_slice(v, &[rows, cols]).unwrap()).to_vec::<f64>().unwrap()[0];
                let num = (at(&hi) - at(&lo)) / 2e-6;
                assert!((got[i] - num).abs() < 1e-5, "{rows}x{cols} element {i}: {} vs {num}", got[i]);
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
    fn norm_p_matches_hand_values() {
        let x = Tensor::from_slice(&[3.0, 4.0], &[2]).unwrap();
        assert_eq!(
            x.norm_p(0.0, &[0], false).unwrap().item::<f64>().unwrap(),
            2.0
        );
        assert_eq!(
            x.norm_p(1.0, &[0], false).unwrap().item::<f64>().unwrap(),
            7.0
        );
        assert_eq!(
            x.norm_p(2.0, &[0], false).unwrap().item::<f64>().unwrap(),
            5.0
        );
        let linf = x
            .norm_p(f64::INFINITY, &[0], false)
            .unwrap()
            .item::<f64>()
            .unwrap();
        assert_eq!(linf, 4.0);
        // the norm of a zero vector is exactly 0
        let z = Tensor::from_slice(&[0.0, 0.0], &[2]).unwrap();
        assert_eq!(
            z.norm_p(2.0, &[0], false).unwrap().item::<f64>().unwrap(),
            0.0
        );
        assert!(x.norm_p(f64::NAN, &[0], false).is_err());
    }

    #[test]
    fn cdist_matches_hand_values() {
        let a = Tensor::from_slice(&[0.0, 0.0], &[1, 2]).unwrap();
        let b = Tensor::from_slice(&[3.0, 4.0], &[1, 2]).unwrap();
        let d = a.cdist(&b).unwrap().to_vec::<f64>().unwrap();
        assert_close(&d, &[5.0], 1e-9, "3-4-5");
        // identical points have exact distance 0.0 (matching cdist)
        let d0 = a.cdist(&a).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(d0[0], 0.0, "identical points: {}", d0[0]);
    }

    #[test]
    fn cholesky_roundtrip_and_rejects_non_spd() {
        // A = [[4,2],[2,3]] -> L = [[2,0],[1,sqrt(2)]]
        let a = Tensor::from_slice(&[4.0, 2.0, 2.0, 3.0], &[2, 2]).unwrap();
        let l = a.cholesky().unwrap();
        let got = l.to_vec::<f64>().unwrap();
        assert_close(&got, &[2.0, 0.0, 1.0, 2.0f64.sqrt()], 1e-12, "cholesky");
        let back = l.matmul(&l.t().unwrap()).unwrap().to_vec::<f64>().unwrap();
        assert_close(&back, &[4.0, 2.0, 2.0, 3.0], 1e-12, "L L^T");
        // not positive definite -> error, not NaN
        let bad = Tensor::from_slice(&[1.0, 2.0, 2.0, 1.0], &[2, 2]).unwrap();
        assert!(bad.cholesky().is_err());
        let nonsq = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        assert!(nonsq.cholesky().is_err());
    }

    #[test]
    fn triangular_solve_matches_hand_values_and_rejects_singular() {
        // L = [[2,0],[1,3]], B = [4,11] -> X = [2,3]
        let l = Tensor::from_slice(&[2.0, 0.0, 1.0, 3.0], &[2, 2]).unwrap();
        let b = Tensor::from_slice(&[4.0, 11.0], &[2, 1]).unwrap();
        let x = l
            .triangular_solve(&b, true, false)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&x, &[2.0, 3.0], 1e-12, "forward substitution");
        // transposed path solves U^T X = B with U upper
        let u = Tensor::from_slice(&[2.0, 1.0, 0.0, 3.0], &[2, 2]).unwrap();
        let x2 = u
            .triangular_solve(&b, false, true)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&x2, &[2.0, 3.0], 1e-12, "transposed");
        // zero diagonal -> error
        let s = Tensor::from_slice(&[0.0, 0.0, 1.0, 3.0], &[2, 2]).unwrap();
        assert!(s.triangular_solve(&b, true, false).is_err());
    }

    #[test]
    fn solve_and_inv_match_hand_values_and_reject_singular() {
        // A = [[3,1],[1,2]], B = [9,8] -> X = [2,3]
        let a = Tensor::from_slice(&[3.0, 1.0, 1.0, 2.0], &[2, 2]).unwrap();
        let b = Tensor::from_slice(&[9.0, 8.0], &[2, 1]).unwrap();
        let x = a.solve(&b).unwrap().to_vec::<f64>().unwrap();
        assert_close(&x, &[2.0, 3.0], 1e-12, "solve");
        // A^-1 = (1/5)[[2,-1],[-1,3]]
        let inv = a.inv().unwrap().to_vec::<f64>().unwrap();
        assert_close(&inv, &[0.4, -0.2, -0.2, 0.6], 1e-12, "inv");
        let eye = a
            .matmul(&a.inv().unwrap())
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&eye, &[1.0, 0.0, 0.0, 1.0], 1e-12, "A A^-1");
        // singular -> error, not NaN
        let s = Tensor::from_slice(&[1.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
        assert!(s.solve(&b).is_err());
        assert!(s.inv().is_err());
    }

    #[test]
    fn slogdet_and_det_match_hand_values_and_singular() {
        // det [[3,1],[1,2]] = 5
        let a = Tensor::from_slice(&[3.0, 1.0, 1.0, 2.0], &[2, 2]).unwrap();
        let (sign, ld) = a.slogdet().unwrap();
        assert_eq!(sign.item::<f64>().unwrap(), 1.0);
        assert!((ld.item::<f64>().unwrap() - 5.0f64.ln()).abs() <= 1e-12);
        assert!((a.det().unwrap().item::<f64>().unwrap() - 5.0).abs() <= 1e-12);
        // negative determinant: [[0,1],[1,0]] -> -1
        let f = Tensor::from_slice(&[0.0, 1.0, 1.0, 0.0], &[2, 2]).unwrap();
        let (s2, ld2) = f.slogdet().unwrap();
        assert_eq!(s2.item::<f64>().unwrap(), -1.0);
        assert!(ld2.item::<f64>().unwrap().abs() <= 1e-12);
        // singular -> (0, -inf) and det 0
        let s = Tensor::from_slice(&[1.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
        let (s0, ld0) = s.slogdet().unwrap();
        assert_eq!(s0.item::<f64>().unwrap(), 0.0);
        assert_eq!(ld0.item::<f64>().unwrap(), f64::NEG_INFINITY);
        assert_eq!(s.det().unwrap().item::<f64>().unwrap(), 0.0);
        // ...and its gradient is the cofactor matrix [[4, -2], [-2, 1]] (it used to fail with "singular matrix")
        let sg = Tensor::from_slice(&[1.0, 2.0, 2.0, 4.0], &[2, 2])
            .unwrap()
            .requires_grad_(true);
        sg.det().unwrap().backward().unwrap();
        assert_eq!(sg.grad().unwrap().to_vec::<f64>().unwrap(), vec![4.0, -2.0, -2.0, 1.0]);
    }

    #[test]
    fn qr_reconstructs_and_orthogonalizes_full_rank() {
        // A = [[12,-51,4],[6,167,-68],[-4,24,-41]] (classic MGS example)
        let a = Tensor::from_slice(
            &[12.0, -51.0, 4.0, 6.0, 167.0, -68.0, -4.0, 24.0, -41.0],
            &[3, 3],
        )
        .unwrap();
        let (q, r) = a.qr().unwrap();
        let qtq = q.t().unwrap().matmul(&q).unwrap().to_vec::<f64>().unwrap();
        assert_close(
            &qtq,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            1e-9,
            "Q orthonormal",
        );
        let back = q.matmul(&r).unwrap().to_vec::<f64>().unwrap();
        assert_close(
            &back,
            &[12.0, -51.0, 4.0, 6.0, 167.0, -68.0, -4.0, 24.0, -41.0],
            1e-9,
            "Q R = A",
        );
        let rv = r.to_vec::<f64>().unwrap();
        assert!(
            rv[3] == 0.0 && rv[6] == 0.0 && rv[7] == 0.0,
            "R upper: {rv:?}"
        );
        // wide matrices are refused (reduced mode needs m >= n)
        let wide = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        assert!(wide.qr().is_err());
        // rank-deficient input still yields orthonormal Q with reconstruction
        let dep = Tensor::from_slice(&[1.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
        let (qd, rd) = dep.qr().unwrap();
        let qtq_d = qd
            .t()
            .unwrap()
            .matmul(&qd)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(
            &qtq_d,
            &[1.0, 0.0, 0.0, 1.0],
            1e-12,
            "deficient Q orthonormal",
        );
        let back_d = qd.matmul(&rd).unwrap().to_vec::<f64>().unwrap();
        assert_close(&back_d, &[1.0, 2.0, 2.0, 4.0], 1e-9, "deficient Q R = A");
        // ...with a ~0 R diagonal entry marking the dependent column
        let rdv = rd.to_vec::<f64>().unwrap();
        assert!(rdv[3].abs() <= 1e-9, "R[1,1] ~ 0: {rdv:?}");
        // NaN propagates instead of erroring
        let nan = Tensor::from_slice(&[f64::NAN, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let (qn, rn) = nan.qr().unwrap();
        let has_nan = qn
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .chain(rn.to_vec::<f64>().unwrap())
            .any(|v| v.is_nan());
        assert!(has_nan, "qr propagates NaN");
    }

    #[test]
    fn eigh_returns_sorted_spectrum_with_orthonormal_vectors() {
        // [[2,1],[1,2]] has eigenvalues 1, 3
        let a = Tensor::from_slice(&[2.0, 1.0, 1.0, 2.0], &[2, 2]).unwrap();
        let (vals, vecs) = a.eigh().unwrap();
        assert_close(
            &vals.to_vec::<f64>().unwrap(),
            &[1.0, 3.0],
            1e-12,
            "ascending",
        );
        let vtv = vecs
            .t()
            .unwrap()
            .matmul(&vecs)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&vtv, &[1.0, 0.0, 0.0, 1.0], 1e-12, "orthonormal");
        // A = V diag V^T (sign-proof reconstruction)
        let d = Tensor::from_slice(&[1.0, 0.0, 0.0, 3.0], &[2, 2]).unwrap();
        let back = vecs
            .matmul(&d)
            .unwrap()
            .matmul(&vecs.t().unwrap())
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&back, &[2.0, 1.0, 1.0, 2.0], 1e-9, "spectral");
        // NaN eigenvalues sort last (deterministic)
        let n = Tensor::from_slice(&[f64::NAN, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let (nv, _) = n.eigh().unwrap();
        let got = nv.to_vec::<f64>().unwrap();
        assert_eq!(got[0], 1.0);
        assert!(got[1].is_nan(), "NaN sorts last: {got:?}");
    }

    #[test]
    fn svd_reconstructs_with_descending_singular_values() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let (u, s, vt) = a.svd().unwrap();
        let sv = s.to_vec::<f64>().unwrap();
        assert!(sv[0] >= sv[1] && sv[1] > 0.0, "descending positive: {sv:?}");
        let d = Tensor::from_slice(&[sv[0], 0.0, 0.0, sv[1]], &[2, 2]).unwrap();
        let back = u
            .matmul(&d)
            .unwrap()
            .matmul(&vt)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&back, &[1.0, 2.0, 3.0, 4.0], 1e-8, "U S Vt");
        // tall (m > n) and wide (m < n) shapes
        let tall = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
        let (ut, st, vtt) = tall.svd().unwrap();
        assert_eq!(ut.shape(), &[3, 2]);
        assert_eq!(st.shape(), &[2]);
        assert_eq!(vtt.shape(), &[2, 2]);
        let wide = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let (uw, sw, vtw) = wide.svd().unwrap();
        assert_eq!(uw.shape(), &[2, 2]);
        assert_eq!(sw.shape(), &[2]);
        assert_eq!(vtw.shape(), &[2, 3]);
        // NaN propagates into S (never silenced to 0)
        let n = Tensor::from_slice(&[f64::NAN, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let (_, sn, _) = n.svd().unwrap();
        assert!(
            sn.to_vec::<f64>().unwrap().iter().any(|v| v.is_nan()),
            "S keeps NaN"
        );
    }

    #[test]
    fn pinv_satisfies_moore_penrose_and_propagates_nan() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let p = a.pinv(1e-6).unwrap();
        let back = a
            .matmul(&p)
            .unwrap()
            .matmul(&a)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&back, &[1.0, 2.0, 3.0, 4.0], 1e-6, "A pinv A");
        // rank-deficient: pinv still satisfies A pinv A = A
        let r = Tensor::from_slice(&[1.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
        let pr = r.pinv(1e-6).unwrap();
        let back2 = r
            .matmul(&pr)
            .unwrap()
            .matmul(&r)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert_close(&back2, &[1.0, 2.0, 2.0, 4.0], 1e-6, "rank-deficient");
        // NaN propagates (never silenced to zeros)
        let n = Tensor::from_slice(&[f64::NAN, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let pn = n.pinv(1e-6).unwrap().to_vec::<f64>().unwrap();
        assert!(pn.iter().any(|v| v.is_nan()), "pinv keeps NaN: {pn:?}");
    }

    #[test]
    fn matrix_exp_power_kron_and_cond_match_hand_values() {
        // exp(0) = I; exp of nilpotent [[0,1],[0,0]] = I + A
        let z = Tensor::from_slice(&[0.0, 0.0, 0.0, 0.0], &[2, 2]).unwrap();
        let e0 = z.matrix_exp().unwrap().to_vec::<f64>().unwrap();
        assert_close(&e0, &[1.0, 0.0, 0.0, 1.0], 1e-12, "exp(0)");
        let n = Tensor::from_slice(&[0.0, 1.0, 0.0, 0.0], &[2, 2]).unwrap();
        let en = n.matrix_exp().unwrap().to_vec::<f64>().unwrap();
        assert_close(&en, &[1.0, 1.0, 0.0, 1.0], 1e-12, "exp(nilpotent)");
        // powers of diag([1,2]): ^3 = diag([1,8]), ^0 = I, ^-1 inverts
        let d = Tensor::from_slice(&[1.0, 0.0, 0.0, 2.0], &[2, 2]).unwrap();
        let p3 = d.matrix_power(3).unwrap().to_vec::<f64>().unwrap();
        assert_close(&p3, &[1.0, 0.0, 0.0, 8.0], 0.0, "pow3");
        let p0 = d.matrix_power(0).unwrap().to_vec::<f64>().unwrap();
        assert_close(&p0, &[1.0, 0.0, 0.0, 1.0], 0.0, "pow0");
        let pm1 = d.matrix_power(-1).unwrap().to_vec::<f64>().unwrap();
        assert_close(&pm1, &[1.0, 0.0, 0.0, 0.5], 1e-12, "pow-1");
        // kron([[1,2],[3,4]], [[0,5],[6,7]]) hand value
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Tensor::from_slice(&[0.0, 5.0, 6.0, 7.0], &[2, 2]).unwrap();
        let k = a.kron(&b).unwrap().to_vec::<f64>().unwrap();
        assert_close(
            &k,
            &[
                0.0, 5.0, 0.0, 10.0, 6.0, 7.0, 12.0, 14.0, 0.0, 15.0, 0.0, 20.0, 18.0, 21.0, 24.0,
                28.0,
            ],
            1e-12,
            "kron",
        );
        // cond(diag([2,1])) = 2
        let c = Tensor::from_slice(&[2.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        assert!((c.cond().unwrap().item::<f64>().unwrap() - 2.0).abs() <= 1e-9);
    }

    #[test]
    fn matrix_rank_counts_above_threshold_and_lstsq_solves() {
        let d = Tensor::from_slice(&[1.0, 0.0, 0.0, 0.0], &[2, 2]).unwrap();
        assert_eq!(d.matrix_rank(0.5).unwrap(), 1);
        let z = Tensor::from_slice(&[0.0, 0.0, 0.0, 0.0], &[2, 2]).unwrap();
        assert_eq!(z.matrix_rank(0.0).unwrap(), 0);
        // min-norm least squares: [[1],[1]] x = [2,4] -> x = 3
        let a = Tensor::from_slice(&[1.0, 1.0], &[2, 1]).unwrap();
        let b = Tensor::from_slice(&[2.0, 4.0], &[2]).unwrap();
        let x = a.lstsq(&b, 1e-6).unwrap().to_vec::<f64>().unwrap();
        assert_close(&x, &[3.0], 1e-9, "lstsq");
    }

    /// The Giles (2008) QR backward must match central differences on both
    /// the Q and R branches.
    #[test]
    fn qr_backward_matches_finite_differences() {
        // tall full-rank input keeps every R diagonal safely from zero
        let base = vec![1.0, 2.0, 3.0, 4.0, 5.0, 7.0];
        for branch in 0..2 {
            let x = Tensor::from_slice(&base, &[3, 2])
                .unwrap()
                .requires_grad_(true);
            let (q, r) = x.qr().unwrap();
            let loss = if branch == 0 {
                q.sum().unwrap()
            } else {
                r.sum().unwrap()
            };
            loss.backward().unwrap();
            let analytic = x.grad().unwrap().to_vec::<f64>().unwrap();
            let e = 1e-6;
            for i in 0..base.len() {
                let mut up = base.clone();
                up[i] += e;
                let mut dn = base.clone();
                dn[i] -= e;
                let lp = Tensor::from_slice(&up, &[3, 2]).unwrap().qr().unwrap();
                let lm = Tensor::from_slice(&dn, &[3, 2]).unwrap().qr().unwrap();
                let lpv = if branch == 0 {
                    lp.0.sum().unwrap()
                } else {
                    lp.1.sum().unwrap()
                };
                let lmv = if branch == 0 {
                    lm.0.sum().unwrap()
                } else {
                    lm.1.sum().unwrap()
                };
                let numeric = (lpv.item::<f64>().unwrap() - lmv.item::<f64>().unwrap()) / (2.0 * e);
                assert!(
                    (analytic[i] - numeric).abs() <= 1e-4,
                    "branch {branch} element {i}: {} vs {numeric}",
                    analytic[i]
                );
            }
        }
    }

    #[test]
    fn advanced_linalg_values_match_reference() {
        // pinv + lstsq on a 3x2 full-rank factor (the reference library float64, rcond=1e-7)
        let a = Tensor::from_slice(&[2.0, 1.0, 0.5, 3.0, -1.0, 1.5], &[3, 2]).unwrap();
        assert_close(
            &a.pinv(1e-7).unwrap().to_vec::<f64>().unwrap(),
            &[
                0.3730569948186528,
                0.0020725388601036746,
                -0.25284974093264245,
                0.020725388601036288,
                0.2445595854922279,
                0.16373056994818652,
            ],
            1e-9,
            "pinv",
        );
        let b1 = Tensor::from_slice(&[4.0, 2.5, 1.0], &[3]).unwrap();
        assert_close(
            &a.lstsq(&b1, 1e-7).unwrap().to_vec::<f64>().unwrap(),
            &[1.2445595854922282, 0.8580310880829013],
            1e-9,
            "lstsq1",
        );
        // rank-deficient pinv respects rcond (reference-verified)
        let rd =
            Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3]).unwrap();
        assert_close(
            &rd.pinv(1e-7).unwrap().to_vec::<f64>().unwrap(),
            &[
                -0.6388888888888886,
                -0.16666666666666594,
                0.305555555555555,
                -0.05555555555555532,
                1.3877787807814457e-16,
                0.05555555555555542,
                0.5277777777777773,
                0.166666666666666,
                -0.19444444444444384,
            ],
            1e-9,
            "pinv-def",
        );
        // matrix_exp: 10th-order Taylor + scaling/squaring (reference-verified)
        let s = Tensor::from_slice(&[0.2, 0.1, -0.1, 0.3], &[2, 2]).unwrap();
        assert_close(
            &s.matrix_exp().unwrap().to_vec::<f64>().unwrap(),
            &[
                1.2150922807226585,
                0.12824209866963274,
                -0.12824209866963274,
                1.3433343793922912,
            ],
            1e-9,
            "exp-small",
        );
        let big = Tensor::from_slice(
            &[
                0.8066936952585986,
                1.6760526659953197,
                -1.4385151569387185,
                -0.8066870498643491,
                -1.1932707252302546,
                0.3640729701226111,
                -1.7133491865927486,
                2.201208341806854,
                -2.1423747262182946,
            ],
            &[3, 3],
        )
        .unwrap();
        assert_close(
            &big.matrix_exp().unwrap().to_vec::<f64>().unwrap(),
            &[
                2.9116376562532484,
                1.0437118010042326,
                -1.119669455809908,
                -1.1502064858841625,
                0.024785508799804505,
                0.4603592927160276,
                -2.0884330556575303,
                -0.1991664969561021,
                0.888452390492152,
            ],
            1e-9,
            "exp-big",
        );
        // matrix_power incl. p=0 identity (reference-verified)
        assert_close(
            &s.matrix_power(0).unwrap().to_vec::<f64>().unwrap(),
            &[1.0, 0.0, 0.0, 1.0],
            0.0,
            "pow0",
        );
        assert_close(
            &s.matrix_power(3).unwrap().to_vec::<f64>().unwrap(),
            &[0.001, 0.018, -0.018, 0.019],
            1e-12,
            "pow3",
        );
        // cond + rank (explicit tol; the reference library's *default* tol scales by eps while
        // oxideon's tol<=0 fallback scales by 1e-6: deliberate, documented)
        assert!((a.cond().unwrap().item::<f64>().unwrap() - 1.6457563846065935).abs() <= 1e-9);
        assert!((s.cond().unwrap().item::<f64>().unwrap() - 1.4560832005096074).abs() <= 1e-9);
        assert_eq!(rd.matrix_rank(1e-6).unwrap(), 2);
        assert_eq!(a.matrix_rank(1e-6).unwrap(), 2);
        // kron 1D + 2D (reference-verified)
        let k1 = Tensor::from_slice(&[1.0, 2.0], &[2]).unwrap();
        let k2 = Tensor::from_slice(&[3.0, 4.0, 5.0], &[3]).unwrap();
        assert_close(
            &k1.kron(&k2).unwrap().to_vec::<f64>().unwrap(),
            &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
            0.0,
            "kron1",
        );
        let e2 = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        assert_close(
            &e2.kron(&s).unwrap().to_vec::<f64>().unwrap(),
            &[
                0.2, 0.1, 0.0, 0.0, -0.1, 0.3, 0.0, 0.0, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0, -0.1, 0.3,
            ],
            1e-12,
            "kron2",
        );
        // cdist general case (reference-verified)
        let c1 = Tensor::from_slice(
            &[
                0.12270123916331216,
                -0.5663174751548546,
                0.37311463418249957,
                -0.8919953148065625,
                -1.509107744632202,
                0.3703935333738153,
                1.4565026067903366,
                0.9398099079535257,
                0.7748488177844168,
                0.19186942747902466,
                1.2637947253235853,
                -1.29043510317847,
            ],
            &[4, 3],
        )
        .unwrap();
        let c2 = Tensor::from_slice(
            &[
                -0.7911026902762878,
                -0.020879472995974358,
                -0.7184800423600348,
                0.5186367489510352,
                -1.3125219619835629,
                0.19199507185683629,
                0.5427713494727768,
                -2.2187793699300005,
                0.2589845413662202,
                -1.029702181843019,
                -0.5007584123764369,
                0.27336773842007633,
                -0.9180999735255815,
                -0.040421087473651175,
                0.28811682688855406,
            ],
            &[5, 3],
        )
        .unwrap();
        assert_close(
            &c1.cdist(&c2).unwrap().to_vec::<f64>().unwrap(),
            &[
                1.5245062064531991,
                0.8639388635379239,
                1.7088343656848441,
                1.158568547248595,
                1.1692128985585084,
                1.8467940800515312,
                1.4353936046646656,
                1.604556374883796,
                1.0223236092236394,
                1.4712210597161997,
                2.8643820873988526,
                2.5084476691325976,
                3.328318943347283,
                2.916836404312409,
                2.614669816592646,
                1.715737325964609,
                2.9902815552276145,
                3.827813438856606,
                2.6554405095690488,
                2.329127981334475,
            ],
            1e-9,
            "cdist",
        );
        // slogdet/det with negative determinant (reference-verified)
        let n = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let (sign, logdet) = n.slogdet().unwrap();
        assert_eq!(sign.item::<f64>().unwrap(), -1.0);
        assert!((logdet.item::<f64>().unwrap() - std::f64::consts::LN_2).abs() <= 1e-12);
        assert!((n.det().unwrap().item::<f64>().unwrap() - -2.0).abs() <= 1e-12);
    }
}
