//! More numerical building blocks:
//! - [`morphology`]: grayscale dilation / erosion of `[N, C, H, W]` images with an additive structuring element
//!   (differentiable, built from padding + `unfold2d` + max / min);
//! - [`multiscale_ssim`]: multi-scale structural similarity (contrast-structure terms over a 2x pyramid);
//! - [`solve_tridiagonal`]: batched tridiagonal systems with partial pivoting (LAPACK `gtsv` scheme), many
//!   right-hand sides at once;
//! - [`matrix_sqrt`]: principal square root of a general square matrix by the Denman-Beavers iteration
//!   (differentiable through the iteration);
//! - [`householder_qr`] / [`apply_householder`]: QR in compact form (reflectors below the diagonal of `R`, plus
//!   their scales) and products with `Q` / `Q^T` from either side without forming `Q`.

use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// Grayscale morphology of `x [N, C, H, W]` with the additive structuring element `structure [kh, kw]`:
/// dilation `max_{i,j} x[h+i-ph, w+j-pw] + s[i,j]`, erosion `min_{i,j} x[h+i-ph, w+j-pw] - s[i,j]`.
/// `same = true` pads so the output keeps `H x W` (padding never wins: it is -inf / +inf), otherwise only full
/// windows are used. `stride` steps the window.
pub fn morphology(x: &Tensor, structure: &Tensor, dilate: bool, stride: (usize, usize), same: bool) -> Result<Tensor> {
    if x.ndim() != 4 || structure.ndim() != 2 {
        return Err(Error::Msg(format!("morphology: needs x [N, C, H, W] and structure [kh, kw], got {:?} and {:?}", x.shape(), structure.shape())));
    }
    if stride.0 == 0 || stride.1 == 0 {
        return Err(Error::Msg("morphology: stride must be positive".into()));
    }
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (kh, kw) = (structure.shape()[0], structure.shape()[1]);
    let fill = if dilate { f64::NEG_INFINITY } else { f64::INFINITY };
    let xp = if same {
        let (pt, pl) = ((kh - 1) / 2, (kw - 1) / 2);
        x.pad(&[(0, 0), (0, 0), (pt, kh - 1 - pt), (pl, kw - 1 - pl)], fill)?
    } else {
        if h < kh || w < kw {
            return Err(Error::Msg(format!("morphology: {h}x{w} image is smaller than the {kh}x{kw} structuring element")));
        }
        x.clone()
    };
    let (hp, wp) = (xp.shape()[2], xp.shape()[3]);
    let (oh, ow) = ((hp - kh) / stride.0 + 1, (wp - kw) / stride.1 + 1);
    let cols = xp.unfold2d((kh, kw), stride, (0, 0), (1, 1))?.reshape(&[n, c, kh * kw, oh * ow])?;
    let s = structure.to_dtype(x.dtype())?.reshape(&[1, 1, kh * kw, 1])?;
    let r = if dilate { cols.add(&s)?.max_axis(2, false)? } else { cols.sub(&s)?.min_axis(2, false)? };
    r.reshape(&[n, c, oh, ow])
}

/// Multi-scale SSIM of `a`, `b` (`[N, C, H, W]`): `prod_{j<M} cs_j^{w_j} * ssim_M^{w_M}` over `M = weights.len()`
/// scales, halving the resolution (2x2 mean) between scales. Negative contrast-structure terms are clamped to 0.
/// Returns `[N]`. The smallest scale must still be at least `window` pixels on each side.
#[allow(clippy::too_many_arguments)]
pub fn multiscale_ssim(a: &Tensor, b: &Tensor, max_val: f64, weights: &[f64], window: usize, sigma: f64, k1: f64, k2: f64) -> Result<Tensor> {
    if a.ndim() != 4 || a.shape() != b.shape() {
        return Err(Error::Msg(format!("multiscale_ssim: needs two equal [N, C, H, W] shapes, got {:?} and {:?}", a.shape(), b.shape())));
    }
    if weights.is_empty() {
        return Err(Error::Msg("multiscale_ssim: needs at least one scale weight".into()));
    }
    let need = window << (weights.len() - 1);
    if a.shape()[2] < need || a.shape()[3] < need {
        return Err(Error::Msg(format!(
            "multiscale_ssim: {} scales with a {window}-pixel window need images of at least {need}x{need}, got {}x{}",
            weights.len(),
            a.shape()[2],
            a.shape()[3]
        )));
    }
    let (mut x, mut y) = (a.clone(), b.clone());
    let mut out: Option<Tensor> = None;
    for (j, &wj) in weights.iter().enumerate() {
        let (s, cs) = crate::image_ops::ssim_parts(&x, &y, max_val, window, sigma, k1, k2)?;
        let last = j + 1 == weights.len();
        let term = if last { s.relu()?.powf(wj)? } else { cs.relu()?.powf(wj)? };
        out = Some(match out {
            None => term,
            Some(o) => o.mul(&term)?,
        });
        if !last {
            x = x.avg_pool2d((2, 2), (2, 2), (0, 0))?;
            y = y.avg_pool2d((2, 2), (2, 2), (0, 0))?;
        }
    }
    Ok(out.expect("at least one scale"))
}

/// Solves one tridiagonal system in place (LAPACK `gtsv` with partial pivoting). `sub`, `sup` have `n - 1`
/// entries, `diag` `n`; `b` is `n x k` row-major and receives the solution.
fn gtsv(sub: &mut [f64], diag: &mut [f64], sup: &mut [f64], b: &mut [f64], n: usize, k: usize) -> Result<()> {
    let singular = || Error::Msg("solve_tridiagonal: the matrix is singular".into());
    let mut second = vec![0.0; n.saturating_sub(2)]; // fill-in on the second superdiagonal from row swaps
    for i in 0..n.saturating_sub(1) {
        if diag[i].abs() >= sub[i].abs() {
            if diag[i] == 0.0 {
                return Err(singular());
            }
            let f = sub[i] / diag[i];
            diag[i + 1] -= f * sup[i];
            for j in 0..k {
                b[(i + 1) * k + j] -= f * b[i * k + j];
            }
        } else {
            let f = diag[i] / sub[i];
            diag[i] = sub[i];
            let t = diag[i + 1];
            diag[i + 1] = sup[i] - f * t;
            if i + 2 < n {
                second[i] = sup[i + 1];
                sup[i + 1] *= -f;
            }
            sup[i] = t;
            for j in 0..k {
                let t = b[i * k + j];
                b[i * k + j] = b[(i + 1) * k + j];
                b[(i + 1) * k + j] = t - f * b[(i + 1) * k + j];
            }
        }
    }
    if diag[n - 1] == 0.0 {
        return Err(singular());
    }
    for j in 0..k {
        b[(n - 1) * k + j] /= diag[n - 1];
        if n > 1 {
            b[(n - 2) * k + j] = (b[(n - 2) * k + j] - sup[n - 2] * b[(n - 1) * k + j]) / diag[n - 2];
        }
        for i in (0..n.saturating_sub(2)).rev() {
            b[i * k + j] = (b[i * k + j] - sup[i] * b[(i + 1) * k + j] - second[i] * b[(i + 2) * k + j]) / diag[i];
        }
    }
    Ok(())
}

/// Solves `A x = rhs` for tridiagonal `A` given its sub-diagonal `sub [..., n-1]`, diagonal `diag [..., n]` and
/// super-diagonal `sup [..., n-1]`; `rhs` is `[..., n, k]` (batch dims broadcast-free: all must match).
/// Computed in f64, returned in the dtype of `rhs`.
pub fn solve_tridiagonal(sub: &Tensor, diag: &Tensor, sup: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    let d = diag.shape();
    if d.is_empty() || rhs.ndim() != d.len() + 1 {
        return Err(Error::Msg(format!("solve_tridiagonal: needs diag [..., n] and rhs [..., n, k], got {:?} and {:?}", d, rhs.shape())));
    }
    let n = d[d.len() - 1];
    let batch = &d[..d.len() - 1];
    let mut off = batch.to_vec();
    off.push(n.saturating_sub(1));
    if n == 0 || sub.shape() != off.as_slice() || sup.shape() != off.as_slice() || &rhs.shape()[..d.len()] != d {
        return Err(Error::Msg(format!(
            "solve_tridiagonal: shapes do not fit: sub {:?}, diag {:?}, sup {:?}, rhs {:?}",
            sub.shape(),
            d,
            sup.shape(),
            rhs.shape()
        )));
    }
    let k = rhs.shape()[rhs.ndim() - 1];
    let (mut lo, mut di, mut up, mut b) = (sub.to_vec::<f64>()?, diag.to_vec::<f64>()?, sup.to_vec::<f64>()?, rhs.to_vec::<f64>()?);
    let m = n - 1;
    for s in 0..batch.iter().product::<usize>() {
        gtsv(&mut lo[s * m..(s + 1) * m], &mut di[s * n..(s + 1) * n], &mut up[s * m..(s + 1) * m], &mut b[s * n * k..(s + 1) * n * k], n, k)?;
    }
    Tensor::from_slice_on(&b, rhs.shape(), &rhs.device())?.to_dtype(rhs.dtype())
}

/// Principal square root of `a [..., n, n]` by the Denman-Beavers iteration `Y <- (Y + Z^-1) / 2`,
/// `Z <- (Z + Y^-1) / 2` (`Y -> sqrt(A)`, `Z -> sqrt(A)^-1`), stopping when the relative change drops below
/// `tol` or after `max_iter` steps. Needs a matrix without eigenvalues on the closed negative real axis.
/// Differentiable (gradients flow through the iterations).
pub fn matrix_sqrt(a: &Tensor, max_iter: usize, tol: f64) -> Result<Tensor> {
    let s = a.shape();
    if s.len() < 2 || s[s.len() - 1] != s[s.len() - 2] {
        return Err(Error::Msg(format!("matrix_sqrt: needs square matrices [..., n, n], got {s:?}")));
    }
    let n = s[s.len() - 1];
    let eye = Tensor::eye(n, a.dtype(), &a.device())?.broadcast_to(s)?;
    let (mut y, mut z) = (a.clone(), eye);
    for _ in 0..max_iter.max(1) {
        let yn = y.add(&z.inv()?)?.mul_scalar(0.5)?;
        let zn = z.add(&y.inv()?)?.mul_scalar(0.5)?;
        let diff: f64 = yn.sub(&y)?.square()?.sum()?.to_vec::<f64>()?[0].sqrt();
        let norm: f64 = yn.square()?.sum()?.to_vec::<f64>()?[0].sqrt();
        y = yn;
        z = zn;
        if !diff.is_finite() || !norm.is_finite() {
            return Err(Error::Msg("matrix_sqrt: the iteration diverged (eigenvalues on the negative real axis?)".into()));
        }
        if diff <= tol * norm.max(f64::MIN_POSITIVE) {
            break;
        }
    }
    Ok(y)
}

/// QR in compact form for `a [..., m, n]`: returns `(packed, tau)` where the upper triangle of `packed` is `R` and
/// column `j` below the diagonal holds the reflector `v_j` (with an implicit leading 1); `Q = H_0 H_1 ... H_{k-1}`,
/// `H_j = I - tau_j v_j v_j^T`, `k = min(m, n)`. Computed in f64, returned in the input dtype.
pub fn householder_qr(a: &Tensor) -> Result<(Tensor, Tensor)> {
    let s = a.shape();
    if s.len() < 2 {
        return Err(Error::Msg(format!("householder_qr: needs matrices [..., m, n], got {s:?}")));
    }
    let (m, n) = (s[s.len() - 2], s[s.len() - 1]);
    let kk = m.min(n);
    let batch: usize = s[..s.len() - 2].iter().product();
    let mut data = a.contiguous()?.to_vec::<f64>()?;
    let mut taus = vec![0.0; batch * kk];
    for bi in 0..batch {
        let mat = &mut data[bi * m * n..(bi + 1) * m * n];
        for j in 0..kk {
            let alpha = mat[j * n + j];
            let xnorm = ((j + 1)..m).map(|i| mat[i * n + j] * mat[i * n + j]).sum::<f64>().sqrt();
            if xnorm == 0.0 {
                continue; // H_j = I, tau_j = 0
            }
            let beta = -alpha.signum() * alpha.hypot(xnorm);
            let beta = if alpha == 0.0 { -alpha.hypot(xnorm) } else { beta };
            let tau = (beta - alpha) / beta;
            let scale = 1.0 / (alpha - beta);
            for i in (j + 1)..m {
                mat[i * n + j] *= scale;
            }
            mat[j * n + j] = beta;
            taus[bi * kk + j] = tau;
            for c in (j + 1)..n {
                let mut w = mat[j * n + c];
                for i in (j + 1)..m {
                    w += mat[i * n + j] * mat[i * n + c];
                }
                w *= tau;
                mat[j * n + c] -= w;
                for i in (j + 1)..m {
                    mat[i * n + c] -= w * mat[i * n + j];
                }
            }
        }
    }
    let mut ts = s[..s.len() - 2].to_vec();
    ts.push(kk);
    let dev = a.device();
    Ok((
        Tensor::from_slice_on(&data, s, &dev)?.to_dtype(a.dtype())?,
        Tensor::from_slice_on(&taus, &ts, &dev)?.to_dtype(a.dtype())?,
    ))
}

/// Multiplies `c` by the `Q` of [`householder_qr`] without forming it: `Q c` (`left`, not `transpose`), `Q^T c`,
/// `c Q` or `c Q^T`. `packed [..., m, k']`, `tau [..., k]` (`k <= k'`); `c [..., m, p]` for `left`, `[..., p, m]`
/// otherwise. Computed in f64, returned in the dtype of `c`.
pub fn apply_householder(packed: &Tensor, tau: &Tensor, c: &Tensor, left: bool, transpose: bool) -> Result<Tensor> {
    let (ps, cs) = (packed.shape(), c.shape());
    if ps.len() < 2 || cs.len() != ps.len() || tau.ndim() != ps.len() - 1 {
        return Err(Error::Msg(format!("apply_householder: needs packed [..., m, k], tau [..., k], c [..., r, s]; got {ps:?}, {:?}, {cs:?}", tau.shape())));
    }
    let (m, kp) = (ps[ps.len() - 2], ps[ps.len() - 1]);
    let k = tau.shape()[tau.ndim() - 1];
    let (r, q) = (cs[cs.len() - 2], cs[cs.len() - 1]);
    if k > kp.min(m) || (left && r != m) || (!left && q != m) {
        return Err(Error::Msg(format!("apply_householder: shapes do not fit: packed {ps:?}, tau {:?}, c {cs:?}", tau.shape())));
    }
    let batch: usize = ps[..ps.len() - 2].iter().product();
    let (pv, tv) = (packed.contiguous()?.to_vec::<f64>()?, tau.contiguous()?.to_vec::<f64>()?);
    let mut cv = c.contiguous()?.to_vec::<f64>()?;
    // Q c applies H_{k-1} first; Q^T c applies H_0 first; c Q applies H_0 first; c Q^T applies H_{k-1} first.
    let forward = left == transpose;
    for bi in 0..batch {
        let p = &pv[bi * m * kp..(bi + 1) * m * kp];
        let cm = &mut cv[bi * r * q..(bi + 1) * r * q];
        for step in 0..k {
            let j = if forward { step } else { k - 1 - step };
            let t = tv[bi * k + j];
            if t == 0.0 {
                continue;
            }
            let v = |i: usize| if i == j { 1.0 } else if i > j { p[i * kp + j] } else { 0.0 };
            if left {
                for col in 0..q {
                    let w: f64 = (j..m).map(|i| v(i) * cm[i * q + col]).sum::<f64>() * t;
                    for i in j..m {
                        cm[i * q + col] -= w * v(i);
                    }
                }
            } else {
                for row in 0..r {
                    let w: f64 = (j..m).map(|i| cm[row * q + i] * v(i)).sum::<f64>() * t;
                    for i in j..m {
                        cm[row * q + i] -= w * v(i);
                    }
                }
            }
        }
    }
    Tensor::from_slice_on(&cv, cs, &c.device())?.to_dtype(c.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(v: &[f64], s: &[usize]) -> Tensor {
        Tensor::from_slice(v, s).unwrap()
    }

    #[test]
    fn tridiagonal_matches_dense_solve_with_pivoting() {
        // a zero leading diagonal forces a row swap
        let (sub, diag, sup) = (vec![2.0, 1.0, 3.0], vec![0.0, 4.0, -1.0, 2.0], vec![1.0, 5.0, 2.0]);
        let rhs = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let x = solve_tridiagonal(&t(&sub, &[3]), &t(&diag, &[4]), &t(&sup, &[3]), &t(&rhs, &[4, 2])).unwrap().to_vec::<f64>().unwrap();
        let mut a = [0.0; 16];
        for i in 0..4 {
            a[i * 4 + i] = diag[i];
            if i < 3 {
                a[(i + 1) * 4 + i] = sub[i];
                a[i * 4 + i + 1] = sup[i];
            }
        }
        for r in 0..4 {
            for c in 0..2 {
                let got: f64 = (0..4).map(|j| a[r * 4 + j] * x[j * 2 + c]).sum();
                assert!((got - rhs[r * 2 + c]).abs() < 1e-12, "row {r} col {c}: {got}");
            }
        }
    }

    #[test]
    fn householder_reconstructs_and_applies() {
        let a = vec![2.0, -1.0, 0.5, 1.0, 3.0, -2.0, 0.0, 1.0, 4.0, 1.5, -0.5, 2.0];
        let (p, tau) = householder_qr(&t(&a, &[4, 3])).unwrap();
        let r = p.triu(0).unwrap().narrow(0, 0, 3).unwrap();
        // Q R == A, applying Q to [R; 0]
        let rpad = Tensor::cat(&[r, Tensor::zeros(&[1, 3], crate::dtype::DType::F64, &crate::device::Device::Cpu).unwrap()], 0).unwrap();
        let back = apply_householder(&p, &tau, &rpad, true, false).unwrap().to_vec::<f64>().unwrap();
        for (x, y) in back.iter().zip(&a) {
            assert!((x - y).abs() < 1e-12);
        }
        // Q^T A == [R; 0]
        let qta = apply_householder(&p, &tau, &t(&a, &[4, 3]), true, true).unwrap().to_vec::<f64>().unwrap();
        assert!(qta[9..].iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn matrix_sqrt_squares_back() {
        let a = t(&[4.0, 1.0, 0.0, 2.0, 5.0, 1.0, 0.0, 1.0, 3.0], &[3, 3]);
        let s = matrix_sqrt(&a, 50, 1e-14).unwrap();
        let sq = s.matmul(&s).unwrap().to_vec::<f64>().unwrap();
        for (x, y) in sq.iter().zip(a.to_vec::<f64>().unwrap()) {
            assert!((x - y).abs() < 1e-10);
        }
    }

    #[test]
    fn dilation_and_erosion_flat() {
        let x = t(&[1.0, 5.0, 2.0, 0.0, 3.0, 1.0, 4.0, 2.0, 6.0], &[1, 1, 3, 3]);
        let k = t(&[0.0; 9], &[3, 3]);
        let d = morphology(&x, &k, true, (1, 1), true).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(d, vec![5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 4.0, 6.0, 6.0]);
        let e = morphology(&x, &k, false, (1, 1), false).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(e, vec![0.0]);
    }
}
