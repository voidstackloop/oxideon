//! Dense linear algebra on complex (`C64` / `C128`) matrices: LU (determinant, inverse, solve), Cholesky, Householder QR,
//! Hermitian Jacobi eigen-decomposition, one-sided Jacobi SVD, and the general eigenproblem. The real routines read only the
//! real part of a complex tensor, which silently gave wrong answers, so every entry point now dispatches here for complex
//! input. Computation is in `f64` complex arithmetic; `C64` input comes back as `C64` / `F32`. None of these record autograd.

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::linalg_extra::{eigenvectors_c, eigenvalues_c, C};
use crate::tensor::Tensor;

fn cz() -> C {
    C::ZERO
}

fn out_dtype(like: DType) -> (DType, DType) {
    if like == DType::C64 { (DType::C64, DType::F32) } else { (DType::C128, DType::F64) }
}

/// Reads `[..., rows, cols]` complex data: `(batch dims, rows, cols, row-major values)`.
fn read(op: &str, t: &Tensor) -> Result<(Vec<usize>, usize, usize, Vec<C>)> {
    let nd = t.ndim();
    if nd < 2 {
        return Err(Error::Msg(format!("{op}: expects a matrix or a batch of matrices, got shape {:?}", t.shape())));
    }
    let data = t.to_c128_vec()?.into_iter().map(|[r, i]| C::new(r, i)).collect();
    Ok((t.shape()[..nd - 2].to_vec(), t.shape()[nd - 2], t.shape()[nd - 1], data))
}

fn read_square(op: &str, t: &Tensor) -> Result<(Vec<usize>, usize, Vec<C>)> {
    let (batch, m, n, d) = read(op, t)?;
    if m != n {
        return Err(Error::Msg(format!("{op}: expects square matrices, got {m} x {n}")));
    }
    Ok((batch, n, d))
}

fn complex_tensor(data: &[C], shape: &[usize], like: DType) -> Result<Tensor> {
    let t = Tensor::from_c128_vec(data.iter().map(|z| [z.re, z.im]).collect(), shape)?;
    if out_dtype(like).0 == DType::C64 { t.to_dtype(DType::C64) } else { Ok(t) }
}

fn real_tensor(data: &[f64], shape: &[usize], like: DType) -> Result<Tensor> {
    let t = Tensor::from_vec(data.to_vec(), shape)?;
    if out_dtype(like).1 == DType::F32 { t.to_dtype(DType::F32) } else { Ok(t) }
}

fn conj_t(a: &[C], rows: usize, cols: usize) -> Vec<C> {
    let mut out = vec![cz(); a.len()];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j].conj();
        }
    }
    out
}

fn matmul_c(a: &[C], b: &[C], m: usize, k: usize, n: usize) -> Vec<C> {
    let mut out = vec![cz(); m * n];
    for i in 0..m {
        for p in 0..k {
            let x = a[i * k + p];
            if x.re == 0.0 && x.im == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] = out[i * n + j].add(x.mul(b[p * n + j]));
            }
        }
    }
    out
}

// ---- LU ---------------------------------------------------------------------------------------------------------------------

/// In-place LU with partial pivoting on an `n x n` matrix: `(row swaps, odd permutation, singular)`. A zero pivot column is
/// skipped (and flagged) rather than aborting, so the determinant of a singular matrix is exactly zero.
fn lu_c(a: &mut [C], n: usize) -> (Vec<usize>, bool, bool) {
    let mut piv = vec![0usize; n];
    let (mut odd, mut singular) = (false, false);
    for k in 0..n {
        // LAPACK's izamax picks the largest |re| + |im|, not the modulus: the same pivots as zgetrf
        let cabs1 = |z: C| z.re.abs() + z.im.abs();
        let mut p = k;
        let mut best = cabs1(a[k * n + k]);
        for i in k + 1..n {
            let v = cabs1(a[i * n + k]);
            if v > best {
                best = v;
                p = i;
            }
        }
        piv[k] = p;
        if best == 0.0 {
            singular = true;
            continue;
        }
        if p != k {
            odd = !odd;
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
        }
        let d = a[k * n + k];
        for i in k + 1..n {
            let f = a[i * n + k].div(d);
            a[i * n + k] = f;
            if f.re == 0.0 && f.im == 0.0 {
                continue;
            }
            for j in k + 1..n {
                a[i * n + j] = a[i * n + j].sub(f.mul(a[k * n + j]));
            }
        }
    }
    (piv, odd, singular)
}

/// Solves with the factors of [`lu_c`]: `b` is `n x k` row-major, overwritten with the solution.
fn lu_solve_c(lu: &[C], piv: &[usize], n: usize, b: &mut [C], k: usize) {
    for i in 0..n {
        if piv[i] != i {
            for j in 0..k {
                b.swap(i * k + j, piv[i] * k + j);
            }
        }
    }
    for i in 0..n {
        for p in 0..i {
            let l = lu[i * n + p];
            for j in 0..k {
                b[i * k + j] = b[i * k + j].sub(l.mul(b[p * k + j]));
            }
        }
    }
    for i in (0..n).rev() {
        for p in i + 1..n {
            let u = lu[i * n + p];
            for j in 0..k {
                b[i * k + j] = b[i * k + j].sub(u.mul(b[p * k + j]));
            }
        }
        let d = lu[i * n + i];
        for j in 0..k {
            b[i * k + j] = b[i * k + j].div(d);
        }
    }
}

fn det_parts(lu: &[C], n: usize, odd: bool, singular: bool) -> (C, f64, C) {
    // (sign, log|det|, det)
    if singular {
        return (cz(), f64::NEG_INFINITY, cz());
    }
    let mut sign = if odd { C::new(-1.0, 0.0) } else { C::ONE };
    let mut det = sign;
    let mut logabs = 0.0;
    for i in 0..n {
        let d = lu[i * n + i];
        let m = d.abs();
        sign = sign.mul(d.scale(1.0 / m));
        logabs += m.ln();
        det = det.mul(d);
    }
    (sign, logabs, det)
}

impl Tensor {
    /// Determinant of complex square matrices `[..., n, n]`.
    pub(crate) fn det_complex(&self) -> Result<Tensor> {
        let (batch, n, data) = read_square("det", self)?;
        let b: usize = batch.iter().product();
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let mut m = data[bi * n * n..(bi + 1) * n * n].to_vec();
            let (_, odd, sing) = lu_c(&mut m, n);
            out.push(det_parts(&m, n, odd, sing).2);
        }
        complex_tensor(&out, &batch, self.dtype())
    }

    /// `(sign, log|det|)` of complex square matrices: the sign is a unit complex number (0 for a singular matrix).
    pub(crate) fn slogdet_complex(&self) -> Result<(Tensor, Tensor)> {
        let (batch, n, data) = read_square("slogdet", self)?;
        let b: usize = batch.iter().product();
        let (mut signs, mut logs) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for bi in 0..b {
            let mut m = data[bi * n * n..(bi + 1) * n * n].to_vec();
            let (_, odd, sing) = lu_c(&mut m, n);
            let (s, l, _) = det_parts(&m, n, odd, sing);
            signs.push(s);
            logs.push(l);
        }
        Ok((complex_tensor(&signs, &batch, self.dtype())?, real_tensor(&logs, &batch, self.dtype())?))
    }

    /// Solves `A X = B` for complex (or mixed real / complex) `A [..., n, n]`, `B [..., n, k]`.
    pub(crate) fn solve_complex(&self, rhs: &Tensor) -> Result<Tensor> {
        let (batch, n, a) = read_square("solve", self)?;
        let (rb, rm, k, bdata) = read("solve", rhs)?;
        if rm != n || rb != batch {
            return Err(Error::Msg(format!("solve: shapes do not fit: {:?} and {:?}", self.shape(), rhs.shape())));
        }
        let like = if self.dtype() == DType::C64 && (rhs.dtype() == DType::C64 || !rhs.dtype().is_complex()) { DType::C64 } else if self.dtype().is_complex() { self.dtype() } else { rhs.dtype() };
        let bn: usize = batch.iter().product();
        let mut x = bdata;
        for bi in 0..bn {
            let mut m = a[bi * n * n..(bi + 1) * n * n].to_vec();
            let (piv, _, singular) = lu_c(&mut m, n);
            if singular {
                return Err(Error::Msg("solve: singular matrix encountered".into()));
            }
            lu_solve_c(&m, &piv, n, &mut x[bi * n * k..(bi + 1) * n * k], k);
        }
        complex_tensor(&x, rhs.shape(), like)
    }

    /// Packed LU of complex square matrices with LAPACK's 1-based row interchanges and `info` (0, or 1 + the first exact zero pivot).
    pub(crate) fn lu_factor_complex(&self) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, n, data) = read_square("lu_factor_ex", self)?;
        let bn: usize = batch.iter().product();
        let (mut packed, mut pivs, mut infos) = (Vec::with_capacity(bn * n * n), Vec::with_capacity(bn * n), Vec::with_capacity(bn));
        for bi in 0..bn {
            let mut m = data[bi * n * n..(bi + 1) * n * n].to_vec();
            let (piv, _, _) = lu_c(&mut m, n);
            let info = (0..n).find(|&i| m[i * n + i].abs() == 0.0).map_or(0, |i| i as i32 + 1);
            pivs.extend(piv.iter().map(|&p| p as i32 + 1));
            infos.push(info);
            packed.extend(m);
        }
        let mut pshape = batch.clone();
        pshape.push(n);
        Ok((
            complex_tensor(&packed, self.shape(), self.dtype())?,
            Tensor::from_slice_on(&pivs, &pshape, &self.device())?,
            Tensor::from_slice_on(&infos, &batch, &self.device())?,
        ))
    }

    /// Solves `A X = B` from `lu_factor_ex`'s packed complex LU and 1-based pivots (`B` is `[..., n, k]` or a batch of vectors).
    pub(crate) fn lu_solve_complex(lu: &Tensor, pivots: &Tensor, b: &Tensor) -> Result<Tensor> {
        let (batch, n, a) = read_square("lu_solve", lu)?;
        let bn: usize = batch.iter().product();
        let piv: Vec<i64> = pivots.to_vec::<i64>()?;
        if piv.len() != bn * n || piv.iter().any(|&p| p < 1 || p as usize > n) {
            return Err(Error::Msg("lu_solve: pivots must be 1-based row interchanges as returned by lu_factor".into()));
        }
        let vector = b.ndim() == 1 || (b.ndim() == batch.len() + 1 && b.shape()[..batch.len()] == *batch && b.shape()[batch.len()] == n);
        let b2 = if vector { b.unsqueeze(-1)? } else { b.clone() };
        let (rb, rows, k, mut x) = read("lu_solve", &b2)?;
        if rows != n || rb != batch {
            return Err(Error::Msg(format!("lu_solve: shapes do not fit: {:?} and {:?}", lu.shape(), b.shape())));
        }
        for bi in 0..bn {
            let pv: Vec<usize> = piv[bi * n..(bi + 1) * n].iter().map(|&p| p as usize - 1).collect();
            lu_solve_c(&a[bi * n * n..(bi + 1) * n * n], &pv, n, &mut x[bi * n * k..(bi + 1) * n * k], k);
        }
        let like = if lu.dtype() == DType::C64 && b.dtype() != DType::C128 { DType::C64 } else { DType::C128 };
        complex_tensor(&x, b2.shape(), like)?.reshape(b.shape())
    }

    pub(crate) fn inv_complex(&self) -> Result<Tensor> {
        let (batch, n, a) = read_square("inv", self)?;
        let bn: usize = batch.iter().product();
        let mut out = Vec::with_capacity(bn * n * n);
        for bi in 0..bn {
            let mut m = a[bi * n * n..(bi + 1) * n * n].to_vec();
            let (piv, _, singular) = lu_c(&mut m, n);
            if singular {
                return Err(Error::Msg("inv: singular matrix encountered".into()));
            }
            let mut x = vec![cz(); n * n];
            for i in 0..n {
                x[i * n + i] = C::ONE;
            }
            lu_solve_c(&m, &piv, n, &mut x, n);
            out.extend(x);
        }
        complex_tensor(&out, self.shape(), self.dtype())
    }

    /// `inv_ex` for complex matrices: the inverse plus `info` (1 + the first exact-zero pivot); a singular matrix's "inverse" is inf.
    pub(crate) fn inv_ex_complex(&self) -> Result<(Tensor, Tensor)> {
        let (batch, n, a) = read_square("inv_ex", self)?;
        let bn: usize = batch.iter().product();
        let mut out = Vec::with_capacity(bn * n * n);
        let mut infos = Vec::with_capacity(bn);
        for bi in 0..bn {
            let mut m = a[bi * n * n..(bi + 1) * n * n].to_vec();
            let (piv, _, _) = lu_c(&mut m, n);
            let info = (0..n).find(|&i| m[i * n + i].abs() == 0.0).map_or(0, |i| i as i32 + 1);
            infos.push(info);
            if info != 0 {
                out.extend(std::iter::repeat_n(C::new(f64::INFINITY, 0.0), n * n));
                continue;
            }
            let mut x = vec![cz(); n * n];
            for i in 0..n {
                x[i * n + i] = C::ONE;
            }
            lu_solve_c(&m, &piv, n, &mut x, n);
            out.extend(x);
        }
        Ok((complex_tensor(&out, self.shape(), self.dtype())?, Tensor::from_slice_on(&infos, &batch, &self.device())?))
    }

    /// `solve_ex` for complex (or mixed) operands: `A X = B` (`left`) or `X A = B`; a singular `A` reports `info` and its solution is NaN.
    pub(crate) fn solve_ex_complex(a: &Tensor, b: &Tensor, left: bool) -> Result<(Tensor, Tensor)> {
        let (batch, n, _) = read_square("solve_ex", a)?;
        let vector = b.ndim() == 1 || (b.ndim() == batch.len() + 1 && b.shape()[..batch.len()] == *batch && b.shape()[batch.len()] == n);
        let mut b2 = if vector { b.unsqueeze(-1)? } else { b.clone() };
        if b2.ndim() == 2 && !batch.is_empty() {
            let mut s = batch.clone();
            s.extend_from_slice(b2.shape());
            b2 = b2.expand(&s)?.contiguous()?;
        }
        if !left {
            b2 = b2.transpose(-2, -1)?.contiguous()?; // X A = B  <=>  A^T X^T = B^T
        }
        let (rb, rows, k, mut x) = read("solve_ex", &b2)?;
        if rows != n || rb != batch {
            return Err(Error::Msg(format!("solve_ex: shapes do not fit: {:?} and {:?}", a.shape(), b.shape())));
        }
        let (_, _, ad) = read_square("solve_ex", a)?;
        let bn: usize = batch.iter().product();
        let mut infos = Vec::with_capacity(bn);
        for bi in 0..bn {
            let mut m = ad[bi * n * n..(bi + 1) * n * n].to_vec();
            if !left {
                m = (0..n * n).map(|p| ad[bi * n * n + (p % n) * n + p / n]).collect(); // plain transpose
            }
            let (piv, _, _) = lu_c(&mut m, n);
            let info = (0..n).find(|&i| m[i * n + i].abs() == 0.0).map_or(0, |i| i as i32 + 1);
            infos.push(info);
            let xs = &mut x[bi * n * k..(bi + 1) * n * k];
            if info != 0 {
                xs.iter_mut().for_each(|e| *e = C::new(f64::NAN, f64::NAN));
            } else {
                lu_solve_c(&m, &piv, n, xs, k);
            }
        }
        let like = if a.dtype() == DType::C64 && b.dtype() != DType::C128 { DType::C64 } else if a.dtype().is_complex() && a.dtype() != DType::C64 { DType::C128 } else if b.dtype().is_complex() { b.dtype() } else { a.dtype() };
        let mut out = complex_tensor(&x, b2.shape(), like)?;
        if !left {
            out = out.transpose(-2, -1)?.contiguous()?;
        }
        let out = if vector { out.squeeze_axis(-1)? } else { out };
        Ok((out, Tensor::from_slice_on(&infos, &batch, &a.device())?))
    }

    /// `cholesky_ex` for complex matrices: the factor (`L`, or `U = L^H` with `upper`) and `info` (the order of the first
    /// non-positive-definite leading minor, 0 when the factorization succeeded).
    pub(crate) fn cholesky_ex_complex(&self, upper: bool) -> Result<(Tensor, Tensor)> {
        let (batch, n, a) = read_square("cholesky_ex", self)?;
        let bn: usize = batch.iter().product();
        let mut out = vec![cz(); bn * n * n];
        let mut infos = vec![0i32; bn];
        for bi in 0..bn {
            let src = &a[bi * n * n..(bi + 1) * n * n];
            let l = &mut out[bi * n * n..(bi + 1) * n * n];
            'cols: for j in 0..n {
                let mut d = src[j * n + j].re;
                for k in 0..j {
                    d -= l[j * n + k].abs().powi(2);
                }
                if d <= 0.0 || d.is_nan() {
                    infos[bi] = j as i32 + 1;
                    break 'cols;
                }
                let ljj = d.sqrt();
                l[j * n + j] = C::new(ljj, 0.0);
                for i in j + 1..n {
                    let mut s = src[i * n + j];
                    for k in 0..j {
                        s = s.sub(l[i * n + k].mul(l[j * n + k].conj()));
                    }
                    l[i * n + j] = s.scale(1.0 / ljj);
                }
            }
            if upper {
                let u = conj_t(l, n, n);
                l.copy_from_slice(&u);
            }
        }
        Ok((complex_tensor(&out, self.shape(), self.dtype())?, Tensor::from_slice_on(&infos, &batch, &self.device())?))
    }

    /// Lower Cholesky factor `L` with `A = L L^H` of Hermitian positive-definite matrices (only the lower triangle is read).
    pub(crate) fn cholesky_complex(&self) -> Result<Tensor> {
        let (batch, n, a) = read_square("cholesky", self)?;
        let bn: usize = batch.iter().product();
        let mut out = vec![cz(); bn * n * n];
        for bi in 0..bn {
            let src = &a[bi * n * n..(bi + 1) * n * n];
            let l = &mut out[bi * n * n..(bi + 1) * n * n];
            for j in 0..n {
                let mut d = src[j * n + j].re;
                for k in 0..j {
                    d -= l[j * n + k].abs().powi(2);
                }
                if d <= 0.0 || d.is_nan() {
                    return Err(Error::Msg("cholesky: the matrix is not positive definite".into()));
                }
                let ljj = d.sqrt();
                l[j * n + j] = C::new(ljj, 0.0);
                for i in j + 1..n {
                    let mut s = src[i * n + j];
                    for k in 0..j {
                        s = s.sub(l[i * n + k].mul(l[j * n + k].conj()));
                    }
                    l[i * n + j] = s.scale(1.0 / ljj);
                }
            }
        }
        complex_tensor(&out, self.shape(), self.dtype())
    }

    /// Reduced QR of complex `[..., m, n]` by Householder reflectors (LAPACK's `zgeqrf` conventions: a real `R` diagonal).
    pub(crate) fn qr_complex(&self, complete: bool) -> Result<(Tensor, Tensor)> {
        let (batch, m, n, a) = read("qr", self)?;
        let k = m.min(n);
        let kq = if complete { m } else { k };
        let bn: usize = batch.iter().product();
        let (mut qs, mut rs) = (Vec::with_capacity(bn * m * kq), Vec::with_capacity(bn * kq * n));
        for bi in 0..bn {
            let mut r = a[bi * m * n..(bi + 1) * m * n].to_vec();
            let mut reflectors: Vec<(Vec<C>, C)> = Vec::with_capacity(k);
            for j in 0..k {
                let alpha = r[j * n + j];
                let xnorm = (j + 1..m).map(|i| r[i * n + j].abs().powi(2)).sum::<f64>().sqrt();
                if xnorm == 0.0 && alpha.im == 0.0 {
                    reflectors.push((vec![C::ONE; 1].into_iter().chain((j + 1..m).map(|_| cz())).collect(), cz()));
                    continue;
                }
                let norm = (alpha.abs().powi(2) + xnorm * xnorm).sqrt();
                let beta = if alpha.re >= 0.0 { -norm } else { norm };
                let tau = C::new((beta - alpha.re) / beta, -alpha.im / beta);
                let scale = C::ONE.div(alpha.sub(C::new(beta, 0.0)));
                let mut v = vec![C::ONE];
                v.extend((j + 1..m).map(|i| r[i * n + j].mul(scale)));
                // apply H^H = I - conj(tau) v v^H to the trailing columns
                for c in j + 1..n {
                    let mut dot = cz();
                    for (t, vi) in v.iter().enumerate() {
                        dot = dot.add(vi.conj().mul(r[(j + t) * n + c]));
                    }
                    let f = tau.conj().mul(dot);
                    for (t, vi) in v.iter().enumerate() {
                        r[(j + t) * n + c] = r[(j + t) * n + c].sub(vi.mul(f));
                    }
                }
                r[j * n + j] = C::new(beta, 0.0);
                for i in j + 1..m {
                    r[i * n + j] = cz();
                }
                reflectors.push((v, tau));
            }
            // Q = H_0 H_1 ... H_{k-1} applied to the first k columns of the identity
            let mut q = vec![cz(); m * kq];
            for i in 0..kq {
                q[i * kq + i] = C::ONE;
            }
            for j in (0..k).rev() {
                let (v, tau) = &reflectors[j];
                if tau.re == 0.0 && tau.im == 0.0 {
                    continue;
                }
                for c in 0..kq {
                    let mut dot = cz();
                    for (t, vi) in v.iter().enumerate() {
                        dot = dot.add(vi.conj().mul(q[(j + t) * kq + c]));
                    }
                    let f = tau.mul(dot);
                    for (t, vi) in v.iter().enumerate() {
                        q[(j + t) * kq + c] = q[(j + t) * kq + c].sub(vi.mul(f));
                    }
                }
            }
            qs.extend(q);
            for i in 0..kq {
                rs.extend_from_slice(&r[i * n..(i + 1) * n]);
            }
        }
        let mut qshape = batch.clone();
        qshape.extend([m, kq]);
        let mut rshape = batch;
        rshape.extend([kq, n]);
        Ok((complex_tensor(&qs, &qshape, self.dtype())?, complex_tensor(&rs, &rshape, self.dtype())?))
    }

    /// Eigen-decomposition of Hermitian matrices (the lower triangle defines the matrix): ascending real eigenvalues and
    /// unitary eigenvectors in the columns, by cyclic complex Jacobi rotations.
    pub(crate) fn eigh_complex(&self) -> Result<(Tensor, Tensor)> {
        let (batch, n, a) = read_square("eigh", self)?;
        let bn: usize = batch.iter().product();
        let (mut ws, mut vs) = (Vec::with_capacity(bn * n), Vec::with_capacity(bn * n * n));
        for bi in 0..bn {
            let mut h = a[bi * n * n..(bi + 1) * n * n].to_vec();
            // symmetrise from the lower triangle
            for i in 0..n {
                h[i * n + i] = C::new(h[i * n + i].re, 0.0);
                for j in i + 1..n {
                    h[i * n + j] = h[j * n + i].conj();
                }
            }
            if h.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
                return Err(Error::Msg("eigh: the matrix contains non-finite values".into()));
            }
            let mut v = vec![cz(); n * n];
            for i in 0..n {
                v[i * n + i] = C::ONE;
            }
            let fro: f64 = h.iter().map(|z| z.abs().powi(2)).sum::<f64>().sqrt().max(f64::MIN_POSITIVE);
            for _sweep in 0..100 {
                let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| h[i * n + j].abs().powi(2)).sum::<f64>().sqrt();
                if off <= 1e-15 * fro {
                    break;
                }
                for p in 0..n {
                    for q in p + 1..n {
                        let apq = h[p * n + q];
                        let r = apq.abs();
                        if r <= 1e-300 || r <= 1e-17 * (h[p * n + p].re.abs() + h[q * n + q].re.abs()) {
                            continue;
                        }
                        let e = apq.scale(1.0 / r);
                        let theta = (h[q * n + q].re - h[p * n + p].re) / (2.0 * r);
                        let t = (if theta >= 0.0 { 1.0 } else { -1.0 }) / (theta.abs() + (theta * theta + 1.0).sqrt());
                        let c = 1.0 / (t * t + 1.0).sqrt();
                        let s = t * c;
                        let ec = e.conj();
                        // columns: A <- A J, V <- V J with J_pp = c, J_pq = s, J_qp = -s conj(e), J_qq = c conj(e)
                        for mat in [&mut h, &mut v] {
                            for k in 0..n {
                                let (xp, xq) = (mat[k * n + p], mat[k * n + q]);
                                mat[k * n + p] = xp.scale(c).sub(xq.mul(ec).scale(s));
                                mat[k * n + q] = xp.scale(s).add(xq.mul(ec).scale(c));
                            }
                        }
                        // rows: A <- J^H A
                        for k in 0..n {
                            let (xp, xq) = (h[p * n + k], h[q * n + k]);
                            h[p * n + k] = xp.scale(c).sub(xq.mul(e).scale(s));
                            h[q * n + k] = xp.scale(s).add(xq.mul(e).scale(c));
                        }
                        h[p * n + q] = cz();
                        h[q * n + p] = cz();
                        h[p * n + p] = C::new(h[p * n + p].re, 0.0);
                        h[q * n + q] = C::new(h[q * n + q].re, 0.0);
                    }
                }
            }
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| h[i * n + i].re.total_cmp(&h[j * n + j].re));
            for &i in &order {
                ws.push(h[i * n + i].re);
            }
            for r in 0..n {
                for &c in &order {
                    vs.push(v[r * n + c]);
                }
            }
        }
        let mut wshape = batch.clone();
        wshape.push(n);
        Ok((real_tensor(&ws, &wshape, self.dtype())?, complex_tensor(&vs, self.shape(), self.dtype())?))
    }

    /// Reduced SVD `A = U diag(S) V^H` of complex `[..., m, n]`: `(U [m, k], S [k], Vh [k, n])`, `S` descending, by one-sided
    /// (Hestenes) Jacobi rotations, which keep every singular value to full relative accuracy.
    pub(crate) fn svd_complex(&self) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, m, n, a) = read("svd", self)?;
        let k = m.min(n);
        let bn: usize = batch.iter().product();
        let (mut us, mut ss, mut vhs) = (Vec::with_capacity(bn * m * k), Vec::with_capacity(bn * k), Vec::with_capacity(bn * k * n));
        for bi in 0..bn {
            let src = &a[bi * m * n..(bi + 1) * m * n];
            if src.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
                return Err(Error::Msg("svd: the matrix contains non-finite values".into()));
            }
            // work on a tall matrix: transpose-conjugate a wide one and swap the factors at the end
            let wide = m < n;
            let (rows, cols, work) = if wide { (n, m, conj_t(src, m, n)) } else { (m, n, src.to_vec()) };
            let (u, s, v) = jacobi_svd_c(&work, rows, cols);
            // tall: A = U S V^H.  wide: A^H = U S V^H, so A = V S U^H
            let (ua, va) = if wide { (v, u) } else { (u, v) };
            us.extend(ua.iter().copied());
            ss.extend(s.iter().copied());
            // Vh is the conjugate transpose of va ([n, k])
            vhs.extend(conj_t(&va, n, k));
        }
        let mut ushape = batch.clone();
        ushape.extend([m, k]);
        let mut sshape = batch.clone();
        sshape.push(k);
        let mut vshape = batch;
        vshape.extend([k, n]);
        Ok((complex_tensor(&us, &ushape, self.dtype())?, real_tensor(&ss, &sshape, self.dtype())?, complex_tensor(&vhs, &vshape, self.dtype())?))
    }

    /// Moore-Penrose pseudoinverse of complex `[..., m, n]` with relative cutoff `rcond`.
    pub(crate) fn pinv_complex(&self, rcond: f64) -> Result<Tensor> {
        let (u, s, vh) = self.svd_complex()?;
        let nd = self.ndim();
        let (m, n) = (self.shape()[nd - 2], self.shape()[nd - 1]);
        let k = m.min(n);
        let batch = self.shape()[..nd - 2].to_vec();
        let bn: usize = batch.iter().product();
        let (ud, sd, vd) = (u.to_c128_vec()?, s.to_vec::<f64>()?, vh.to_c128_vec()?);
        let mut out = Vec::with_capacity(bn * n * m);
        for bi in 0..bn {
            let sv = &sd[bi * k..(bi + 1) * k];
            let cutoff = rcond * sv.iter().copied().fold(0.0f64, f64::max);
            let uu: Vec<C> = ud[bi * m * k..(bi + 1) * m * k].iter().map(|&[r, i]| C::new(r, i)).collect();
            let vv: Vec<C> = vd[bi * k * n..(bi + 1) * k * n].iter().map(|&[r, i]| C::new(r, i)).collect();
            // A^+ = V diag(1/s) U^H = (Vh)^H diag(1/s) U^H
            let vh_h = conj_t(&vv, k, n); // [n, k]
            let mut scaled = vh_h;
            for r in 0..n {
                for c in 0..k {
                    let f = if sv[c] > cutoff { 1.0 / sv[c] } else { 0.0 };
                    scaled[r * k + c] = scaled[r * k + c].scale(f);
                }
            }
            out.extend(matmul_c(&scaled, &conj_t(&uu, m, k), n, k, m));
        }
        let mut shape = batch;
        shape.extend([n, m]);
        complex_tensor(&out, &shape, self.dtype())
    }

    /// Eigenvalues (and optionally unit-norm eigenvectors) of complex square matrices, as `(w_re, w_im, v_re, v_im)`.
    pub(crate) fn eig_complex_input(&self, vectors: bool) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (batch, n, a) = read_square("eig", self)?;
        let bn: usize = batch.iter().product();
        let (mut wr, mut wi) = (Vec::with_capacity(bn * n), Vec::with_capacity(bn * n));
        let (mut vr, mut vi) = (Vec::new(), Vec::new());
        for bi in 0..bn {
            let m = &a[bi * n * n..(bi + 1) * n * n];
            let vals = eigenvalues_c(hessenberg_c(m, n), n)?;
            for z in &vals {
                wr.push(z.re);
                wi.push(z.im);
            }
            if vectors {
                let vecs = eigenvectors_c(m, n, &vals);
                for r in 0..n {
                    for c in 0..n {
                        vr.push(vecs[c][r].re);
                        vi.push(vecs[c][r].im);
                    }
                }
            }
        }
        let (dt, _) = out_dtype(self.dtype());
        let real = if dt == DType::C64 { DType::F32 } else { DType::F64 };
        let mut wshape = batch;
        wshape.push(n);
        let mk = |v: &[f64], shape: &[usize]| -> Result<Tensor> {
            let t = Tensor::from_vec(v.to_vec(), shape)?;
            if real == DType::F32 { t.to_dtype(DType::F32) } else { Ok(t) }
        };
        let (vre, vim) = if vectors { (mk(&vr, self.shape())?, mk(&vi, self.shape())?) } else { (mk(&[], &[0])?, mk(&[], &[0])?) };
        Ok((mk(&wr, &wshape)?, mk(&wi, &wshape)?, vre, vim))
    }

    /// `exp(A)` of complex square matrices by scaling and squaring with a Taylor series.
    pub(crate) fn matrix_exp_complex(&self) -> Result<Tensor> {
        let (batch, n, a) = read_square("matrix_exp", self)?;
        let bn: usize = batch.iter().product();
        let mut out = Vec::with_capacity(bn * n * n);
        for bi in 0..bn {
            let m = &a[bi * n * n..(bi + 1) * n * n];
            let norm = (0..n).map(|i| (0..n).map(|j| m[i * n + j].abs()).sum::<f64>()).fold(0.0f64, f64::max);
            let s = if norm > 0.5 { (norm * 2.0).log2().ceil().max(0.0) as usize } else { 0 };
            let scale = 2f64.powi(s as i32);
            let scaled: Vec<C> = m.iter().map(|z| z.scale(1.0 / scale)).collect();
            let mut result = vec![cz(); n * n];
            let mut term = vec![cz(); n * n];
            for i in 0..n {
                result[i * n + i] = C::ONE;
                term[i * n + i] = C::ONE;
            }
            for k in 1..=18 {
                term = matmul_c(&term, &scaled, n, n, n).into_iter().map(|z| z.scale(1.0 / k as f64)).collect();
                for (r, t) in result.iter_mut().zip(&term) {
                    *r = r.add(*t);
                }
            }
            for _ in 0..s {
                result = matmul_c(&result, &result, n, n, n);
            }
            out.extend(result);
        }
        complex_tensor(&out, self.shape(), self.dtype())
    }
}

/// Householder reduction of a complex matrix to upper Hessenberg form (`P H P` with Hermitian reflectors).
fn hessenberg_c(a: &[C], n: usize) -> Vec<C> {
    let mut h = a.to_vec();
    for k in 0..n.saturating_sub(2) {
        let mut x: Vec<C> = (k + 1..n).map(|i| h[i * n + k]).collect();
        let norm = x.iter().map(|z| z.abs().powi(2)).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let phase = if x[0].abs() > 0.0 { x[0].scale(1.0 / x[0].abs()) } else { C::ONE };
        let alpha = phase.scale(-norm);
        x[0] = x[0].sub(alpha);
        let vn = x.iter().map(|z| z.abs().powi(2)).sum::<f64>().sqrt();
        if vn == 0.0 {
            continue;
        }
        for z in &mut x {
            *z = z.scale(1.0 / vn);
        }
        let len = x.len();
        // H <- P H with P = I - 2 x x^H on rows k+1..n
        for j in 0..n {
            let mut dot = cz();
            for i in 0..len {
                dot = dot.add(x[i].conj().mul(h[(k + 1 + i) * n + j]));
            }
            for i in 0..len {
                h[(k + 1 + i) * n + j] = h[(k + 1 + i) * n + j].sub(x[i].mul(dot).scale(2.0));
            }
        }
        // H <- H P on columns k+1..n
        for i in 0..n {
            let mut dot = cz();
            for j in 0..len {
                dot = dot.add(h[i * n + k + 1 + j].mul(x[j]));
            }
            for j in 0..len {
                h[i * n + k + 1 + j] = h[i * n + k + 1 + j].sub(dot.mul(x[j].conj()).scale(2.0));
            }
        }
    }
    h
}

/// One-sided Jacobi SVD of a tall complex `[m, n]` matrix (`m >= n`): `(U [m, n], S [n], V [n, n])`, `S` descending.
fn jacobi_svd_c(a: &[C], m: usize, n: usize) -> (Vec<C>, Vec<f64>, Vec<C>) {
    let mut cols: Vec<Vec<C>> = (0..n).map(|j| (0..m).map(|i| a[i * n + j]).collect()).collect();
    let mut vcols: Vec<Vec<C>> = (0..n)
        .map(|j| {
            let mut e = vec![cz(); n];
            e[j] = C::ONE;
            e
        })
        .collect();
    let dot = |x: &[C], y: &[C]| -> C { x.iter().zip(y).fold(cz(), |acc, (p, q)| acc.add(p.conj().mul(*q))) };
    for _sweep in 0..80 {
        let mut rotated = false;
        for i in 0..n {
            for j in i + 1..n {
                let alpha = dot(&cols[i], &cols[i]).re;
                let beta = dot(&cols[j], &cols[j]).re;
                let gamma = dot(&cols[i], &cols[j]);
                let g = gamma.abs();
                if g == 0.0 || g <= f64::EPSILON * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let phase = gamma.scale(1.0 / g).conj(); // q' = q * conj(gamma / |gamma|) makes <p, q'> = |gamma|
                let zeta = (beta - alpha) / (2.0 * g);
                let t = (if zeta >= 0.0 { 1.0 } else { -1.0 }) / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                let (lo, hi) = cols.split_at_mut(j);
                let (ci, cj) = (&mut lo[i], &mut hi[0]);
                for (x, y) in ci.iter_mut().zip(cj.iter_mut()) {
                    let (p, q) = (*x, y.mul(phase));
                    *x = p.scale(c).sub(q.scale(s));
                    *y = p.scale(s).add(q.scale(c));
                }
                let (lo, hi) = vcols.split_at_mut(j);
                let (vi, vj) = (&mut lo[i], &mut hi[0]);
                for (x, y) in vi.iter_mut().zip(vj.iter_mut()) {
                    let (p, q) = (*x, y.mul(phase));
                    *x = p.scale(c).sub(q.scale(s));
                    *y = p.scale(s).add(q.scale(c));
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<f64> = cols.iter().map(|c| dot(c, c).re.sqrt()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| norms[q].total_cmp(&norms[p]));
    let mut s = vec![0.0f64; n];
    let mut v = vec![cz(); n * n];
    let mut ucols: Vec<Vec<C>> = Vec::with_capacity(n);
    for (dst, &src) in order.iter().enumerate() {
        s[dst] = norms[src];
        for r in 0..n {
            v[r * n + dst] = vcols[src][r];
        }
        ucols.push(if norms[src] > 0.0 { cols[src].iter().map(|z| z.scale(1.0 / norms[src])).collect() } else { Vec::new() });
    }
    // complete the basis for zero singular values (Gram-Schmidt over the unit vectors)
    let mut e = 0usize;
    for dst in 0..n {
        if !ucols[dst].is_empty() {
            continue;
        }
        while e < m {
            let mut cand = vec![cz(); m];
            cand[e] = C::ONE;
            e += 1;
            for _ in 0..2 {
                for other in ucols.iter().filter(|c| !c.is_empty()) {
                    let p = dot(other, &cand);
                    for (x, o) in cand.iter_mut().zip(other) {
                        *x = x.sub(p.mul(*o));
                    }
                }
            }
            let nrm = dot(&cand, &cand).re.sqrt();
            if nrm > 1e-8 {
                ucols[dst] = cand.iter().map(|z| z.scale(1.0 / nrm)).collect();
                break;
            }
        }
    }
    let mut u = vec![cz(); m * n];
    for (c, col) in ucols.iter().enumerate() {
        for r in 0..m {
            u[r * n + c] = col[r];
        }
    }
    (u, s, v)
}
