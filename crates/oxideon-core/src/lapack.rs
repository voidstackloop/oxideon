//! LAPACK-style dense factorizations that report failure through an `info` code instead of an error, in the
//! conventions `linalg` uses: partially pivoted LU (`getrf`, 1-based row interchanges), Cholesky (`potrf`),
//! the Bunch-Kaufman `L D L^T` factorization of symmetric indefinite matrices (`sytrf`, LAPACK's compact format with
//! 1x1 and 2x2 pivots) and the solves that use them. Every function works on a batch `[..., m, n]`; the arithmetic
//! is done in `f64` and the results come back in the input's floating-point dtype. These are forward-only (no
//! autograd graph).

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// Unblocked LU with partial pivoting of a row-major `m x n` matrix, in place (LAPACK `dgetf2`). `piv[j]` is the
/// 1-based row swapped with row `j`. Returns `info`: 0, or `j + 1` for the first exactly-zero pivot `U[j, j]`.
pub fn getrf(a: &mut [f64], m: usize, n: usize, piv: &mut [i32]) -> i32 {
    let k = m.min(n);
    let mut info = 0;
    // large matrices: the blocked factorization `det` and `solve` use (tolerance 0, so no column fails)
    if k >= 64
        && let Ok(rows) = crate::linalg::lu_factor_partial(&mut a[..m * n], m, n, 0.0)
    {
        for (j, (p, row)) in piv.iter_mut().zip(rows).enumerate() {
            *p = (row + 1) as i32;
            if info == 0 && a[j * n + j] == 0.0 {
                info = (j + 1) as i32;
            }
        }
        return info;
    }
    for j in 0..k {
        let mut p = j;
        let mut best = a[j * n + j].abs();
        for i in j + 1..m {
            let v = a[i * n + j].abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        piv[j] = (p + 1) as i32;
        let pivot = a[p * n + j] != 0.0;
        if pivot {
            if p != j {
                let (head, tail) = a.split_at_mut(p * n);
                head[j * n..(j + 1) * n].swap_with_slice(&mut tail[..n]);
            }
        } else if info == 0 {
            info = (j + 1) as i32;
        }
        let (top, below) = a[..m * n].split_at_mut((j + 1) * n);
        let (d, u) = (top[j * n + j], &top[j * n + j + 1..]);
        // the rows below: the multiplier into column j, then its multiple of the pivot row taken off the rest
        for row in below.chunks_mut(n) {
            if pivot {
                row[j] /= d;
            }
            let l = row[j];
            if l != 0.0 {
                sub_scaled(&mut row[j + 1..], u, l);
            }
        }
    }
    info
}

/// `x -= l * u`, with AVX2 where the CPU has it (the same operations in the same order, only wider).
fn sub_scaled(x: &mut [f64], u: &[f64], l: f64) {
    #[inline(always)]
    fn scalar(x: &mut [f64], u: &[f64], l: f64) {
        for (x, &u) in x.iter_mut().zip(u) {
            *x -= l * u;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(x: &mut [f64], u: &[f64], l: f64) {
            scalar(x, u, l);
        }
        // SAFETY: AVX2 support was just detected
        return unsafe { wide(x, u, l) };
    }
    scalar(x, u, l);
}

/// Solves `A X = B` (or `A^T X = B` with `transpose`) in place in the row-major `n x nrhs` `b`, from `getrf`'s output.
pub fn getrs(lu: &[f64], piv: &[i32], n: usize, b: &mut [f64], nrhs: usize, transpose: bool) {
    let row_swap = |b: &mut [f64], i: usize, j: usize| {
        if i != j {
            for c in 0..nrhs {
                b.swap(i * nrhs + c, j * nrhs + c);
            }
        }
    };
    if !transpose {
        for (i, &p) in piv.iter().enumerate() {
            row_swap(b, i, (p - 1) as usize);
        }
        for i in 0..n {
            for k in 0..i {
                let l = lu[i * n + k];
                if l != 0.0 {
                    for c in 0..nrhs {
                        b[i * nrhs + c] -= l * b[k * nrhs + c];
                    }
                }
            }
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                let u = lu[i * n + k];
                if u != 0.0 {
                    for c in 0..nrhs {
                        b[i * nrhs + c] -= u * b[k * nrhs + c];
                    }
                }
            }
            let d = lu[i * n + i];
            for c in 0..nrhs {
                b[i * nrhs + c] /= d;
            }
        }
    } else {
        // A = P^T L U, so A^T = U^T L^T P: solve U^T, then L^T, then undo the interchanges in reverse order
        for i in 0..n {
            for k in 0..i {
                let u = lu[k * n + i];
                if u != 0.0 {
                    for c in 0..nrhs {
                        b[i * nrhs + c] -= u * b[k * nrhs + c];
                    }
                }
            }
            let d = lu[i * n + i];
            for c in 0..nrhs {
                b[i * nrhs + c] /= d;
            }
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                let l = lu[k * n + i];
                if l != 0.0 {
                    for c in 0..nrhs {
                        b[i * nrhs + c] -= l * b[k * nrhs + c];
                    }
                }
            }
        }
        for (i, &p) in piv.iter().enumerate().rev() {
            row_swap(b, i, (p - 1) as usize);
        }
    }
}

/// Lower Cholesky factor of a row-major `n x n` matrix (only its lower triangle is read), in place (LAPACK `dpotf2`).
/// Returns `info`: 0, or `j + 1` when the leading minor of order `j + 1` is not positive definite; the non-positive
/// pivot is then left on the diagonal and the rest of the matrix is not touched. The strict upper triangle is zeroed.
pub fn potrf_lower(a: &mut [f64], n: usize) -> i32 {
    for i in 0..n {
        for j in i + 1..n {
            a[i * n + j] = 0.0;
        }
    }
    for j in 0..n {
        let mut ajj = a[j * n + j];
        for k in 0..j {
            ajj -= a[j * n + k] * a[j * n + k];
        }
        if ajj.is_nan() || ajj <= 0.0 {
            a[j * n + j] = ajj;
            return (j + 1) as i32;
        }
        let ajj = ajj.sqrt();
        a[j * n + j] = ajj;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / ajj;
        }
    }
    0
}

/// Bunch-Kaufman `L D L^T` factorization of a symmetric row-major `n x n` matrix (only its lower triangle is read), in
/// place (LAPACK `dsytf2`, lower). On return the lower triangle holds L (unit diagonal implied) and the 1x1 / 2x2
/// blocks of D; `ipiv` gets LAPACK's 1-based interchanges, negative (and repeated) for a 2x2 block. Returns `info`:
/// 0, or `k + 1` when `D[k, k]` is exactly zero (D singular). The strict upper triangle is zeroed.
pub fn sytrf_lower(a: &mut [f64], n: usize, ipiv: &mut [i32]) -> i32 {
    let at = |i: usize, j: usize| i * n + j;
    // symmetric working copy, so row and column reads below agree
    for i in 0..n {
        for j in i + 1..n {
            a[at(i, j)] = a[at(j, i)];
        }
    }
    let alpha = (1.0 + 17f64.sqrt()) / 8.0;
    let mut info = 0;
    let mut k = 0;
    while k < n {
        let mut kstep = 1;
        let absakk = a[at(k, k)].abs();
        let (imax, colmax) = if k + 1 < n {
            let mut im = k + 1;
            let mut cm = a[at(k + 1, k)].abs();
            for i in k + 2..n {
                if a[at(i, k)].abs() > cm {
                    cm = a[at(i, k)].abs();
                    im = i;
                }
            }
            (im, cm)
        } else {
            (k, 0.0)
        };
        let kp;
        if absakk.max(colmax) == 0.0 || absakk.is_nan() {
            if info == 0 {
                info = (k + 1) as i32;
            }
            kp = k;
        } else {
            if absakk >= alpha * colmax {
                kp = k;
            } else {
                let mut rowmax = 0.0f64;
                for j in k..imax {
                    rowmax = rowmax.max(a[at(imax, j)].abs());
                }
                for j in imax + 1..n {
                    rowmax = rowmax.max(a[at(j, imax)].abs());
                }
                if absakk >= alpha * colmax * (colmax / rowmax) {
                    kp = k;
                } else if a[at(imax, imax)].abs() >= alpha * rowmax {
                    kp = imax;
                } else {
                    kp = imax;
                    kstep = 2;
                }
            }
            let kk = k + kstep - 1;
            if kp != kk {
                for i in kp + 1..n {
                    a.swap(at(i, kk), at(i, kp));
                }
                for j in kk + 1..kp {
                    a.swap(at(j, kk), at(kp, j));
                }
                a.swap(at(kk, kk), at(kp, kp));
                if kstep == 2 {
                    a.swap(at(k + 1, k), at(kp, k));
                }
            }
            if kstep == 1 {
                if k + 1 < n {
                    let d11 = 1.0 / a[at(k, k)];
                    for j in k + 1..n {
                        let cj = a[at(j, k)];
                        for i in j..n {
                            a[at(i, j)] -= d11 * a[at(i, k)] * cj;
                        }
                    }
                    for i in k + 1..n {
                        a[at(i, k)] *= d11;
                    }
                }
            } else if k + 2 < n {
                let mut d21 = a[at(k + 1, k)];
                let d11 = a[at(k + 1, k + 1)] / d21;
                let d22 = a[at(k, k)] / d21;
                let t = 1.0 / (d11 * d22 - 1.0);
                d21 = t / d21;
                for j in k + 2..n {
                    let wk = d21 * (d11 * a[at(j, k)] - a[at(j, k + 1)]);
                    let wkp1 = d21 * (d22 * a[at(j, k + 1)] - a[at(j, k)]);
                    for i in j..n {
                        a[at(i, j)] -= a[at(i, k)] * wk + a[at(i, k + 1)] * wkp1;
                    }
                    a[at(j, k)] = wk;
                    a[at(j, k + 1)] = wkp1;
                }
            }
        }
        if kstep == 1 {
            ipiv[k] = (kp + 1) as i32;
        } else {
            ipiv[k] = -((kp + 1) as i32);
            ipiv[k + 1] = -((kp + 1) as i32);
        }
        k += kstep;
    }
    for i in 0..n {
        for j in i + 1..n {
            a[at(i, j)] = 0.0;
        }
    }
    info
}

/// Solves `A X = B` in place in the row-major `n x nrhs` `b` from `sytrf_lower`'s output (LAPACK `dsytrs`, lower).
pub fn sytrs_lower(a: &[f64], ipiv: &[i32], n: usize, b: &mut [f64], nrhs: usize) {
    let at = |i: usize, j: usize| i * n + j;
    let swap_rows = |b: &mut [f64], i: usize, j: usize| {
        if i != j {
            for c in 0..nrhs {
                b.swap(i * nrhs + c, j * nrhs + c);
            }
        }
    };
    let mut k = 0;
    while k < n {
        if ipiv[k] > 0 {
            swap_rows(b, k, (ipiv[k] - 1) as usize);
            for i in k + 1..n {
                let l = a[at(i, k)];
                for c in 0..nrhs {
                    b[i * nrhs + c] -= l * b[k * nrhs + c];
                }
            }
            let d = a[at(k, k)];
            for c in 0..nrhs {
                b[k * nrhs + c] /= d;
            }
            k += 1;
        } else {
            swap_rows(b, k + 1, (-ipiv[k] - 1) as usize);
            for i in k + 2..n {
                let (l0, l1) = (a[at(i, k)], a[at(i, k + 1)]);
                for c in 0..nrhs {
                    b[i * nrhs + c] -= l0 * b[k * nrhs + c] + l1 * b[(k + 1) * nrhs + c];
                }
            }
            let akm1k = a[at(k + 1, k)];
            let akm1 = a[at(k, k)] / akm1k;
            let ak = a[at(k + 1, k + 1)] / akm1k;
            let denom = akm1 * ak - 1.0;
            for c in 0..nrhs {
                let bkm1 = b[k * nrhs + c] / akm1k;
                let bk = b[(k + 1) * nrhs + c] / akm1k;
                b[k * nrhs + c] = (ak * bkm1 - bk) / denom;
                b[(k + 1) * nrhs + c] = (akm1 * bk - bkm1) / denom;
            }
            k += 2;
        }
    }
    let mut k = n as isize - 1;
    while k >= 0 {
        let ku = k as usize;
        if ipiv[ku] > 0 {
            for c in 0..nrhs {
                let mut s = 0.0;
                for i in ku + 1..n {
                    s += a[at(i, ku)] * b[i * nrhs + c];
                }
                b[ku * nrhs + c] -= s;
            }
            swap_rows(b, ku, (ipiv[ku] - 1) as usize);
            k -= 1;
        } else {
            for c in 0..nrhs {
                let (mut s0, mut s1) = (0.0, 0.0);
                for i in ku + 1..n {
                    s0 += a[at(i, ku)] * b[i * nrhs + c];
                    s1 += a[at(i, ku - 1)] * b[i * nrhs + c];
                }
                b[ku * nrhs + c] -= s0;
                b[(ku - 1) * nrhs + c] -= s1;
            }
            swap_rows(b, ku, (-ipiv[ku] - 1) as usize);
            k -= 2;
        }
    }
}

/// `[..., m, n]` split into (batch shape, m, n), with a readable error for anything else.
fn mats(t: &Tensor, op: &str) -> Result<(Vec<usize>, usize, usize)> {
    if t.dtype().is_complex() {
        return Err(Error::Msg(format!("{op}: complex matrices are not supported")));
    }
    if t.ndim() < 2 {
        return Err(Error::Msg(format!("{op}: expected a tensor of matrices ([..., m, n]), got shape {:?}", t.shape())));
    }
    let s = t.shape();
    Ok((s[..s.len() - 2].to_vec(), s[s.len() - 2], s[s.len() - 1]))
}

fn square(t: &Tensor, op: &str) -> Result<(Vec<usize>, usize)> {
    let (batch, m, n) = mats(t, op)?;
    if m != n {
        return Err(Error::Msg(format!("{op}: expected square matrices, got {m} x {n}")));
    }
    Ok((batch, n))
}

/// The floating-point dtype results come back in (`f32` for integer input).
fn out_dtype(t: &Tensor) -> DType {
    if t.dtype().is_floating_point() { t.dtype() } else { DType::F32 }
}

fn finish(data: &[f64], shape: &[usize], like: &Tensor) -> Result<Tensor> {
    Tensor::from_slice_on(data, shape, &like.device())?.to_dtype(out_dtype(like))
}

/// [`finish`] that keeps `data` as the storage on the CPU (no copy).
fn finish_vec(data: Vec<f64>, shape: &[usize], like: &Tensor) -> Result<Tensor> {
    if like.is_cpu() { Tensor::from_vec(data, shape)?.to_dtype(out_dtype(like)) } else { finish(&data, shape, like) }
}

/// A buffer of `len` elements with unspecified contents, recycled from the pool when one is there: a fresh allocation of a
/// few megabytes faults in new pages (about 0.25 ms a megabyte on Windows), as long as the factorization itself.
fn scratch(len: usize) -> Vec<f64> {
    crate::pool::take::<f64>(len).unwrap_or_else(|| vec![0.0; len])
}

fn ints(data: &[i32], shape: &[usize], like: &Tensor) -> Result<Tensor> {
    Tensor::from_slice_on(data, shape, &like.device())
}

/// Right-hand sides for the solves: `[..., n, k]` or (when `vector`) `[..., n]`, broadcast to the matrices' batch.
fn rhs(b: &Tensor, batch: &[usize], n: usize, op: &str) -> Result<(Vec<f64>, usize, bool)> {
    //: B is a (batch of) vector(s) when it is 1-D or has exactly A's batch shape plus n
    let vector = b.ndim() == 1 || (b.ndim() == batch.len() + 1 && b.shape()[..batch.len()] == *batch && b.shape()[batch.len()] == n);
    let b2 = if vector { b.unsqueeze(-1)? } else { b.clone() };
    let (bb, rows, k) = mats(&b2, op)?;
    if rows != n {
        return Err(Error::Msg(format!("{op}: B has {rows} rows, A is {n} x {n}")));
    }
    let count: usize = batch.iter().product();
    let data = b2.to_vec::<f64>()?;
    let per = n * k;
    let out = if bb.as_slice() == batch {
        data
    } else if bb.is_empty() {
        data.iter().copied().cycle().take(count * per).collect()
    } else {
        return Err(Error::Msg(format!("{op}: the batch shape of B ({bb:?}) does not match A's ({batch:?})")));
    };
    Ok((out, k, vector))
}

impl Tensor {
    /// `lu_factor_ex`: the packed LU, the 1-based pivots (`i32`) and `info` (`i32`, one per matrix).
    pub fn lu_factor_ex(&self) -> Result<(Tensor, Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.lu_factor_complex();
        }
        let (batch, m, n) = mats(self, "lu_factor_ex")?;
        let k = m.min(n);
        let mut a = self.to_vec::<f64>()?;
        let count: usize = batch.iter().product();
        let mut piv = vec![0i32; count * k];
        let mut info = vec![0i32; count];
        for b in 0..count {
            info[b] = getrf(&mut a[b * m * n..(b + 1) * m * n], m, n, &mut piv[b * k..(b + 1) * k]);
        }
        let mut pshape = batch.clone();
        pshape.push(k);
        Ok((finish_vec(a, self.shape(), self)?, ints(&piv, &pshape, self)?, ints(&info, &batch, self)?))
    }

    /// Solves `A X = B` (or `X A = B` with `left == false`) from `lu_factor_ex`'s packed LU and 1-based pivots.
    pub fn lu_solve_packed(lu: &Tensor, pivots: &Tensor, b: &Tensor, left: bool) -> Result<Tensor> {
        if lu.dtype().is_complex() || b.dtype().is_complex() {
            if !left {
                return Err(Error::Msg("lu_solve: left=False is not supported for complex matrices".into()));
            }
            return Tensor::lu_solve_complex(lu, pivots, b);
        }
        let (batch, n) = square(lu, "lu_solve")?;
        let a = lu.to_vec::<f64>()?;
        let piv: Vec<i32> = pivots.to_vec::<i64>()?.into_iter().map(|p| p as i32).collect();
        if piv.len() != batch.iter().product::<usize>() * n || piv.iter().any(|&p| p < 1 || p as usize > n) {
            return Err(Error::Msg("lu_solve: pivots must be 1-based row interchanges as returned by lu_factor".into()));
        }
        let count: usize = batch.iter().product();
        if left {
            let (mut x, k, vector) = rhs(b, &batch, n, "lu_solve")?;
            for i in 0..count {
                getrs(&a[i * n * n..(i + 1) * n * n], &piv[i * n..(i + 1) * n], n, &mut x[i * n * k..(i + 1) * n * k], k, false);
            }
            let mut shape = batch.clone();
            shape.push(n);
            if !vector {
                shape.push(k);
            }
            finish(&x, &shape, b)
        } else {
            // X A = B  <=>  A^T X^T = B^T
            let bt = b.transpose(-2, -1)?.contiguous()?;
            let (mut x, k, _) = rhs(&bt, &batch, n, "lu_solve")?;
            for i in 0..count {
                getrs(&a[i * n * n..(i + 1) * n * n], &piv[i * n..(i + 1) * n], n, &mut x[i * n * k..(i + 1) * n * k], k, true);
            }
            let mut shape = batch.clone();
            shape.push(n);
            shape.push(k);
            finish(&x, &shape, b)?.transpose(-2, -1)?.contiguous()
        }
    }

    /// `inv_ex`: the inverse and `info` (non-zero for a singular matrix, whose "inverse" is then inf / nan).
    pub fn inv_ex(&self) -> Result<(Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.inv_ex_complex();
        }
        let (batch, n) = square(self, "inv_ex")?;
        let (lu, piv, info) = self.lu_factor_ex()?;
        let a = lu.to_dtype(DType::F64)?.to_vec::<f64>()?;
        let p: Vec<i32> = piv.to_vec::<i64>()?.into_iter().map(|v| v as i32).collect();
        let infos = info.to_vec::<i64>()?;
        let count: usize = batch.iter().product();
        let mut out = vec![0.0f64; count * n * n];
        for i in 0..count {
            let x = &mut out[i * n * n..(i + 1) * n * n];
            if infos[i] != 0 {
                x.iter_mut().for_each(|v| *v = f64::INFINITY);
                continue;
            }
            for r in 0..n {
                x[r * n + r] = 1.0;
            }
            getrs(&a[i * n * n..(i + 1) * n * n], &p[i * n..(i + 1) * n], n, x, n, false);
        }
        Ok((finish(&out, self.shape(), self)?, info))
    }

    /// `solve_ex`: solves `A X = B` (`left`) or `X A = B`, returning `info` instead of failing on a
    /// singular `A` (whose solution is then nan).
    pub fn solve_ex(a: &Tensor, b: &Tensor, left: bool) -> Result<(Tensor, Tensor)> {
        if a.dtype().is_complex() || b.dtype().is_complex() {
            return Tensor::solve_ex_complex(a, b, left);
        }
        let (lu, piv, info) = a.lu_factor_ex()?;
        let lu64 = lu.to_dtype(DType::F64)?;
        let x = Tensor::lu_solve_packed(&lu64, &piv, b, left)?;
        let bad: Vec<i64> = info.to_vec::<i64>()?;
        if bad.iter().all(|&v| v == 0) {
            return Ok((x.to_dtype(out_dtype(a))?, info));
        }
        let mut data = x.to_vec::<f64>()?;
        let per = data.len() / bad.len().max(1);
        for (i, &v) in bad.iter().enumerate() {
            if v != 0 {
                data[i * per..(i + 1) * per].iter_mut().for_each(|e| *e = f64::NAN);
            }
        }
        Ok((finish(&data, x.shape(), a)?, info))
    }

    /// `cholesky_ex`: the lower (or, with `upper`, upper) Cholesky factor and `info` (0, or the order of
    /// the first leading minor that is not positive definite).
    pub fn cholesky_ex(&self, upper: bool) -> Result<(Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.cholesky_ex_complex(upper);
        }
        let (batch, n) = square(self, "cholesky_ex")?;
        let mut a = self.to_vec::<f64>()?;
        let count: usize = batch.iter().product();
        let mut info = vec![0i32; count];
        for i in 0..count {
            info[i] = potrf_lower(&mut a[i * n * n..(i + 1) * n * n], n);
        }
        let l = finish(&a, self.shape(), self)?;
        let l = if upper { l.transpose(-2, -1)?.contiguous()? } else { l };
        Ok((l, ints(&info, &batch, self)?))
    }

    /// `ldl_factor_ex`: the compact Bunch-Kaufman factorization `LD`, LAPACK's 1-based pivots (negative
    /// for 2x2 blocks) and `info` (non-zero when D is singular). Only the lower triangle of the input is read.
    pub fn ldl_factor_ex(&self) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, n) = square(self, "ldl_factor_ex")?;
        let mut a = self.to_vec::<f64>()?;
        let count: usize = batch.iter().product();
        let mut piv = vec![0i32; count * n];
        let mut info = vec![0i32; count];
        for i in 0..count {
            info[i] = sytrf_lower(&mut a[i * n * n..(i + 1) * n * n], n, &mut piv[i * n..(i + 1) * n]);
        }
        let mut pshape = batch.clone();
        pshape.push(n);
        Ok((finish_vec(a, self.shape(), self)?, ints(&piv, &pshape, self)?, ints(&info, &batch, self)?))
    }

    /// `ldl_solve`: solves `A X = B` from `ldl_factor_ex`'s result.
    pub fn ldl_solve(ld: &Tensor, pivots: &Tensor, b: &Tensor) -> Result<Tensor> {
        let (batch, n) = square(ld, "ldl_solve")?;
        let a = ld.to_vec::<f64>()?;
        let piv: Vec<i32> = pivots.to_vec::<i64>()?.into_iter().map(|p| p as i32).collect();
        let count: usize = batch.iter().product();
        if piv.len() != count * n || piv.iter().any(|&p| p == 0 || p.unsigned_abs() as usize > n) {
            return Err(Error::Msg("ldl_solve: pivots must be LAPACK interchanges as returned by ldl_factor".into()));
        }
        let (mut x, k, vector) = rhs(b, &batch, n, "ldl_solve")?;
        for i in 0..count {
            sytrs_lower(&a[i * n * n..(i + 1) * n * n], &piv[i * n..(i + 1) * n], n, &mut x[i * n * k..(i + 1) * n * k], k);
        }
        let mut shape = batch.clone();
        shape.push(n);
        if !vector {
            shape.push(k);
        }
        finish(&x, &shape, b)
    }
}

/// Householder QR of a row-major `m x n` matrix in LAPACK's convention (`dgeqr2` + `dorg2r`, so the signs agree with
/// NumPy and the reference library): returns `Q` (`m x m` when `complete`, else `m x k`) and `R` (`m x n` / `k x n`), `k = min(m, n)`.
pub fn householder_qr(a: &[f64], m: usize, n: usize, complete: bool) -> (Vec<f64>, Vec<f64>) {
    let k = m.min(n);
    let (r, blocks) = factor_blocked(a, m, n, None);
    let qc = if complete { m } else { k };
    let mut q = scratch(m * qc); // column-major
    q.fill(0.0);
    for i in 0..qc.min(m) {
        q[i * m + i] = 1.0;
    }
    // Q = H_0 H_1 ... built from the right; columns before a block's first are still unit vectors with nothing in its rows
    for block in blocks.iter().rev() {
        block.apply(&mut q[block.j0 * m..], m, qc - block.j0, false);
    }
    let rout = r_rows(&r, m, n, if complete { m } else { k });
    let mut qout = scratch(m * qc);
    transpose_into(&q, qc, m, &mut qout);
    crate::pool::give_typed(r);
    crate::pool::give_typed(q);
    (qout, rout)
}

/// The blocked factorization of [`householder_qr`] of the row-major `m x n` `a`: the column-major `R` and reflections
/// (below its diagonal), and the block reflectors. Each block is also applied (as `Q^T` from the left) to the column-major
/// `m`-row matrix `extra` of the given column count, so that ends as `Q^T extra`.
fn factor_blocked(a: &[f64], m: usize, n: usize, mut extra: Option<(&mut [f64], usize)>) -> (Vec<f64>, Vec<BlockReflector>) {
    let k = m.min(n);
    // column-major working copy: every step runs down columns, and walked through row-major storage each element was a
    // cache miss apart
    let mut r = scratch(m * n);
    transpose_into(a, m, n, &mut r);
    let mut taus = vec![0.0; k];
    // panels of `QR_BLOCK` reflections, each factored column by column inside the panel and then applied to the columns right
    // of it at once as `I - V T V^T` (two matrix products: LAPACK's dgeqrf / dlarft / dlarfb). One reflection at a time
    // over the whole trailing matrix (dgeqr2) ran at memory speed, 4x behind the reference.
    let mut blocks = Vec::new();
    let mut j0 = 0;
    while j0 < k {
        let pe = (j0 + QR_BLOCK).min(k);
        factor_panel(&mut r, m, j0, pe, &mut taus);
        let block = BlockReflector::new(&r, m, j0, &taus[j0..pe]);
        if pe < n {
            block.apply(&mut r[pe * m..], m, n - pe, true);
        }
        if let Some((e, cols)) = extra.as_mut() {
            block.apply(e, m, *cols, true);
        }
        blocks.push(block);
        j0 = pe;
    }
    (r, blocks)
}

/// The first `rows` rows of `R`, row-major, from the column-major factorization `r` (zero below the diagonal).
fn r_rows(r: &[f64], m: usize, n: usize, rows: usize) -> Vec<f64> {
    let mut rout = vec![0.0; rows * n];
    for i in 0..rows.min(m.min(n)) {
        for c in i..n {
            rout[i * n + c] = r[c * m + i];
        }
    }
    rout
}

/// `R` (`min(m, n) x n`, row-major) of [`householder_qr`] without forming `Q` (half the work for a square matrix), and
/// `Q^T B` (`m x nr`, row-major) when the row-major `m x nr` `B` is given.
pub fn householder_r(a: &[f64], m: usize, n: usize, b: Option<(&[f64], usize)>) -> (Vec<f64>, Vec<f64>) {
    let mut bc = b.map(|(bv, nr)| {
        let mut c = scratch(m * nr);
        transpose_into(bv, m, nr, &mut c);
        (c, nr)
    });
    let (r, _) = factor_blocked(a, m, n, bc.as_mut().map(|(c, nr)| (&mut c[..], *nr)));
    let rout = r_rows(&r, m, n, m.min(n));
    crate::pool::give_typed(r);
    let qtb = match bc {
        Some((c, nr)) => {
            let mut out = vec![0.0; m * nr];
            transpose_into(&c, nr, m, &mut out);
            crate::pool::give_typed(c);
            out
        }
        None => Vec::new(),
    };
    (rout, qtb)
}

/// dgeqr2 on columns `j0..pe` of the column-major `m`-row `r`: each reflection is made and applied to the panel's later
/// columns only.
fn factor_panel(r: &mut [f64], m: usize, j0: usize, pe: usize, taus: &mut [f64]) {
    for j in j0..pe {
        let (head, trail) = r.split_at_mut((j + 1) * m);
        let col = &mut head[j * m..];
        let alpha = col[j];
        let xnorm = crate::vecf64::dot(&col[j + 1..], &col[j + 1..]).sqrt();
        if xnorm == 0.0 {
            continue; // H = I
        }
        let beta = -alpha.signum() * alpha.hypot(xnorm);
        let beta = if alpha == 0.0 { -alpha.hypot(xnorm) } else { beta };
        taus[j] = (beta - alpha) / beta;
        let scale = 1.0 / (alpha - beta);
        col[j + 1..].iter_mut().for_each(|v| *v *= scale);
        col[j] = beta;
        reflect(&mut trail[..(pe - j - 1) * m], m, &col[j + 1..], taus[j], j);
    }
}

/// `dst[c * rows + r] = src[r * cols + c]` (a row-major `rows x cols` matrix to column-major), in tiles so that both sides
/// stay in cache (element by element every write was a column apart).
fn transpose_into(src: &[f64], rows: usize, cols: usize, dst: &mut [f64]) {
    const T: usize = 32;
    for r0 in (0..rows).step_by(T) {
        for c0 in (0..cols).step_by(T) {
            for c in c0..(c0 + T).min(cols) {
                for r in r0..(r0 + T).min(rows) {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
}

/// Reflections per block of [`householder_qr`].
const QR_BLOCK: usize = 32;

/// `H_j0 H_j0+1 ... = I - V T V^T` for the reflections stored below the diagonal of columns `j0..j0 + b` of a column-major
/// `m`-row matrix: `V` (`(m - j0) x b`, unit lower trapezoidal) and the upper triangular `T` (`b x b`), both column-major.
struct BlockReflector {
    j0: usize,
    b: usize,
    v: Vec<f64>,
    t: Vec<f64>,
}

impl BlockReflector {
    fn new(r: &[f64], m: usize, j0: usize, taus: &[f64]) -> Self {
        let (b, mp) = (taus.len(), m - j0);
        let mut v = vec![0.0; mp * b];
        for c in 0..b {
            v[c * mp + c] = 1.0;
            v[c * mp + c + 1..(c + 1) * mp].copy_from_slice(&r[(j0 + c) * m + j0 + c + 1..(j0 + c + 1) * m]);
        }
        // LAPACK's dlarft (forward, columnwise): T[c, c] = tau_c, T[..c, c] = -tau_c T[..c, ..c] (V[:, ..c]^T v_c)
        // all the products V[:, i] . v_c at once: W = V^T V (one matrix product instead of b^2 / 2 dot products)
        let mut w = vec![0.0; b * b];
        // SAFETY: `v` is `mp x b` column-major and `w` `b x b`, separate buffers
        unsafe { gemm_add(b, b, mp, w.as_mut_ptr(), 1, b as isize, v.as_ptr(), mp as isize, 1, v.as_ptr(), 1, mp as isize, 1.0) };
        let mut t = vec![0.0; b * b];
        for c in 0..b {
            t[c * b + c] = taus[c];
            if taus[c] == 0.0 {
                continue;
            }
            for i in 0..c {
                t[c * b + i] = -taus[c] * (i..c).map(|p| t[p * b + i] * w[c * b + p]).sum::<f64>();
            }
        }
        Self { j0, b, v, t }
    }

    /// `C <- (I - V T V^T) C`, or with `T^T` when `transpose` (Q^T from the left), on rows `j0..` of the `nc` columns of `cols`
    /// (column-major, `m` rows).
    fn apply(&self, cols: &mut [f64], m: usize, nc: usize, transpose: bool) {
        let (b, mp, j0) = (self.b, m - self.j0, self.j0 as isize);
        if nc == 0 || mp == 0 {
            return;
        }
        let (mut w, mut tw) = (vec![0.0; b * nc], vec![0.0; b * nc]);
        let (vp, tp, c) = (self.v.as_ptr(), self.t.as_ptr(), cols.as_mut_ptr());
        let (t_rs, t_cs) = if transpose { (b as isize, 1) } else { (1, b as isize) };
        // SAFETY: every operand is a whole column-major buffer of the stated extent (`cols` holds `nc` columns of `m` rows and
        // rows `j0..m` are used); `w` and `tw` are separate from what is read into them
        unsafe {
            gemm_add(b, nc, mp, w.as_mut_ptr(), 1, b as isize, vp, mp as isize, 1, c.offset(j0), 1, m as isize, 1.0);
            gemm_add(b, nc, b, tw.as_mut_ptr(), 1, b as isize, tp, t_rs, t_cs, w.as_ptr(), 1, b as isize, 1.0);
            gemm_add(mp, nc, b, c.offset(j0), 1, m as isize, vp, 1, mp as isize, tw.as_ptr(), 1, b as isize, -1.0);
        }
    }
}

/// `c[i, j] += alpha * sum_p a[i, p] b[p, j]` for `m x n` / `m x k` / `k x n` matrices, element `(i, j)` of each at
/// `x + i * rs + j * cs`.
///
/// # Safety
/// Every element named must be in bounds, and `c` must not overlap `a` or `b`.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_add(m: usize, n: usize, k: usize, c: *mut f64, c_rs: isize, c_cs: isize, a: *const f64, a_rs: isize, a_cs: isize, b: *const f64, b_rs: isize, b_cs: isize, alpha: f64) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    #[cfg(feature = "fast-gemm")]
    unsafe {
        // threads pay off from about 4M products
        let par = if crate::hot::in_parallel() || m * n * k < 1 << 22 { ::gemm::Parallelism::None } else { crate::gemm::parallelism() };
        ::gemm::gemm(m, n, k, c, c_cs, c_rs, true, a, a_cs, a_rs, b, b_cs, b_rs, 1.0, alpha, false, false, false, par);
    }
    #[cfg(not(feature = "fast-gemm"))]
    unsafe {
        for j in 0..n as isize {
            for i in 0..m as isize {
                let s: f64 = (0..k as isize).map(|p| *a.offset(i * a_rs + p * a_cs) * *b.offset(p * b_rs + j * b_cs)).sum();
                *c.offset(i * c_rs + j * c_cs) += alpha * s;
            }
        }
    }
}

/// Applies `H = I - tau v v^T` (`v` = `[1, tail]`, acting on rows `j..`) to each column (length `m`) of `cols`.
fn reflect(cols: &mut [f64], m: usize, tail: &[f64], tau: f64, j: usize) {
    let apply = |_: usize, col: &mut [f64]| {
        let t = tau * (col[j] + crate::vecf64::dot(tail, &col[j + 1..]));
        col[j] -= t;
        crate::vecf64::axpy(&mut col[j + 1..], -t, tail);
    };
    // below this the hand-off to other threads costs more than the reflections
    if cols.len() / m.max(1) * (tail.len() + 1) >= 1 << 15 {
        crate::hot::for_chunks_mut(cols, m, apply);
    } else {
        cols.chunks_mut(m.max(1)).enumerate().for_each(|(c, col)| apply(c, col));
    }
}

impl Tensor {
    /// `qr` mode "r": `R` alone (`[..., min(m, n), n]`), without forming `Q` (forward-only, real).
    pub fn qr_r(&self) -> Result<Tensor> {
        let (batch, m, n) = mats(self, "qr")?;
        let a = self.to_vec::<f64>()?;
        let mut rs = Vec::with_capacity(batch.iter().product::<usize>() * m.min(n) * n);
        for i in 0..batch.iter().product() {
            rs.extend_from_slice(&householder_r(&a[i * m * n..(i + 1) * m * n], m, n, None).0);
        }
        let mut shape = batch;
        shape.extend([m.min(n), n]);
        finish_vec(rs, &shape, self)
    }

    /// The least-squares solution of `self X = b` (`[..., m, n]` with `m >= n`, `b` `[..., m, nr]` of the same batch) as
    /// `R^-1 Q^T b`, or `None` unless `||R||_F ||R^-1||_F < 1 / rcond` for every matrix: that bounds `cond_2(A)` from above, so
    /// an SVD solve cutting singular values below `rcond * s_max` would keep them all and give the same solution.
    pub fn lstsq_qr(&self, b: &Tensor, rcond: f64) -> Result<Option<Tensor>> {
        let (batch, m, n) = mats(self, "lstsq")?;
        let real = matches!(self.dtype(), crate::dtype::DType::F32 | crate::dtype::DType::F64);
        if !real || b.dtype() != self.dtype() || m < n || n == 0 || b.ndim() != self.ndim() || b.shape()[..batch.len()] != batch[..] || b.shape()[batch.len()] != m {
            return Ok(None);
        }
        let nr = b.shape()[b.ndim() - 1];
        let (a, bv) = (self.to_vec::<f64>()?, b.to_vec::<f64>()?);
        let mut x = vec![0.0; batch.iter().product::<usize>() * n * nr];
        let mut rinv = scratch(n * n);
        for i in 0..batch.iter().product() {
            let (r, qtb) = householder_r(&a[i * m * n..(i + 1) * m * n], m, n, Some((&bv[i * m * nr..(i + 1) * m * nr], nr)));
            if (0..n).any(|d| r[d * n + d] == 0.0) {
                return Ok(None);
            }
            rinv.fill(0.0);
            (0..n).for_each(|d| rinv[d * n + d] = 1.0);
            crate::linalg::trsm_rows(&r, n, &mut rinv, n, false, false);
            let cond_f = (crate::vecf64::dot(&r, &r) * crate::vecf64::dot(&rinv, &rinv)).sqrt();
            let well_conditioned = cond_f * rcond < 1.0;
            if !well_conditioned {
                return Ok(None); // (NaN too)
            }
            let xi = &mut x[i * n * nr..(i + 1) * n * nr];
            xi.copy_from_slice(&qtb[..n * nr]);
            crate::linalg::trsm_rows(&r, n, xi, nr, false, false);
        }
        crate::pool::give_typed(rinv);
        let mut shape = batch;
        shape.extend([n, nr]);
        Ok(Some(finish_vec(x, &shape, self)?))
    }

    /// `qr` for any `[..., m, n]` shape: `mode` reduced (`complete == false`) or complete, computed with
    /// LAPACK-convention Householder reflections (forward-only).
    pub fn qr_householder(&self, complete: bool) -> Result<(Tensor, Tensor)> {
        if self.dtype().is_complex() {
            return self.qr_complex(complete);
        }
        let (batch, m, n) = mats(self, "qr")?;
        let k = m.min(n);
        let a = self.to_vec::<f64>()?;
        let count: usize = batch.iter().product();
        let (qc, rr) = if complete { (m, m) } else { (k, k) };
        let (qs, rs) = if count == 1 {
            householder_qr(&a, m, n, complete) // one matrix: its buffers are the outputs (no gathering copy)
        } else {
            let mut qs = Vec::with_capacity(count * m * qc);
            let mut rs = Vec::with_capacity(count * rr * n);
            for i in 0..count {
                let (q, r) = householder_qr(&a[i * m * n..(i + 1) * m * n], m, n, complete);
                qs.extend_from_slice(&q);
                rs.extend_from_slice(&r);
                crate::pool::give_typed(q);
            }
            (qs, rs)
        };
        crate::pool::give_typed(a);
        let mut qshape = batch.clone();
        qshape.extend([m, qc]);
        let mut rshape = batch.clone();
        rshape.extend([rr, n]);
        Ok((finish_vec(qs, &qshape, self)?, finish_vec(rs, &rshape, self)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matmul(a: &[f64], b: &[f64], n: usize, k: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * k];
        for i in 0..n {
            for j in 0..k {
                out[i * k + j] = (0..n).map(|t| a[i * n + t] * b[t * k + j]).sum();
            }
        }
        out
    }

    fn sym(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = next();
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        a
    }

    #[test]
    fn lu_and_ldl_solve_symmetric_indefinite_systems() {
        for n in [1usize, 2, 3, 5, 9, 16] {
            for seed in 0..20u64 {
                let mut a = sym(n, seed);
                if seed % 4 == 0 {
                    a[0] = 0.0; // force a 2x2 pivot or an interchange
                }
                let x_true: Vec<f64> = (0..n * 2).map(|i| (i as f64 * 0.37).sin()).collect();
                let b = matmul(&a, &x_true, n, 2);
                let mut ld = a.clone();
                let mut piv = vec![0i32; n];
                if sytrf_lower(&mut ld, n, &mut piv) == 0 {
                    let mut x = b.clone();
                    sytrs_lower(&ld, &piv, n, &mut x, 2);
                    for (u, v) in x.iter().zip(&x_true) {
                        assert!((u - v).abs() < 1e-6, "ldl n={n} seed={seed}");
                    }
                }
                let mut lu = a.clone();
                let mut p = vec![0i32; n];
                if getrf(&mut lu, n, n, &mut p) == 0 {
                    let mut x = b.clone();
                    getrs(&lu, &p, n, &mut x, 2, false);
                    for (u, v) in x.iter().zip(&x_true) {
                        assert!((u - v).abs() < 1e-6, "lu n={n} seed={seed}");
                    }
                    // A^T X = A^T x_true
                    let mut at = vec![0.0; n * n];
                    for i in 0..n {
                        for j in 0..n {
                            at[i * n + j] = a[j * n + i];
                        }
                    }
                    let mut y = matmul(&at, &x_true, n, 2);
                    getrs(&lu, &p, n, &mut y, 2, true);
                    for (u, v) in y.iter().zip(&x_true) {
                        assert!((u - v).abs() < 1e-6, "lu transpose n={n} seed={seed}");
                    }
                }
            }
        }
    }

    #[test]
    fn info_codes() {
        let mut z = vec![0.0; 9];
        let mut piv = vec![0i32; 3];
        assert_eq!(sytrf_lower(&mut z.clone(), 3, &mut piv), 1);
        assert_eq!(getrf(&mut z, 3, 3, &mut piv), 1);
        let mut not_pd = vec![1.0, 2.0, 2.0, 1.0];
        assert_eq!(potrf_lower(&mut not_pd, 2), 2);
        assert_eq!(not_pd[3], -3.0); // the failing pivot is left in place, as LAPACK does
        let mut spd = vec![4.0, 2.0, 2.0, 3.0];
        assert_eq!(potrf_lower(&mut spd, 2), 0);
        assert!((spd[0] - 2.0).abs() < 1e-15 && (spd[2] - 1.0).abs() < 1e-15 && spd[1] == 0.0);
    }
}
