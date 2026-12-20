//! Differentiable Fast Fourier Transform (`fft`, `ifft`, `rfft`, `irfft`, `fft2d`, `ifft2d`),
//! complex arithmetic (`complex_mul`, `complex_abs`), and Short-Time Fourier Transform (`stft`).
//!
//! Complex tensors of logical shape `[..., N]` are stored with a trailing dimension of size 2
//! (`[..., N, 2]` holding `[real, imag]`, matching the reference library's `view_as_real` convention).
//! Because $\text{DFT}^H = N \cdot \text{IDFT}$, the backward pass of [`Tensor::fft`] is
//! `grad.ifft() * N` and the backward pass of [`Tensor::ifft`] is `grad.fft() / N`,
//! making both operations higher-order differentiable!

use crate::DType;
use std::f64::consts::TAU;

use crate::backend::{CpuStorage, Storage};
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::tensor::Tensor;

impl Tensor {
    /// 1D Fast Fourier Transform along the second-to-last axis of a complex tensor
    /// `[..., N, 2]` -> `[..., N, 2]`.
    pub fn fft(&self) -> Result<Tensor> {
        self.fft_impl(false)
    }

    /// 1D Inverse Fast Fourier Transform along the second-to-last axis of a complex tensor
    /// `[..., N, 2]` -> `[..., N, 2]`.
    pub fn ifft(&self) -> Result<Tensor> {
        self.fft_impl(true)
    }

    fn fft_impl(&self, inverse: bool) -> Result<Tensor> {
        let r = self.ndim();
        if r < 2 || self.shape()[r - 1] != 2 {
            return Err(Error::Msg(format!(
                "fft/ifft expects complex tensor of shape [..., N, 2], got {:?}",
                self.shape()
            )));
        }
        if !self.dtype().is_floating_point() {
            return Err(Error::Msg(format!(
                "fft/ifft expects a floating-point dtype, got {:?} (integer input is \
                 rejected instead of truncating the spectrum)",
                self.dtype()
            )));
        }
        let n = self.shape()[r - 2];
        let batch: usize = self.shape()[..r - 2].iter().product();
        let shape = self.shape().to_vec();
        // smooth lengths, several rows, contiguous host f32 / f64 input: rows as the lanes of one vectorized transform,
        // the input read in place and the result written in its dtype into a pooled buffer (the f64 copy of the input,
        // a fresh f64 output and its conversion were three fresh megabytes for 64 x 1024 values, 3x the transform)
        // a strided view (the second axis of `fft2d` is a transposed one) is packed first: it took the slow path, 10x
        let packed = if self.device().is_cpu() && !self.is_contiguous() { Some(self.contiguous()?) } else { None };
        let src = packed.as_ref().unwrap_or(self);
        let guard = if src.device().is_cpu() { Some(src.storage().cpu_ref()?) } else { None };
        let (in32, in64): (Option<&[f32]>, Option<&[f64]>) = match guard.as_deref() {
            Some(CpuStorage::F32(v)) => (src.layout().contiguous_range_in(v.len()).map(|r| &v[r]), None),
            Some(CpuStorage::F64(v)) => (None, src.layout().contiguous_range_in(v.len()).map(|r| &v[r])),
            _ => (None, None),
        };
        let lane = if batch > 1 && n > 0 && (in32.is_some() || in64.is_some()) { lane_plan(n) } else { None };
        let storage = if let Some(lp) = &lane {
            let total = batch * n * 2;
            let (sgn, scale) = if inverse { (-1.0, 1.0 / n as f64) } else { (1.0, 1.0) };
            let lanes = (8192 / n).clamp(1, 8);
            let parallel = total >= 4096;
            let group = if parallel {
                batch.div_ceil(crate::rayon::current_num_threads().max(1) * 2).next_multiple_of(lanes).min(batch)
            } else {
                batch
            };
            macro_rules! lanes_into {
                ($out:expr, $at:expr, $cast:expr) => {{
                    let (at, cast) = ($at, $cast);
                    let args = (n, lanes, &lp.0[..], &lp.1[..], sgn, scale);
                    if parallel {
                        use crate::rayon::prelude::*;
                        $out.par_chunks_mut(2 * n * group)
                            .enumerate()
                            .for_each(|(gi, d)| with_lane_ws(|ws| fft_rows_lanes(&at, d, gi * group, args, cast, ws)));
                    } else {
                        with_lane_ws(|ws| fft_rows_lanes(&at, &mut $out, 0, args, cast, ws));
                    }
                }};
            }
            match (in32, in64) {
                (Some(x), _) => {
                    let mut out = crate::pool::take_f32(total).unwrap_or_else(|| vec![0.0f32; total]);
                    lanes_into!(out, |i: usize| f64::from(x[i]), |v: f64| v as f32);
                    Storage::new_cpu(CpuStorage::F32(out))
                }
                (_, Some(x)) => {
                    let mut out = crate::pool::take::<f64>(total).unwrap_or_else(|| vec![0.0f64; total]);
                    lanes_into!(out, |i: usize| x[i], |v: f64| v);
                    Storage::new_cpu(CpuStorage::F64(out))
                }
                _ => unreachable!("the lane path needs a host f32 or f64 input"),
            }
        } else {
            let data = self.to_vec::<f64>()?;
            let mut out = vec![0.0f64; data.len()];
            // one plan for every row; rows run in parallel when there is enough work
            if n > 0 && batch > 0 {
                let plan = FftPlan::cached(n, inverse);
                if batch > 1 && data.len() >= 4096 {
                    use crate::rayon::prelude::*;
                    out.par_chunks_mut(2 * n)
                        .zip(data.par_chunks(2 * n))
                        .for_each_init(Vec::new, |scratch, (dst, src)| plan.run(src, dst, scratch));
                } else {
                    let mut scratch = Vec::new();
                    for (dst, src) in out.chunks_mut(2 * n).zip(data.chunks(2 * n)) {
                        plan.run(src, dst, &mut scratch);
                    }
                }
            }
            let cpu = CpuStorage::F64(out).to_dtype(&Layout::contiguous(shape.clone()), self.dtype())?;
            Storage::new_cpu(cpu).to_device(&Layout::contiguous(shape.clone()), &self.device())?
        };
        drop(guard);

        Ok(Tensor::from_op(
            storage,
            Layout::contiguous(shape),
            if inverse { "ifft" } else { "fft" },
            vec![self.clone()],
            move |g| {
                let grad_in = if inverse {
                    g.fft()?.div_scalar(n as f64)?
                } else {
                    g.ifft()?.mul_scalar(n as f64)?
                };
                Ok(vec![Some(grad_in)])
            },
        ))
    }

    /// Real-to-complex 1D FFT: converts a real tensor `[..., N]` into complex `[..., N, 2]`
    /// and applies [`Tensor::fft`].
    ///
    /// NOTE — deliberate `rfft` divergence: this returns the FULL two-sided
    /// `[..., N, 2]` spectrum, not the reference library's one-sided `[..., N/2+1]`. The Rust-side
    /// [`Tensor::stft`] and mel frontend consume the full spectrum; Python users get true
    /// reference behaviour from the numpy-backed `oxideon.fft.rfft` shim instead.
    pub fn rfft(&self) -> Result<Tensor> {
        let imag = self.zeros_like()?;
        let complex = Self::stack(&[self.clone(), imag], -1)?;
        complex.fft()
    }

    /// One-sided real FFT along the last axis: real `[..., n]` -> `[..., n / 2 + 1, 2]` (`(re, im)` pairs, the reference
    /// library's `rfft` layout), in the input's float dtype. Rows are transformed in parallel with one shared plan (any
    /// length, O(n log n)); the backward is `n * Re(ifft(g zero-padded to n))`, computed directly unless a graph is being
    /// recorded for a higher-order gradient, where it goes through the differentiable `ifft`.
    pub fn rfft_onesided(&self) -> Result<Tensor> {
        if self.ndim() < 1 || !self.dtype().is_floating_point() {
            return Err(Error::Msg(format!(
                "rfft: expects a real floating-point tensor with at least one dimension, got {:?} {:?}",
                self.dtype(),
                self.shape()
            )));
        }
        let n = self.shape()[self.ndim() - 1];
        let k = n / 2 + 1;
        let rows: usize = self.shape()[..self.ndim() - 1].iter().product();
        // f32 input stays f32 until its row is transformed (widened inside the parallel loop, not in one serial pass)
        let wide = self.dtype() != DType::F32;
        // a contiguous host f32 input is read in place (copying it first was a serial pass over fresh pages)
        let guard = if !wide && self.device().is_cpu() { Some(self.storage().cpu_ref()?) } else { None };
        let borrowed: Option<&[f32]> = guard.as_ref().and_then(|g| match &**g {
            CpuStorage::F32(v) => self.layout().contiguous_range_in(v.len()).map(|r| &v[r]),
            _ => None,
        });
        let owned32: Vec<f32> = if wide || borrowed.is_some() { Vec::new() } else { self.to_vec::<f32>()? };
        let data32: &[f32] = borrowed.unwrap_or(&owned32);
        let data: Vec<f64> = if wide { self.to_vec::<f64>()? } else { Vec::new() };
        let narrow_out = self.dtype() == DType::F32 && self.device().is_cpu();
        // every row writes its whole output, so a pooled buffer's stale contents are overwritten (fresh zeroed pages were
        // faulted in by all the workers at once, which the OS serializes: 64 rows ran only ~3x faster than one)
        let written = n > 0 && rows > 0;
        let mut out = if narrow_out { Vec::new() } else { vec![0.0f64; rows * k * 2] };
        let mut out32 = if !narrow_out {
            Vec::new()
        } else if let Some(buf) = crate::pool::take_f32(rows * k * 2).filter(|_| written) {
            buf
        } else {
            vec![0.0f32; rows * k * 2]
        };
        if n > 0 && rows > 0 {
            // Even lengths: the real row read as n / 2 complex values (x[2j] + i x[2j + 1]) is transformed with a half-length
            // plan and unpacked (X[k] = E[k] + w^k O[k]); half the work and no zero-imaginary copy. Odd lengths and n < 8
            // transform the row as complex data.
            let half = (n % 2 == 0 && n >= 8).then(|| {
                let h = n / 2;
                let tw = cached(&RFFT_TW, (n, false), || {
                    (0..=h)
                        .map(|j| {
                            let a = -TAU * j as f64 / n as f64;
                            (a.cos(), a.sin())
                        })
                        .collect::<Vec<(f64, f64)>>()
                });
                (FftPlan::cached(h, false), tw)
            });
            let plan = if half.is_none() { Some(FftPlan::cached(n, false)) } else { None };
            let row = |ri: usize, dst: &mut [f64], buf: &mut (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)| {
                let (cin, cout, scratch, rowbuf) = buf;
                let src: &[f64] = if wide {
                    &data[ri * n..(ri + 1) * n]
                } else {
                    rowbuf.clear();
                    rowbuf.extend(data32[ri * n..(ri + 1) * n].iter().map(|&x| f64::from(x)));
                    rowbuf
                };
                if let Some((hp, tw)) = &half {
                    let h = n / 2;
                    cout.resize(2 * h, 0.0);
                    hp.run(src, cout, scratch);
                    let (z0r, z0i) = (cout[0], cout[1]);
                    dst[0] = z0r + z0i;
                    dst[1] = 0.0;
                    dst[2 * h] = z0r - z0i;
                    dst[2 * h + 1] = 0.0;
                    for j in 1..h {
                        let (a, b) = (cout[2 * j], cout[2 * j + 1]);
                        let (c, d) = (cout[2 * (h - j)], cout[2 * (h - j) + 1]);
                        let (er, ei) = (0.5 * (a + c), 0.5 * (b - d));
                        let (or_, oi) = (0.5 * (b + d), -0.5 * (a - c));
                        let (wr, wi) = tw[j];
                        dst[2 * j] = er + wr * or_ - wi * oi;
                        dst[2 * j + 1] = ei + wr * oi + wi * or_;
                    }
                } else {
                    cin.resize(2 * n, 0.0);
                    for (c, &x) in cin.chunks_exact_mut(2).zip(src) {
                        c[0] = x;
                        c[1] = 0.0;
                    }
                    cout.resize(2 * n, 0.0);
                    plan.as_ref().unwrap().run(cin, cout, scratch);
                    dst.copy_from_slice(&cout[..2 * k]);
                }
            };
            let parallel = rows > 1 && rows * n >= 4096;
            // groups of rows per task (a task per row was mostly scheduling for short transforms)
            let group = if parallel { (16384 / n.max(1)).clamp(1, 64).min(rows.div_ceil(crate::rayon::current_num_threads().max(1) * 2)).max(1) } else { rows };
            // smooth even lengths: eight rows at a time as the lanes of one vectorized transform
            let lane = if half.is_some() { lane_plan(n / 2) } else { None };
            if let (Some(lp), Some((_, utw))) = (&lane, &half) {
                // groups of whole batches (two-row tasks left the lanes mostly empty)
                let group = if parallel { group.next_multiple_of(4).min(rows) } else { rows };
                macro_rules! lanes_into {
                    ($out:expr, $at:expr, $cast:expr) => {{
                        let (at, cast) = ($at, $cast);
                        if parallel {
                            use crate::rayon::prelude::*;
                            $out.par_chunks_mut(2 * k * group).enumerate().for_each(|(gi, d)| {
                                with_lane_ws(|ws| rfft_rows_lanes(&at, d, gi * group, n, &lp.0, &lp.1, utw, cast, ws))
                            });
                        } else {
                            with_lane_ws(|ws| rfft_rows_lanes(&at, &mut $out, 0, n, &lp.0, &lp.1, utw, cast, ws));
                        }
                    }};
                }
                match (narrow_out, wide) {
                    (true, _) => lanes_into!(out32, |i: usize| f64::from(data32[i]), |v: f64| v as f32),
                    (false, false) => lanes_into!(out, |i: usize| f64::from(data32[i]), |v: f64| v),
                    (false, true) => lanes_into!(out, |i: usize| data[i], |v: f64| v),
                }
            } else if narrow_out {
                // f32 result: each row is computed in f64 and narrowed straight into the output (no f64 result array)
                let work = |gi: usize, dsts: &mut [f32], b: &mut (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), tmp: &mut Vec<f64>| {
                    tmp.resize(2 * k, 0.0);
                    for (j, dst) in dsts.chunks_mut(2 * k).enumerate() {
                        row(gi * group + j, tmp, b);
                        for (d, &v) in dst.iter_mut().zip(tmp.iter()) {
                            *d = v as f32;
                        }
                    }
                };
                if parallel {
                    use crate::rayon::prelude::*;
                    out32.par_chunks_mut(2 * k * group).enumerate().for_each_init(
                        || ((Vec::new(), Vec::new(), Vec::new(), Vec::new()), Vec::new()),
                        |(b, tmp), (gi, dsts)| work(gi, dsts, b, tmp),
                    );
                } else {
                    let (mut b, mut tmp) = ((Vec::new(), Vec::new(), Vec::new(), Vec::new()), Vec::new());
                    work(0, &mut out32, &mut b, &mut tmp);
                }
            } else if parallel {
                use crate::rayon::prelude::*;
                out.par_chunks_mut(2 * k * group).enumerate().for_each_init(
                    || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
                    |b, (gi, dsts)| {
                        for (j, dst) in dsts.chunks_mut(2 * k).enumerate() {
                            row(gi * group + j, dst, b);
                        }
                    },
                );
            } else {
                let mut b = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for (ri, dst) in out.chunks_mut(2 * k).enumerate() {
                    row(ri, dst, &mut b);
                }
            }
        }
        let mut shape = self.shape().to_vec();
        shape.pop();
        shape.extend([k, 2]);
        let dtype = self.dtype();
        let dev = self.device();
        let value = if narrow_out {
            Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out32)), Layout::contiguous(shape.clone()))
        } else {
            Tensor::from_slice_on(&out, &shape, &dev)?.to_dtype(dtype)?
        };
        let in_shape = self.shape().to_vec();
        Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "rfft_onesided", vec![self.clone()], move |g| {
            if crate::tensor::is_grad_enabled() && g.requires_grad() {
                // recorded form: pad the one-sided gradient to n bins, inverse transform, real part times n
                let r = g.ndim();
                let padded = if n > k {
                    let mut zshape = g.shape().to_vec();
                    zshape[r - 2] = n - k;
                    Tensor::cat(&[g.clone(), Tensor::zeros(&zshape, g.dtype(), &g.device())?], (r - 2) as isize)?
                } else {
                    g.narrow((r - 2) as isize, 0, n)?
                };
                return Ok(vec![Some(padded.ifft()?.select(-1, 0)?.mul_scalar(n as f64)?)]);
            }
            let gv = g.to_vec::<f64>()?;
            let mut dx = vec![0.0f64; rows * n];
            if n > 0 && rows > 0 {
                let plan = FftPlan::cached(n, true);
                let row = |src: &[f64], dst: &mut [f64], buf: &mut (Vec<f64>, Vec<f64>, Vec<f64>)| {
                    let (cin, cout, scratch) = buf;
                    cin.clear();
                    cin.extend_from_slice(&src[..2 * k.min(n)]);
                    cin.resize(2 * n, 0.0);
                    cout.resize(2 * n, 0.0);
                    plan.run(cin, cout, scratch);
                    // the inverse plan divides by n; the gradient wants n * Re(ifft)
                    for (d, c) in dst.iter_mut().zip(cout.chunks(2)) {
                        *d = c[0] * n as f64;
                    }
                };
                if rows > 1 && gv.len() >= 4096 {
                    use crate::rayon::prelude::*;
                    dx.par_chunks_mut(n)
                        .zip(gv.par_chunks(2 * k))
                        .for_each_init(|| (Vec::new(), Vec::new(), Vec::new()), |b, (dst, src)| row(src, dst, b));
                } else {
                    let mut b = (Vec::new(), Vec::new(), Vec::new());
                    for (dst, src) in dx.chunks_mut(n).zip(gv.chunks(2 * k)) {
                        row(src, dst, &mut b);
                    }
                }
            }
            Ok(vec![Some(Tensor::from_slice_on(&dx, &in_shape, &dev)?.to_dtype(dtype)?)])
        }))
    }

    /// Complex-to-real 1D IFFT: applies [`Tensor::ifft`] to `[..., N, 2]` and extracts the
    /// real part `[..., N]`.
    pub fn irfft(&self) -> Result<Tensor> {
        self.ifft()?.select(-1, 0)
    }

    /// 2D Fast Fourier Transform over the last two spatial dimensions of a complex tensor
    /// `[..., H, W, 2]` -> `[..., H, W, 2]`.
    pub fn fft2d(&self) -> Result<Tensor> {
        if self.ndim() < 3 || self.shape()[self.ndim() - 1] != 2 {
            return Err(Error::Msg(
                "fft2d expects complex tensor [..., H, W, 2]".into(),
            ));
        }
        let r = self.ndim();
        let w_fft = self.fft()?;
        w_fft
            .transpose((r - 3) as isize, (r - 2) as isize)?
            .fft()?
            .transpose((r - 3) as isize, (r - 2) as isize)
    }

    /// 2D Inverse Fast Fourier Transform over `[..., H, W, 2]` -> `[..., H, W, 2]`.
    pub fn ifft2d(&self) -> Result<Tensor> {
        if self.ndim() < 3 || self.shape()[self.ndim() - 1] != 2 {
            return Err(Error::Msg(
                "ifft2d expects complex tensor [..., H, W, 2]".into(),
            ));
        }
        let r = self.ndim();
        let w_ifft = self.ifft()?;
        w_ifft
            .transpose((r - 3) as isize, (r - 2) as isize)?
            .ifft()?
            .transpose((r - 3) as isize, (r - 2) as isize)
    }

    /// Element-wise complex multiplication of two `[..., 2]` complex tensors:
    /// $(a_r + i a_i)(b_r + i b_i) = (a_r b_r - a_i b_i) + i (a_r b_i + a_i b_r)$.
    pub fn complex_mul(&self, other: &Tensor) -> Result<Tensor> {
        for (what, t) in [("lhs", self), ("rhs", other)] {
            if t.ndim() < 1 || t.shape()[t.ndim() - 1] != 2 {
                return Err(Error::Msg(format!(
                    "complex_mul expects {what} with trailing complex-pair dim 2, got {:?}",
                    t.shape()
                )));
            }
        }
        let ar = self.select(-1, 0)?;
        let ai = self.select(-1, 1)?;
        let br = other.select(-1, 0)?;
        let bi = other.select(-1, 1)?;

        let real = ar.mul(&br)?.sub(&ai.mul(&bi)?)?;
        let imag = ar.mul(&bi)?.add(&ai.mul(&br)?)?;
        Self::stack(&[real, imag], -1)
    }

    /// Magnitude $|z| = \sqrt{\text{re}^2 + \text{im}^2}$ of a `[..., 2]` complex tensor.
    pub fn complex_abs(&self) -> Result<Tensor> {
        if self.ndim() < 1 || self.shape()[self.ndim() - 1] != 2 {
            return Err(Error::Msg(format!(
                "complex_abs expects trailing complex-pair dim 2, got {:?}",
                self.shape()
            )));
        }
        self.norm_p(2.0, &[-1], false)
    }

    /// Short-Time Fourier Transform (`STFT`) on a 1D `[L]` or 2D `[batch, L]` real signal,
    /// returning complex frames `[batch, num_frames, n_fft, 2]`.
    pub fn stft(&self, n_fft: usize, hop_length: usize, hann_window: bool) -> Result<Tensor> {
        let x = if self.ndim() == 1 {
            self.unsqueeze(0)?
        } else if self.ndim() == 2 {
            self.clone()
        } else {
            return Err(Error::Msg(
                "stft expects 1D [L] or 2D [batch, L] signal".into(),
            ));
        };
        let len = x.shape()[1];
        if len < n_fft || hop_length == 0 {
            return Err(Error::Msg(
                "stft: signal shorter than n_fft or hop_length == 0".into(),
            ));
        }

        let window = if hann_window {
            let w_vec: Vec<f64> = (0..n_fft)
                .map(|i| 0.5 * (1.0 - (TAU * (i as f64) / (n_fft as f64)).cos()))
                .collect();
            Some(Tensor::from_slice_on(&w_vec, &[1, n_fft], &x.device())?.to_dtype(x.dtype())?)
        } else {
            None
        };

        let mut frames = Vec::new();
        let mut start = 0usize;
        // `len >= n_fft` was validated above, so `len - n_fft` cannot
        // underflow; the saturating step keeps a giant `hop_length` from
        // overflowing `start` on the final iteration.
        let last_start = len - n_fft;
        while start <= last_start {
            let mut frame = x.narrow(1, start, n_fft)?;
            if let Some(w) = &window {
                frame = frame.mul(w)?;
            }
            frames.push(frame);
            start = start.saturating_add(hop_length);
        }
        let stacked = Self::stack(&frames, 1)?; // [batch, num_frames, n_fft]
        stacked.rfft()
    }
}

/// One transform length, planned once per call and shared by every row: a twiddle table for powers of two, Bluestein's
/// chirp-z for other lengths (the length-`n` DFT as a circular convolution done with power-of-two transforms, O(n log n)),
/// and the direct sum only for short odd lengths. Every other length used to take the O(n^2) direct sum: 64 rows of
/// length 1000 took 0.8 s.
struct FftPlan {
    n: usize,
    inverse: bool,
    kind: PlanKind,
}

enum PlanKind {
    Direct,
    Pow2 { tw: Vec<(f64, f64)> },
    /// Lengths made of 2, 3, 5 and 7: Stockham stages of those radices with a full-circle twiddle table.
    Mixed { factors: Vec<usize>, tw: Vec<(f64, f64)> },
    Bluestein { m: usize, chirp: Vec<(f64, f64)>, fb: Vec<f64>, tw: Vec<(f64, f64)> },
}

/// `exp(-2 pi i k / n)` for `k < n / 2` (forward twiddles; the inverse conjugates them).
fn pow2_twiddles(n: usize) -> Vec<(f64, f64)> {
    (0..n / 2)
        .map(|k| {
            let a = -TAU * k as f64 / n as f64;
            (a.cos(), a.sin())
        })
        .collect()
}

/// In-place radix-2 transform of `n` interleaved complex values with a precomputed twiddle table; `conj` gives the
/// inverse direction. Unscaled.
fn fft_pow2(buf: &mut [f64], n: usize, tw: &[(f64, f64)], conj: bool) {
    if n >= 16 {
        return fft_pow2_stockham(buf, n, tw, conj);
    }
    fft_pow2_small(buf, n, tw, conj)
}

thread_local! {
    /// Split-format workspace of the Stockham transform (two real and two imaginary rows), reused between calls.
    static FFT_WS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `n` as radix-4, 2, 3, 5 and 7 stages (fours first), or `None` when it has another prime factor.
fn mixed_factors(mut n: usize) -> Option<Vec<usize>> {
    let mut f = Vec::new();
    while n % 4 == 0 {
        f.push(4);
        n /= 4;
    }
    for p in [2, 3, 5, 7] {
        while n % p == 0 {
            f.push(p);
            n /= p;
        }
    }
    (n == 1).then_some(f)
}

/// Mixed-radix Stockham transform of `n` interleaved complex values (`factors` from [`mixed_factors`], `tw[t]` =
/// `exp(-2 pi i t / n)`); `conj` gives the inverse direction. Unscaled. Same stage layout as [`fft_pow2_stockham`].
fn fft_mixed(buf: &mut [f64], n: usize, factors: &[usize], tw: &[(f64, f64)], conj: bool) {
    FFT_WS.with(|cell| {
        let mut ws = cell.borrow_mut();
        if ws.len() < 4 * n {
            ws.resize(4 * n, 0.0);
        }
        let (x, y) = ws[..4 * n].split_at_mut(2 * n);
        let (xr, xi) = x.split_at_mut(n);
        let (yr, yi) = y.split_at_mut(n);
        for k in 0..n {
            xr[k] = buf[2 * k];
            xi[k] = buf[2 * k + 1];
        }
        let (mut ar, mut ai, mut br, mut bi) = (xr, xi, yr, yi);
        let sgn = if conj { -1.0 } else { 1.0 };
        let (mut len, mut s) = (n, 1usize);
        for &r in factors {
            let m = len / r;
            let tstep = n / len;
            let st = Stage { m, s, tstep, tw, sgn };
            match r {
                4 => st.radix4(ar, ai, br, bi),
                2 => st.radix::<2>(ar, ai, br, bi),
                3 => st.radix::<3>(ar, ai, br, bi),
                5 => st.radix::<5>(ar, ai, br, bi),
                7 => st.radix::<7>(ar, ai, br, bi),
                _ => unreachable!("mixed_factors yields 2, 3, 4, 5 and 7 only"),
            }
            std::mem::swap(&mut ar, &mut br);
            std::mem::swap(&mut ai, &mut bi);
            len = m;
            s *= r;
        }
        for k in 0..n {
            buf[2 * k] = ar[k];
            buf[2 * k + 1] = ai[k];
        }
    });
}

/// One mixed-radix stage: `m` butterflies of `s` lanes, the twiddle of butterfly `p` and output `k` is `tw[k p tstep]`.
struct Stage<'a> {
    m: usize,
    s: usize,
    tstep: usize,
    tw: &'a [(f64, f64)],
    sgn: f64,
}

impl Stage<'_> {
    fn w(&self, t: usize) -> (f64, f64) {
        let (c, s) = self.tw[t];
        (c, s * self.sgn)
    }

    fn radix4(&self, ar: &[f64], ai: &[f64], br: &mut [f64], bi: &mut [f64]) {
        let (m, s) = (self.m, self.s);
        for p in 0..m {
            let w = [self.w(p * self.tstep), self.w(2 * p * self.tstep), self.w(3 * p * self.tstep)];
            for q in 0..s {
                let i = |j: usize| s * (p + j * m) + q;
                let y = bf4([ar[i(0)], ar[i(1)], ar[i(2)], ar[i(3)]], [ai[i(0)], ai[i(1)], ai[i(2)], ai[i(3)]], self.sgn, w);
                for (k, (re, im)) in y.into_iter().enumerate() {
                    br[s * (4 * p + k) + q] = re;
                    bi[s * (4 * p + k) + q] = im;
                }
            }
        }
    }

    /// A radix-`R` stage as a small direct DFT per butterfly.
    fn radix<const R: usize>(&self, ar: &[f64], ai: &[f64], br: &mut [f64], bi: &mut [f64]) {
        let (m, s) = (self.m, self.s);
        // W_R^(jk) = tw[(jk mod R) n / R], and n / R = tstep * m
        let mut wr = [[(0.0, 0.0); R]; R];
        for (j, row) in wr.iter_mut().enumerate() {
            for (k, w) in row.iter_mut().enumerate() {
                *w = self.w((j * k % R) * self.tstep * m);
            }
        }
        for p in 0..m {
            let mut t = [(1.0, 0.0); R];
            for (k, tk) in t.iter_mut().enumerate().skip(1) {
                *tk = self.w(k * p * self.tstep);
            }
            for q in 0..s {
                let mut x = [(0.0, 0.0); R];
                for (j, xj) in x.iter_mut().enumerate() {
                    *xj = (ar[s * (p + j * m) + q], ai[s * (p + j * m) + q]);
                }
                for k in 0..R {
                    let (mut yr, mut yi) = x[0];
                    for j in 1..R {
                        let (c, sn) = wr[j][k];
                        yr += x[j].0 * c - x[j].1 * sn;
                        yi += x[j].0 * sn + x[j].1 * c;
                    }
                    let (c, sn) = t[k];
                    let o = s * (R * p + k) + q;
                    br[o] = yr * c - yi * sn;
                    bi[o] = yr * sn + yi * c;
                }
            }
        }
    }
}

thread_local! {
    /// Workspace of the batched transforms, kept per thread (a fresh 256 KB one per task meant page faults, which the OS
    /// serializes across threads: 16 threads ran a 64 x 4096 transform slower than 4).
    static LANE_WS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_lane_ws<R>(f: impl FnOnce(&mut Vec<f64>) -> R) -> R {
    LANE_WS.with(|w| f(&mut w.borrow_mut()))
}

/// Batched-transform data by length: the radices and the full-circle twiddles `exp(-2 pi i t / n)`.
static LANE_PLANS: Cache<(Vec<usize>, Vec<(f64, f64)>)> = std::sync::LazyLock::new(Default::default);

/// The batched-transform plan of length `n`, or `None` when `n` has a prime factor above 7.
fn lane_plan(n: usize) -> Option<std::sync::Arc<(Vec<usize>, Vec<(f64, f64)>)>> {
    let factors = mixed_factors(n)?;
    Some(cached(&LANE_PLANS, (n, false), || {
        let tw = (0..n)
            .map(|k| {
                let a = -TAU * k as f64 / n as f64;
                (a.cos(), a.sin())
            })
            .collect();
        (factors, tw)
    }))
}

/// Forward transforms of `lanes` rows at once on split real / imaginary arrays, element `k` of row `b` at
/// `k * lanes + b`: the Stockham stages with their stride starting at `lanes`, so every inner loop runs over at least
/// `lanes` contiguous values and vectorizes across rows (one row at a time, the early stages were scalar). The result
/// is left in `re` / `im`; `wr` / `wi` are workspace. Unscaled.
#[allow(clippy::too_many_arguments)]
fn fft_lanes(re: &mut [f64], im: &mut [f64], wr: &mut [f64], wi: &mut [f64], n: usize, lanes: usize, factors: &[usize], tw: &[(f64, f64)]) {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            // SAFETY: the CPU supports AVX2 and FMA (checked above)
            return unsafe { fft_lanes_avx2(re, im, wr, wi, n, lanes, factors, tw) };
        }
    }
    fft_lanes_body(re, im, wr, wi, n, lanes, factors, tw)
}

/// [`fft_lanes_body`] compiled for AVX2 + FMA (the stages inline into it): four values per instruction instead of two.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fft_lanes_avx2(re: &mut [f64], im: &mut [f64], wr: &mut [f64], wi: &mut [f64], n: usize, lanes: usize, factors: &[usize], tw: &[(f64, f64)]) {
    fft_lanes_body(re, im, wr, wi, n, lanes, factors, tw)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fft_lanes_body(re: &mut [f64], im: &mut [f64], wr: &mut [f64], wi: &mut [f64], n: usize, lanes: usize, factors: &[usize], tw: &[(f64, f64)]) {
    let (mut ar, mut ai, mut br, mut bi) = (re, im, wr, wi);
    let (mut len, mut s, mut swapped) = (n, lanes, false);
    for &r in factors {
        let m = len / r;
        let tstep = n / len;
        match r {
            4 => lanes_stage4(ar, ai, br, bi, m, s, tstep, tw),
            2 => lanes_stage::<2>(ar, ai, br, bi, m, s, tstep, tw),
            3 => lanes_stage::<3>(ar, ai, br, bi, m, s, tstep, tw),
            5 => lanes_stage::<5>(ar, ai, br, bi, m, s, tstep, tw),
            7 => lanes_stage::<7>(ar, ai, br, bi, m, s, tstep, tw),
            _ => unreachable!("mixed_factors yields 2, 3, 4, 5 and 7 only"),
        }
        std::mem::swap(&mut ar, &mut br);
        std::mem::swap(&mut ai, &mut bi);
        swapped = !swapped;
        len = m;
        s *= r;
    }
    if swapped {
        // the result is in the workspace (`ar`), and `br` is the caller's `re` again
        br.copy_from_slice(ar);
        bi.copy_from_slice(ai);
    }
}

/// One radix-4 Stockham stage on `lanes`-wide data: `m` butterflies of `s` values each, input `j` of butterfly `p` at
/// `s (p + j m) + q`, output `k` at `s (4 p + k) + q`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lanes_stage4(ar: &[f64], ai: &[f64], br: &mut [f64], bi: &mut [f64], m: usize, s: usize, tstep: usize, tw: &[(f64, f64)]) {
    // every index below is under `4 m s`, which is the length of all four arrays (`len * s` is `n * lanes` at every stage)
    assert!(ar.len() >= 4 * m * s && ai.len() >= 4 * m * s && br.len() >= 4 * m * s && bi.len() >= 4 * m * s);
    for p in 0..m {
        let w = [tw[p * tstep], tw[2 * p * tstep], tw[3 * p * tstep]];
        let (i0, o0) = (s * p, 4 * s * p);
        for q in 0..s {
            // SAFETY: indices are below `4 m s` (asserted above). Checked indexing kept this loop scalar; it is the
            // inner loop over the rows' lanes that vectorizes
            unsafe {
                let at = |a: &[f64], j: usize| *a.get_unchecked(i0 + j * s * m + q);
                let y = bf4([at(ar, 0), at(ar, 1), at(ar, 2), at(ar, 3)], [at(ai, 0), at(ai, 1), at(ai, 2), at(ai, 3)], 1.0, w);
                for k in 0..4 {
                    *br.get_unchecked_mut(o0 + k * s + q) = y[k].0;
                    *bi.get_unchecked_mut(o0 + k * s + q) = y[k].1;
                }
            }
        }
    }
}

/// One radix-`R` stage (a small direct DFT per butterfly), same layout as [`lanes_stage4`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lanes_stage<const R: usize>(ar: &[f64], ai: &[f64], br: &mut [f64], bi: &mut [f64], m: usize, s: usize, tstep: usize, tw: &[(f64, f64)]) {
    // W_R^(jk) = tw[(jk mod R) n / R], and n / R = tstep * m
    let w: [[(f64, f64); R]; R] = std::array::from_fn(|j| std::array::from_fn(|k| tw[(j * k % R) * tstep * m]));
    assert!(ar.len() >= R * m * s && ai.len() >= R * m * s && br.len() >= R * m * s && bi.len() >= R * m * s);
    for p in 0..m {
        let t: [(f64, f64); R] = std::array::from_fn(|k| tw[k * p * tstep]);
        let (i0, o0) = (s * p, R * s * p);
        for q in 0..s {
            // SAFETY: indices are below `R m s` (asserted above)
            unsafe {
                let at = |a: &[f64], j: usize| *a.get_unchecked(i0 + j * s * m + q);
                for k in 0..R {
                    let (mut sr, mut si) = (at(ar, 0), at(ai, 0));
                    for j in 1..R {
                        let (c, sn) = w[j][k];
                        let (a, b) = (at(ar, j), at(ai, j));
                        sr += a * c - b * sn;
                        si += a * sn + b * c;
                    }
                    let (c, sn) = t[k];
                    *br.get_unchecked_mut(o0 + k * s + q) = sr * c - si * sn;
                    *bi.get_unchecked_mut(o0 + k * s + q) = sr * sn + si * c;
                }
            }
        }
    }
}

/// Complex transforms of the rows `first_row..` (row `r` value `i` of its `2 n` interleaved values is `at(r * 2 n + i)`)
/// into `dst`, `lanes` rows at a time through [`fft_lanes`]; `sgn = -1` conjugates on the way in and out (the inverse,
/// with `scale = 1 / n`). `ws` is reusable workspace.
fn fft_rows_lanes<D: Copy>(
    at: &impl Fn(usize) -> f64,
    dst: &mut [D],
    first_row: usize,
    (n, lanes, factors, tw, sgn, scale): (usize, usize, &[usize], &[(f64, f64)], f64, f64),
    cast: impl Fn(f64) -> D,
    ws: &mut Vec<f64>,
) {
    if ws.len() < 4 * n * lanes {
        ws.resize(4 * n * lanes, 0.0);
    }
    let rows = dst.len() / (2 * n);
    for b0 in (0..rows).step_by(lanes) {
        let nb = lanes.min(rows - b0);
        let (re, rest) = ws[..4 * n * nb].split_at_mut(n * nb);
        let (im, rest) = rest.split_at_mut(n * nb);
        let (wr, wi) = rest.split_at_mut(n * nb);
        for b in 0..nb {
            let base = (first_row + b0 + b) * 2 * n;
            for j in 0..n {
                re[j * nb + b] = at(base + 2 * j);
                im[j * nb + b] = sgn * at(base + 2 * j + 1);
            }
        }
        fft_lanes(re, im, wr, wi, n, nb, factors, tw);
        for b in 0..nb {
            let d = &mut dst[(b0 + b) * 2 * n..][..2 * n];
            for j in 0..n {
                d[2 * j] = cast(re[j * nb + b] * scale);
                d[2 * j + 1] = cast(sgn * im[j * nb + b] * scale);
            }
        }
    }
}

/// One-sided transforms of the real rows `first_row..` (row `r` element `i` is `at(r * n + i)`, `n` even) into `dst`
/// (`n + 2` values a row), eight rows at a time through [`fft_lanes`] on the half-length complex view, then unpacked
/// (`X[k] = E[k] + w^k O[k]` with `utw[k] = exp(-2 pi i k / n)`). `ws` is reusable workspace.
#[allow(clippy::too_many_arguments)]
fn rfft_rows_lanes<D: Copy>(
    at: &impl Fn(usize) -> f64,
    dst: &mut [D],
    first_row: usize,
    n: usize,
    factors: &[usize],
    tw: &[(f64, f64)],
    utw: &[(f64, f64)],
    cast: impl Fn(f64) -> D,
    ws: &mut Vec<f64>,
) {
    let h = n / 2;
    // up to eight rows, with the four workspace arrays within ~256 KB (eight 2048-point rows spilled out of L2)
    let lanes = (8192 / h.max(1)).clamp(1, 8);
    let rows = dst.len() / (n + 2);
    if ws.len() < 4 * h * lanes {
        ws.resize(4 * h * lanes, 0.0);
    }
    for r0 in (0..rows).step_by(lanes) {
        let nb = lanes.min(rows - r0);
        let (re, rest) = ws[..4 * h * nb].split_at_mut(h * nb);
        let (im, rest) = rest.split_at_mut(h * nb);
        let (wr, wi) = rest.split_at_mut(h * nb);
        for b in 0..nb {
            let base = (first_row + r0 + b) * n;
            for j in 0..h {
                re[j * nb + b] = at(base + 2 * j);
                im[j * nb + b] = at(base + 2 * j + 1);
            }
        }
        fft_lanes(re, im, wr, wi, h, nb, factors, tw);
        for b in 0..nb {
            let d = &mut dst[(r0 + b) * (n + 2)..][..n + 2];
            let (z0r, z0i) = (re[b], im[b]);
            d[0] = cast(z0r + z0i);
            d[1] = cast(0.0);
            d[2 * h] = cast(z0r - z0i);
            d[2 * h + 1] = cast(0.0);
            for j in 1..h {
                let (a, bb) = (re[j * nb + b], im[j * nb + b]);
                let (c, dd) = (re[(h - j) * nb + b], im[(h - j) * nb + b]);
                let (er, ei) = (0.5 * (a + c), 0.5 * (bb - dd));
                let (or_, oi) = (0.5 * (bb + dd), -0.5 * (a - c));
                let (wr_, wi_) = utw[j];
                d[2 * j] = cast(er + wr_ * or_ - wi_ * oi);
                d[2 * j + 1] = cast(ei + wr_ * oi + wi_ * or_);
            }
        }
    }
}

/// One radix-4 butterfly: inputs `x0..x3` (real parts `r`, imaginary parts `i`), outputs `y0` and `y1..y3` times the
/// twiddles `w1..w3`; `sgn` is -1 for the inverse direction.
#[inline(always)]
fn bf4(r: [f64; 4], i: [f64; 4], sgn: f64, w: [(f64, f64); 3]) -> [(f64, f64); 4] {
    let (apcr, apci) = (r[0] + r[2], i[0] + i[2]);
    let (amcr, amci) = (r[0] - r[2], i[0] - i[2]);
    let (bpdr, bpdi) = (r[1] + r[3], i[1] + i[3]);
    // sgn * i * (b - d)
    let (jr, ji) = (-sgn * (i[1] - i[3]), sgn * (r[1] - r[3]));
    let rot = |(ur, ui): (f64, f64), (wr, wi): (f64, f64)| (ur * wr - ui * wi, ur * wi + ui * wr);
    [
        (apcr + bpdr, apci + bpdi),
        rot((amcr - jr, amci - ji), w[0]),
        rot((apcr - bpdr, apci - bpdi), w[1]),
        rot((amcr + jr, amci + ji), w[2]),
    ]
}

/// Stockham autosort radix-2 transform on split real / imaginary arrays: no bit reversal, and every stage's inner loop runs over
/// contiguous elements with one twiddle, so it vectorizes (the in-place butterfly read the twiddle table with a stride and
/// swapped interleaved pairs). Same result as [`fft_pow2_small`] up to rounding. Unscaled.
fn fft_pow2_stockham(buf: &mut [f64], n: usize, tw: &[(f64, f64)], conj: bool) {
    FFT_WS.with(|cell| {
        let mut ws = cell.borrow_mut();
        if ws.len() < 4 * n {
            ws.resize(4 * n, 0.0);
        }
        let (x, y) = ws[..4 * n].split_at_mut(2 * n);
        let (xr, xi) = x.split_at_mut(n);
        let (yr, yi) = y.split_at_mut(n);
        for k in 0..n {
            xr[k] = buf[2 * k];
            xi[k] = buf[2 * k + 1];
        }
        let (mut ar, mut ai, mut br, mut bi) = (xr, xi, yr, yi);
        let sgn = if conj { -1.0 } else { 1.0 };
        let (mut len, mut s) = (n, 1usize);
        // radix-4 stages: half the passes over the data of radix-2 ones (a 4096-point transform ran at 1.8 GFLOP/s, bound by
        // its 12 passes); an odd power of two finishes with one radix-2 stage below
        while len >= 4 {
            let m = len / 4;
            let tstep = n / len;
            for p in 0..m {
                let (w1r, w1i) = (tw[p * tstep].0, tw[p * tstep].1 * sgn);
                let (w2r, w2i) = (tw[2 * p * tstep].0, tw[2 * p * tstep].1 * sgn);
                let (w3r, w3i) = (w1r * w2r - w1i * w2i, w1r * w2i + w1i * w2r);
                let (i0, o0) = (s * p, 4 * s * p);
                let (i1, i2, i3) = (i0 + s * m, i0 + 2 * s * m, i0 + 3 * s * m);
                if s < 16 {
                    // early stages: short inner loops, so plain indexing (sixteen slice splits per `p` cost more than the
                    // butterflies: the first stage of a 512-point transform was most of its time)
                    for q in 0..s {
                        let y = bf4(
                            [ar[i0 + q], ar[i1 + q], ar[i2 + q], ar[i3 + q]],
                            [ai[i0 + q], ai[i1 + q], ai[i2 + q], ai[i3 + q]],
                            sgn,
                            [(w1r, w1i), (w2r, w2i), (w3r, w3i)],
                        );
                        for (j, (r, i)) in y.into_iter().enumerate() {
                            br[o0 + j * s + q] = r;
                            bi[o0 + j * s + q] = i;
                        }
                    }
                    continue;
                }
                let (x0r, x1r, x2r, x3r) = (&ar[i0..i0 + s], &ar[i1..i1 + s], &ar[i2..i2 + s], &ar[i3..i3 + s]);
                let (x0i, x1i, x2i, x3i) = (&ai[i0..i0 + s], &ai[i1..i1 + s], &ai[i2..i2 + s], &ai[i3..i3 + s]);
                let (y0r, rest) = br[o0..o0 + 4 * s].split_at_mut(s);
                let (y1r, rest) = rest.split_at_mut(s);
                let (y2r, y3r) = rest.split_at_mut(s);
                let (y0i, rest) = bi[o0..o0 + 4 * s].split_at_mut(s);
                let (y1i, rest) = rest.split_at_mut(s);
                let (y2i, y3i) = rest.split_at_mut(s);
                for q in 0..s {
                    let [(a, b), (c, d), (e, f), (g, h)] = bf4(
                        [x0r[q], x1r[q], x2r[q], x3r[q]],
                        [x0i[q], x1i[q], x2i[q], x3i[q]],
                        sgn,
                        [(w1r, w1i), (w2r, w2i), (w3r, w3i)],
                    );
                    (y0r[q], y0i[q], y1r[q], y1i[q]) = (a, b, c, d);
                    (y2r[q], y2i[q], y3r[q], y3i[q]) = (e, f, g, h);
                }
            }
            std::mem::swap(&mut ar, &mut br);
            std::mem::swap(&mut ai, &mut bi);
            len = m;
            s *= 4;
        }
        while len > 1 {
            let m = len / 2;
            let tstep = n / len;
            if s < 16 {
                // early stages: many short inner loops, so plain indexing (slicing per `p` cost more than the butterflies)
                for p in 0..m {
                    let (wr, wi0) = tw[p * tstep];
                    let wi = wi0 * sgn;
                    let (i0, i1, o0) = (s * p, s * (p + m), 2 * s * p);
                    for q in 0..s {
                        let (xr_, xi_, yr_, yi_) = (ar[i0 + q], ai[i0 + q], ar[i1 + q], ai[i1 + q]);
                        br[o0 + q] = xr_ + yr_;
                        bi[o0 + q] = xi_ + yi_;
                        let (dr, di) = (xr_ - yr_, xi_ - yi_);
                        br[o0 + s + q] = dr * wr - di * wi;
                        bi[o0 + s + q] = dr * wi + di * wr;
                    }
                }
                std::mem::swap(&mut ar, &mut br);
                std::mem::swap(&mut ai, &mut bi);
                len = m;
                s *= 2;
                continue;
            }
            for p in 0..m {
                let (wr, wi0) = tw[p * tstep];
                let wi = wi0 * sgn;
                let (a0r, a1r) = (&ar[s * p..s * p + s], &ar[s * (p + m)..s * (p + m) + s]);
                let (a0i, a1i) = (&ai[s * p..s * p + s], &ai[s * (p + m)..s * (p + m) + s]);
                let (o0r, o1r) = br[2 * s * p..2 * s * p + 2 * s].split_at_mut(s);
                let (o0i, o1i) = bi[2 * s * p..2 * s * p + 2 * s].split_at_mut(s);
                for q in 0..s {
                    let (xr_, xi_, yr_, yi_) = (a0r[q], a0i[q], a1r[q], a1i[q]);
                    o0r[q] = xr_ + yr_;
                    o0i[q] = xi_ + yi_;
                    let (dr, di) = (xr_ - yr_, xi_ - yi_);
                    o1r[q] = dr * wr - di * wi;
                    o1i[q] = dr * wi + di * wr;
                }
            }
            std::mem::swap(&mut ar, &mut br);
            std::mem::swap(&mut ai, &mut bi);
            len = m;
            s *= 2;
        }
        for k in 0..n {
            buf[2 * k] = ar[k];
            buf[2 * k + 1] = ai[k];
        }
    });
}

/// In-place radix-2 butterflies with bit reversal (short transforms, where the split-format round trip is not worth it).
fn fft_pow2_small(buf: &mut [f64], n: usize, tw: &[(f64, f64)], conj: bool) {
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(2 * i, 2 * j);
            buf.swap(2 * i + 1, 2 * j + 1);
        }
    }
    let sgn = if conj { -1.0 } else { 1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        let mut i = 0;
        while i < n {
            for k in 0..half {
                let (wr, wi) = tw[k * step];
                let wi = wi * sgn;
                let (u, v) = (2 * (i + k), 2 * (i + k + half));
                let (vr, vi) = (buf[v] * wr - buf[v + 1] * wi, buf[v] * wi + buf[v + 1] * wr);
                let (ur, ui) = (buf[u], buf[u + 1]);
                buf[u] = ur + vr;
                buf[u + 1] = ui + vi;
                buf[v] = ur - vr;
                buf[v + 1] = ui - vi;
            }
            i += len;
        }
        len <<= 1;
    }
}

type Cache<T> = std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<(usize, bool), std::sync::Arc<T>>>>;
/// Plans by (length, inverse), shared across calls: building one cost `n / 2` sines and cosines, and a Bluestein plan a
/// whole extra transform, on every call (most of a single 4096-point `rfft`).
static PLANS: Cache<FftPlan> = std::sync::LazyLock::new(Default::default);
/// The one-sided real transform's unpacking twiddles, by length.
static RFFT_TW: Cache<Vec<(f64, f64)>> = std::sync::LazyLock::new(Default::default);

/// The cached value for `key`, made by `make` on first use (a full cache starts over: lengths are few in practice).
fn cached<T>(cache: &Cache<T>, key: (usize, bool), make: impl FnOnce() -> T) -> std::sync::Arc<T> {
    if let Some(v) = cache.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return v.clone();
    }
    // built outside the lock (a long Bluestein plan must not stall other lengths); a racing builder's copy is dropped
    let v = std::sync::Arc::new(make());
    let mut map = cache.lock().unwrap_or_else(|p| p.into_inner());
    if map.len() >= 64 {
        map.clear();
    }
    map.entry(key).or_insert(v).clone()
}

impl FftPlan {
    fn cached(n: usize, inverse: bool) -> std::sync::Arc<Self> {
        cached(&PLANS, (n, inverse), || Self::new(n, inverse))
    }

    fn new(n: usize, inverse: bool) -> Self {
        let kind = if n.is_power_of_two() {
            PlanKind::Pow2 { tw: pow2_twiddles(n) }
        } else if n <= 16 {
            PlanKind::Direct
        } else if let Some(factors) = mixed_factors(n) {
            // a direct transform of smooth lengths (STFT frames of 400 or 480 points went through Bluestein's two
            // power-of-two transforms of 1024 points and three chirp passes)
            let tw = (0..n)
                .map(|k| {
                    let a = -TAU * k as f64 / n as f64;
                    (a.cos(), a.sin())
                })
                .collect();
            PlanKind::Mixed { factors, tw }
        } else {
            let m = (2 * n - 1).next_power_of_two();
            let sign = if inverse { 1.0 } else { -1.0 };
            // k^2 reduced mod 2n before scaling keeps the chirp's angle exact for long transforms
            let chirp: Vec<(f64, f64)> = (0..n)
                .map(|k| {
                    let a = sign * std::f64::consts::PI * ((k * k) % (2 * n)) as f64 / n as f64;
                    (a.cos(), a.sin())
                })
                .collect();
            let tw = pow2_twiddles(m);
            let mut fb = vec![0.0f64; 2 * m];
            for k in 0..n {
                let (c, s) = chirp[k];
                fb[2 * k] = c;
                fb[2 * k + 1] = -s;
                if k > 0 {
                    fb[2 * (m - k)] = c;
                    fb[2 * (m - k) + 1] = -s;
                }
            }
            fft_pow2(&mut fb, m, &tw, false);
            PlanKind::Bluestein { m, chirp, fb, tw }
        };
        Self { n, inverse, kind }
    }

    /// Transforms one row (`2n` interleaved values) into `dst`; `scratch` is reused between rows.
    fn run(&self, src: &[f64], dst: &mut [f64], scratch: &mut Vec<f64>) {
        let n = self.n;
        if n == 0 {
            return;
        }
        match &self.kind {
            PlanKind::Direct => {
                dft_direct(src, dst, n, self.inverse);
                return;
            }
            PlanKind::Pow2 { tw } => {
                dst.copy_from_slice(src);
                fft_pow2(dst, n, tw, self.inverse);
            }
            PlanKind::Mixed { factors, tw } => {
                dst.copy_from_slice(src);
                fft_mixed(dst, n, factors, tw, self.inverse);
            }
            PlanKind::Bluestein { m, chirp, fb, tw } => {
                let m = *m;
                scratch.clear();
                scratch.resize(2 * m, 0.0);
                for k in 0..n {
                    let (c, s) = chirp[k];
                    let (xr, xi) = (src[2 * k], src[2 * k + 1]);
                    scratch[2 * k] = xr * c - xi * s;
                    scratch[2 * k + 1] = xr * s + xi * c;
                }
                fft_pow2(scratch, m, tw, false);
                for k in 0..m {
                    let (ar, ai) = (scratch[2 * k], scratch[2 * k + 1]);
                    let (br, bi) = (fb[2 * k], fb[2 * k + 1]);
                    scratch[2 * k] = ar * br - ai * bi;
                    scratch[2 * k + 1] = ar * bi + ai * br;
                }
                fft_pow2(scratch, m, tw, true);
                let inv_m = 1.0 / m as f64;
                for k in 0..n {
                    let (c, s) = chirp[k];
                    let (yr, yi) = (scratch[2 * k] * inv_m, scratch[2 * k + 1] * inv_m);
                    dst[2 * k] = yr * c - yi * s;
                    dst[2 * k + 1] = yr * s + yi * c;
                }
            }
        }
        if self.inverse {
            let inv_n = 1.0 / n as f64;
            for v in dst.iter_mut() {
                *v *= inv_n;
            }
        }
    }
}

/// One transform of one row (plans per call; the batched paths plan once and share it). Kept with the radix-2 routine
/// below as reference implementations the plan is tested against.
#[cfg_attr(not(test), allow(dead_code))]
fn fft_1d_slice(src: &[f64], dst: &mut [f64], n: usize, inverse: bool) {
    FftPlan::new(n, inverse).run(src, dst, &mut Vec::new());
}

#[cfg_attr(not(test), allow(dead_code))]
fn cooley_tukey_in_place(buf: &mut [f64], n: usize, inverse: bool) {
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(2 * i, 2 * j);
            buf.swap(2 * i + 1, 2 * j + 1);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = sign * TAU / (len as f64);
        let (wlen_r, wlen_i) = (angle.cos(), angle.sin());

        let mut i = 0;
        while i < n {
            let (mut wr, mut wi) = (1.0f64, 0.0f64);
            for k in 0..half {
                let u_idx = 2 * (i + k);
                let v_idx = 2 * (i + k + half);
                let (ur, ui) = (buf[u_idx], buf[u_idx + 1]);
                let (vr, vi) = (
                    buf[v_idx] * wr - buf[v_idx + 1] * wi,
                    buf[v_idx] * wi + buf[v_idx + 1] * wr,
                );
                buf[u_idx] = ur + vr;
                buf[u_idx + 1] = ui + vi;
                buf[v_idx] = ur - vr;
                buf[v_idx + 1] = ui - vi;

                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for v in buf.iter_mut() {
            *v *= inv_n;
        }
    }
}

fn dft_direct(src: &[f64], dst: &mut [f64], n: usize, inverse: bool) {
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        let mut sum_r = 0.0f64;
        let mut sum_i = 0.0f64;
        for t in 0..n {
            let angle = sign * TAU * ((k * t) as f64) / (n as f64);
            let (c, s) = (angle.cos(), angle.sin());
            let (xr, xi) = (src[2 * t], src[2 * t + 1]);
            sum_r += xr * c - xi * s;
            sum_i += xr * s + xi * c;
        }
        dst[2 * k] = sum_r * scale;
        dst[2 * k + 1] = sum_i * scale;
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn row_batched_complex_transforms_match_the_direct_sum() {
        for n in [1usize, 2, 6, 16, 20, 49, 200, 1024] {
            for rows in [2usize, 9] {
                let x: Vec<f64> = (0..rows * 2 * n).map(|i| ((i * 7919 % 1013) as f64 / 506.5) - 1.0).collect();
                let t = Tensor::from_slice(&x, &[rows, n, 2]).unwrap();
                for inverse in [false, true] {
                    let got = if inverse { t.ifft() } else { t.fft() }.unwrap().to_vec::<f64>().unwrap();
                    for r in 0..rows {
                        let mut want = vec![0.0; 2 * n];
                        dft_direct(&x[r * 2 * n..(r + 1) * 2 * n], &mut want, n, inverse);
                        let scale = want.iter().fold(1.0f64, |a, v| a.max(v.abs()));
                        let err = want.iter().zip(&got[r * 2 * n..]).fold(0.0f64, |a, (w, g)| a.max((w - g).abs()));
                        assert!(err <= 1e-11 * scale, "n={n} rows={rows} inverse={inverse} err={err}");
                    }
                }
            }
        }
    }

    #[test]
    fn row_batched_real_transforms_match_the_direct_sum() {
        let mut state = 11u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for n in [8usize, 10, 12, 16, 18, 20, 28, 30, 64, 200, 400, 1000, 2048, 4096] {
            let lp = lane_plan(n / 2).expect("smooth length");
            let utw: Vec<(f64, f64)> = (0..=n / 2).map(|j| (-TAU * j as f64 / n as f64).sin_cos()).map(|(s, c)| (c, s)).collect();
            for rows in [1usize, 3, 8, 11] {
                let x: Vec<f64> = (0..rows * n).map(|_| rnd()).collect();
                let mut got = vec![0.0; rows * (n + 2)];
                rfft_rows_lanes(&|i: usize| x[i], &mut got, 0, n, &lp.0, &lp.1, &utw, |v: f64| v, &mut Vec::new());
                for r in 0..rows {
                    let src: Vec<f64> = x[r * n..(r + 1) * n].iter().flat_map(|&v| [v, 0.0]).collect();
                    let mut want = vec![0.0; 2 * n];
                    dft_direct(&src, &mut want, n, false);
                    let scale = want.iter().fold(1.0f64, |a, v| a.max(v.abs()));
                    let err = want[..n + 2].iter().zip(&got[r * (n + 2)..(r + 1) * (n + 2)]).fold(0.0f64, |a, (w, g)| a.max((w - g).abs()));
                    assert!(err <= 1e-11 * scale, "n={n} rows={rows} row={r} err={err}");
                }
            }
        }
    }

    #[test]
    fn planned_transforms_match_the_direct_sum_for_every_length() {
        let mut state = 7u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for n in (1..=70).chain([100, 127, 128, 200, 210, 343, 400, 480, 1000, 1001, 1023, 1029, 1200]) {
            let src: Vec<f64> = (0..2 * n).map(|_| rnd()).collect();
            for inverse in [false, true] {
                let (mut want, mut got) = (vec![0.0; 2 * n], vec![0.0; 2 * n]);
                dft_direct(&src, &mut want, n, inverse);
                FftPlan::new(n, inverse).run(&src, &mut got, &mut Vec::new());
                let scale = want.iter().fold(1.0f64, |a, v| a.max(v.abs()));
                let err = want.iter().zip(&got).fold(0.0f64, |a, (w, g)| a.max((w - g).abs()));
                assert!(err <= 1e-11 * scale, "n={n} inverse={inverse} err={err}");
                let mut one = vec![0.0; 2 * n];
                fft_1d_slice(&src, &mut one, n, inverse);
                assert_eq!(one, got);
                if n.is_power_of_two() {
                    let mut ct = src.clone();
                    cooley_tukey_in_place(&mut ct, n, inverse);
                    assert!(want.iter().zip(&ct).all(|(w, c)| (w - c).abs() <= 1e-10 * scale));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in `[-1, 1)`.
    fn values(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f64 / (1u64 << 23) as f64) - 1.0
            })
            .collect()
    }

    fn complex_tensor(n: usize, seed: u64) -> Tensor {
        Tensor::from_slice(&values(2 * n, seed), &[n, 2]).unwrap()
    }

    /// O(n^2) DFT/IDFT over interleaved `[re, im]` pairs, independent of the
    /// Cooley-Tukey path: fresh angles per element, no twiddle recurrence.
    fn naive_dft(src: &[f64], inverse: bool) -> Vec<f64> {
        let n = src.len() / 2;
        let sign = if inverse { 1.0 } else { -1.0 };
        let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
        let mut dst = vec![0.0; src.len()];
        for k in 0..n {
            let mut sr = 0.0;
            let mut si = 0.0;
            for t in 0..n {
                let angle = sign * TAU * (k * t) as f64 / (n as f64);
                let (c, s) = (angle.cos(), angle.sin());
                sr += src[2 * t] * c - src[2 * t + 1] * s;
                si += src[2 * t] * s + src[2 * t + 1] * c;
            }
            dst[2 * k] = sr * scale;
            dst[2 * k + 1] = si * scale;
        }
        dst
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

    /// Power-of-two sizes take the Cooley-Tukey path, the rest the direct
    /// DFT; both must match an independent naive reference.
    #[test]
    fn fft_matches_naive_dft_for_many_sizes() {
        for n in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 31, 32, 33, 64, 100, 127, 128, 129, 256,
        ] {
            let x = complex_tensor(n, 7);
            let src = x.to_vec::<f64>().unwrap();
            let got = x.fft().unwrap().to_vec::<f64>().unwrap();
            let want = naive_dft(&src, false);
            // the twiddle recurrence drifts a little for large power-of-two sizes
            let tol = if n.is_power_of_two() {
                1e-9 * (n as f64)
            } else {
                1e-9
            };
            assert_close(&got, &want, tol, &format!("fft n={n}"));
        }
    }

    #[test]
    fn ifft_matches_naive_inverse_dft() {
        for n in [0usize, 1, 2, 3, 5, 8, 9, 16, 33, 64, 100, 128] {
            let x = complex_tensor(n, 11);
            let src = x.to_vec::<f64>().unwrap();
            let got = x.ifft().unwrap().to_vec::<f64>().unwrap();
            let want = naive_dft(&src, true);
            let tol = if n.is_power_of_two() {
                1e-9 * (n as f64)
            } else {
                1e-9
            };
            assert_close(&got, &want, tol, &format!("ifft n={n}"));
        }
    }

    #[test]
    fn ifft_inverts_fft_roundtrip() {
        for n in [0usize, 1, 4, 7, 16, 33, 128] {
            let x = complex_tensor(n, 13);
            let src = x.to_vec::<f64>().unwrap();
            let back = x.fft().unwrap().ifft().unwrap().to_vec::<f64>().unwrap();
            assert_close(&back, &src, 1e-9, &format!("roundtrip n={n}"));
        }
    }

    #[test]
    fn fft_maps_batches_independently() {
        let n = 9;
        let rows: Vec<f64> = (0..2).flat_map(|b| values(2 * n, 100 + b)).collect();
        let x = Tensor::from_slice(&rows, &[2, n, 2]).unwrap();
        let got = x.fft().unwrap().to_vec::<f64>().unwrap();
        for b in 0..2 {
            let want = naive_dft(&rows[b * 2 * n..(b + 1) * 2 * n], false);
            assert_close(
                &got[b * 2 * n..(b + 1) * 2 * n],
                &want,
                1e-9,
                &format!("batch {b}"),
            );
        }
    }

    #[test]
    fn rfft_then_irfft_recovers_real_signal() {
        let x = Tensor::from_slice(&values(24, 17), &[24]).unwrap();
        let back = x.rfft().unwrap().irfft().unwrap().to_vec::<f64>().unwrap();
        assert_close(&back, &values(24, 17), 1e-9, "rfft/irfft");
    }

    #[test]
    fn fft2d_matches_separable_reference() {
        for (h, w) in [(4usize, 4usize), (3, 5)] {
            let x = Tensor::from_slice(&values(2 * h * w, 19), &[h, w, 2]).unwrap();
            let src = x.to_vec::<f64>().unwrap();
            // rows, then columns
            let mut tmp = vec![0.0; src.len()];
            for r in 0..h {
                let row = naive_dft(&src[r * 2 * w..(r + 1) * 2 * w], false);
                tmp[r * 2 * w..(r + 1) * 2 * w].copy_from_slice(&row);
            }
            let mut want = vec![0.0; src.len()];
            for c in 0..w {
                let col: Vec<f64> = (0..h)
                    .flat_map(|r| [tmp[(r * w + c) * 2], tmp[(r * w + c) * 2 + 1]])
                    .collect();
                let col_fft = naive_dft(&col, false);
                for r in 0..h {
                    want[(r * w + c) * 2] = col_fft[2 * r];
                    want[(r * w + c) * 2 + 1] = col_fft[2 * r + 1];
                }
            }
            let got = x.fft2d().unwrap().to_vec::<f64>().unwrap();
            assert_close(&got, &want, 1e-9, &format!("fft2d {h}x{w}"));
            let back = x
                .fft2d()
                .unwrap()
                .ifft2d()
                .unwrap()
                .to_vec::<f64>()
                .unwrap();
            assert_close(&back, &src, 1e-9, &format!("fft2d roundtrip {h}x{w}"));
        }
    }

    #[test]
    fn complex_mul_and_abs_match_hand_computed_values() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, -4.0], &[2, 2]).unwrap();
        let b = Tensor::from_slice(&[3.0, 4.0, 1.0, 1.0], &[2, 2]).unwrap();
        let got = a.complex_mul(&b).unwrap().to_vec::<f64>().unwrap();
        // (1+2i)(3+4i) = -5+10i, (3-4i)(1+i) = 7-i
        assert_close(&got, &[-5.0, 10.0, 7.0, -1.0], 0.0, "complex_mul");
        let mag = a.complex_abs().unwrap().to_vec::<f64>().unwrap();
        assert_close(&mag, &[5.0f64.sqrt(), 5.0], 1e-12, "complex_abs");
    }

    #[test]
    fn stft_frames_match_manual_framing() {
        let signal = values(16, 23);
        let x = Tensor::from_slice(&signal, &[16]).unwrap();
        let out = x.stft(8, 4, false).unwrap();
        assert_eq!(out.shape(), &[1usize, 3, 8, 2]);
        let got = out.to_vec::<f64>().unwrap();
        for (f, start) in [0usize, 4, 8].iter().enumerate() {
            let frame: Vec<f64> = signal[*start..*start + 8]
                .iter()
                .flat_map(|&v| [v, 0.0])
                .collect();
            let want = naive_dft(&frame, false);
            assert_close(
                &got[f * 16..(f + 1) * 16],
                &want,
                1e-9,
                &format!("frame {f}"),
            );
        }
    }

    #[test]
    fn stft_hann_window_differs_and_stays_finite() {
        let x = Tensor::from_slice(&values(16, 29), &[16]).unwrap();
        let plain = x.stft(8, 4, false).unwrap().to_vec::<f64>().unwrap();
        let hann = x.stft(8, 4, true).unwrap().to_vec::<f64>().unwrap();
        assert!(hann.iter().all(|v| v.is_finite()));
        let diff: f64 = hann
            .iter()
            .zip(plain.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-6, "hann window must change the spectrum");
    }

    #[test]
    fn fft_and_stft_reject_bad_shapes() {
        assert!(
            Tensor::from_slice(&[1.0, 2.0], &[2])
                .unwrap()
                .fft()
                .is_err()
        );
        assert!(
            Tensor::from_slice(&[1.0; 6], &[2, 3])
                .unwrap()
                .fft()
                .is_err()
        );
        assert!(
            Tensor::from_slice(&[1.0; 4], &[2, 2])
                .unwrap()
                .fft2d()
                .is_err()
        );
        assert!(
            Tensor::from_slice(&[1.0; 8], &[2, 2, 2])
                .unwrap()
                .ifft2d()
                .is_ok()
        );
        let short = Tensor::from_slice(&[1.0; 4], &[4]).unwrap();
        assert!(short.stft(8, 4, false).is_err());
        let ok = Tensor::from_slice(&[1.0; 16], &[16]).unwrap();
        assert!(ok.stft(8, 0, false).is_err());
        let bad_rank = Tensor::from_slice(&[1.0; 16], &[2, 2, 4]).unwrap();
        assert!(bad_rank.stft(4, 2, false).is_err());
    }

    /// The DFT is linear: check the autograd rule against central differences.
    #[test]
    fn fft_backward_matches_finite_differences() {
        for n in [7usize, 8] {
            let base = values(2 * n, 31);
            let x = Tensor::from_slice(&base, &[n, 2])
                .unwrap()
                .requires_grad_(true);
            x.fft().unwrap().sum().unwrap().backward().unwrap();
            let analytic = x.grad().unwrap().to_vec::<f64>().unwrap();
            let e = 1e-6;
            for i in 0..base.len() {
                let mut up = base.clone();
                up[i] += e;
                let mut dn = base.clone();
                dn[i] -= e;
                let lp = Tensor::from_slice(&up, &[n, 2])
                    .unwrap()
                    .fft()
                    .unwrap()
                    .sum()
                    .unwrap()
                    .item::<f64>()
                    .unwrap();
                let lm = Tensor::from_slice(&dn, &[n, 2])
                    .unwrap()
                    .fft()
                    .unwrap()
                    .sum()
                    .unwrap()
                    .item::<f64>()
                    .unwrap();
                let numeric = (lp - lm) / (2.0 * e);
                assert!(
                    (analytic[i] - numeric).abs() <= 1e-5,
                    "n={n} element {i}: {} vs {numeric}",
                    analytic[i]
                );
            }
        }
    }

    /// Hand-computed DFT values (independent of any FFT code path, verifiable by hand
    /// from the DFT sum): impulse -> ones, and DFT([1,2,3,4]) = [10, -2+2i, -2, -2-2i].
    #[test]
    fn fft_matches_hand_computed_dft_values() {
        let imp = Tensor::from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[4, 2]).unwrap();
        let got = imp.fft().unwrap().to_vec::<f64>().unwrap();
        assert_close(
            &got,
            &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            1e-12,
            "impulse",
        );
        let x = Tensor::from_slice(&[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0], &[4, 2]).unwrap();
        let got = x.fft().unwrap().to_vec::<f64>().unwrap();
        assert_close(
            &got,
            &[10.0, 0.0, -2.0, 2.0, -2.0, 0.0, -2.0, -2.0],
            1e-12,
            "dft 1..4",
        );
        // ifft inverts to the original samples.
        let back = x.fft().unwrap().ifft().unwrap().to_vec::<f64>().unwrap();
        assert_close(
            &back,
            &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
            1e-12,
            "dft 1..4 roundtrip",
        );
    }

    /// The DC bin of a spectrum equals the sum of the windowed signal. For an all-ones
    /// signal under the periodic Hann window, that sum is exactly n_fft / 2 (each window
    /// value averages 1/2), which pins both the window formula and its normalization
    /// without duplicating the formula.
    #[test]
    fn stft_hann_dc_bin_equals_window_sum() {
        let x = Tensor::from_slice(&[1.0f64; 8], &[8]).unwrap();
        let out = x.stft(8, 8, true).unwrap();
        assert_eq!(out.shape(), &[1usize, 1, 8, 2]);
        let got = out.to_vec::<f64>().unwrap();
        assert_close(&got[0..2], &[4.0, 0.0], 1e-12, "hann dc bin");
    }

    /// Like the reference library (`fft` on an integer tensor raises), the FFT rejects
    /// non-floating dtypes instead of silently truncating the spectrum back to int.
    #[test]
    fn fft_rejects_non_float_dtypes() {
        use crate::dtype::{DType, bf16, f16};
        for dtype in [DType::U8, DType::I32, DType::I64, DType::Bool] {
            let x = Tensor::zeros(&[4, 2], dtype, &crate::backend::Device::Cpu).unwrap();
            assert!(x.fft().is_err(), "fft must reject {dtype:?}");
            assert!(x.ifft().is_err(), "ifft must reject {dtype:?}");
        }
        let f16x = Tensor::from_slice(&[f16::from_bits(0x3C00); 8], &[4, 2]).unwrap();
        assert!(f16x.fft().is_ok());
        let bf16x = Tensor::from_slice(&[bf16::from_bits(0x3F80); 8], &[4, 2]).unwrap();
        assert!(bf16x.ifft().is_ok());
        let f32x = Tensor::zeros(&[4, 2], DType::F32, &crate::backend::Device::Cpu).unwrap();
        assert!(f32x.fft().is_ok());
        let real = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        assert!(real.rfft().is_ok());
    }

    /// `complex_mul`/`complex_abs` promise complex-pair semantics, so a trailing dim
    /// other than 2 must error rather than silently operate on the wrong lanes.
    #[test]
    fn complex_ops_reject_non_pair_trailing_dim() {
        let a = Tensor::from_slice(&[1.0f64; 12], &[4, 3]).unwrap();
        let b = Tensor::from_slice(&[2.0f64; 12], &[4, 3]).unwrap();
        assert!(a.complex_mul(&b).is_err());
        assert!(a.complex_abs().is_err());
        let ok_a = Tensor::from_slice(&[1.0f64; 8], &[4, 2]).unwrap();
        let ok_b = Tensor::from_slice(&[2.0f64; 8], &[4, 2]).unwrap();
        assert!(ok_a.complex_mul(&ok_b).is_ok());
        assert!(ok_a.complex_abs().is_ok());
    }

    /// DELIBERATE the reference library divergence, pinned: Rust `Tensor::rfft` returns the FULL
    /// two-sided `[..., N, 2]` spectrum (plain `fft` of a zero-imag signal), NOT the
    /// one-sided `[..., N/2+1]` of `rfft`. Rationale: the Rust-side `stft`
    /// and mel frontend consume the full spectrum and slice what they need, while the
    /// Python `oxideon.fft.rfft` shim is numpy-backed with true reference behaviour — so no
    /// Python user ever sees this shape.
    #[test]
    fn rfft_returns_full_two_sided_spectrum() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let got = x.rfft().unwrap();
        assert_eq!(got.shape(), &[4usize, 2]);
        let flat = got.to_vec::<f64>().unwrap();
        assert_close(
            &flat,
            &[10.0, 0.0, -2.0, 2.0, -2.0, 0.0, -2.0, -2.0],
            1e-12,
            "rfft full spectrum",
        );
        // ...and irfft inverts it back to the real signal.
        let back = got.irfft().unwrap().to_vec::<f64>().unwrap();
        assert_close(&back, &[1.0, 2.0, 3.0, 4.0], 1e-12, "irfft");
    }
}

#[cfg(test)]
mod fft_bench {
    // `cargo test --release fft_bench -- --ignored --nocapture`: microseconds per power-of-two transform
    use super::*;
    #[test]
    #[ignore]
    fn bench_batched_complex() {
        for &(rows, n) in &[(64usize, 1024usize), (64, 1023), (8, 1024)] {
            let x: Vec<f64> = (0..rows * n * 2).map(|i| (i as f64 * 0.37).sin()).collect();
            let t = Tensor::from_slice(&x, &[rows, n, 2]).unwrap();
            t.fft().unwrap();
            let st = std::time::Instant::now();
            for _ in 0..50 {
                t.fft().unwrap();
            }
            let us = st.elapsed().as_secs_f64() * 1e6 / 50.0;
            let st = std::time::Instant::now();
            for _ in 0..50 {
                t.to_vec::<f64>().unwrap();
            }
            println!("fft {rows}x{n}: {us:.0} us (to_vec {:.0} us)", st.elapsed().as_secs_f64() * 1e6 / 50.0);
        }
    }

    #[test]
    #[ignore]
    fn bench_lanes_vs_rows() {
        for &(n, lanes) in &[(1024usize, 8usize), (1024, 4), (400, 8), (4096, 4)] {
            let lp = lane_plan(n).unwrap();
            let src: Vec<f64> = (0..2 * n * lanes).map(|i| (i as f64 * 0.37).sin()).collect();
            let mut re: Vec<f64> = (0..n * lanes).map(|i| src[2 * i]).collect();
            let mut im: Vec<f64> = (0..n * lanes).map(|i| src[2 * i + 1]).collect();
            let (mut wr, mut wi) = (vec![0.0; n * lanes], vec![0.0; n * lanes]);
            let reps = 2000;
            let st = std::time::Instant::now();
            for _ in 0..reps {
                fft_lanes(&mut re, &mut im, &mut wr, &mut wi, n, lanes, &lp.0, &lp.1);
            }
            let lane_us = st.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let plan = FftPlan::new(n, false);
            let (mut dst, mut sc) = (vec![0.0; 2 * n], Vec::new());
            let st = std::time::Instant::now();
            for _ in 0..reps {
                for r in 0..lanes {
                    plan.run(&src[r * 2 * n..(r + 1) * 2 * n], &mut dst, &mut sc);
                }
            }
            let row_us = st.elapsed().as_secs_f64() * 1e6 / reps as f64;
            println!("n={n} lanes={lanes}: lanes {lane_us:.1} us, per-row {row_us:.1} us for {lanes} rows");
        }
    }

    #[test]
    #[ignore]
    fn bench_pow2_row() {
        for &n in &[256usize, 1024, 65536] {
            let plan = FftPlan::new(n, false);
            let src: Vec<f64> = (0..2 * n).map(|i| (i as f64 * 0.37).sin()).collect();
            let mut dst = vec![0.0; 2 * n];
            let mut sc = Vec::new();
            let reps = (4_000_000 / n).max(4);
            plan.run(&src, &mut dst, &mut sc);
            let t = std::time::Instant::now();
            for _ in 0..reps {
                plan.run(&src, &mut dst, &mut sc);
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            println!("n={n}: {us:.2} us per transform");
        }
    }
}
