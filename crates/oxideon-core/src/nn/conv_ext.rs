//! Convolution and pooling pieces the layer set lacked: grouped / depthwise [`conv1d_grouped`],
//! [`max_pool2d_with_indices`] with its inverse [`max_unpool2d`], [`adaptive_max_pool`] for any number of spatial
//! dimensions, and the [`Fold`] / [`Unfold`] modules.

use super::Module;
use crate::error::{Error, Result};
use crate::backend::{CpuStorage, Storage};
use crate::dtype::DType;
use crate::tensor::Tensor;

/// 1-D convolution with `groups` (`groups == in_channels` is depthwise). `x` is `[N, C, L]`, `weight`
/// `[O, C / groups, K]`.
pub fn conv1d_grouped(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> Result<Tensor> {
    if x.ndim() != 3 || weight.ndim() != 3 {
        return Err(Error::Msg("conv1d_grouped: expects x [N, C, L] and weight [O, C/groups, K]".into()));
    }
    let y = x.unsqueeze(2)?.conv2d_grouped(&weight.unsqueeze(2)?, bias, (1, stride), (0, padding), (1, dilation), groups)?;
    y.squeeze_axis(2)
}

/// Max pooling that also returns, for every output element, the flat index (`row * W + col`) of its maximum within
/// the input plane. The values are differentiable.
pub fn max_pool2d_with_indices(
    x: &Tensor,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
) -> Result<(Tensor, Tensor)> {
    if x.ndim() != 4 {
        return Err(Error::Msg("max_pool2d_with_indices: expects [N, C, H, W]".into()));
    }
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    if kernel.0 > h + 2 * padding.0 || kernel.1 > w + 2 * padding.1 || stride.0 == 0 || stride.1 == 0 {
        return Err(Error::Msg("max_pool2d_with_indices: the window does not fit the padded input".into()));
    }
    let oh = (h + 2 * padding.0 - kernel.0) / stride.0 + 1;
    let ow = (w + 2 * padding.1 - kernel.1) / stride.1 + 1;
    let data = x.to_vec::<f64>()?;
    let mut idx = Vec::with_capacity(n * c * oh * ow);
    for plane in 0..n * c {
        let base = plane * h * w;
        for i in 0..oh {
            for j in 0..ow {
                let mut best = (f64::NEG_INFINITY, usize::MAX);
                for ki in 0..kernel.0 {
                    for kj in 0..kernel.1 {
                        let (r, col) = ((i * stride.0 + ki) as isize - padding.0 as isize, (j * stride.1 + kj) as isize - padding.1 as isize);
                        if r < 0 || col < 0 || r >= h as isize || col >= w as isize {
                            continue;
                        }
                        let flat = r as usize * w + col as usize;
                        let v = data[base + flat];
                        if v > best.0 || best.1 == usize::MAX || v.is_nan() {
                            best = (v, flat);
                        }
                    }
                }
                idx.push(best.1 as i64);
            }
        }
    }
    let indices = Tensor::from_slice_on(&idx, &[n, c, oh, ow], &x.device())?;
    let values = x.reshape(&[n, c, h * w])?.gather(2, &indices.reshape(&[n, c, oh * ow])?)?.reshape(&[n, c, oh, ow])?;
    Ok((values, indices))
}

/// Puts the pooled `values` back at their `indices` in a zero tensor of `output_size = (H, W)`
/// 
pub fn max_unpool2d(values: &Tensor, indices: &Tensor, output_size: (usize, usize)) -> Result<Tensor> {
    if values.ndim() != 4 || values.shape() != indices.shape() {
        return Err(Error::Msg("max_unpool2d: values and indices must be [N, C, H', W'] of the same shape".into()));
    }
    let (n, c) = (values.shape()[0], values.shape()[1]);
    let plane = output_size.0 * output_size.1;
    if indices.to_vec::<i64>()?.iter().any(|&i| i < 0 || i as usize >= plane) {
        return Err(Error::Msg("max_unpool2d: an index lies outside the output plane".into()));
    }
    let flat_v = values.reshape(&[n, c, values.numel() / (n * c).max(1)])?;
    let flat_i = indices.reshape(&[n, c, indices.numel() / (n * c).max(1)])?;
    // assign, not add: with overlapping windows one input element can be the maximum of several windows
    Tensor::zeros(&[n, c, plane], values.dtype(), &values.device())?
        .scatter(2, &flat_i, &flat_v)?
        .reshape(&[n, c, output_size.0, output_size.1])
}

/// Adaptive max pooling of `[N, C, spatial...]` to `output_size` (`None` keeps a dimension). Windows follow the reference library:
/// `[floor(i * in / out), ceil((i + 1) * in / out))`.
pub fn adaptive_max_pool(x: &Tensor, output_size: &[Option<usize>]) -> Result<Tensor> {
    if x.ndim() < 3 || output_size.len() != x.ndim() - 2 {
        return Err(Error::Msg("adaptive_max_pool: output_size needs one entry per spatial dimension".into()));
    }
    let mut y = x.clone();
    for (d, want) in output_size.iter().enumerate() {
        let axis = (d + 2) as isize;
        let n_in = y.shape()[d + 2];
        let n_out = want.unwrap_or(n_in);
        if n_out == 0 {
            return Err(Error::Msg("adaptive_max_pool: output size must be positive".into()));
        }
        crate::limits::check_elements("adaptive_max_pool", &[n_out])?;
        let parts: Vec<Tensor> = (0..n_out)
            .map(|o| {
                let (start, end) = ((o * n_in) / n_out, ((o + 1) * n_in).div_ceil(n_out));
                y.narrow(axis, start, end - start)?.max_axis(axis, true)
            })
            .collect::<Result<_>>()?;
        y = Tensor::cat(&parts, axis)?;
    }
    Ok(y)
}

/// Extracts sliding local blocks: `[N, C, H, W] -> [N, C * kh * kw, L]`.
pub struct Unfold {
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub dilation: (usize, usize),
}

impl Module for Unfold {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.unfold2d(self.kernel, self.stride, self.padding, self.dilation)
    }
}

/// Sums sliding blocks back into an image: `[N, C * kh * kw, L] -> [N, C, H, W]`.
pub struct Fold {
    pub output_size: (usize, usize),
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub dilation: (usize, usize),
}

impl Module for Fold {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.fold2d(self.output_size, self.kernel, self.stride, self.padding, self.dilation)
    }
}

/// Output length of one pooled dimension, with `ceil_mode`'s rule that the last
/// window must start inside the input or its left padding.
fn pooled_len(len: usize, kernel: usize, stride: usize, pad: usize, dil: usize, ceil_mode: bool) -> Result<usize> {
    let span = (len + 2 * pad) as isize - (dil * (kernel - 1)) as isize - 1;
    // the reference library's rule: floor((span + (stride - 1 if ceil_mode)) / stride) + 1, so in ceil_mode a window wider than
    // the padded input still gives one (clipped) output when span + stride - 1 >= 0
    let s = stride as isize;
    let out = (span + if ceil_mode { s - 1 } else { 0 }).div_euclid(s) + 1;
    if out < 1 {
        return Err(Error::Msg(format!(
            "max_pool: the window ({kernel} x dilation {dil}) does not fit the padded input ({len} + 2 x {pad})"
        )));
    }
    let mut out = out as usize;
    if ceil_mode && (out - 1) * stride >= len + pad {
        out -= 1;
    }
    Ok(out)
}

/// Finds, for every output position of every plane, the flat spatial index of its window's maximum (the first
/// maximum; a NaN is taken over any number, as the reference library CPU kernel does), then gathers the values from `x`, so they
/// stay differentiable. `windows[o]` lists the in-bounds flat input indices of output position `o`.
fn pool_by_windows(x: &Tensor, nd: usize, out_shape: &[usize], windows: Vec<Vec<usize>>) -> Result<(Tensor, Tensor)> {
    let shape = x.shape().to_vec();
    let lead = &shape[..shape.len() - nd];
    let planes: usize = lead.iter().product();
    let plane_len: usize = shape[shape.len() - nd..].iter().product();
    let n_out: usize = out_shape.iter().product();
    if windows.iter().any(Vec::is_empty) {
        return Err(Error::Msg("max_pool: a pooling window lies entirely in the padding".into()));
    }
    // the windows as one flat list with offsets (one allocation, read in order), and contiguous f32 host data read in place:
    // converting the whole input to f64 first cost more than the pooling
    let mut starts = Vec::with_capacity(n_out + 1);
    starts.push(0usize);
    let mut flat_w: Vec<u32> = Vec::with_capacity(windows.iter().map(Vec::len).sum());
    for w in &windows {
        flat_w.extend(w.iter().map(|&f| f as u32));
        starts.push(flat_w.len());
    }
    if plane_len > u32::MAX as usize {
        return Err(Error::Msg("max_pool: a spatial plane above 2^32 elements is not supported".into()));
    }
    let mut full = lead.to_vec();
    full.extend_from_slice(out_shape);
    // CUDA float tensors: the window maxima are found on the device (the scan below downloaded the whole tensor); the
    // values are a gather of them either way, so the gradient stays on the device
    if x.device().is_cuda() && n_out > 0 {
        let starts_u64: Vec<u64> = starts.iter().map(|&s| s as u64).collect();
        if let Some(s) = x.storage().cuda_window_argmax(x.layout(), &starts_u64, &flat_w, planes, plane_len, n_out)? {
            let indices = Tensor::from_storage(s, crate::layout::Layout::contiguous(vec![planes, n_out]));
            let values = x.reshape(&[planes, plane_len])?.gather(1, &indices)?.reshape(&full)?;
            return Ok((values, indices.reshape(&full)?));
        }
    }
    // a recycled buffer (a fresh 1 MB index spent most of the forward in page faults), moved into the result tensor
    let mut idx = crate::pool::take::<i64>(planes * n_out).unwrap_or_else(|| vec![0i64; planes * n_out]);
    if n_out > 0 {
        let guard = x.storage().cpu_ref().ok();
        let host_f32 = match (&guard, x.dtype(), x.device().is_cpu()) {
            (Some(g), DType::F32, true) => match &**g {
                CpuStorage::F32(v) => x.layout().contiguous_range_in(v.len()).map(|r| &v[r]),
                _ => None,
            },
            _ => None,
        };
        match host_f32 {
            Some(data) => argmax_windows(data, plane_len, n_out, &starts, &flat_w, &mut idx, f32::is_nan),
            None => {
                let data = x.to_vec::<f64>()?;
                argmax_windows(&data, plane_len, n_out, &starts, &flat_w, &mut idx, f64::is_nan);
            }
        }
    }
    let indices = if x.device().is_cpu() {
        Tensor::from_storage(
            crate::backend::Storage::new_cpu(CpuStorage::I64(idx)),
            crate::layout::Layout::contiguous(vec![planes, n_out]),
        )
    } else {
        Tensor::from_slice_on(&idx, &[planes, n_out], &x.device())?
    };
    let values = x.reshape(&[planes, plane_len])?.gather(1, &indices)?.reshape(&full)?;
    Ok((values, indices.reshape(&full)?))
}

/// The flat position of the maximum of every window of every plane (`starts`/`flat_w` hold the windows as one list): NaN wins
/// (the last one, as in the reference kernel), otherwise the first of equal maxima. Planes run in parallel.
#[allow(clippy::too_many_arguments)]
fn argmax_windows<T: Copy + PartialOrd + Send + Sync>(
    data: &[T],
    plane_len: usize,
    n_out: usize,
    starts: &[usize],
    flat_w: &[u32],
    idx: &mut [i64],
    is_nan: fn(T) -> bool,
) {
    let body = |plane: usize, out: &mut [i64]| {
        let src = &data[plane * plane_len..(plane + 1) * plane_len];
        for (o, slot) in out.iter_mut().enumerate() {
            let w = &flat_w[starts[o]..starts[o + 1]];
            let mut at = w[0] as usize;
            let mut best = src[at];
            for &f in &w[1..] {
                let v = src[f as usize];
                if v > best || is_nan(v) {
                    best = v;
                    at = f as usize;
                }
            }
            *slot = at as i64;
        }
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        idx.par_chunks_mut(n_out).enumerate().for_each(|(p, out)| body(p, out));
    }
    #[cfg(not(feature = "rayon"))]
    for (p, out) in idx.chunks_mut(n_out).enumerate() {
        body(p, out);
    }
}

/// Splits a flat output position into per-dimension coordinates (row-major).
fn unravel(mut o: usize, dims: &[usize]) -> Vec<usize> {
    let mut coord = vec![0usize; dims.len()];
    for d in (0..dims.len()).rev() {
        coord[d] = o % dims[d];
        o /= dims[d];
    }
    coord
}

/// Max pooling over the last `kernel.len()` (1 to 3) dimensions with stride, padding, dilation and `ceil_mode`,
/// returning the values (differentiable) and the indices of the maxima in the flattened spatial input, like
/// `max_pool{1,2,3}d(..., return_indices=True)`.
pub fn max_pool_nd_with_indices(
    x: &Tensor,
    kernel: &[usize],
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
    ceil_mode: bool,
) -> Result<(Tensor, Tensor)> {
    let nd = kernel.len();
    if !(1..=3).contains(&nd) || stride.len() != nd || padding.len() != nd || dilation.len() != nd {
        return Err(Error::Msg(
            "max_pool: kernel, stride, padding and dilation need one entry per spatial dimension (1 to 3)".into(),
        ));
    }
    if x.ndim() < nd + 1 {
        return Err(Error::Msg(format!("max_pool{nd}d: expected at least {} dimensions, got {:?}", nd + 1, x.shape())));
    }
    if kernel.iter().chain(stride).chain(dilation).any(|&v| v == 0) {
        return Err(Error::Msg("max_pool: kernel_size, stride and dilation must be positive".into()));
    }
    if padding.iter().zip(kernel).any(|(&p, &k)| p > k / 2) {
        return Err(Error::Msg(format!(
            "max_pool{nd}d: padding should be at most half of the kernel size, got padding {padding:?} and kernel {kernel:?}"
        )));
    }
    let spatial: Vec<usize> = x.shape()[x.ndim() - nd..].to_vec();
    let out: Vec<usize> = (0..nd)
        .map(|d| pooled_len(spatial[d], kernel[d], stride[d], padding[d], dilation[d], ceil_mode))
        .collect::<Result<_>>()?;
    let slots: usize = kernel.iter().product();
    let n_out: usize = out.iter().product();
    // 2-D pooling of a CUDA tensor without dilation: the device kernel finds the winners (the host window scan below read the
    // whole tensor back, 6x slower than the CPU); the values are a gather of them, so the gradient stays on the device
    if nd == 2 && dilation == [1, 1] && x.device().is_cuda() && n_out > 0 {
        let planes: usize = x.shape()[..x.ndim() - 2].iter().product();
        let plane_len = spatial[0] * spatial[1];
        if let Some(g) = crate::backend::cuda_ops::ConvGeo::new(1, planes, spatial[0], spatial[1], (kernel[0], kernel[1]), (stride[0], stride[1]), (padding[0], padding[1]), (1, 1), out[0], out[1])
            && let Some((_, Some(arg))) = x.storage().cuda_max_pool(x.layout(), &g, true)?
        {
            let idx = Tensor::from_storage(arg, crate::layout::Layout::contiguous(vec![planes, n_out]));
            let mut full = x.shape()[..x.ndim() - 2].to_vec();
            full.extend_from_slice(&out);
            let values = x.reshape(&[planes, plane_len])?.gather(1, &idx)?.reshape(&full)?;
            return Ok((values, idx.reshape(&full)?));
        }
    }
    // the same on a wgpu GPU, whose backend has no device gather: the kernel writes the values too, and the gradient is
    // scattered back onto the winners (29 ms -> a few ms for a [16, 64, 56, 56] input)
    if nd == 2 && dilation == [1, 1] && x.device().is_wgpu() && n_out > 0 {
        let planes: usize = x.shape()[..x.ndim() - 2].iter().product();
        let geo = [spatial[0], spatial[1], kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], out[0], out[1]];
        if let Some((vals, arg)) = x.storage().wgpu_max_pool2d(x.layout(), planes, geo)? {
            let mut full = x.shape()[..x.ndim() - 2].to_vec();
            full.extend_from_slice(&out);
            let idx = Tensor::from_storage(arg, crate::layout::Layout::contiguous(vec![planes, n_out])).to_dtype(DType::I64)?;
            let (xshape, plane_len, idx_b) = (x.shape().to_vec(), spatial[0] * spatial[1], idx.clone());
            let values = Tensor::from_op(vals, crate::layout::Layout::contiguous(full.clone()), "max_pool2d", vec![x.clone()], move |g| {
                let gx = Tensor::zeros(&[planes, plane_len], g.dtype(), &g.device())?.scatter_add(1, &idx_b, &g.reshape(&[planes, n_out])?)?;
                Ok(vec![Some(gx.reshape(&xshape)?)])
            });
            return Ok((values, idx.reshape(&full)?));
        }
    }
    let windows = (0..n_out)
        .map(|o| {
            let coord = unravel(o, &out);
            (0..slots)
                .filter_map(|slot| {
                    let offs = unravel(slot, kernel);
                    let mut flat = 0usize;
                    for d in 0..nd {
                        let p = (coord[d] * stride[d] + offs[d] * dilation[d]) as isize - padding[d] as isize;
                        if p < 0 || p >= spatial[d] as isize {
                            return None;
                        }
                        flat = flat * spatial[d] + p as usize;
                    }
                    Some(flat)
                })
                .collect()
        })
        .collect();
    pool_by_windows(x, nd, &out, windows)
}

/// Adaptive max pooling over the last `output_size.len()` (1 to 3) dimensions with the indices of the maxima, like
/// `adaptive_max_pool{1,2,3}d(..., return_indices=True)`: output position `o` of a dimension of
/// length `L` covers `[floor(o L / out), ceil((o + 1) L / out))`.
pub fn adaptive_max_pool_nd_with_indices(x: &Tensor, output_size: &[usize]) -> Result<(Tensor, Tensor)> {
    let nd = output_size.len();
    if !(1..=3).contains(&nd) || x.ndim() < nd + 1 {
        return Err(Error::Msg(
            "adaptive_max_pool: output_size needs 1 to 3 entries and the input one more dimension".into(),
        ));
    }
    if output_size.contains(&0) {
        return Err(Error::Msg("adaptive_max_pool: output_size must be positive".into()));
    }
    crate::limits::check_elements("adaptive_max_pool", output_size)?; // the window tables are sized by the output alone
    let mut out_shape = x.shape()[..x.ndim() - nd].to_vec();
    out_shape.extend_from_slice(output_size);
    crate::limits::check_elements("adaptive_max_pool", &out_shape)?;
    let spatial: Vec<usize> = x.shape()[x.ndim() - nd..].to_vec();
    let n_out: usize = output_size.iter().product();
    let windows = (0..n_out)
        .map(|o| {
            let coord = unravel(o, output_size);
            let mut list = vec![0usize];
            for d in 0..nd {
                let (s, e) = (
                    (coord[d] * spatial[d]) / output_size[d],
                    ((coord[d] + 1) * spatial[d]).div_ceil(output_size[d]),
                );
                let len = spatial[d];
                list = list.iter().flat_map(|&base| (s..e).map(move |p| base * len + p)).collect();
            }
            list
        })
        .collect();
    pool_by_windows(x, nd, output_size, windows)
}


/// Windows as one flat list with offsets (`starts[o]..starts[o + 1]` indexes `flat` for output position `o`).
struct FlatWindows {
    starts: Vec<usize>,
    flat: Vec<u32>,
}

impl FlatWindows {
    fn new(n_out: usize, plane_len: usize, mut each: impl FnMut(usize, &mut Vec<u32>)) -> Result<Self> {
        if plane_len > u32::MAX as usize {
            return Err(Error::Msg("pooling: a spatial plane above 2^32 elements is not supported".into()));
        }
        let mut starts = Vec::with_capacity(n_out + 1);
        starts.push(0usize);
        let mut flat = Vec::new();
        for o in 0..n_out {
            each(o, &mut flat);
            starts.push(flat.len());
        }
        Ok(Self { starts, flat })
    }

    fn get(&self, o: usize) -> &[u32] {
        &self.flat[self.starts[o]..self.starts[o + 1]]
    }

    /// `starts` as `u64` (the device kernels' offsets).
    fn starts_u64(&self) -> Vec<u64> {
        self.starts.iter().map(|&s| s as u64).collect()
    }

    /// The reverse index: for each plane element, the outputs whose windows contain it, as `(starts, outputs)`.
    fn reverse(&self, plane_len: usize) -> (Vec<u64>, Vec<u32>) {
        let mut counts = vec![0u64; plane_len + 1];
        for &f in &self.flat {
            counts[f as usize + 1] += 1;
        }
        for e in 0..plane_len {
            counts[e + 1] += counts[e];
        }
        let mut fill = counts.clone();
        let mut outs = vec![0u32; self.flat.len()];
        for o in 0..self.starts.len() - 1 {
            for &f in self.get(o) {
                outs[fill[f as usize] as usize] = o as u32;
                fill[f as usize] += 1;
            }
        }
        (counts, outs)
    }
}

/// Sums every window of every plane (accumulated in f64, as the reference CPU kernels do for f32) and scales it by
/// `inv_div[o]`. Planes run in parallel.
fn window_means<T: Copy + Into<f64> + Send + Sync, O: Copy + Send + Sync>(
    data: &[T],
    plane_len: usize,
    w: &FlatWindows,
    inv_div: &[f64],
    out: &mut [O],
    cast: fn(f64) -> O,
) {
    let n_out = inv_div.len();
    let body = |plane: usize, dst: &mut [O]| {
        let src = &data[plane * plane_len..(plane + 1) * plane_len];
        for (o, slot) in dst.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for &f in w.get(o) {
                acc += src[f as usize].into();
            }
            *slot = cast(acc * inv_div[o]);
        }
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(n_out).enumerate().for_each(|(p, dst)| body(p, dst));
    }
    #[cfg(not(feature = "rayon"))]
    for (p, dst) in out.chunks_mut(n_out).enumerate() {
        body(p, dst);
    }
}

/// The backward of [`window_means`]: every window spreads `g[o] * inv_div[o]` over its elements. Each plane writes only its
/// own slice of `dx`, so planes run in parallel without atomics.
fn window_means_backward<T: Copy + Send + Sync>(
    g: &[f64],
    plane_len: usize,
    w: &FlatWindows,
    inv_div: &[f64],
    dx: &mut [T],
    zero: T,
    cast: fn(f64) -> T,
    add: fn(T, T) -> T,
) {
    let n_out = inv_div.len();
    let body = |plane: usize, dst: &mut [T]| {
        dst.fill(zero);
        let gp = &g[plane * n_out..(plane + 1) * n_out];
        for o in 0..n_out {
            let v = cast(gp[o] * inv_div[o]);
            for &f in w.get(o) {
                let s = &mut dst[f as usize];
                *s = add(*s, v);
            }
        }
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        dx.par_chunks_mut(plane_len).enumerate().for_each(|(p, dst)| body(p, dst));
    }
    #[cfg(not(feature = "rayon"))]
    for (p, dst) in dx.chunks_mut(plane_len).enumerate() {
        body(p, dst);
    }
}

/// Average of every window over the last `nd` dimensions of `x` (`[*lead, *spatial]` -> `[*lead, *out_shape]`), each
/// scaled by its own divisor, with a closed-form backward. The kernels behind average and adaptive average pooling: one
/// pass over the input instead of a sliced reduction per output position.
fn mean_by_windows(x: &Tensor, nd: usize, out_shape: &[usize], w: FlatWindows, inv_div: Vec<f64>) -> Result<Tensor> {
    let shape = x.shape().to_vec();
    let lead = shape[..shape.len() - nd].to_vec();
    let planes: usize = lead.iter().product();
    let plane_len: usize = shape[shape.len() - nd..].iter().product();
    let n_out = inv_div.len();
    let dtype = if x.dtype().is_floating_point() { x.dtype() } else { DType::F32 };
    let mut full = lead.clone();
    full.extend_from_slice(out_shape);
    // CUDA float tensors: the window sums on the device (they were downloaded, pooled on the host and uploaded)
    if x.device().is_cuda() && dtype == x.dtype() {
        if let Some(s) = x.storage().cuda_window_mean(x.layout(), &w.starts_u64(), &w.flat, &inv_div, planes, plane_len, n_out, false)? {
            let value = Tensor::from_storage(s, crate::layout::Layout::contiguous(full.clone()));
            if !(crate::tensor::is_grad_enabled() && x.requires_grad()) {
                return Ok(value);
            }
            let (rev, inv_div) = (std::sync::Arc::new(w.reverse(plane_len)), std::sync::Arc::new(inv_div));
            return Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "mean_by_windows", vec![x.clone()], move |g| {
                let g = if g.dtype() == dtype { g.clone() } else { g.to_dtype(dtype)? };
                let dx = match g.storage().cuda_window_mean(g.layout(), &rev.0, &rev.1, &inv_div, planes, plane_len, n_out, true)? {
                    Some(s) => Tensor::from_storage(s, crate::layout::Layout::contiguous(shape.clone())),
                    None => return Err(Error::Msg("avg_pool backward: the CUDA window kernel did not apply".into())),
                };
                Ok(vec![Some(dx)])
            }));
        }
    }
    let guard = x.storage().cpu_ref().ok();
    let host_f32 = match (&guard, x.dtype(), x.device().is_cpu()) {
        (Some(g), DType::F32, true) => match &**g {
            CpuStorage::F32(v) => x.layout().contiguous_range_in(v.len()).map(|r| &v[r]),
            _ => None,
        },
        _ => None,
    };
    let value = if let Some(data) = host_f32 {
        // f32 host input: the means land in a pooled f32 buffer that becomes the output (an f64 buffer plus two
        // converting copies used to cost more than the pooling)
        let len = planes * n_out;
        let mut o32: Vec<f32> = crate::pool::take::<f32>(len).unwrap_or_default();
        if o32.len() != len {
            o32 = vec![0.0f32; len];
        }
        if n_out > 0 && planes > 0 {
            window_means(data, plane_len, &w, &inv_div, &mut o32, |a| a as f32);
        }
        Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(o32)), crate::layout::Layout::contiguous(full.clone()))
    } else {
        let mut out = vec![0.0f64; planes * n_out];
        if n_out > 0 && planes > 0 {
            window_means(&x.to_vec::<f64>()?, plane_len, &w, &inv_div, &mut out, |a| a);
        }
        if dtype == DType::F32 {
            let v: Vec<f32> = out.iter().map(|&a| a as f32).collect();
            Tensor::from_slice_on(&v, &full, &x.device())?
        } else {
            Tensor::from_slice_on(&out, &full, &x.device())?.to_dtype(dtype)?
        }
    };
    drop(guard);
    if !(crate::tensor::is_grad_enabled() && x.requires_grad()) {
        return Ok(value);
    }
    let (w, inv_div, dev) = (std::sync::Arc::new(w), std::sync::Arc::new(inv_div), x.device());
    Ok(Tensor::from_op(value.storage().clone(), value.layout().clone(), "mean_by_windows", vec![x.clone()], move |g| {
        let gv = g.to_vec::<f64>()?;
        let dx = if dtype == DType::F32 {
            // a pooled buffer (every plane fills its slice first) handed over without another copy
            let len = planes * plane_len;
            let mut dx: Vec<f32> = crate::pool::take::<f32>(len).unwrap_or_default();
            if dx.len() != len {
                dx = vec![0.0f32; len];
            }
            window_means_backward(&gv, plane_len, &w, &inv_div, &mut dx, 0.0, |a| a as f32, |a, b| a + b);
            if dev.is_cpu() {
                Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(dx)), crate::layout::Layout::contiguous(shape.clone()))
            } else {
                Tensor::from_slice_on(&dx, &shape, &dev)?
            }
        } else {
            let mut dx = vec![0.0f64; planes * plane_len];
            window_means_backward(&gv, plane_len, &w, &inv_div, &mut dx, 0.0, |a| a, |a, b| a + b);
            Tensor::from_slice_on(&dx, &shape, &dev)?.to_dtype(dtype)?
        };
        Ok(vec![Some(dx)])
    }))
}

/// Average pooling over the last `kernel.len()` (1 to 3) dimensions with the reference semantics: `ceil_mode` windows may
/// start in the right padding but not past it, `count_include_pad` divides by the window clipped to the padded extent
/// (otherwise by its in-bounds element count), and a nonzero `divisor_override` replaces the divisor.
pub fn avg_pool_nd(
    x: &Tensor,
    kernel: &[usize],
    stride: &[usize],
    padding: &[usize],
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: Option<i64>,
) -> Result<Tensor> {
    let nd = kernel.len();
    if !(1..=3).contains(&nd) || stride.len() != nd || padding.len() != nd {
        return Err(Error::Msg("avg_pool: kernel, stride and padding need one entry per spatial dimension (1 to 3)".into()));
    }
    if x.ndim() < nd + 1 {
        return Err(Error::Msg(format!("avg_pool{nd}d: expected at least {} dimensions, got {:?}", nd + 1, x.shape())));
    }
    if kernel.iter().chain(stride).any(|&v| v == 0) {
        return Err(Error::Msg("avg_pool: kernel_size and stride must be positive".into()));
    }
    if padding.iter().zip(kernel).any(|(&p, &k)| 2 * p > k) {
        return Err(Error::Msg(format!(
            "avg_pool{nd}d: padding should be at most half of the kernel size, got padding {padding:?} and kernel {kernel:?}"
        )));
    }
    if divisor_override == Some(0) {
        return Err(Error::Msg("avg_pool: divisor_override must be non-zero".into()));
    }
    let spatial: Vec<usize> = x.shape()[x.ndim() - nd..].to_vec();
    let out: Vec<usize> =
        (0..nd).map(|d| pooled_len(spatial[d], kernel[d], stride[d], padding[d], 1, ceil_mode)).collect::<Result<_>>()?;
    let n_out: usize = out.iter().product();
    let plane_len: usize = spatial.iter().product();
    let mut inv_div = Vec::with_capacity(n_out);
    let w = FlatWindows::new(n_out, plane_len, |o, flat| {
        let coord = unravel(o, &out);
        // per dimension: the in-bounds range and the window length clipped to the padded extent
        let mut ranges = [(0usize, 0usize); 3];
        let (mut padded_count, mut inside) = (1usize, 1usize);
        for d in 0..nd {
            let start = (coord[d] * stride[d]) as isize - padding[d] as isize;
            let end = (start + kernel[d] as isize).min((spatial[d] + padding[d]) as isize);
            padded_count *= (end - start).max(0) as usize;
            let (lo, hi) = (start.max(0) as usize, (end.min(spatial[d] as isize)).max(0) as usize);
            ranges[d] = (lo, hi.max(lo));
            inside *= hi.saturating_sub(lo);
        }
        let base = flat.len();
        flat.push(0);
        for d in 0..nd {
            let (lo, hi) = ranges[d];
            let prev: Vec<u32> = flat.drain(base..).collect();
            for &b in &prev {
                for p in lo..hi {
                    flat.push((b as usize * spatial[d] + p) as u32);
                }
            }
        }
        let div = match divisor_override {
            Some(v) => v as f64,
            None if count_include_pad => padded_count as f64,
            None => inside as f64,
        };
        // an empty window (possible only with ceil_mode) averages to 0/0 = NaN in the reference too
        inv_div.push(1.0 / div);
    })?;
    mean_by_windows(x, nd, &out, w, inv_div)
}

/// Adaptive average pooling over the last `output_size.len()` (1 to 3) dimensions: output position `o` of a dimension of
/// length `L` averages `[floor(o L / out), ceil((o + 1) L / out))`.
pub fn adaptive_avg_pool_nd(x: &Tensor, output_size: &[usize]) -> Result<Tensor> {
    let nd = output_size.len();
    if !(1..=3).contains(&nd) || x.ndim() < nd + 1 {
        return Err(Error::Msg(
            "adaptive_avg_pool: output_size needs 1 to 3 entries and the input one more dimension".into(),
        ));
    }
    if output_size.contains(&0) {
        return Err(Error::Msg("adaptive_avg_pool: output_size must be positive".into()));
    }
    // refuse an output that can never fit before anything is reserved for it (a huge output_size aborted the process)
    crate::limits::check_elements("adaptive_avg_pool", output_size)?; // the window tables are sized by the output alone
    let mut out_shape = x.shape()[..x.ndim() - nd].to_vec();
    out_shape.extend_from_slice(output_size);
    crate::limits::check_elements("adaptive_avg_pool", &out_shape)?;
    let spatial: Vec<usize> = x.shape()[x.ndim() - nd..].to_vec();
    let n_out: usize = output_size.iter().product();
    let plane_len: usize = spatial.iter().product();
    let mut inv_div = Vec::with_capacity(n_out);
    let w = FlatWindows::new(n_out, plane_len, |o, flat| {
        let coord = unravel(o, output_size);
        let base = flat.len();
        flat.push(0);
        let mut count = 1usize;
        for d in 0..nd {
            let (s, e) = ((coord[d] * spatial[d]) / output_size[d], ((coord[d] + 1) * spatial[d]).div_ceil(output_size[d]));
            count *= e - s;
            let prev: Vec<u32> = flat.drain(base..).collect();
            for &b in &prev {
                for p in s..e {
                    flat.push((b as usize * spatial[d] + p) as u32);
                }
            }
        }
        inv_div.push(1.0 / count as f64);
    })?;
    mean_by_windows(x, nd, output_size, w, inv_div)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn vals(t: &Tensor) -> Vec<f64> {
        t.to_vec::<f64>().unwrap()
    }

    #[test]
    fn avg_pool_windows_padding_ceil_and_backward() {
        // 1 x 1 x 4: kernel 3, stride 2, padding 1, ceil_mode -> windows [-1, 2), [1, 4), [3, 5) clipped to [3, 4)
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).unwrap().requires_grad_(true);
        let incl = avg_pool_nd(&x, &[3], &[2], &[1], true, true, None).unwrap();
        // count_include_pad divides by the window clipped to the padded extent [-1, 5): 3, 3, 2
        assert_eq!(vals(&incl), vec![3.0 / 3.0, 9.0 / 3.0, 4.0 / 2.0]);
        let excl = avg_pool_nd(&x, &[3], &[2], &[1], true, false, None).unwrap();
        assert_eq!(vals(&excl), vec![1.5, 3.0, 4.0]);
        let ovr = avg_pool_nd(&x, &[3], &[2], &[1], true, true, Some(2)).unwrap();
        assert_eq!(vals(&ovr), vec![1.5, 4.5, 2.0]);
        incl.sum().unwrap().backward().unwrap();
        assert_eq!(vals(&x.grad().unwrap()), vec![1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 + 0.5]);
        // adaptive: length 5 into 3 -> [0, 2), [1, 4), [3, 5)
        let y = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 5]).unwrap();
        assert_eq!(vals(&adaptive_avg_pool_nd(&y, &[3]).unwrap()), vec![1.5, 3.0, 4.5]);
        // 2-D window: 1 x 3 x 3 with a 2 x 2 kernel, stride 1
        let z = Tensor::from_slice(&(1..=9).map(f64::from).collect::<Vec<_>>(), &[1, 3, 3]).unwrap();
        assert_eq!(vals(&avg_pool_nd(&z, &[2, 2], &[1, 1], &[0, 0], false, true, None).unwrap()), vec![3.0, 4.0, 6.0, 7.0]);
    }

    #[test]
    fn unpool_assigns_when_windows_overlap() {
        // the element 5 is the maximum of both overlapping windows; the reference library writes it once (not 10)
        let x = Tensor::from_slice(&[1.0f64, 5.0, 2.0], &[1, 1, 1, 3]).unwrap();
        let (v, i) = max_pool2d_with_indices(&x, (1, 2), (1, 1), (0, 0)).unwrap();
        assert_eq!(vals(&max_unpool2d(&v, &i, (1, 3)).unwrap()), vec![0.0, 5.0, 0.0]);
    }

    #[test]
    fn grouped_and_depthwise_1d_convolution() {
        let x = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], &[1, 2, 4]).unwrap();
        // depthwise: each channel convolved with its own [1, 1] kernel
        let w = Tensor::from_slice(&[1.0f64, 1.0, 0.5, 0.5], &[2, 1, 2]).unwrap();
        let y = conv1d_grouped(&x, &w, None, 1, 0, 1, 2).unwrap();
        assert_eq!(vals(&y), vec![3.0, 5.0, 7.0, 15.0, 25.0, 35.0]);
        // groups = 1 matches the ordinary convolution
        let w1 = Tensor::from_slice(&[1.0f64, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0], &[2, 2, 2]).unwrap();
        let a = conv1d_grouped(&x, &w1, None, 1, 1, 1, 1).unwrap();
        let b = x.conv1d(&w1, None, 1, 1, 1).unwrap();
        assert_eq!(vals(&a), vals(&b));
        assert!(conv1d_grouped(&x, &w, None, 1, 0, 1, 3).is_err());
    }

    #[test]
    fn pooling_with_indices_round_trips() {
        let x = Tensor::from_slice(&[1.0f64, 3.0, 2.0, 0.0, 4.0, 2.0, 1.0, 5.0, 0.0, 1.0, 7.0, 2.0, 3.0, 2.0, 1.0, 6.0], &[1, 1, 4, 4]).unwrap().requires_grad_(true);
        let (v, i) = max_pool2d_with_indices(&x, (2, 2), (2, 2), (0, 0)).unwrap();
        assert_eq!(vals(&v), vec![4.0, 5.0, 3.0, 7.0]);
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![4, 7, 12, 10]);
        let reference = x.max_pool2d((2, 2), (2, 2), (0, 0)).unwrap();
        assert_eq!(vals(&reference), vals(&v));
        let up = max_unpool2d(&v, &i, (4, 4)).unwrap();
        let u = vals(&up);
        assert_eq!((u[4], u[7], u[12], u[10]), (4.0, 5.0, 3.0, 7.0));
        assert_eq!(u.iter().filter(|&&a| a != 0.0).count(), 4);
        // gradient flows only to the winning positions
        v.sum().unwrap().backward().unwrap();
        let g = vals(&x.grad().unwrap());
        assert_eq!(g.iter().sum::<f64>(), 4.0);
        assert_eq!((g[4], g[7], g[12], g[10]), (1.0, 1.0, 1.0, 1.0));
        // padded windows ignore the padding
        let (pv, _) = max_pool2d_with_indices(&Tensor::from_slice(&[-1.0f64, -2.0, -3.0, -4.0], &[1, 1, 2, 2]).unwrap(), (3, 3), (1, 1), (1, 1)).unwrap();
        assert!(vals(&pv).iter().all(|&a| a == -1.0));
        assert!(max_unpool2d(&v, &Tensor::from_slice(&[99i64, 0, 0, 0], &[1, 1, 2, 2]).unwrap(), (4, 4)).is_err());
    }

    #[test]
    fn adaptive_max_and_fold_unfold() {
        let x = Tensor::from_slice(&[1.0f64, 5.0, 2.0, 4.0, 3.0], &[1, 1, 5]).unwrap();
        assert_eq!(vals(&adaptive_max_pool(&x, &[Some(2)]).unwrap()), vec![5.0, 4.0]); // windows [0,3) and [2,5)
        assert_eq!(vals(&adaptive_max_pool(&x, &[Some(5)]).unwrap()), vals(&x));
        let v = Tensor::from_slice(&(0..8).map(f64::from).collect::<Vec<_>>(), &[1, 1, 2, 2, 2]).unwrap();
        assert_eq!(vals(&adaptive_max_pool(&v, &[Some(1), Some(1), Some(1)]).unwrap()), vec![7.0]);
        // unfold then fold with non-overlapping blocks restores the image
        let img = Tensor::from_slice(&(0..16).map(f64::from).collect::<Vec<_>>(), &[1, 1, 4, 4]).unwrap();
        let unfold = Unfold { kernel: (2, 2), stride: (2, 2), padding: (0, 0), dilation: (1, 1) };
        let cols = unfold.forward(&img).unwrap();
        assert_eq!(cols.shape(), [1, 4, 4]);
        let fold = Fold { output_size: (4, 4), kernel: (2, 2), stride: (2, 2), padding: (0, 0), dilation: (1, 1) };
        assert_eq!(vals(&fold.forward(&cols).unwrap()), vals(&img));
    }
}

#[cfg(test)]
mod max_pool_nd_tests {
    use super::*;

    #[test]
    fn agrees_with_the_2d_kernel() {
        let data: Vec<f32> = (0..2 * 3 * 7 * 6).map(|i| ((i * 37 % 101) as f32) * 0.1 - 5.0).collect();
        let x = Tensor::from_slice(&data, &[2, 3, 7, 6]).unwrap();
        let (v, i) = max_pool_nd_with_indices(&x, &[3, 2], &[2, 2], &[1, 0], &[1, 1], false).unwrap();
        let (v2, i2) = max_pool2d_with_indices(&x, (3, 2), (2, 2), (1, 0)).unwrap();
        assert_eq!(i.to_vec::<i64>().unwrap(), i2.to_vec::<i64>().unwrap());
        assert_eq!(v.to_vec::<f32>().unwrap(), v2.to_vec::<f32>().unwrap());
    }

    #[test]
    fn ceil_mode_dilation_and_adaptive() {
        let x = Tensor::from_slice(&(0..11).map(|v| v as f32).collect::<Vec<_>>(), &[1, 1, 11]).unwrap();
        // dilation 2, padding 1, stride 2, ceil_mode: windows {-1,1,3} {1,3,5} {3,5,7} {5,7,9} {7,9,11}; 11 is past the end
        let (v, i) = max_pool_nd_with_indices(&x, &[3], &[2], &[1], &[2], true).unwrap();
        assert_eq!(i.to_vec::<i64>().unwrap(), vec![3, 5, 7, 9, 9]);
        assert_eq!(v.to_vec::<f32>().unwrap(), vec![3.0, 5.0, 7.0, 9.0, 9.0]);
        let (a, ai) = adaptive_max_pool_nd_with_indices(&x, &[4]).unwrap();
        assert_eq!(ai.to_vec::<i64>().unwrap(), vec![2, 5, 8, 10]);
        assert_eq!(a.shape(), &[1, 1, 4]);
        assert!(max_pool_nd_with_indices(&x, &[3], &[1], &[2], &[1], false).is_err()); // padding > kernel / 2
    }
}

/// Geometry of a 2-D depthwise convolution: `[N, C, H, W]` input, `C * mult` output channels, `[OH, OW]` output.
#[derive(Clone, Copy)]
struct DwGeom {
    n: usize,
    c: usize,
    mult: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    oh: usize,
    ow: usize,
    s: (usize, usize),
    p: (usize, usize),
    d: (usize, usize),
}

impl DwGeom {
    /// Output columns `ow` whose input column `ow * sw - pw + kj * dw` lies inside `[0, W)`, as a range.
    fn col_range(&self, kj: usize) -> std::ops::Range<usize> {
        let off = (kj * self.d.1) as isize - self.p.1 as isize; // iw = ow * sw + off
        let lo = if off >= 0 { 0 } else { ((-off) as usize).div_ceil(self.s.1) };
        let hi_num = self.w as isize - 1 - off;
        let hi = if hi_num < 0 { 0 } else { (hi_num as usize / self.s.1 + 1).min(self.ow) };
        lo.min(hi)..hi
    }

    /// Input row of output row `oh` and kernel row `ki`, if inside the image.
    fn in_row(&self, oh: usize, ki: usize) -> Option<usize> {
        let ih = (oh * self.s.0 + ki * self.d.0) as isize - self.p.0 as isize;
        (ih >= 0 && (ih as usize) < self.h).then_some(ih as usize)
    }

    fn in_col(&self, ow: usize, kj: usize) -> usize {
        ow * self.s.1 + kj * self.d.1 - self.p.1
    }
}

trait DwElem: Copy + Default + Send + Sync + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> + std::ops::AddAssign + 'static {}
impl DwElem for f32 {}
impl DwElem for f64 {}

/// `y[n, oc] = sum_{ki,kj} w[oc, ki, kj] * x[n, oc / mult, ...] (+ b[oc])`, one output plane per task.
fn dw_forward<T: DwElem>(x: &[T], wt: &[T], b: Option<&[T]>, g: DwGeom) -> Vec<T> {
    let (plane_in, plane_out, oc_n) = (g.h * g.w, g.oh * g.ow, g.c * g.mult);
    let total = g.n * oc_n * plane_out;
    let mut out = crate::pool::take::<T>(total).unwrap_or_else(|| vec![T::default(); total]);
    let ranges: Vec<_> = (0..g.kw).map(|kj| g.col_range(kj)).collect();
    let plane = |idx: usize, dst: &mut [T]| {
        let (ni, oc) = (idx / oc_n, idx % oc_n);
        let src = &x[(ni * g.c + oc / g.mult) * plane_in..][..plane_in];
        let wk = &wt[oc * g.kh * g.kw..][..g.kh * g.kw];
        dst.fill(b.map_or(T::default(), |b| b[oc]));
        for oh in 0..g.oh {
            let row = &mut dst[oh * g.ow..(oh + 1) * g.ow];
            for ki in 0..g.kh {
                let Some(ih) = g.in_row(oh, ki) else { continue };
                let srow = &src[ih * g.w..(ih + 1) * g.w];
                for kj in 0..g.kw {
                    let wv = wk[ki * g.kw + kj];
                    let r = ranges[kj].clone();
                    if r.is_empty() {
                        continue;
                    }
                    if g.s.1 == 1 {
                        let c0 = g.in_col(r.start, kj);
                        for (o, &v) in row[r.clone()].iter_mut().zip(&srow[c0..c0 + r.len()]) {
                            *o += wv * v;
                        }
                    } else {
                        for owi in r {
                            row[owi] += wv * srow[g.in_col(owi, kj)];
                        }
                    }
                }
            }
        }
    };
    use rayon::prelude::*;
    if plane_out > 0 {
        out.par_chunks_mut(plane_out).enumerate().for_each(|(i, d)| plane(i, d));
    }
    out
}

/// Input gradient: each input plane gathers from its `mult` output planes (the transposed correlation).
fn dw_grad_input<T: DwElem>(gy: &[T], wt: &[T], g: DwGeom) -> Vec<T> {
    let (plane_in, plane_out) = (g.h * g.w, g.oh * g.ow);
    let total = g.n * g.c * plane_in;
    let mut dx = crate::pool::take::<T>(total).unwrap_or_else(|| vec![T::default(); total]);
    let ranges: Vec<_> = (0..g.kw).map(|kj| g.col_range(kj)).collect();
    let plane = |idx: usize, dst: &mut [T]| {
        let (ni, ic) = (idx / g.c, idx % g.c);
        dst.fill(T::default());
        for m in 0..g.mult {
            let oc = ic * g.mult + m;
            let gp = &gy[(ni * g.c * g.mult + oc) * plane_out..][..plane_out];
            let wk = &wt[oc * g.kh * g.kw..][..g.kh * g.kw];
            for oh in 0..g.oh {
                let grow = &gp[oh * g.ow..(oh + 1) * g.ow];
                for ki in 0..g.kh {
                    let Some(ih) = g.in_row(oh, ki) else { continue };
                    let drow = &mut dst[ih * g.w..(ih + 1) * g.w];
                    for kj in 0..g.kw {
                        let wv = wk[ki * g.kw + kj];
                        let r = ranges[kj].clone();
                        if r.is_empty() {
                            continue;
                        }
                        if g.s.1 == 1 {
                            let c0 = g.in_col(r.start, kj);
                            for (dv, &gv) in drow[c0..c0 + r.len()].iter_mut().zip(&grow[r.clone()]) {
                                *dv += wv * gv;
                            }
                        } else {
                            for owi in r {
                                drow[g.in_col(owi, kj)] += wv * grow[owi];
                            }
                        }
                    }
                }
            }
        }
    };
    use rayon::prelude::*;
    if plane_in > 0 {
        dx.par_chunks_mut(plane_in).enumerate().for_each(|(i, d)| plane(i, d));
    }
    dx
}

/// Weight and bias gradients: one task per output channel, summing over the batch.
fn dw_grad_weight<T: DwElem>(gy: &[T], x: &[T], g: DwGeom, want_bias: bool) -> (Vec<T>, Vec<T>) {
    let (plane_in, plane_out, oc_n, kk) = (g.h * g.w, g.oh * g.ow, g.c * g.mult, g.kh * g.kw);
    let ranges: Vec<_> = (0..g.kw).map(|kj| g.col_range(kj)).collect();
    use rayon::prelude::*;
    let per: Vec<(Vec<T>, T)> = (0..oc_n)
        .into_par_iter()
        .map(|oc| {
            let mut dwk = vec![T::default(); kk];
            let mut db = T::default();
            for ni in 0..g.n {
                let gp = &gy[(ni * oc_n + oc) * plane_out..][..plane_out];
                let src = &x[(ni * g.c + oc / g.mult) * plane_in..][..plane_in];
                if want_bias {
                    for &v in gp {
                        db += v;
                    }
                }
                for oh in 0..g.oh {
                    let grow = &gp[oh * g.ow..(oh + 1) * g.ow];
                    for ki in 0..g.kh {
                        let Some(ih) = g.in_row(oh, ki) else { continue };
                        let srow = &src[ih * g.w..(ih + 1) * g.w];
                        for kj in 0..g.kw {
                            let r = ranges[kj].clone();
                            let mut acc = T::default();
                            if g.s.1 == 1 && !r.is_empty() {
                                let c0 = g.in_col(r.start, kj);
                                for (&gv, &xv) in grow[r.clone()].iter().zip(&srow[c0..c0 + r.len()]) {
                                    acc += gv * xv;
                                }
                            } else {
                                for owi in r {
                                    acc += grow[owi] * srow[g.in_col(owi, kj)];
                                }
                            }
                            dwk[ki * g.kw + kj] += acc;
                        }
                    }
                }
            }
            (dwk, db)
        })
        .collect();
    let mut dw = Vec::with_capacity(oc_n * kk);
    let mut db = Vec::with_capacity(oc_n);
    for (k, b) in per {
        dw.extend_from_slice(&k);
        db.push(b);
    }
    (dw, db)
}

/// Direct depthwise 2-D convolution (`groups == C_in`, `C_out = mult * C_in`) for host `f32` / `f64`: one pass per
/// output plane instead of `C_in` separate convolutions and a concatenation, with a closed-form backward (a recorded
/// group-loop form when a graph is recorded, so higher-order gradients stay exact). `None` when not applicable.
pub(crate) fn depthwise_conv2d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
) -> Result<Option<Tensor>> {
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::F64)
        || weight.dtype() != dtype
        || bias.is_some_and(|b| b.dtype() != dtype || b.ndim() != 1 || b.shape()[0] != weight.shape()[0])
        || !x.device().is_cpu()
        || !weight.device().is_cpu()
        || bias.is_some_and(|b| !b.device().is_cpu())
        || x.ndim() != 4
        || weight.ndim() != 4
        || weight.shape()[1] != 1
        || stride.0 == 0
        || stride.1 == 0
        || dilation.0 == 0
        || dilation.1 == 0
    {
        return Ok(None);
    }
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oc_n, kh, kw) = (weight.shape()[0], weight.shape()[2], weight.shape()[3]);
    if c == 0 || oc_n % c != 0 || kh == 0 || kw == 0 {
        return Ok(None);
    }
    let span = |len: usize, p: usize, d: usize, k: usize, s: usize| -> Option<usize> {
        let eff = d * (k - 1) + 1;
        (len + 2 * p >= eff).then(|| (len + 2 * p - eff) / s + 1)
    };
    let (Some(oh), Some(ow)) = (span(h, padding.0, dilation.0, kh, stride.0), span(w, padding.1, dilation.1, kw, stride.1)) else {
        return Ok(None);
    };
    let geom = DwGeom { n, c, mult: oc_n / c, h, w, kh, kw, oh, ow, s: stride, p: padding, d: dilation };
    let (xc, wc) = (x.contiguous()?, weight.contiguous()?);
    let bc = bias.map(|b| b.contiguous()).transpose()?;
    macro_rules! data {
        ($t:expr, $variant:ident) => {{
            let g = $t.storage().cpu_ref()?;
            match &*g {
                CpuStorage::$variant(v) => match $t.layout().contiguous_range_in(v.len()) {
                    Some(r) => v[r].to_vec(),
                    None => return Ok(None),
                },
                _ => return Ok(None),
            }
        }};
    }
    let out_shape = vec![n, oc_n, oh, ow];
    let storage = match dtype {
        DType::F32 => {
            let (xg, wg) = (xc.storage().cpu_ref()?, wc.storage().cpu_ref()?);
            let (CpuStorage::F32(xv), CpuStorage::F32(wv)) = (&*xg, &*wg) else { return Ok(None) };
            let (Some(xr), Some(wr)) = (xc.layout().contiguous_range_in(xv.len()), wc.layout().contiguous_range_in(wv.len())) else {
                return Ok(None);
            };
            let bv: Option<Vec<f32>> = match &bc { Some(b) => Some(data!(b, F32)), None => None };
            CpuStorage::F32(dw_forward(&xv[xr], &wv[wr], bv.as_deref(), geom))
        }
        _ => {
            let (xg, wg) = (xc.storage().cpu_ref()?, wc.storage().cpu_ref()?);
            let (CpuStorage::F64(xv), CpuStorage::F64(wv)) = (&*xg, &*wg) else { return Ok(None) };
            let (Some(xr), Some(wr)) = (xc.layout().contiguous_range_in(xv.len()), wc.layout().contiguous_range_in(wv.len())) else {
                return Ok(None);
            };
            let bv: Option<Vec<f64>> = match &bc { Some(b) => Some(data!(b, F64)), None => None };
            CpuStorage::F64(dw_forward(&xv[xr], &wv[wr], bv.as_deref(), geom))
        }
    };
    let mut inputs = vec![x.clone(), weight.clone()];
    if let Some(b) = bias {
        inputs.push(b.clone());
    }
    let (xs, ws, bs) = (x.clone(), weight.clone(), bias.cloned());
    let has_bias = bias.is_some();
    Ok(Some(Tensor::from_op(
        crate::backend::Storage::new_cpu(storage),
        crate::layout::Layout::contiguous(out_shape),
        "depthwise_conv2d",
        inputs,
        move |g| {
            if crate::tensor::is_grad_enabled() {
                // a recorded graph: differentiate the group-loop form so second-order gradients are exact
                let y = xs.conv2d_grouped_loop(&ws, bs.as_ref(), stride, padding, dilation, xs.shape()[1])?;
                let mut all = vec![xs.clone(), ws.clone()];
                if let Some(b) = &bs {
                    all.push(b.clone());
                }
                let wrt: Vec<Tensor> = all.iter().filter(|t| t.requires_grad()).cloned().collect();
                let mut got = if wrt.is_empty() {
                    Vec::new()
                } else {
                    crate::tensor::grad(&[y], &wrt, Some(&[g.clone()]), true)?
                }
                .into_iter();
                return all.iter().map(|t| Ok(if t.requires_grad() { got.next().flatten() } else { None })).collect();
            }
            let gc = g.contiguous()?.to_dtype(dtype)?;
            let (xs_c, ws_c) = (xs.detach().contiguous()?, ws.detach().contiguous()?);
            // the gradient, input and weight are read in place and the results become tensors without a copy
            let own = |st: CpuStorage, shape: Vec<usize>| {
                Tensor::from_storage(crate::backend::Storage::new_cpu(st), crate::layout::Layout::contiguous(shape))
            };
            let (gg, xg, wg) = (gc.storage().cpu_ref()?, xs_c.storage().cpu_ref()?, ws_c.storage().cpu_ref()?);
            let (Some(gr), Some(xr), Some(wr)) = (
                gc.layout().contiguous_range_in(gc.numel() + gc.layout().offset()),
                xs_c.layout().contiguous_range_in(xs_c.numel() + xs_c.layout().offset()),
                ws_c.layout().contiguous_range_in(ws_c.numel() + ws_c.layout().offset()),
            ) else {
                return Err(Error::Msg("depthwise_conv2d backward: expected contiguous buffers".into()));
            };
            macro_rules! run {
                ($variant:ident) => {{
                    let (CpuStorage::$variant(gv), CpuStorage::$variant(xv), CpuStorage::$variant(wv)) = (&*gg, &*xg, &*wg) else {
                        return Err(Error::Msg("depthwise_conv2d backward: dtype changed".into()));
                    };
                    let (gv, xv, wv) = (&gv[gr], &xv[xr], &wv[wr]);
                    let dx = dw_grad_input(gv, wv, geom);
                    let (dwv, dbv) = dw_grad_weight(gv, xv, geom, has_bias);
                    let mut out = vec![
                        Some(own(CpuStorage::$variant(dx), vec![geom.n, geom.c, geom.h, geom.w])),
                        Some(own(CpuStorage::$variant(dwv), vec![geom.c * geom.mult, 1, geom.kh, geom.kw])),
                    ];
                    if has_bias {
                        out.push(Some(own(CpuStorage::$variant(dbv), vec![geom.c * geom.mult])));
                    }
                    out
                }};
            }
            Ok(if dtype == DType::F32 { run!(F32) } else { run!(F64) })
        },
    )))
}
