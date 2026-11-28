//! Differentiable image operations on channels-first tensors `[..., C, H, W]` (values usually in `[0, 1]`):
//! colour-space conversions (grey, YUV, HSV), colour adjustments (brightness, contrast, saturation, hue, gamma),
//! finite-difference and Sobel gradients, total variation, PSNR and SSIM, centre crops, and bilinear
//! crop-and-resize of boxes. Built from differentiable primitives, so gradients reach the pixels.

use crate::error::{Error, Result};
use crate::tensor::Tensor;

fn need_channels(name: &str, x: &Tensor, c: usize) -> Result<()> {
    if x.ndim() < 3 || x.shape()[x.ndim() - 3] != c {
        return Err(Error::Msg(format!("{name}: expects [..., {c}, H, W], got {:?}", x.shape())));
    }
    Ok(())
}

fn chan(x: &Tensor, i: usize) -> Result<Tensor> {
    x.narrow(-3, i, 1)
}

fn scalar_like(x: &Tensor, v: f64) -> Result<Tensor> {
    Tensor::full(&[1], v, x.dtype(), &x.device())
}

/// Mixes the 3 channels with a 3x3 matrix: `out[i] = sum_j m[i][j] * x[j]`.
fn mix3(x: &Tensor, m: [[f64; 3]; 3]) -> Result<Tensor> {
    let (a, b, c) = (chan(x, 0)?, chan(x, 1)?, chan(x, 2)?);
    let rows = m
        .iter()
        .map(|r| a.mul_scalar(r[0])?.add(&b.mul_scalar(r[1])?)?.add(&c.mul_scalar(r[2])?))
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&rows, -3)
}

const YUV: [[f64; 3]; 3] = [[0.299, 0.587, 0.114], [-0.14714119, -0.28886916, 0.43601035], [0.61497538, -0.51496512, -0.10001026]];
const YUV_INV: [[f64; 3]; 3] = [[1.0, 0.0, 1.13988303], [1.0, -0.394642334, -0.58062185], [1.0, 2.03206185, 0.0]];

/// Luma `0.299 R + 0.587 G + 0.114 B`: `[..., 3, H, W] -> [..., 1, H, W]`.
pub fn rgb_to_gray(x: &Tensor) -> Result<Tensor> {
    need_channels("rgb_to_gray", x, 3)?;
    chan(x, 0)?.mul_scalar(0.299)?.add(&chan(x, 1)?.mul_scalar(0.587)?)?.add(&chan(x, 2)?.mul_scalar(0.114)?)
}

/// RGB -> YUV (BT.601 analogue).
pub fn rgb_to_yuv(x: &Tensor) -> Result<Tensor> {
    need_channels("rgb_to_yuv", x, 3)?;
    mix3(x, YUV)
}

/// YUV -> RGB (inverse of [`rgb_to_yuv`]).
pub fn yuv_to_rgb(x: &Tensor) -> Result<Tensor> {
    need_channels("yuv_to_rgb", x, 3)?;
    mix3(x, YUV_INV)
}

/// RGB -> HSV with all three channels in `[0, 1]` (hue as a fraction of a full turn).
pub fn rgb_to_hsv(x: &Tensor) -> Result<Tensor> {
    need_channels("rgb_to_hsv", x, 3)?;
    let (r, g, b) = (chan(x, 0)?, chan(x, 1)?, chan(x, 2)?);
    let maxc = r.maximum(&g)?.maximum(&b)?;
    let minc = r.minimum(&g)?.minimum(&b)?;
    let delta = maxc.sub(&minc)?;
    let zero = scalar_like(x, 0.0)?;
    let one = scalar_like(x, 1.0)?;
    let has_delta = delta.gt(&zero)?;
    let safe_delta = Tensor::where_cond(&has_delta, &delta, &one.broadcast_to(delta.shape())?)?;
    let safe_max = Tensor::where_cond(&maxc.gt(&zero)?, &maxc, &one.broadcast_to(maxc.shape())?)?;
    let s = Tensor::where_cond(&maxc.gt(&zero)?, &delta.div(&safe_max)?, &zero.broadcast_to(maxc.shape())?)?;
    let six = scalar_like(x, 6.0)?;
    let hr = g.sub(&b)?.div(&safe_delta)?.remainder(&six)?;
    let hg = b.sub(&r)?.div(&safe_delta)?.add_scalar(2.0)?;
    let hb = r.sub(&g)?.div(&safe_delta)?.add_scalar(4.0)?;
    let h = Tensor::where_cond(&r.eq_tensor(&maxc)?, &hr, &Tensor::where_cond(&g.eq_tensor(&maxc)?, &hg, &hb)?)?;
    let h = Tensor::where_cond(&has_delta, &h.mul_scalar(1.0 / 6.0)?, &zero.broadcast_to(h.shape())?)?;
    Tensor::cat(&[h, s, maxc], -3)
}

/// HSV (all in `[0, 1]`) -> RGB.
pub fn hsv_to_rgb(x: &Tensor) -> Result<Tensor> {
    need_channels("hsv_to_rgb", x, 3)?;
    let (h, s, v) = (chan(x, 0)?, chan(x, 1)?, chan(x, 2)?);
    let six = scalar_like(x, 6.0)?;
    let h6 = h.mul_scalar(6.0)?;
    let vs = v.mul(&s)?;
    // f(n) = v - v s max(0, min(k, 4 - k, 1)), k = (n + 6h) mod 6
    let f = |n: f64| -> Result<Tensor> {
        let k = h6.add_scalar(n)?.remainder(&six)?;
        let t = k.minimum(&k.mul_scalar(-1.0)?.add_scalar(4.0)?)?.clamp(0.0, 1.0)?;
        v.sub(&vs.mul(&t)?)
    };
    Tensor::cat(&[f(5.0)?, f(3.0)?, f(1.0)?], -3)
}

/// `x + delta`.
pub fn adjust_brightness(x: &Tensor, delta: f64) -> Result<Tensor> {
    x.add_scalar(delta)
}

/// Scales each channel's deviation from its spatial mean by `factor`.
pub fn adjust_contrast(x: &Tensor, factor: f64) -> Result<Tensor> {
    if x.ndim() < 2 {
        return Err(Error::Msg("adjust_contrast: expects [..., H, W]".into()));
    }
    let mean = x.mean_axes(&[-2, -1], true)?;
    x.sub(&mean)?.mul_scalar(factor)?.add(&mean)
}

/// Blends each pixel with its grey value: `gray + factor * (x - gray)` (0 = greyscale, 1 = unchanged).
pub fn adjust_saturation(x: &Tensor, factor: f64) -> Result<Tensor> {
    let gray = rgb_to_gray(x)?;
    x.sub(&gray)?.mul_scalar(factor)?.add(&gray)
}

/// Rotates the hue by `delta` turns (any real number; wraps around).
pub fn adjust_hue(x: &Tensor, delta: f64) -> Result<Tensor> {
    let hsv = rgb_to_hsv(x)?;
    let one = scalar_like(x, 1.0)?;
    let h = chan(&hsv, 0)?.add_scalar(delta)?.remainder(&one)?;
    hsv_to_rgb(&Tensor::cat(&[h, chan(&hsv, 1)?, chan(&hsv, 2)?], -3)?)
}

/// `gain * x^gamma`.
pub fn adjust_gamma(x: &Tensor, gamma: f64, gain: f64) -> Result<Tensor> {
    x.clamp(0.0, f64::INFINITY)?.powf(gamma)?.mul_scalar(gain)
}

/// Forward differences `(dy, dx)` with the same shape as `x` (the last row / column is 0).
pub fn image_gradients(x: &Tensor) -> Result<(Tensor, Tensor)> {
    if x.ndim() < 2 {
        return Err(Error::Msg("image_gradients: expects [..., H, W]".into()));
    }
    let (h, w) = (x.shape()[x.ndim() - 2], x.shape()[x.ndim() - 1]);
    let nd = x.ndim();
    let mut pad_y = vec![(0usize, 0usize); nd];
    pad_y[nd - 2] = (0, 1);
    let mut pad_x = vec![(0usize, 0usize); nd];
    pad_x[nd - 1] = (0, 1);
    let dy = if h > 1 { x.narrow(-2, 1, h - 1)?.sub(&x.narrow(-2, 0, h - 1)?)?.pad(&pad_y, 0.0)? } else { x.zeros_like()? };
    let dx = if w > 1 { x.narrow(-1, 1, w - 1)?.sub(&x.narrow(-1, 0, w - 1)?)?.pad(&pad_x, 0.0)? } else { x.zeros_like()? };
    Ok((dy, dx))
}

/// Mirror-pads one pixel on every side of the last two dims (needs H, W >= 2).
fn reflect_pad1(x: &Tensor) -> Result<Tensor> {
    let (h, w) = (x.shape()[x.ndim() - 2], x.shape()[x.ndim() - 1]);
    let x = Tensor::cat(&[x.narrow(-2, 1, 1)?, x.clone(), x.narrow(-2, h - 2, 1)?], -2)?;
    Tensor::cat(&[x.narrow(-1, 1, 1)?, x.clone(), x.narrow(-1, w - 2, 1)?], -1)
}

/// Applies a 2-D kernel to every channel of `[..., C, H, W]` separately (valid correlation).
fn per_channel_filter(x: &Tensor, kernel: &[f64], kh: usize, kw: usize) -> Result<Tensor> {
    let shape = x.shape().to_vec();
    let (h, w) = (shape[shape.len() - 2], shape[shape.len() - 1]);
    let planes: usize = shape[..shape.len() - 2].iter().product();
    let k = Tensor::from_slice_on(kernel, &[1, 1, kh, kw], &x.device())?.to_dtype(x.dtype())?;
    let y = x.reshape(&[planes, 1, h, w])?.conv2d(&k, None, (1, 1), (0, 0), (1, 1))?;
    let mut out = shape[..shape.len() - 2].to_vec();
    out.extend_from_slice(&[h + 1 - kh, w + 1 - kw]);
    y.reshape(&out)
}

/// Sobel derivatives `(gy, gx)` per channel, same shape as `x` (reflect padding; needs H, W >= 2).
pub fn sobel_edges(x: &Tensor) -> Result<(Tensor, Tensor)> {
    if x.ndim() < 2 || x.shape()[x.ndim() - 2] < 2 || x.shape()[x.ndim() - 1] < 2 {
        return Err(Error::Msg("sobel_edges: expects [..., H, W] with H, W >= 2".into()));
    }
    let p = reflect_pad1(x)?;
    let ky = [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
    let kx = [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
    Ok((per_channel_filter(&p, &ky, 3, 3)?, per_channel_filter(&p, &kx, 3, 3)?))
}

/// Sum of absolute differences between neighbouring pixels over the last three dims: `[..., C, H, W] -> [...]`.
pub fn total_variation(x: &Tensor) -> Result<Tensor> {
    if x.ndim() < 3 {
        return Err(Error::Msg("total_variation: expects [..., C, H, W]".into()));
    }
    let (dy, dx) = image_gradients(x)?;
    dy.abs()?.sum_axes(&[-3, -2, -1], false)?.add(&dx.abs()?.sum_axes(&[-3, -2, -1], false)?)
}

/// Peak signal-to-noise ratio in dB over the last three dims: `[..., C, H, W] -> [...]`.
pub fn psnr(a: &Tensor, b: &Tensor, max_val: f64) -> Result<Tensor> {
    if a.shape() != b.shape() || a.ndim() < 3 {
        return Err(Error::Msg(format!("psnr: needs two equal [..., C, H, W] shapes, got {:?} and {:?}", a.shape(), b.shape())));
    }
    let mse = a.sub(b)?.square()?.mean_axes(&[-3, -2, -1], false)?;
    // 10 log10(max^2 / mse)
    mse.ln()?.mul_scalar(-10.0 / std::f64::consts::LN_10)?.add_scalar(20.0 * max_val.log10())
}

fn gaussian_kernel(size: usize, sigma: f64) -> Vec<f64> {
    let c = (size as f64 - 1.0) / 2.0;
    let g: Vec<f64> = (0..size).map(|i| (-((i as f64 - c).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = g.iter().sum();
    let g: Vec<f64> = g.iter().map(|v| v / s).collect();
    g.iter().flat_map(|a| g.iter().map(move |b| a * b)).collect()
}

/// Structural similarity (Gaussian window `window` x `window`, std `sigma`, constants `k1`, `k2`), averaged over the
/// last three dims: `[..., C, H, W] -> [...]`. Images must be at least `window` pixels on each side.
pub fn ssim(a: &Tensor, b: &Tensor, max_val: f64, window: usize, sigma: f64, k1: f64, k2: f64) -> Result<Tensor> {
    Ok(ssim_parts(a, b, max_val, window, sigma, k1, k2)?.0)
}

/// `(ssim, contrast-structure term)`, both averaged over the last three dims; the second is SSIM without the
/// luminance factor (the per-scale term of multi-scale SSIM).
pub(crate) fn ssim_parts(a: &Tensor, b: &Tensor, max_val: f64, window: usize, sigma: f64, k1: f64, k2: f64) -> Result<(Tensor, Tensor)> {
    if a.shape() != b.shape() || a.ndim() < 3 {
        return Err(Error::Msg(format!("ssim: needs two equal [..., C, H, W] shapes, got {:?} and {:?}", a.shape(), b.shape())));
    }
    let (h, w) = (a.shape()[a.ndim() - 2], a.shape()[a.ndim() - 1]);
    if window == 0 || h < window || w < window {
        return Err(Error::Msg(format!("ssim: images of {h}x{w} are smaller than the {window}x{window} window")));
    }
    let k = gaussian_kernel(window, sigma);
    let f = |t: &Tensor| per_channel_filter(t, &k, window, window);
    let (c1, c2) = ((k1 * max_val).powi(2), (k2 * max_val).powi(2));
    let (mu_a, mu_b) = (f(a)?, f(b)?);
    let (mu_aa, mu_bb, mu_ab) = (mu_a.square()?, mu_b.square()?, mu_a.mul(&mu_b)?);
    let s_aa = f(&a.square()?)?.sub(&mu_aa)?;
    let s_bb = f(&b.square()?)?.sub(&mu_bb)?;
    let s_ab = f(&a.mul(b)?)?.sub(&mu_ab)?;
    let cs = s_ab.mul_scalar(2.0)?.add_scalar(c2)?.div(&s_aa.add(&s_bb)?.add_scalar(c2)?)?;
    let lum = mu_ab.mul_scalar(2.0)?.add_scalar(c1)?.div(&mu_aa.add(&mu_bb)?.add_scalar(c1)?)?;
    Ok((lum.mul(&cs)?.mean_axes(&[-3, -2, -1], false)?, cs.mean_axes(&[-3, -2, -1], false)?))
}

/// Keeps the central `fraction` (in `(0, 1]`) of the height and width.
pub fn center_crop(x: &Tensor, fraction: f64) -> Result<Tensor> {
    if !(fraction > 0.0 && fraction <= 1.0) || x.ndim() < 2 {
        return Err(Error::Msg("center_crop: needs [..., H, W] and 0 < fraction <= 1".into()));
    }
    let (h, w) = (x.shape()[x.ndim() - 2], x.shape()[x.ndim() - 1]);
    let (nh, nw) = (((h as f64) * fraction).round().max(1.0) as usize, ((w as f64) * fraction).round().max(1.0) as usize);
    x.narrow(-2, (h - nh) / 2, nh)?.narrow(-1, (w - nw) / 2, nw)
}

/// Bilinear crops: `images [N, C, H, W]`, `boxes [M, 4]` as `(y1, x1, y2, x2)` in normalised coordinates (0 = first
/// pixel centre, 1 = last), `box_index[m]` picks the image; returns `[M, C, out_h, out_w]`. Points outside the
/// image read 0. Differentiable with respect to the images and the boxes.
pub fn crop_and_resize(images: &Tensor, boxes: &Tensor, box_index: &Tensor, out_h: usize, out_w: usize) -> Result<Tensor> {
    if images.ndim() != 4 || boxes.ndim() != 2 || boxes.shape()[1] != 4 || box_index.ndim() != 1 || box_index.shape()[0] != boxes.shape()[0] {
        return Err(Error::Msg(format!(
            "crop_and_resize: needs images [N, C, H, W], boxes [M, 4], box_index [M]; got {:?}, {:?}, {:?}",
            images.shape(),
            boxes.shape(),
            box_index.shape()
        )));
    }
    if out_h == 0 || out_w == 0 {
        return Err(Error::Msg("crop_and_resize: output size must be positive".into()));
    }
    let m = boxes.shape()[0];
    let dev = images.device();
    let dt = images.dtype();
    let picked = images.index_select(0, box_index)?;
    let lin = |n: usize| -> Vec<f64> { (0..n).map(|i| if n == 1 { 0.5 } else { i as f64 / (n - 1) as f64 }).collect() };
    let ty = Tensor::from_slice_on(&lin(out_h), &[1, out_h, 1], &dev)?.to_dtype(dt)?;
    let tx = Tensor::from_slice_on(&lin(out_w), &[1, 1, out_w], &dev)?.to_dtype(dt)?;
    let b = boxes.to_dtype(dt)?;
    let col = |i: usize| -> Result<Tensor> { b.narrow(1, i, 1)?.reshape(&[m, 1, 1]) };
    let (y1, x1, y2, x2) = (col(0)?, col(1)?, col(2)?, col(3)?);
    // normalised coordinate in [0, 1] -> grid coordinate in [-1, 1] (align_corners)
    let gy = y1.add(&y2.sub(&y1)?.mul(&ty)?)?.mul_scalar(2.0)?.add_scalar(-1.0)?;
    let gx = x1.add(&x2.sub(&x1)?.mul(&tx)?)?.mul_scalar(2.0)?.add_scalar(-1.0)?;
    let gy = gy.broadcast_to(&[m, out_h, out_w])?.unsqueeze(-1)?;
    let gx = gx.broadcast_to(&[m, out_h, out_w])?.unsqueeze(-1)?;
    let grid = Tensor::cat(&[gx, gy], -1)?;
    crate::vision_ops::grid_sample(&picked, &grid, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(v: Vec<f64>, s: &[usize]) -> Tensor {
        Tensor::from_vec(v, s).unwrap()
    }

    fn close(a: &Tensor, b: &[f64], tol: f64) {
        let av = a.to_vec::<f64>().unwrap();
        assert_eq!(av.len(), b.len());
        for (x, y) in av.iter().zip(b) {
            assert!((x - y).abs() < tol, "{av:?} vs {b:?}");
        }
    }

    #[test]
    fn colour_spaces_roundtrip() {
        // pixels: red, green, blue, grey, (0.2, 0.5, 0.9), black
        let px = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5], [0.2, 0.5, 0.9], [0.0, 0.0, 0.0]];
        let mut v = vec![0.0; 18];
        for (i, p) in px.iter().enumerate() {
            for c in 0..3 {
                v[c * 6 + i] = p[c];
            }
        }
        let x = t(v.clone(), &[3, 1, 6]);
        let hsv = rgb_to_hsv(&x).unwrap();
        close(&hsv.narrow(0, 0, 1).unwrap(), &[0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0, (4.0 + (0.2 - 0.5) / 0.7) / 6.0, 0.0], 1e-9);
        close(&hsv.narrow(0, 1, 1).unwrap(), &[1.0, 1.0, 1.0, 0.0, 0.7 / 0.9, 0.0], 1e-9);
        close(&hsv_to_rgb(&hsv).unwrap(), &v, 1e-9);
        close(&yuv_to_rgb(&rgb_to_yuv(&x).unwrap()).unwrap(), &v, 1e-6);
        close(&rgb_to_gray(&x).unwrap(), &[0.299, 0.587, 0.114, 0.5, 0.299 * 0.2 + 0.587 * 0.5 + 0.114 * 0.9, 0.0], 1e-9);
        // a third of a turn maps red -> green -> blue
        close(&adjust_hue(&x, 1.0 / 3.0).unwrap().narrow(-1, 0, 3).unwrap(), &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 1e-9);
        close(&adjust_saturation(&x, 0.0).unwrap().narrow(-1, 3, 1).unwrap(), &[0.5, 0.5, 0.5], 1e-9);
        assert!(rgb_to_hsv(&t(vec![0.0; 4], &[2, 1, 2])).is_err());
    }

    #[test]
    fn gradients_metrics_and_crops() {
        let img: Vec<f64> = (0..20).map(|i| ((i % 5) * (i / 5)) as f64).collect();
        let x = t(img, &[1, 4, 5]).requires_grad_(true);
        let (dy, dx) = image_gradients(&x).unwrap();
        assert_eq!(dy.shape(), &[1, 4, 5]);
        close(&dx.narrow(-2, 1, 1).unwrap(), &[1.0, 1.0, 1.0, 1.0, 0.0], 1e-12);
        let (gy, gx) = sobel_edges(&x).unwrap();
        assert_eq!(gx.shape(), &[1, 4, 5]);
        // interior of x(r, c) = r c: d/dc = r, Sobel weights sum to 4 * 2 = 8 -> 8 r ... check one interior pixel
        let gxv = gx.to_vec::<f64>().unwrap();
        assert!((gxv[5 + 2] - 8.0).abs() < 1e-9 && (gy.to_vec::<f64>().unwrap()[5 + 2] - 16.0).abs() < 1e-9);
        let tv = total_variation(&x).unwrap();
        tv.backward().unwrap();
        assert!(x.grad().is_some());
        let a = t((0..48).map(|i| (i as f64 * 0.37).sin() * 0.5 + 0.5).collect(), &[3, 4, 4]);
        let b = a.add_scalar(0.1).unwrap();
        close(&psnr(&a, &b, 1.0).unwrap(), &[20.0], 1e-9);
        let big = t((0..3 * 16 * 16).map(|i| (i as f64 * 0.13).sin() * 0.5 + 0.5).collect(), &[3, 16, 16]);
        close(&ssim(&big, &big, 1.0, 11, 1.5, 0.01, 0.03).unwrap(), &[1.0], 1e-9);
        let noisy = big.add(&t((0..768).map(|i| ((i * 7919) % 13) as f64 / 130.0 - 0.05).collect(), &[3, 16, 16])).unwrap();
        let s = ssim(&big, &noisy, 1.0, 11, 1.5, 0.01, 0.03).unwrap().to_vec::<f64>().unwrap()[0];
        assert!(s < 0.999 && s > 0.3, "ssim {s}");
        assert_eq!(center_crop(&big, 0.5).unwrap().shape(), &[3, 8, 8]);

        let im = t((0..16).map(f64::from).collect(), &[1, 1, 4, 4]);
        let boxes = t(vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0], &[2, 4]);
        let idx = Tensor::from_vec(vec![0i64, 0], &[2]).unwrap();
        let c = crop_and_resize(&im, &boxes, &idx, 4, 4).unwrap();
        assert_eq!(c.shape(), &[2, 1, 4, 4]);
        close(&c.narrow(0, 0, 1).unwrap(), &(0..16).map(f64::from).collect::<Vec<_>>(), 1e-9);
        // the second box covers pixels 0..1 in both directions: corners 0, 1, 4, 5
        let c2 = c.narrow(0, 1, 1).unwrap().to_vec::<f64>().unwrap();
        assert!((c2[0] - 0.0).abs() < 1e-9 && (c2[3] - 1.0).abs() < 1e-9 && (c2[12] - 4.0).abs() < 1e-9 && (c2[15] - 5.0).abs() < 1e-9);
    }
}
