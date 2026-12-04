//! Python bindings for grouped / point-indexed tensor ops, the block eigensolver, low-rank SVD, and sparse
//! matrices built from diagonals with iterative solves. Exposed as private `_name` functions; the public
//! Python API wraps them (`oxideon.toolkit`, tensor methods).

#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
use crate::dtype::DType;
#[cfg(feature = "python")]
use crate::python::PyTensor;
#[cfg(feature = "python")]
use crate::sparse::SparseCsr;
#[cfg(feature = "python")]
use crate::tensor::Tensor;

#[cfg(feature = "python")]
fn err(e: crate::error::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[cfg(feature = "python")]
fn wrap(inner: Tensor) -> PyTensor {
    PyTensor { inner }
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_group_reduce", signature = (x, ids, n_groups=None, how="sum"))]
fn group_reduce(py: Python<'_>, x: &PyTensor, ids: &PyTensor, n_groups: Option<usize>, how: &str) -> PyResult<PyTensor> {
    py.detach(|| x.inner.group_reduce(&ids.inner, n_groups, how)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_gather_points")]
fn gather_points(py: Python<'_>, x: &PyTensor, coords: &PyTensor) -> PyResult<PyTensor> {
    py.detach(|| x.inner.gather_points(&coords.inner)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_scatter_points", signature = (x, coords, values, accumulate=false))]
fn scatter_points(py: Python<'_>, x: &PyTensor, coords: &PyTensor, values: &PyTensor, accumulate: bool) -> PyResult<PyTensor> {
    py.detach(|| x.inner.scatter_points(&coords.inner, &values.inner, accumulate)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_stitch_frames")]
fn stitch_frames(py: Python<'_>, x: &PyTensor, hop: usize) -> PyResult<PyTensor> {
    py.detach(|| x.inner.stitch_frames(hop)).map(wrap).map_err(err)
}

/// Dense symmetric matrix -> (values [k], vectors [n, k], iterations, converged).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_block_eigensolve", signature = (a, k, largest=true, tol=1e-8, max_iter=500, seed=0))]
fn block_eigensolve(py: Python<'_>, a: &PyTensor, k: usize, largest: bool, tol: f64, max_iter: usize, seed: u64) -> PyResult<(PyTensor, PyTensor, usize, bool)> {
    let shape = a.inner.shape().to_vec();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err(format!("block eigensolve: needs a square matrix, got {shape:?}")));
    }
    let n = shape[0];
    let dt = a.inner.dtype();
    let dev = a.inner.device();
    let m = a.inner.detach().contiguous().and_then(|t| t.to_dtype(DType::F64)).and_then(|t| t.to_vec::<f64>()).map_err(err)?;
    let r = py.detach(|| {
        let mv = |x: &[f64]| -> Vec<f64> { (0..n).map(|i| m[i * n..(i + 1) * n].iter().zip(x).map(|(p, q)| p * q).sum()).collect() };
        crate::iterative::block_eigensolve(mv, n, k, largest, tol, max_iter, seed)
    }).map_err(err)?;
    let vals = Tensor::from_slice_on(&r.values, &[k], &dev).and_then(|t| t.to_dtype(dt)).map_err(err)?;
    let mut flat = vec![0.0; n * k];
    for (j, v) in r.vectors.iter().enumerate() {
        for i in 0..n {
            flat[i * k + j] = v[i];
        }
    }
    let vecs = Tensor::from_slice_on(&flat, &[n, k], &dev).and_then(|t| t.to_dtype(dt)).map_err(err)?;
    Ok((wrap(vals), wrap(vecs), r.iterations, r.converged))
}

/// Randomized truncated SVD of a 2-D tensor -> (U [m, r], S [r], Vt [r, n]).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_low_rank_svd", signature = (a, rank, oversample=10, power_iters=2, seed=0))]
fn low_rank_svd(py: Python<'_>, a: &PyTensor, rank: usize, oversample: usize, power_iters: usize, seed: u64) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let shape = a.inner.shape().to_vec();
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!("low-rank svd: needs a 2-D tensor, got {shape:?}")));
    }
    let (m, n) = (shape[0], shape[1]);
    let dt = a.inner.dtype();
    let dev = a.inner.device();
    let v = a.inner.detach().contiguous().and_then(|t| t.to_dtype(DType::F64)).and_then(|t| t.to_vec::<f64>()).map_err(err)?;
    let mat: Vec<Vec<f64>> = (0..m).map(|i| v[i * n..(i + 1) * n].to_vec()).collect();
    let (u, s, vt) = py.detach(|| crate::iterative::randomized_svd(&mat, rank, oversample, power_iters, seed)).map_err(err)?;
    let to_t = |rows: &Vec<Vec<f64>>| -> PyResult<PyTensor> {
        let r = rows.len();
        let c = rows.first().map_or(0, Vec::len);
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        Tensor::from_slice_on(&flat, &[r, c], &dev).and_then(|t| t.to_dtype(dt)).map(wrap).map_err(err)
    };
    let st = Tensor::from_slice_on(&s, &[s.len()], &dev).and_then(|t| t.to_dtype(dt)).map(wrap).map_err(err)?;
    Ok((to_t(&u)?, st, to_t(&vt)?))
}

/// -> (row_ptr, col_idx, values)
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_csr_from_diagonals")]
fn csr_from_diagonals(diagonals: Vec<Vec<f64>>, offsets: Vec<isize>, shape: (usize, usize)) -> PyResult<(Vec<usize>, Vec<usize>, Vec<f64>)> {
    let c = SparseCsr::from_diagonals(&diagonals, &offsets, [shape.0, shape.1]).map_err(err)?;
    Ok((c.row_ptr, c.col_idx, c.values))
}

/// -> (x, iterations, residual_norm, converged)
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_csr_solve", signature = (row_ptr, col_idx, values, shape, b, method="cg", tol=1e-8, max_iter=1000))]
#[allow(clippy::too_many_arguments)]
fn csr_solve(py: Python<'_>, row_ptr: Vec<usize>, col_idx: Vec<usize>, values: Vec<f64>, shape: (usize, usize), b: Vec<f64>, method: &str, tol: f64, max_iter: usize) -> PyResult<(Vec<f64>, usize, f64, bool)> {
    let c = SparseCsr::new(row_ptr, col_idx, values, [shape.0, shape.1]).map_err(err)?;
    let s = py.detach(|| c.solve(&b, method, tol, max_iter)).map_err(err)?;
    Ok((s.x, s.iterations, s.residual_norm, s.converged))
}

/// CSR operator -> (values [k], vectors as k lists of length n, iterations, converged).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_csr_block_eigensolve", signature = (row_ptr, col_idx, values, n, k, largest=true, tol=1e-8, max_iter=500, seed=0))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn csr_block_eigensolve(py: Python<'_>, row_ptr: Vec<usize>, col_idx: Vec<usize>, values: Vec<f64>, n: usize, k: usize, largest: bool, tol: f64, max_iter: usize, seed: u64) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, usize, bool)> {
    let c = SparseCsr::new(row_ptr, col_idx, values, [n, n]).map_err(err)?;
    let r = py.detach(|| crate::iterative::block_eigensolve(|x| c.matvec(x).expect("square"), n, k, largest, tol, max_iter, seed)).map_err(err)?;
    Ok((r.values, r.vectors, r.iterations, r.converged))
}

/// Window of length `n`: `kind` is "cosine_sum" (with `coeffs`), "generalized_hamming" (`alpha`), "nuttall",
/// "blackman_harris", "flat_top", "sine" or "tukey" (`alpha`).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_window", signature = (kind, n, periodic=false, alpha=0.5, coeffs=None))]
fn window(kind: &str, n: usize, periodic: bool, alpha: f64, coeffs: Option<Vec<f64>>) -> PyResult<PyTensor> {
    use crate::signal as sg;
    let dt = DType::F32;
    let r = match kind {
        "cosine_sum" => sg::cosine_sum_window(n, &coeffs.unwrap_or_default(), periodic, dt),
        "generalized_hamming" => sg::generalized_hamming_window(n, alpha, periodic, dt),
        "nuttall" => sg::nuttall_window(n, periodic, dt),
        "blackman_harris" => sg::blackman_harris_window(n, periodic, dt),
        "flat_top" => sg::flat_top_window(n, periodic, dt),
        "sine" => sg::sine_window(n, periodic, dt),
        "tukey" => sg::tukey_window(n, alpha, periodic, dt),
        "vorbis" => sg::vorbis_window(n, dt),
        _ => return Err(PyValueError::new_err(format!("unknown window {kind:?}"))),
    };
    r.map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_cosine_transform", signature = (x, inverse=false, ortho=true))]
fn cosine_transform(py: Python<'_>, x: &PyTensor, inverse: bool, ortho: bool) -> PyResult<PyTensor> {
    py.detach(|| if inverse { crate::signal::idct(&x.inner, ortho) } else { crate::signal::dct(&x.inner, ortho) }).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_phase_from_magnitude", signature = (mag, n_fft, hop_length, window=None, win_length=None, center=true, normalized=false, n_iter=32, momentum=0.99, seed=0))]
#[allow(clippy::too_many_arguments)]
fn phase_from_magnitude(py: Python<'_>, mag: &PyTensor, n_fft: usize, hop_length: usize, window: Option<&PyTensor>, win_length: Option<usize>, center: bool, normalized: bool, n_iter: usize, momentum: f64, seed: u64) -> PyResult<PyTensor> {
    let mut o = crate::signal::StftOptions::new(n_fft, hop_length);
    o.window = window.map(|w| w.inner.clone());
    o.win_length = win_length;
    o.center = center;
    o.normalized = normalized;
    py.detach(|| crate::signal::griffin_lim(&mag.inner, &o, n_iter, momentum, seed)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_quant_dequant", signature = (x, scale, zero_point, qmin, qmax, axis=None))]
fn quant_dequant(py: Python<'_>, x: &PyTensor, scale: Vec<f64>, zero_point: Vec<f64>, qmin: f64, qmax: f64, axis: Option<isize>) -> PyResult<PyTensor> {
    py.detach(|| x.inner.quant_dequant(&scale, &zero_point, qmin, qmax, axis)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_flat_to_coords")]
fn flat_to_coords(x: &PyTensor, shape: Vec<usize>) -> PyResult<PyTensor> {
    x.inner.flat_to_coords(&shape).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_reduce_into", signature = (x, axis, index, source, how="sum", include_self=true))]
fn reduce_into(py: Python<'_>, x: &PyTensor, axis: isize, index: &PyTensor, source: &PyTensor, how: &str, include_self: bool) -> PyResult<PyTensor> {
    py.detach(|| x.inner.reduce_into(axis, &index.inner, &source.inner, how, include_self)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_sampled_matmul")]
fn sampled_matmul(py: Python<'_>, a: &PyTensor, b: &PyTensor, rows: &PyTensor, cols: &PyTensor) -> PyResult<PyTensor> {
    py.detach(|| a.inner.sampled_matmul(&b.inner, &rows.inner, &cols.inner)).map(wrap).map_err(err)
}

/// Image ops on `[..., C, H, W]` tensors; `op` selects the function, `a` / `b` / `c` are its scalar arguments.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_image_op", signature = (op, x, a=0.0, b=0.0))]
fn image_op(py: Python<'_>, op: &str, x: &PyTensor, a: f64, b: f64) -> PyResult<PyTensor> {
    use crate::image_ops as im;
    let x = &x.inner;
    py.detach(|| match op {
        "rgb_to_gray" => im::rgb_to_gray(x),
        "rgb_to_yuv" => im::rgb_to_yuv(x),
        "yuv_to_rgb" => im::yuv_to_rgb(x),
        "rgb_to_hsv" => im::rgb_to_hsv(x),
        "hsv_to_rgb" => im::hsv_to_rgb(x),
        "brightness" => im::adjust_brightness(x, a),
        "contrast" => im::adjust_contrast(x, a),
        "saturation" => im::adjust_saturation(x, a),
        "hue" => im::adjust_hue(x, a),
        "gamma" => im::adjust_gamma(x, a, b),
        "total_variation" => im::total_variation(x),
        "center_crop" => im::center_crop(x, a),
        _ => Err(crate::error::Error::Msg(format!("unknown image op {op:?}"))),
    })
    .map(wrap)
    .map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_image_gradients", signature = (x, sobel=false))]
fn image_gradients(py: Python<'_>, x: &PyTensor, sobel: bool) -> PyResult<(PyTensor, PyTensor)> {
    let (dy, dx) = py
        .detach(|| if sobel { crate::image_ops::sobel_edges(&x.inner) } else { crate::image_ops::image_gradients(&x.inner) })
        .map_err(err)?;
    Ok((wrap(dy), wrap(dx)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_image_similarity", signature = (kind, a, b, max_val=1.0, window=11, sigma=1.5, k1=0.01, k2=0.03))]
#[allow(clippy::too_many_arguments)]
fn image_similarity(py: Python<'_>, kind: &str, a: &PyTensor, b: &PyTensor, max_val: f64, window: usize, sigma: f64, k1: f64, k2: f64) -> PyResult<PyTensor> {
    py.detach(|| match kind {
        "psnr" => crate::image_ops::psnr(&a.inner, &b.inner, max_val),
        "ssim" => crate::image_ops::ssim(&a.inner, &b.inner, max_val, window, sigma, k1, k2),
        _ => Err(crate::error::Error::Msg(format!("unknown similarity {kind:?}"))),
    })
    .map(wrap)
    .map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_crop_and_resize")]
fn crop_and_resize(py: Python<'_>, images: &PyTensor, boxes: &PyTensor, box_index: &PyTensor, out_h: usize, out_w: usize) -> PyResult<PyTensor> {
    py.detach(|| crate::image_ops::crop_and_resize(&images.inner, &boxes.inner, &box_index.inner, out_h, out_w)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_morphology", signature = (x, structure, dilate, stride=(1, 1), same=true))]
fn morphology(py: Python<'_>, x: &PyTensor, structure: &PyTensor, dilate: bool, stride: (usize, usize), same: bool) -> PyResult<PyTensor> {
    py.detach(|| crate::numerics_more::morphology(&x.inner, &structure.inner, dilate, stride, same)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_multiscale_ssim")]
#[allow(clippy::too_many_arguments)]
fn multiscale_ssim(py: Python<'_>, a: &PyTensor, b: &PyTensor, max_val: f64, weights: Vec<f64>, window: usize, sigma: f64, k1: f64, k2: f64) -> PyResult<PyTensor> {
    py.detach(|| crate::numerics_more::multiscale_ssim(&a.inner, &b.inner, max_val, &weights, window, sigma, k1, k2)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_solve_tridiagonal")]
fn solve_tridiagonal(py: Python<'_>, sub: &PyTensor, diag: &PyTensor, sup: &PyTensor, rhs: &PyTensor) -> PyResult<PyTensor> {
    py.detach(|| crate::numerics_more::solve_tridiagonal(&sub.inner, &diag.inner, &sup.inner, &rhs.inner)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_matrix_sqrt")]
fn matrix_sqrt(py: Python<'_>, a: &PyTensor, max_iter: usize, tol: f64) -> PyResult<PyTensor> {
    py.detach(|| crate::numerics_more::matrix_sqrt(&a.inner, max_iter, tol)).map(wrap).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_householder_qr")]
fn householder_qr(py: Python<'_>, a: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    py.detach(|| crate::numerics_more::householder_qr(&a.inner)).map(|(p, t)| (wrap(p), wrap(t))).map_err(err)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_apply_householder")]
fn apply_householder(py: Python<'_>, packed: &PyTensor, tau: &PyTensor, c: &PyTensor, left: bool, transpose: bool) -> PyResult<PyTensor> {
    py.detach(|| crate::numerics_more::apply_householder(&packed.inner, &tau.inner, &c.inner, left, transpose)).map(wrap).map_err(err)
}

/// A graph node whose forward value was computed in Python and whose backward is a Python callable
/// `backward(grad_output) -> sequence of (tensor or None)`, one entry per input.
#[cfg(feature = "python")]
struct PyBackwardOp {
    value: Tensor,
    backward: Py<PyAny>,
}

#[cfg(feature = "python")]
impl crate::tensor::CustomOp for PyBackwardOp {
    fn name(&self) -> &'static str {
        "python_function"
    }

    fn forward(&self, _inputs: &[Tensor]) -> crate::error::Result<Tensor> {
        Ok(self.value.clone())
    }

    fn backward(&self, inputs: &[Tensor], grad_output: &Tensor) -> crate::error::Result<Vec<Option<Tensor>>> {
        // the engine runs backward closures with recording off; a Python backward may recompute and differentiate
        // (activation checkpointing), so recording is switched back on for it
        let _recording = crate::tensor::set_grad_enabled(true);
        Python::attach(|py| -> PyResult<Vec<Option<Tensor>>> {
            let res = self.backward.call1(py, (wrap(grad_output.clone()),))?;
            let items: Vec<Option<PyRef<'_, PyTensor>>> = res.extract(py)?;
            let mut out: Vec<Option<Tensor>> = items.into_iter().map(|g| g.map(|t| t.inner.clone())).collect();
            out.resize(inputs.len(), None);
            Ok(out)
        })
        .map_err(|e| crate::error::Error::Msg(format!("custom function backward failed: {e}")))
    }
}

/// Wraps an already-computed `value` as the output of a differentiable node over `inputs`: during backward
/// `backward(grad_output)` is called and must return one gradient (or None) per input.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_function_node")]
fn function_node(value: &PyTensor, inputs: Vec<PyRef<'_, PyTensor>>, backward: Py<PyAny>) -> PyResult<PyTensor> {
    let ins: Vec<Tensor> = inputs.iter().map(|t| t.inner.clone()).collect();
    let v = value.inner.detach();
    Tensor::apply_custom(PyBackwardOp { value: v, backward }, &ins).map(wrap).map_err(err)
}

/// Registers the Python callable `hook(grad) -> tensor or None` with the autograd engine, which runs it whenever a
/// gradient for `t` is computed (leaf, intermediate or root; before it is accumulated into `.grad`). Returns the id
/// `_remove_grad_hook` takes.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_register_grad_hook")]
fn register_grad_hook(t: &PyTensor, hook: Py<PyAny>) -> u64 {
    t.inner.register_hook(move |g: &Tensor| {
        Python::attach(|py| -> PyResult<Option<Tensor>> {
            let res = hook.call1(py, (wrap(g.clone()),))?;
            if res.is_none(py) {
                return Ok(None);
            }
            let t: PyRef<'_, PyTensor> = res.extract(py)?;
            Ok(Some(t.inner.clone()))
        })
        .map_err(|e| crate::error::Error::Msg(format!("tensor hook failed: {e}")))
    })
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_remove_grad_hook")]
fn remove_grad_hook(t: &PyTensor, id: u64) -> bool {
    t.inner.remove_hook(id)
}

#[cfg(feature = "python")]
pub fn register_toolkit_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(function_node, m)?)?;
    m.add_function(wrap_pyfunction!(register_grad_hook, m)?)?;
    m.add_function(wrap_pyfunction!(remove_grad_hook, m)?)?;
    m.add_function(wrap_pyfunction!(morphology, m)?)?;
    m.add_function(wrap_pyfunction!(multiscale_ssim, m)?)?;
    m.add_function(wrap_pyfunction!(solve_tridiagonal, m)?)?;
    m.add_function(wrap_pyfunction!(matrix_sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(householder_qr, m)?)?;
    m.add_function(wrap_pyfunction!(apply_householder, m)?)?;
    m.add_function(wrap_pyfunction!(group_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(gather_points, m)?)?;
    m.add_function(wrap_pyfunction!(scatter_points, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_frames, m)?)?;
    m.add_function(wrap_pyfunction!(block_eigensolve, m)?)?;
    m.add_function(wrap_pyfunction!(low_rank_svd, m)?)?;
    m.add_function(wrap_pyfunction!(csr_from_diagonals, m)?)?;
    m.add_function(wrap_pyfunction!(csr_solve, m)?)?;
    m.add_function(wrap_pyfunction!(csr_block_eigensolve, m)?)?;
    m.add_function(wrap_pyfunction!(window, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_transform, m)?)?;
    m.add_function(wrap_pyfunction!(phase_from_magnitude, m)?)?;
    m.add_function(wrap_pyfunction!(quant_dequant, m)?)?;
    m.add_function(wrap_pyfunction!(flat_to_coords, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_into, m)?)?;
    m.add_function(wrap_pyfunction!(sampled_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(image_op, m)?)?;
    m.add_function(wrap_pyfunction!(image_gradients, m)?)?;
    m.add_function(wrap_pyfunction!(image_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(crop_and_resize, m)?)?;
    Ok(())
}
