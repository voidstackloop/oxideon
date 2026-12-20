//! The specialised `f32` kernels (direct max pooling, per-image convolution, vectorizable exp / sigmoid / gelu) against
//! the general paths they shortcut: the same operation in `f64`, or with gradient tracking on, still goes the old way.

use oxideon_core::{DType, Tensor};

fn img(shape: &[usize], seed: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_slice(&(0..n).map(|i| ((i as f32 + seed) * 0.6180339).sin() * 3.0).collect::<Vec<f32>>(), shape).unwrap()
}

fn close(what: &str, a: &Tensor, b: &Tensor, tol: f64) {
    assert_eq!(a.shape(), b.shape(), "{what}: shape");
    let a = a.to_dtype(DType::F64).unwrap().to_vec::<f64>().unwrap();
    let b = b.to_dtype(DType::F64).unwrap().to_vec::<f64>().unwrap();
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()) || (x.is_nan() && y.is_nan()), "{what}: element {i}: {x} vs {y}");
    }
}

#[test]
fn direct_max_pool_matches_the_general_path_in_values_and_gradients() {
    for (k, s, p) in [((2, 2), (2, 2), (0, 0)), ((3, 3), (1, 1), (1, 1)), ((3, 2), (2, 1), (1, 0)), ((5, 5), (3, 3), (2, 2)), ((2, 2), (3, 3), (1, 1))] {
        let x32 = img(&[2, 3, 11, 9], 1.0);
        let x64 = x32.to_dtype(DType::F64).unwrap();
        let what = format!("kernel {k:?} stride {s:?} padding {p:?}");
        close(&what, &x32.max_pool2d(k, s, p).unwrap(), &x64.max_pool2d(k, s, p).unwrap(), 0.0);

        let (g32, g64) = (x32.detach().requires_grad_(true), x64.detach().requires_grad_(true));
        let probe = img(x32.max_pool2d(k, s, p).unwrap().shape(), 9.0);
        g32.max_pool2d(k, s, p).unwrap().mul(&probe).unwrap().sum().unwrap().backward().unwrap();
        g64.max_pool2d(k, s, p).unwrap().mul(&probe.to_dtype(DType::F64).unwrap()).unwrap().sum().unwrap().backward().unwrap();
        close(&format!("{what} gradient"), &g32.grad().unwrap(), &g64.grad().unwrap(), 1e-6);
    }
    // all-negative windows next to padding: padding must not win; a NaN must propagate
    let mut v = vec![-5.0f32; 16];
    v[0] = f32::NAN; // the top-left corner belongs to the first window only
    let x = Tensor::from_slice(&v, &[1, 1, 4, 4]).unwrap();
    let y = x.max_pool2d((3, 3), (2, 2), (1, 1)).unwrap().to_vec::<f32>().unwrap();
    assert!(y[0].is_nan());
    assert_eq!(&y[1..], &[-5.0, -5.0, -5.0]);
}

#[test]
fn per_image_convolution_matches_the_autograd_path() {
    for (stride, padding, dilation) in [((1, 1), (1, 1), (1, 1)), ((2, 1), (0, 2), (1, 1)), ((1, 2), (2, 1), (2, 1)), ((3, 3), (1, 1), (1, 2))] {
        let x = img(&[3, 4, 13, 10], 0.0);
        let w = img(&[5, 4, 3, 3], 2.0).mul_scalar(0.2).unwrap();
        let b = img(&[5], 4.0);
        for bias in [None, Some(&b)] {
            let fast = x.conv2d(&w, bias, stride, padding, dilation).unwrap();
            // requiring a gradient sends the same call down the unfold + matmul path
            let slow = x.detach().requires_grad_(true).conv2d(&w, bias, stride, padding, dilation).unwrap();
            close(&format!("stride {stride:?} padding {padding:?} dilation {dilation:?} bias {}", bias.is_some()), &fast, &slow, 2e-5);
        }
    }
    // a strided view of the input falls back and still agrees, to the tolerance above: the fallback's matrix product and the
    // direct kernel add the 27 terms in different orders (at 1e-6 the test pinned one rounding pattern of the small products)
    let x = img(&[2, 3, 8, 8], 5.0);
    let w = img(&[2, 3, 3, 3], 6.0);
    let v = x.transpose(2, 3).unwrap();
    close("view", &v.conv2d(&w, None, (1, 1), (1, 1), (1, 1)).unwrap(), &v.contiguous().unwrap().conv2d(&w, None, (1, 1), (1, 1), (1, 1)).unwrap(), 2e-5);
}

#[test]
fn vectorizable_exp_sigmoid_and_gelu_stay_within_a_few_ulp_of_the_f64_results() {
    // dense sweep plus the edges: overflow, underflow into subnormals, zero, signed infinities, NaN
    let mut v: Vec<f32> = (-40_000..=40_000).map(|i| i as f32 * 0.0025).collect();
    v.extend([88.7, 88.73, 89.5, 200.0, -87.3, -95.0, -103.9, -104.5, -150.0, -1000.0, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-20, -1e-20]);
    let x32 = Tensor::from_slice(&v, &[v.len()]).unwrap();
    // references in f64 from formulas that stay accurate in the tails (`erfc`, not `1 + erf`, for the normal CDF)
    type Op = fn(&Tensor) -> Tensor;
    type Ref = fn(f64) -> f64;
    let sig: Ref = |x| if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { x.exp() / (1.0 + x.exp()) };
    let ops: [(&str, Op, Ref, f64); 4] = [
        ("exp", |t| t.exp().unwrap(), |x| x.exp(), 4e-7),
        ("sigmoid", |t| t.sigmoid().unwrap(), sig, 4e-7),
        ("silu", |t| t.silu().unwrap(), |x| x * if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { x.exp() / (1.0 + x.exp()) }, 6e-7),
        ("gelu", |t| t.gelu().unwrap(), |x| x * 0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2), 4e-6),
    ];
    for (name, f, reference, rel) in ops {
        let got = f(&x32).to_vec::<f32>().unwrap();
        for (&g, &xi) in got.iter().zip(&v) {
            let w = reference(xi as f64);
            // gelu's far left tail (|value| < 1e-10): the exponent -x^2/2 is itself rounded to f32 there, which costs
            // up to ~1e-5 relative on numbers that small
            let rel = if name == "gelu" && w.abs() < 1e-10 { 5e-5 } else { rel };
            let w32 = w as f32; // the correctly rounded single-precision answer
            let ok = if w.is_nan() {
                g.is_nan()
            } else if name != "exp" && xi < -10.0 && g == 0.0 && w.abs() < if name == "gelu" { 1e-34 } else { 1.7e-38 * (1.0 + f64::from(xi.abs())) } {
                true // documented (CHANGELOG): sigmoid, silu and gelu return zero in the far negative tail (sigmoid below x = -87, gelu below -12.6), where sigmoid is under 1.7e-38 (the subnormal edge is 1.18e-38), silu and gelu that times |x|
            } else if w32.is_infinite() || w32 == 0.0 {
                g == w32 || (g as f64 - w).abs() <= 3e-45 * (1.0 + xi.abs() as f64) // exact, or a subnormal grid step away
            } else {
                // relative on the normal range; in the subnormal range one grid step (1.4e-45) of the exponential,
                // scaled by the factor silu / gelu multiply it with
                ((g as f64 - w) / w).abs() <= rel || (g as f64 - w).abs() <= 3e-45 * (1.0 + xi.abs() as f64)
            };
            assert!(ok, "{name}({xi}) = {g}, expected {w}");
        }
    }
}

#[test]
fn host_dropout_keeps_its_share_and_the_backward_uses_the_same_mask() {
    let x = img(&[64, 1000], 2.0);
    for p in [0.1f64, 0.5, 0.9] {
        oxideon_core::rng::manual_seed(7);
        let xr = x.detach().requires_grad_(true);
        let y = xr.dropout_host(p).unwrap().unwrap();
        let (xv, yv) = (x.to_vec::<f32>().unwrap(), y.to_vec::<f32>().unwrap());
        let scale = (1.0 / (1.0 - p)) as f32;
        let kept = yv.iter().filter(|v| **v != 0.0).count() as f64 / yv.len() as f64;
        assert!((kept - (1.0 - p)).abs() < 0.01, "p {p}: kept {kept}");
        assert!(xv.iter().zip(&yv).all(|(a, b)| *b == 0.0 || *b == a * scale), "p {p}: kept values are x / (1 - p)");
        y.sum().unwrap().backward().unwrap();
        let gv = xr.grad().unwrap().to_vec::<f32>().unwrap();
        assert!(gv.iter().zip(&yv).all(|(g, y)| *g == if *y == 0.0 { 0.0 } else { scale }), "p {p}: backward mask");
        // the same seed gives the same mask whatever the number of threads (the generator is per thread: seed it there)
        let again = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap().install(|| {
            oxideon_core::rng::manual_seed(7);
            x.dropout_host(p).unwrap().unwrap().to_vec::<f32>().unwrap()
        });
        assert_eq!(again, yv, "p {p}: reproducible");
    }
    // float64 takes the same mask for the same key
    oxideon_core::rng::manual_seed(7);
    let y64 = x.to_dtype(DType::F64).unwrap().dropout_host(0.1).unwrap().unwrap().to_vec::<f64>().unwrap();
    oxideon_core::rng::manual_seed(7);
    let y32 = x.dropout_host(0.1).unwrap().unwrap().to_vec::<f32>().unwrap();
    assert!(y64.iter().zip(&y32).all(|(a, b)| (*a == 0.0) == (*b == 0.0)));
}

/// The host layer norm keeps only row statistics and recomputes y_hat in a one-pass backward that skips the gradients nobody
/// asked for. Values and all three gradients must match the f64 composed form, for a `.sum()` loss (a stride-0 gradient) and a
/// weighted one, in one row block and in several, with rows shorter than, equal to, and not a multiple of the 8 summing lanes.
/// A frozen weight, bias or input gets no gradient and leaves the others' bits alone, and the bits do not depend on the
/// thread count.
#[test]
fn host_layer_norm_backward_matches_the_composed_form() {
    use oxideon_core::nn::functional_ext::layer_norm;
    // the output and the (input, weight, bias) gradients; `need` says which of the three require one
    let grads = |dt: DType, rows: usize, d: usize, weighted: bool, need: [bool; 3]| {
        let leaf = |t: Tensor, rg: bool| t.to_dtype(dt).unwrap().requires_grad_(rg);
        // a common offset, which the mean kept as hi + lo must survive
        let x = leaf(img(&[rows, d], 1.0).add_scalar(40.0).unwrap(), need[0]);
        let (w, b) = (leaf(img(&[d], 2.0), need[1]), leaf(img(&[d], 3.0), need[2]));
        let y = layer_norm(&x, &[d], Some(&w), Some(&b), 1e-5).unwrap();
        let loss = if weighted { y.mul(&img(&[rows, d], 4.0).to_dtype(dt).unwrap()).unwrap() } else { y.clone() };
        loss.sum().unwrap().backward().unwrap();
        (y, [x.grad(), w.grad(), b.grad()])
    };
    for (rows, d) in [(3, 5), (300, 40), (2000, 21)] {
        for weighted in [false, true] {
            let what = format!("{rows}x{d} weighted {weighted}");
            let ((y32, g32), (y64, g64)) = (grads(DType::F32, rows, d, weighted, [true; 3]), grads(DType::F64, rows, d, weighted, [true; 3]));
            close(&what, &y32, &y64, 1e-5);
            for (k, (a, b)) in g32.iter().zip(&g64).enumerate() {
                close(&format!("{what}: gradient {k}"), a.as_ref().unwrap(), b.as_ref().unwrap(), 1e-4);
            }
            for need in [[true, false, false], [false, true, true], [false, true, false]] {
                let (_, g) = grads(DType::F32, rows, d, weighted, need);
                for k in 0..3 {
                    match (need[k], &g[k]) {
                        (true, Some(t)) => close(&format!("{what}: gradient {k} with {need:?}"), t, g32[k].as_ref().unwrap(), 0.0),
                        (false, None) => {}
                        (n, t) => panic!("{what}: gradient {k} with {need:?}: wanted {n}, got {}", t.is_some()),
                    }
                }
            }
        }
    }
    let bits = |threads: usize| {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| grads(DType::F32, 2000, 21, true, [true; 3]).1.map(|t| t.unwrap().to_vec::<f32>().unwrap()))
    };
    assert_eq!(bits(1), bits(3));
}

/// The fused host group norm (one pass per (sample, group) row with the per-channel affine folded in, a one-pass backward)
/// against the f64 composed form: values and the three gradients for a `.sum()` loss and a weighted one, instance norm (one
/// channel per group), spatial sizes below, at and off the 8 summing lanes, a frozen weight and bias (no gradient, the
/// input's bits unchanged), and the same bits on any thread count.
#[test]
fn host_group_norm_matches_the_composed_form() {
    use oxideon_core::nn::functional_ext::group_norm;
    let grads = |dt: DType, shape: &[usize], groups: usize, weighted: bool, need: [bool; 3]| {
        let c = shape[1];
        let leaf = |t: Tensor, rg: bool| t.to_dtype(dt).unwrap().requires_grad_(rg);
        let x = leaf(img(shape, 1.0).add_scalar(25.0).unwrap(), need[0]);
        let (w, b) = (leaf(img(&[c], 2.0), need[1]), leaf(img(&[c], 3.0), need[2]));
        let y = group_norm(&x, groups, Some(&w), Some(&b), 1e-5).unwrap();
        let loss = if weighted { y.mul(&img(shape, 4.0).to_dtype(dt).unwrap()).unwrap() } else { y.clone() };
        loss.sum().unwrap().backward().unwrap();
        (y, [x.grad(), w.grad(), b.grad()])
    };
    for (shape, groups) in [(vec![2usize, 6, 5, 3], 3usize), (vec![3, 8, 4, 4], 8), (vec![4, 16, 11, 9], 4), (vec![5, 6], 2)] {
        for weighted in [false, true] {
            let what = format!("{shape:?} groups {groups} weighted {weighted}");
            let ((y32, g32), (y64, g64)) = (grads(DType::F32, &shape, groups, weighted, [true; 3]), grads(DType::F64, &shape, groups, weighted, [true; 3]));
            close(&what, &y32, &y64, 1e-5);
            for (k, (a, b)) in g32.iter().zip(&g64).enumerate() {
                close(&format!("{what}: gradient {k}"), a.as_ref().unwrap(), b.as_ref().unwrap(), 2e-4);
            }
            let (_, g) = grads(DType::F32, &shape, groups, weighted, [true, false, false]);
            assert!(g[1].is_none() && g[2].is_none(), "{what}: a frozen weight or bias got a gradient");
            close(&format!("{what}: input gradient with frozen weight"), g[0].as_ref().unwrap(), g32[0].as_ref().unwrap(), 0.0);
        }
    }
    let bits = |threads: usize| {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| grads(DType::F32, &[6, 16, 20, 20], 4, true, [true; 3]).1.map(|t| t.unwrap().to_vec::<f32>().unwrap()))
    };
    assert_eq!(bits(1), bits(3));
}

/// Global average pooling (output size 1) takes the plain mean over the trailing dimensions: one value per plane, the
/// gradient spread evenly, for 1-, 2- and 3-d pooling.
#[test]
fn global_adaptive_average_pooling_is_the_plane_mean() {
    use oxideon_core::nn::conv_ext::adaptive_avg_pool_nd;
    for nd in 1..=3usize {
        let mut shape = vec![2usize, 3];
        shape.extend([4, 5, 6][..nd].iter());
        let plane: usize = shape[2..].iter().product();
        let x = img(&shape, 1.0).requires_grad_(true);
        let y = adaptive_avg_pool_nd(&x, &vec![1; nd]).unwrap();
        let mut want_shape = vec![2, 3];
        want_shape.extend(vec![1; nd]);
        assert_eq!(y.shape(), want_shape.as_slice(), "{nd}-d shape");
        let xv = x.to_vec::<f64>().unwrap();
        let want: Vec<f64> = xv.chunks(plane).map(|p| p.iter().sum::<f64>() / plane as f64).collect();
        let got = y.to_vec::<f64>().unwrap();
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "{nd}-d values {got:?} vs {want:?}");
        y.sum().unwrap().backward().unwrap();
        assert!(x.grad().unwrap().to_vec::<f64>().unwrap().iter().all(|&g| (g - 1.0 / plane as f64).abs() < 1e-7), "{nd}-d gradient");
    }
}
