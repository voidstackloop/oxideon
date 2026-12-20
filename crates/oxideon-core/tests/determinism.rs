//! Results must not depend on how many threads run: reductions (whole-tensor sums too), matmul, conv (and its backward) and softmax are bit-identical
//! on 1, 2, 3 and 8 threads (a parallel reduction that adds in scheduling order would break this).

use oxideon_core::Tensor;

fn data(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 + seed) * 0.37).sin() * 3.0 + 1e-3 * (i % 7) as f32).collect()
}

fn run() -> Vec<Vec<u32>> {
    let a = Tensor::from_slice(&data(300 * 257, 0.0), &[300, 257]).unwrap();
    let b = Tensor::from_slice(&data(257 * 190, 1.0), &[257, 190]).unwrap();
    let img = Tensor::from_slice(&data(2 * 3 * 40 * 40, 2.0), &[2, 3, 40, 40]).unwrap();
    let w = Tensor::from_slice(&data(8 * 3 * 3 * 3, 3.0), &[8, 3, 3, 3]).unwrap();
    let outs = [
        a.sum().unwrap(),
        a.mean_axis(0, false).unwrap(),
        a.sum_axis(1, false).unwrap(),
        a.matmul(&b).unwrap(),
        a.softmax(-1).unwrap(),
        img.conv2d(&w, None, (1, 1), (1, 1), (1, 1)).unwrap(),
        img.conv2d(&w, None, (2, 2), (1, 1), (1, 1)).unwrap(), // im2col tiles
        a.var_axis(1, true, false).unwrap(),
    ];
    let mut bits: Vec<Vec<u32>> = outs.iter().map(|t| t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()).collect();
    // the conv backward: input and weight gradients of a strided layer over 8 images (the weight gradient sums them in
    // groups, which once depended on the thread count: 1, 3 and 8 threads gave three different results)
    let x = Tensor::from_slice(&data(8 * 16 * 12 * 12, 4.0), &[8, 16, 12, 12]).unwrap().requires_grad_(true);
    let k = Tensor::from_slice(&data(16 * 16 * 3 * 3, 5.0), &[16, 16, 3, 3]).unwrap().requires_grad_(true);
    let y = x.conv2d(&k, None, (2, 2), (1, 1), (1, 1)).unwrap();
    let g = Tensor::from_slice(&data(y.shape().iter().product(), 6.0), y.shape()).unwrap();
    y.mul(&g).unwrap().sum().unwrap().backward().unwrap();
    for t in [x.grad().unwrap(), k.grad().unwrap()] {
        bits.push(t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect());
    }
    // whole-tensor sums past the parallel thresholds (f64 from 16K elements, f32 from 384K): the chunk sums must be added in
    // order, not in a tree shaped by the thread count
    let big64: Vec<f64> = data(100_000, 7.0).iter().map(|&v| v as f64 * 1.000_000_1).collect();
    let s64 = Tensor::from_slice(&big64, &[100_000]).unwrap().sum().unwrap().to_vec::<f64>().unwrap()[0].to_bits();
    bits.push(vec![(s64 >> 32) as u32, s64 as u32]);
    let big32 = Tensor::from_slice(&data(1 << 20, 8.0), &[1 << 20]).unwrap();
    bits.push(big32.sum().unwrap().to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect());
    bits
}

#[test]
fn results_are_bit_identical_across_thread_counts() {
    let reference = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run);
    for n in [2, 3, 8] {
        let got = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(run);
        for (i, (g, r)) in got.iter().zip(&reference).enumerate() {
            assert_eq!(g, r, "op #{i} differs between 1 and {n} threads");
        }
    }
    // and repeated runs on the default pool agree too
    assert_eq!(run(), run());
}
