//! NumPy's legacy MT19937 draws (the global `np.random` stream) made in Rust: seeded host sampling keeps NumPy's values
//! without NumPy's temporary arrays.

use crate::backend::{CpuStorage, Storage};
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::tensor::Tensor;

const N: usize = 624;
const M: usize = 397;

/// What to draw; each matches the `np.random` call named.
pub enum Draw<'a> {
    /// `random_sample(shape)` rounded down to multiples of `1 / q`, as `f32`.
    Uniform { shape: &'a [usize], q: f64 },
    /// `randint(low, high, shape, dtype=int64)`, for ranges of at most `2^32`.
    Randint { shape: &'a [usize], low: i64, high: i64 },
    /// `permutation(n)`.
    Permutation(usize),
    /// `binomial(1, p)` for `p <= 0.5`-style inversion, one uniform per element (`p` host `f32` / `f64`).
    Bernoulli(&'a Tensor),
}

/// The generator state `np.random.get_state()` holds.
pub struct Mt19937 {
    key: [u32; N],
    /// `key` tempered: the outputs, made a block at a time (the loop vectorizes).
    block: [u32; N],
    pos: usize,
}

impl Mt19937 {
    /// From the key's native-endian bytes and the read position.
    pub fn new(key: &[u8], pos: usize) -> Result<Self> {
        if key.len() != 4 * N || pos > N {
            return Err(Error::Msg("MT19937 state: expected 624 words and a position within them".into()));
        }
        let mut k = [0u32; N];
        for (w, b) in k.iter_mut().zip(key.chunks_exact(4)) {
            *w = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
        }
        let mut rng = Self { key: k, block: [0; N], pos };
        rng.temper();
        Ok(rng)
    }

    fn temper(&mut self) {
        for (out, &word) in self.block.iter_mut().zip(&self.key) {
            let mut y = word;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            *out = y ^ (y >> 18);
        }
    }

    /// The state to hand back: the key's bytes and the position.
    pub fn state(&self) -> (Vec<u8>, usize) {
        (self.key.iter().flat_map(|w| w.to_ne_bytes()).collect(), self.pos)
    }

    fn refill(&mut self) {
        let mix = |a: u32, b: u32| {
            let y = (a & 0x8000_0000) | (b & 0x7fff_ffff);
            (y >> 1) ^ (0x9908_b0df & (y & 1).wrapping_neg())
        };
        let k = &mut self.key;
        for i in 0..N - M {
            k[i] = k[i + M] ^ mix(k[i], k[i + 1]);
        }
        for i in N - M..N - 1 {
            k[i] = k[i + M - N] ^ mix(k[i], k[i + 1]);
        }
        k[N - 1] = k[M - 1] ^ mix(k[N - 1], k[0]);
        self.pos = 0;
        self.temper();
    }

    fn next_u32(&mut self) -> u32 {
        if self.pos >= N {
            self.refill();
        }
        self.pos += 1;
        self.block[self.pos - 1]
    }

    /// NumPy's `random_sample`: 53 bits from two words.
    fn double(a: u32, b: u32) -> f64 {
        (f64::from(a >> 5) * 67_108_864.0 + f64::from(b >> 6)) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `f(u, element)` for every element of `out`, `u` the successive doubles of the stream.
    fn doubles<T>(&mut self, out: &mut [T], f: impl Fn(f64, &mut T)) {
        let mut i = 0;
        while i < out.len() {
            if self.pos + 2 > N {
                // the pair that starts a new block, or straddles two
                let (a, b) = (self.next_u32(), self.next_u32());
                f(Self::double(a, b), &mut out[i]);
                i += 1;
                continue;
            }
            let pairs = ((N - self.pos) / 2).min(out.len() - i);
            for (o, w) in out[i..i + pairs].iter_mut().zip(self.block[self.pos..].chunks_exact(2)) {
                f(Self::double(w[0], w[1]), o);
            }
            self.pos += 2 * pairs;
            i += pairs;
        }
    }

    /// NumPy's `random_interval`: uniform on `0..=max` by masked rejection.
    fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mask = u32::MAX >> max.leading_zeros();
        loop {
            let v = self.next_u32() & mask;
            if v <= max {
                return v;
            }
        }
    }

    fn bernoulli<T: Copy + Into<f64> + From<u8>>(&mut self, p: &mut [T]) -> Result<()> {
        if !p.iter().all(|&q| (0.0..=1.0).contains(&q.into())) {
            return Err(Error::Msg("bernoulli: p < 0, p > 1 or p is NaN".into()));
        }
        self.doubles(p, |u, v| {
            let q: f64 = (*v).into();
            let hit = ((q <= 0.5) & (u > 1.0 - q)) | ((q > 0.5) & (u <= q));
            *v = T::from(u8::from(hit));
        });
        Ok(())
    }

    /// NumPy's legacy `standard_normal` as `f32`: the polar method, with `cache` holding the second value of the last
    /// pair. The points are drawn in stream order; the logarithms and roots then run in parallel.
    pub fn standard_normal(&mut self, shape: &[usize], cache: &mut Option<f64>) -> Result<Tensor> {
        const CHUNK: usize = 1 << 14;
        let n = crate::limits::check_elements("standard_normal", shape)?;
        let mut out = crate::pool::take::<f32>(n).unwrap_or_else(|| vec![0.0; n]);
        let mut at = 0;
        if let (true, Some(g)) = (n > 0, *cache) {
            out[0] = g as f32;
            *cache = None;
            at = 1;
        }
        let rest = &mut out[at..];
        let pairs = rest.len().div_ceil(2);
        // one spare point: a rejected one is written, then overwritten
        let len = 2 * pairs + 2;
        let mut points = crate::pool::take::<f64>(len).unwrap_or_else(|| vec![0.0; len]);
        let mut i = 0;
        while i < pairs {
            let mut coordinate = || {
                let (a, b) = (self.next_u32(), self.next_u32());
                2.0 * Self::double(a, b) - 1.0
            };
            let (x1, x2) = (coordinate(), coordinate());
            (points[2 * i], points[2 * i + 1]) = (x1, x2);
            let r2 = x1 * x1 + x2 * x2;
            i += usize::from((r2 < 1.0) & (r2 != 0.0));
        }
        let factor = |x: &[f64]| {
            let r2 = x[0] * x[0] + x[1] * x[1];
            (-2.0 * r2.ln() / r2).sqrt()
        };
        let whole = rest.len() / 2;
        let (head, tail) = rest.split_at_mut(2 * whole);
        crate::hot::for_chunks_mut(head, CHUNK, |c, chunk| {
            for (o, x) in chunk.chunks_exact_mut(2).zip(points[c * CHUNK..].chunks_exact(2)) {
                let f = factor(x);
                o[0] = (f * x[1]) as f32;
                o[1] = (f * x[0]) as f32;
            }
        });
        if let [last] = tail {
            let x = &points[2 * whole..2 * whole + 2];
            let f = factor(x);
            *last = (f * x[1]) as f32;
            *cache = Some(f * x[0]);
        }
        crate::pool::give_typed(points);
        Ok(Tensor::from_storage(Storage::new_cpu(CpuStorage::F32(out)), Layout::contiguous(shape.to_vec())))
    }

    pub fn draw(&mut self, what: Draw<'_>) -> Result<Tensor> {
        let wrap = |s: CpuStorage, shape: &[usize]| Tensor::from_storage(Storage::new_cpu(s), Layout::contiguous(shape.to_vec()));
        match what {
            Draw::Uniform { shape, q } => {
                let n = crate::limits::check_elements("rand", shape)?;
                let mut out = crate::pool::take::<f32>(n).unwrap_or_else(|| vec![0.0; n]);
                let step = 1.0 / q;
                // `u * q >= 0`, so truncation is the floor (`floor` is a libm call on baseline x86-64)
                self.doubles(&mut out, |u, v| *v = ((u * q) as i64 as f64 * step) as f32);
                Ok(wrap(CpuStorage::F32(out), shape))
            }
            Draw::Randint { shape, low, high } => {
                let n = crate::limits::check_elements("randint", shape)?;
                let max = high.checked_sub(low).and_then(|r| u32::try_from(r.checked_sub(1)?).ok());
                let max = max.ok_or_else(|| Error::Msg("randint: the range must hold 1 to 2^32 values".into()))?;
                let mut out = crate::layout::try_filled(n, low)?;
                // the masked rejection of `interval` without its unpredictable branch: a rejected word is overwritten
                let mask = u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
                let mut i = 0;
                while max > 0 && i < n {
                    let v = self.next_u32() & mask;
                    out[i] = low + i64::from(v);
                    i += usize::from(v <= max);
                }
                Ok(wrap(CpuStorage::I64(out), shape))
            }
            Draw::Permutation(n) => {
                crate::limits::check_elements("randperm", &[n])?;
                if u32::try_from(n).is_err() {
                    return Err(Error::Msg("randperm: n must be below 2^32".into()));
                }
                let mut out: Vec<i64> = (0..n as i64).collect();
                for i in (1..n).rev() {
                    out.swap(i, self.interval(i as u32) as usize);
                }
                Ok(wrap(CpuStorage::I64(out), &[n]))
            }
            Draw::Bernoulli(p) => {
                let storage = match p.dtype() {
                    crate::dtype::DType::F32 => {
                        let mut v = p.to_vec::<f32>()?;
                        self.bernoulli(&mut v)?;
                        CpuStorage::F32(v)
                    }
                    crate::dtype::DType::F64 => {
                        let mut v = p.to_vec::<f64>()?;
                        self.bernoulli(&mut v)?;
                        CpuStorage::F64(v)
                    }
                    other => return Err(Error::Msg(format!("bernoulli: expected f32 or f64 probabilities, got {other:?}"))),
                };
                Ok(wrap(storage, p.shape()))
            }
        }
    }
}
