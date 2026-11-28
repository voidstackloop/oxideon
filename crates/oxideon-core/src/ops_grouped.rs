//! Grouped and point-indexed tensor operations:
//! - [`Tensor::group_reduce`]: reduce the rows of a tensor into groups given one group id per row (sum, mean, max,
//!   min, prod), ids in any order;
//! - [`Tensor::gather_points`] / [`Tensor::scatter_points`]: read or write whole sub-tensors addressed by integer
//!   coordinate tuples over the leading dimensions;
//! - [`Tensor::stitch_frames`]: overlap-add of equally spaced frames back into one signal (the inverse of framing);
//! - [`Tensor::quant_dequant`]: simulated (fake) quantization with a straight-through gradient;
//! - [`Tensor::flat_to_coords`], [`Tensor::reduce_into`] and [`Tensor::sampled_matmul`] (product entries at given positions).
//!
//! Everything is built from differentiable primitives (`scatter_reduce`, `index_select`, `index_put`, `index_add`),
//! so gradients flow to the data (and, for writes, to the written values).

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::Tensor;

fn int_vec(name: &str, t: &Tensor) -> Result<Vec<i64>> {
    if !matches!(t.dtype(), DType::U8 | DType::I32 | DType::I64) {
        return Err(Error::Msg(format!("{name}: ids must be an integer tensor, got {:?}", t.dtype())));
    }
    t.to_vec::<i64>()
}

/// Row-major linear position of each coordinate tuple (`coords` is `[..., k]`) inside the leading `k` dims of
/// `shape`. Negative coordinates count from the end. Returns `(linear ids, number of tuples)`.
fn linear_ids(name: &str, shape: &[usize], coords: &Tensor) -> Result<(Vec<i64>, usize)> {
    let cs = coords.shape();
    let k = *cs.last().ok_or_else(|| Error::Msg(format!("{name}: coords need a last dimension holding the coordinate tuple")))?;
    if k == 0 || k > shape.len() {
        return Err(Error::Msg(format!("{name}: coordinate tuples of length {k} for a {}-d tensor", shape.len())));
    }
    let c = int_vec(name, coords)?;
    let m = c.len() / k;
    let mut out = Vec::with_capacity(m);
    for t in 0..m {
        let mut lin = 0i64;
        for d in 0..k {
            let size = shape[d] as i64;
            let mut v = c[t * k + d];
            if v < 0 {
                v += size;
            }
            if v < 0 || v >= size {
                return Err(Error::Msg(format!("{name}: coordinate {} out of range for dimension {d} of size {size}", c[t * k + d])));
            }
            lin = lin * size + v;
        }
        out.push(lin);
    }
    Ok((out, m))
}

impl Tensor {
    /// Reduces the rows (dimension 0) of `self` into `n_groups` groups: row `i` goes to group `ids[i]`.
    /// `how` is `"sum"`, `"mean"`, `"max"`, `"min"` or `"prod"`. `n_groups = None` uses `max(ids) + 1`.
    /// Rows with a negative id are left out; groups that receive no row are 0.
    pub fn group_reduce(&self, ids: &Tensor, n_groups: Option<usize>, how: &str) -> Result<Tensor> {
        if self.ndim() == 0 {
            return Err(Error::Msg("group_reduce: needs at least one dimension".into()));
        }
        let reduce = match how {
            "sum" | "mean" | "prod" => how,
            "max" => "amax",
            "min" => "amin",
            _ => return Err(Error::Msg(format!("group_reduce: unknown reduction {how:?} (sum, mean, max, min, prod)"))),
        };
        if ids.ndim() != 1 || ids.shape()[0] != self.shape()[0] {
            return Err(Error::ShapeMismatch { op: "group_reduce", expected: vec![self.shape()[0]], got: ids.shape().to_vec() });
        }
        let idv = int_vec("group_reduce", ids)?;
        let keep: Vec<i64> = (0..idv.len() as i64).filter(|&i| idv[i as usize] >= 0).collect();
        let used: Vec<i64> = keep.iter().map(|&i| idv[i as usize]).collect();
        let max_id = used.iter().copied().max().map_or(0, |m| m as usize + 1);
        let n = n_groups.unwrap_or(max_id);
        if max_id > n {
            return Err(Error::Msg(format!("group_reduce: id {} does not fit in {n} groups", max_id - 1)));
        }
        let mut out_shape = self.shape().to_vec();
        out_shape[0] = n;
        let base = Tensor::zeros(&out_shape, self.dtype(), &self.device())?;
        if keep.is_empty() {
            return Ok(base);
        }
        let rows = if keep.len() == idv.len() {
            self.clone()
        } else {
            self.index_select(0, &Tensor::from_slice_on(&keep, &[keep.len()], &self.device())?)?
        };
        let mut col_shape = vec![1usize; self.ndim()];
        col_shape[0] = used.len();
        let index = Tensor::from_slice_on(&used, &col_shape, &self.device())?.broadcast_to(rows.shape())?.contiguous()?;
        base.scatter_reduce(0, &index, &rows, reduce, false)
    }

    /// Reads the sub-tensors at integer coordinate tuples: `coords` is `[..., k]` and addresses the first `k`
    /// dimensions; the result is `coords.shape[..-1] + self.shape[k..]`. Negative coordinates count from the end.
    pub fn gather_points(&self, coords: &Tensor) -> Result<Tensor> {
        let shape = self.shape().to_vec();
        let (lin, m) = linear_ids("gather_points", &shape, coords)?;
        let k = coords.shape()[coords.ndim() - 1];
        let lead: usize = shape[..k].iter().product();
        let mut flat_shape = vec![lead];
        flat_shape.extend_from_slice(&shape[k..]);
        let picked = self.reshape(&flat_shape)?.index_select(0, &Tensor::from_slice_on(&lin, &[m], &self.device())?)?;
        let mut out_shape = coords.shape()[..coords.ndim() - 1].to_vec();
        out_shape.extend_from_slice(&shape[k..]);
        picked.reshape(&out_shape)
    }

    /// Writes `values` at integer coordinate tuples (see [`Tensor::gather_points`]) and returns the new tensor.
    /// `values` must have shape `coords.shape[..-1] + self.shape[k..]` (or broadcast to it). With `accumulate`
    /// the values are added (repeated coordinates add up); without it a repeated coordinate keeps one of its values.
    pub fn scatter_points(&self, coords: &Tensor, values: &Tensor, accumulate: bool) -> Result<Tensor> {
        let shape = self.shape().to_vec();
        let (lin, m) = linear_ids("scatter_points", &shape, coords)?;
        let k = coords.shape()[coords.ndim() - 1];
        let lead: usize = shape[..k].iter().product();
        let mut flat_shape = vec![lead];
        flat_shape.extend_from_slice(&shape[k..]);
        let mut val_shape = vec![m];
        val_shape.extend_from_slice(&shape[k..]);
        let mut want = coords.shape()[..coords.ndim() - 1].to_vec();
        want.extend_from_slice(&shape[k..]);
        let vals = values.broadcast_to(&want)?.reshape(&val_shape)?;
        let idx = Tensor::from_slice_on(&lin, &[m], &self.device())?;
        self.reshape(&flat_shape)?.index_put(&[idx], &vals, accumulate)?.reshape(&shape)
    }

    /// Overlap-add: `self` is `[..., n_frames, frame_len]` with frames starting every `hop` samples; returns
    /// `[..., (n_frames - 1) * hop + frame_len]` where overlapping samples are summed.
    pub fn stitch_frames(&self, hop: usize) -> Result<Tensor> {
        if self.ndim() < 2 || hop == 0 {
            return Err(Error::Msg("stitch_frames: needs [..., n_frames, frame_len] and hop >= 1".into()));
        }
        let shape = self.shape().to_vec();
        let (f, w) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        if f == 0 || w == 0 {
            return Err(Error::Msg("stitch_frames: empty frames".into()));
        }
        let len = (f - 1) * hop + w;
        let pos: Vec<i64> = (0..f).flat_map(|i| (0..w).map(move |j| (i * hop + j) as i64)).collect();
        let mut flat = shape[..shape.len() - 2].to_vec();
        flat.push(f * w);
        let mut out_shape = shape[..shape.len() - 2].to_vec();
        out_shape.push(len);
        let base = Tensor::zeros(&out_shape, self.dtype(), &self.device())?;
        base.index_add(-1, &Tensor::from_slice_on(&pos, &[f * w], &self.device())?, &self.reshape(&flat)?)
    }
}

impl Tensor {
    /// Simulated quantization: `(clamp(round(x / scale) + zero_point, qmin, qmax) - zero_point) * scale`.
    /// `scale` / `zero_point` are scalars (`axis = None`) or one value per slice along `axis`. The gradient passes
    /// straight through where `x` falls inside the representable range and is 0 where it was clamped.
    pub fn quant_dequant(&self, scale: &[f64], zero_point: &[f64], qmin: f64, qmax: f64, axis: Option<isize>) -> Result<Tensor> {
        if scale.len() != zero_point.len() || scale.is_empty() || scale.iter().any(|&s| s.is_nan() || s <= 0.0) || qmin > qmax {
            return Err(Error::Msg("quant_dequant: need matching positive scales / zero points and qmin <= qmax".into()));
        }
        let (s, z) = match axis {
            None => {
                if scale.len() != 1 {
                    return Err(Error::Msg("quant_dequant: a per-tensor call takes one scale".into()));
                }
                (Tensor::full(&[1], scale[0], self.dtype(), &self.device())?, Tensor::full(&[1], zero_point[0], self.dtype(), &self.device())?)
            }
            Some(ax) => {
                let a = crate::layout::normalize_axis("quant_dequant", ax, self.ndim())?;
                if self.shape()[a] != scale.len() {
                    return Err(Error::Msg(format!("quant_dequant: {} scales for an axis of size {}", scale.len(), self.shape()[a])));
                }
                let mut shape = vec![1usize; self.ndim()];
                shape[a] = scale.len();
                (
                    Tensor::from_slice_on(scale, &shape, &self.device())?.to_dtype(self.dtype())?,
                    Tensor::from_slice_on(zero_point, &shape, &self.device())?.to_dtype(self.dtype())?,
                )
            }
        };
        let x = self.detach();
        let q = x.div(&s)?.round()?.add(&z)?.clamp(qmin, qmax)?;
        let y = q.sub(&z)?.mul(&s)?;
        let lo = Tensor::full(&[1], qmin, self.dtype(), &self.device())?.sub(&z)?.mul(&s)?;
        let hi = Tensor::full(&[1], qmax, self.dtype(), &self.device())?.sub(&z)?.mul(&s)?;
        let inside = x.ge(&lo)?.bitwise_and(&x.le(&hi)?)?;
        // inside: self + (y - self) with only `self` differentiable; outside: the constant clamp value
        let through = self.add(&y.sub(&x)?)?;
        Tensor::where_cond(&inside, &through, &y)
    }

    /// Converts flat (row-major) positions into coordinates for `shape`: an integer tensor `[..., ndim]`.
    pub fn flat_to_coords(&self, shape: &[usize]) -> Result<Tensor> {
        let flat = int_vec("flat_to_coords", self)?;
        let total: usize = shape.iter().product();
        let nd = shape.len();
        let mut out = Vec::with_capacity(flat.len() * nd);
        for &f in &flat {
            if f < 0 || f as usize >= total.max(1) || total == 0 {
                return Err(Error::Msg(format!("flat_to_coords: position {f} is outside a shape with {total} elements")));
            }
            let mut r = f as usize;
            let start = out.len();
            out.resize(start + nd, 0i64);
            for d in (0..nd).rev() {
                out[start + d] = (r % shape[d]) as i64;
                r /= shape[d];
            }
        }
        let mut s = self.shape().to_vec();
        s.push(nd);
        Tensor::from_slice_on(&out, &s, &self.device())
    }

    /// Reduces slices of `source` into `self` along `axis`: slice `i` of `source` goes into slice `index[i]` of
    /// `self` with `how` = "sum", "mean", "max", "min" or "prod". With `include_self` the existing value takes part,
    /// otherwise slices that receive something are replaced by the reduction alone.
    pub fn reduce_into(&self, axis: isize, index: &Tensor, source: &Tensor, how: &str, include_self: bool) -> Result<Tensor> {
        let ax = crate::layout::normalize_axis("reduce_into", axis, self.ndim())?;
        let reduce = match how {
            "sum" | "mean" | "prod" => how,
            "max" => "amax",
            "min" => "amin",
            _ => return Err(Error::Msg(format!("reduce_into: unknown reduction {how:?} (sum, mean, max, min, prod)"))),
        };
        if index.ndim() != 1 || source.ndim() != self.ndim() || source.shape()[ax] != index.shape()[0] {
            return Err(Error::Msg(format!(
                "reduce_into: needs a 1-D index with one entry per slice of source along axis {ax} (index {:?}, source {:?})",
                index.shape(),
                source.shape()
            )));
        }
        for d in 0..self.ndim() {
            if d != ax && source.shape()[d] != self.shape()[d] {
                return Err(Error::ShapeMismatch { op: "reduce_into", expected: self.shape().to_vec(), got: source.shape().to_vec() });
            }
        }
        let mut col = vec![1usize; self.ndim()];
        col[ax] = index.shape()[0];
        let idx = index.to_dtype(DType::I64)?.reshape(&col)?.broadcast_to(source.shape())?.contiguous()?;
        self.scatter_reduce(axis, &idx, source, reduce, include_self)
    }

    /// Entries of the product `self @ other` only at the given `(rows[i], cols[i])` positions: `[nnz]`.
    /// `self` is `[m, k]`, `other` is `[k, n]`. Costs `nnz * k` multiply-adds instead of `m * n * k`; differentiable.
    pub fn sampled_matmul(&self, other: &Tensor, rows: &Tensor, cols: &Tensor) -> Result<Tensor> {
        if self.ndim() != 2 || other.ndim() != 2 || self.shape()[1] != other.shape()[0] {
            return Err(Error::Msg(format!("sampled_matmul: needs [m, k] and [k, n], got {:?} and {:?}", self.shape(), other.shape())));
        }
        if rows.ndim() != 1 || rows.shape() != cols.shape() {
            return Err(Error::Msg("sampled_matmul: rows and cols must be 1-D and of equal length".into()));
        }
        let a = self.index_select(0, &rows.to_dtype(DType::I64)?)?;
        let b = other.transpose(0, 1)?.index_select(0, &cols.to_dtype(DType::I64)?)?;
        a.mul(&b)?.sum_axes(&[1], false)
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::Tensor;

    fn t(v: &[f64], s: &[usize]) -> Tensor {
        Tensor::from_vec(v.to_vec(), s).unwrap()
    }

    #[test]
    fn group_reduce_all_modes() {
        let x = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2]);
        let ids = Tensor::from_vec(vec![2i64, 0, 2, -1], &[4]).unwrap();
        let v = |how: &str| x.group_reduce(&ids, Some(4), how).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(v("sum"), vec![3.0, 4.0, 0.0, 0.0, 6.0, 8.0, 0.0, 0.0]);
        assert_eq!(v("mean"), vec![3.0, 4.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);
        assert_eq!(v("max"), vec![3.0, 4.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0]);
        assert_eq!(v("min"), vec![3.0, 4.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0]);
        assert_eq!(v("prod"), vec![3.0, 4.0, 0.0, 0.0, 5.0, 12.0, 0.0, 0.0]);
        assert_eq!(x.group_reduce(&ids, None, "sum").unwrap().shape(), &[3, 2]);
        assert!(x.group_reduce(&ids, Some(2), "sum").is_err());
        assert!(x.group_reduce(&ids, None, "median").is_err());
    }

    #[test]
    fn group_sum_gradient_is_one_per_kept_row() {
        let x = t(&[1.0, 2.0, 3.0], &[3]).requires_grad_(true);
        let ids = Tensor::from_vec(vec![1i64, -1, 1], &[3]).unwrap();
        x.group_reduce(&ids, None, "sum").unwrap().sum().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f64>().unwrap(), vec![1.0, 0.0, 1.0]);
    }

    #[test]
    fn points_roundtrip_and_gradients() {
        let x = t(&(0..24).map(f64::from).collect::<Vec<_>>(), &[2, 3, 4]).requires_grad_(true);
        let c = Tensor::from_vec(vec![1i64, 2, 0, -1], &[2, 2]).unwrap();
        let g = x.gather_points(&c).unwrap();
        assert_eq!(g.shape(), &[2, 4]);
        assert_eq!(g.to_vec::<f64>().unwrap(), vec![20.0, 21.0, 22.0, 23.0, 8.0, 9.0, 10.0, 11.0]);
        g.sum().unwrap().backward().unwrap();
        let gr = x.grad().unwrap().to_vec::<f64>().unwrap();
        assert_eq!(gr.iter().sum::<f64>(), 8.0);
        assert_eq!(gr[20], 1.0);
        assert_eq!(gr[8], 1.0);

        let base = Tensor::zeros(&[2, 3], crate::dtype::DType::F64, &crate::Device::Cpu).unwrap();
        let pts = Tensor::from_vec(vec![0i64, 1, 1, 2, 0, 1], &[3, 2]).unwrap();
        let vals = t(&[1.0, 2.0, 3.0], &[3]);
        let add = base.scatter_points(&pts, &vals, true).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(add, vec![0.0, 4.0, 0.0, 0.0, 0.0, 2.0]);
        let set = base.scatter_points(&pts, &t(&[5.0, 6.0, 5.0], &[3]), false).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(set, vec![0.0, 5.0, 0.0, 0.0, 0.0, 6.0]);
        assert!(base.scatter_points(&Tensor::from_vec(vec![2i64, 0], &[1, 2]).unwrap(), &vals.reshape(&[3]).unwrap(), true).is_err());
    }

    #[test]
    fn stitch_frames_sums_overlaps() {
        let fr = t(&[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0], &[3, 4]).requires_grad_(true);
        let y = fr.stitch_frames(2).unwrap();
        assert_eq!(y.to_vec::<f64>().unwrap(), vec![1.0, 1.0, 3.0, 3.0, 5.0, 5.0, 3.0, 3.0]);
        y.sum().unwrap().backward().unwrap();
        assert!(fr.grad().unwrap().to_vec::<f64>().unwrap().iter().all(|&v| v == 1.0));
        let batched = t(&[1.0; 12], &[2, 3, 2]).stitch_frames(1).unwrap();
        assert_eq!(batched.shape(), &[2, 4]);
        assert_eq!(batched.to_vec::<f64>().unwrap(), vec![1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0]);
    }
    #[test]
    fn quant_dequant_rounds_clamps_and_passes_gradients() {
        let x = t(&[-1.0, -0.26, 0.0, 0.24, 0.26, 0.9], &[6]).requires_grad_(true);
        // scale 0.5, zero point 0, int range [-1, 1] -> representable [-0.5, 0.5]
        let y = x.quant_dequant(&[0.5], &[0.0], -1.0, 1.0, None).unwrap();
        assert_eq!(y.to_vec::<f64>().unwrap(), vec![-0.5, -0.5, 0.0, 0.0, 0.5, 0.5]);
        y.sum().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f64>().unwrap(), vec![0.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
        let m = t(&[0.3, 0.3, 0.3, 0.3], &[2, 2]);
        let pc = m.quant_dequant(&[0.25, 1.0], &[0.0, 0.0], -8.0, 7.0, Some(0)).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(pc, vec![0.25, 0.25, 0.0, 0.0]);
        assert!(m.quant_dequant(&[0.1], &[0.0, 0.0], -8.0, 7.0, None).is_err());
        assert!(m.quant_dequant(&[0.1, 0.1, 0.1], &[0.0; 3], -8.0, 7.0, Some(1)).is_err());
    }

    #[test]
    fn coords_reduce_into_and_sampled_products() {
        let f = Tensor::from_vec(vec![0i64, 5, 23], &[3]).unwrap();
        assert_eq!(f.flat_to_coords(&[2, 3, 4]).unwrap().to_vec::<i64>().unwrap(), vec![0, 0, 0, 0, 1, 1, 1, 2, 3]);
        assert!(Tensor::from_vec(vec![24i64], &[1]).unwrap().flat_to_coords(&[2, 3, 4]).is_err());

        let base = t(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], &[2, 3]);
        let src = t(&[2.0, 5.0, 4.0, 3.0], &[2, 2]);
        let idx = Tensor::from_vec(vec![2i64, 2], &[2]).unwrap();
        let s = base.reduce_into(1, &idx, &src, "sum", true).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(s, vec![1.0, 1.0, 8.0, 1.0, 1.0, 8.0]);
        let mx = base.reduce_into(1, &idx, &src, "max", false).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(mx, vec![1.0, 1.0, 5.0, 1.0, 1.0, 4.0]);
        assert!(base.reduce_into(1, &idx, &src, "median", true).is_err());

        let a = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).requires_grad_(true);
        let b = t(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2]);
        let r = Tensor::from_vec(vec![0i64, 1, 1], &[3]).unwrap();
        let c = Tensor::from_vec(vec![1i64, 0, 1], &[3]).unwrap();
        let v = a.sampled_matmul(&b, &r, &c).unwrap();
        // full product: [[4, 5], [10, 11]]
        assert_eq!(v.to_vec::<f64>().unwrap(), vec![5.0, 10.0, 11.0]);
        v.sum().unwrap().backward().unwrap();
        assert_eq!(a.grad().unwrap().to_vec::<f64>().unwrap(), vec![0.0, 1.0, 1.0, 1.0, 1.0, 2.0]);
    }
}
