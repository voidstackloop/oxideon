//! Tensor operations on [`CudaStorage`] implemented with the NVRTC-compiled `.cu` kernels of [`cuda_rt`](super::cuda_rt).
//!
//! Every function here returns `Ok(None)` when the combination is not covered (an 8-bit float, an integer division that must
//! report errors, a layout with too many dimensions, NVRTC missing, ...): the caller then takes the CPU path, which defines
//! the reference semantics. Layouts are passed to the kernels as strides, so views (transposes, slices, broadcasts, flips)
//! need no intermediate copy.

use super::cpu::CpuStorage;
use super::cuda_driver::{self, CudaBuffer};
use super::cuda_kernels::CudaStorage;
use super::cuda_rt::{self, Args, contiguous_strides, dtype_code, size_class_code, strided, strided_batch, strided_exact};
use super::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use crate::dtype::{DType, bf16, f16};
use crate::error::{Error, Result};
use crate::layout::Layout;
use std::sync::Arc;

// ---------------------------------------------------------------------------------------------------------------------
// Host <-> device conversion for every dtype
// ---------------------------------------------------------------------------------------------------------------------

static DOWNLOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many whole-tensor device -> host copies have happened (an operation without a kernel falls back to the CPU through
/// one). Useful to find ops that still bounce through the host: compare the value before and after.
pub fn download_count() -> u64 {
    DOWNLOADS.load(std::sync::atomic::Ordering::Relaxed)
}

macro_rules! raw_bytes {
    ($v:expr, $t:ty) => {
        // SAFETY: the element types are plain-old-data (integers, floats, `bool` as one byte, `repr(transparent)` half
        // floats), so viewing the slice as bytes is sound.
        unsafe { std::slice::from_raw_parts($v.as_ptr().cast::<u8>(), $v.len() * std::mem::size_of::<$t>()) }
    };
}

/// The elements of `cpu` as bytes, or `None` for dtypes without a device representation (complex, 8-bit floats).
pub(crate) fn cpu_bytes(cpu: &CpuStorage) -> Option<&[u8]> {
    Some(match cpu {
        CpuStorage::F32(v) => raw_bytes!(v, f32),
        CpuStorage::F64(v) => raw_bytes!(v, f64),
        CpuStorage::F16(v) => raw_bytes!(v, f16),
        CpuStorage::BF16(v) => raw_bytes!(v, bf16),
        CpuStorage::I8(v) => raw_bytes!(v, i8),
        CpuStorage::I16(v) => raw_bytes!(v, i16),
        CpuStorage::I32(v) => raw_bytes!(v, i32),
        CpuStorage::I64(v) => raw_bytes!(v, i64),
        CpuStorage::U8(v) => raw_bytes!(v, u8),
        CpuStorage::U16(v) => raw_bytes!(v, u16),
        CpuStorage::U32(v) => raw_bytes!(v, u32),
        CpuStorage::U64(v) => raw_bytes!(v, u64),
        CpuStorage::Bool(v) => raw_bytes!(v, bool),
        _ => return None,
    })
}

/// Rebuilds host storage of `dtype` from device bytes.
pub(crate) fn bytes_to_cpu(dtype: DType, bytes: &[u8]) -> Result<CpuStorage> {
    macro_rules! typed {
        ($variant:ident, $t:ty) => {{
            let n = bytes.len() / std::mem::size_of::<$t>();
            let mut v: Vec<$t> = vec![<$t>::default(); n];
            // SAFETY: `v` owns `n` elements = `bytes.len()` bytes, and any bit pattern is a valid value of these types.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr().cast::<u8>(), n * std::mem::size_of::<$t>()) };
            CpuStorage::$variant(v)
        }};
    }
    Ok(match dtype {
        DType::F32 => typed!(F32, f32),
        DType::F64 => typed!(F64, f64),
        DType::F16 => typed!(F16, f16),
        DType::BF16 => typed!(BF16, bf16),
        DType::I8 => typed!(I8, i8),
        DType::I16 => typed!(I16, i16),
        DType::I32 => typed!(I32, i32),
        DType::I64 => typed!(I64, i64),
        DType::U8 => typed!(U8, u8),
        DType::U16 => typed!(U16, u16),
        DType::U32 => typed!(U32, u32),
        DType::U64 => typed!(U64, u64),
        DType::Bool => CpuStorage::Bool(bytes.iter().map(|&b| b != 0).collect()),
        other => return Err(Error::Msg(format!("CUDA storage does not support {other:?}"))),
    })
}

pub type LayerNormOut = (CudaStorage, Option<CudaStorage>, Option<CudaStorage>);

impl CudaStorage {
    /// Uploads host storage of any supported dtype.
    pub fn from_cpu_any(cpu: &CpuStorage, device_index: usize) -> Result<Self> {
        let Some(bytes) = cpu_bytes(cpu) else {
            return Err(Error::Msg(format!("CudaStorage does not support {:?} tensors", cpu.dtype())));
        };
        Ok(Self { device_index, dtype: cpu.dtype(), len: cpu.len(), buf: Arc::new(CudaBuffer::from_host_bytes(device_index, bytes)?) })
    }

    /// Downloads the whole buffer as host storage of this tensor's dtype.
    pub fn to_cpu_any(&self) -> Result<CpuStorage> {
        DOWNLOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        super::cuda_driver::cuda_synchronize(self.device_index)?;
        let bytes = self.buf.to_host_bytes(self.len * self.dtype.size_in_bytes())?;
        bytes_to_cpu(self.dtype, &bytes)
    }

    /// An uninitialised device tensor of `len` elements.
    pub fn alloc(device_index: usize, dtype: DType, len: usize) -> Result<Self> {
        Ok(Self { device_index, dtype, len, buf: Arc::new(CudaBuffer::alloc(device_index, len * dtype.size_in_bytes())?) })
    }

    /// Device address of the first element a layout selects.
    pub(crate) fn base(&self, layout: &Layout) -> u64 {
        self.buf.device_ptr() + (layout.offset() * self.dtype.size_in_bytes()) as u64
    }

    fn rt_ready(&self) -> bool {
        cuda_rt::available()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------------------------------

fn unary_code(op: UnaryOp) -> (i32, f64, f64) {
    match op {
        UnaryOp::Neg => (0, 0.0, 0.0),
        UnaryOp::Abs => (1, 0.0, 0.0),
        UnaryOp::Sign => (2, 0.0, 0.0),
        UnaryOp::Exp => (3, 0.0, 0.0),
        UnaryOp::Ln => (4, 0.0, 0.0),
        UnaryOp::Sqrt => (5, 0.0, 0.0),
        UnaryOp::Rsqrt => (6, 0.0, 0.0),
        UnaryOp::Sin => (7, 0.0, 0.0),
        UnaryOp::Cos => (8, 0.0, 0.0),
        UnaryOp::Tanh => (9, 0.0, 0.0),
        UnaryOp::Sigmoid => (10, 0.0, 0.0),
        UnaryOp::Relu => (11, 0.0, 0.0),
        UnaryOp::LeakyRelu(s) => (12, s, 0.0),
        UnaryOp::Gelu => (13, 0.0, 0.0),
        UnaryOp::Silu => (14, 0.0, 0.0),
        UnaryOp::Elu(a) => (15, a, 0.0),
        UnaryOp::Softplus => (16, 0.0, 0.0),
        UnaryOp::Square => (17, 0.0, 0.0),
        UnaryOp::Recip => (18, 0.0, 0.0),
        UnaryOp::Floor => (19, 0.0, 0.0),
        UnaryOp::Ceil => (20, 0.0, 0.0),
        UnaryOp::Round => (21, 0.0, 0.0),
        UnaryOp::Erf => (22, 0.0, 0.0),
        UnaryOp::Powf(p) => (23, p, 0.0),
        UnaryOp::AddScalar(s) => (24, s, 0.0),
        UnaryOp::MulScalar(s) => (25, s, 0.0),
        UnaryOp::Clamp(lo, hi) => (26, lo, hi),
        UnaryOp::LogicalNot => (27, 0.0, 0.0),
    }
}

impl CudaStorage {
    /// Unary operation on the device; `None` when the CPU path must run.
    pub fn unary_gpu(&self, layout: &Layout, op: UnaryOp) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() {
            return Ok(None);
        }
        let Some((sd, n)) = strided(layout.shape(), &[layout.strides()]) else { return Ok(None) };
        let (code, p0, p1) = unary_code(op);
        if op == UnaryOp::LogicalNot {
            let out = Self::alloc(self.device_index, DType::Bool, n as usize)?;
            let f = cuda_rt::func(self.device_index, "elementwise.cu", dt, "logical_not")?;
            Args::new().ptr(self.base(layout)).ptr(out.buf.device_ptr()).u64(n).strided(&sd).launch_1d(&f, n)?;
            return Ok(Some(out));
        }
        if self.dtype == DType::Bool {
            return Ok(None);
        }
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        let f = cuda_rt::func(self.device_index, "elementwise.cu", dt, "unary")?;
        Args::new().ptr(self.base(layout)).ptr(out.buf.device_ptr()).u64(n).i32(code).f64(p0).f64(p1).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// A float function the CPU evaluates in f64 (`tan`, `log1p`, `lgamma`, `erfinv`, the Bessel functions, ...), computed
    /// in double on the device and rounded to this dtype. `None` for other names, non-float dtypes or without NVRTC.
    pub fn unary_f64_gpu(&self, layout: &Layout, name: &str) -> Result<Option<Self>> {
        let code = match name {
            "tan" => 0,
            "asin" => 1,
            "acos" => 2,
            "atan" => 3,
            "sinh" => 4,
            "cosh" => 5,
            "asinh" => 6,
            "acosh" => 7,
            "atanh" => 8,
            "expm1" => 9,
            "log1p" => 10,
            "log2" => 11,
            "log10" => 12,
            "exp2" => 13,
            "trunc" => 14,
            "erfc" => 15,
            "erfinv" => 16,
            "lgamma" => 17,
            // i0 / i1 stay on the host: it computes i0e(x) * exp(|x|) like the reference (NaN at +-inf, overflow
            // from |x| ~ 713), and the CUDA library functions give different values there
            "bessel_j0" => 20,
            "bessel_j1" => 21,
            "bessel_y0" => 22,
            "bessel_y1" => 23,
            "ndtri" => 24,
            _ => return Ok(None),
        };
        if !matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) || !self.rt_ready() {
            return Ok(None);
        }
        // the CUDA Bessel functions are accurate to ~1e-12 absolute for large arguments (libm to the last bits): fine
        // once rounded to f32 / f16, so only f64 keeps the host path
        if self.dtype == DType::F64 && name.starts_with("bessel_") {
            return Ok(None);
        }
        let Some((sd, n)) = strided(layout.shape(), &[layout.strides()]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        let f = cuda_rt::func(self.device_index, "elementwise.cu", dtype_code(self.dtype).unwrap(), "unary_f64")?;
        Args::new().ptr(self.base(layout)).ptr(out.buf.device_ptr()).u64(n).i32(code).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// `atan2(self, x)` over two same-dtype float operands of one (broadcast) shape, in double. `None` when it does not
    /// apply.
    pub fn atan2_gpu(&self, y_layout: &Layout, x: &Self, x_layout: &Layout) -> Result<Option<Self>> {
        if !matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) || x.dtype != self.dtype || !self.rt_ready() || y_layout.shape() != x_layout.shape() {
            return Ok(None);
        }
        let Some((sd, n)) = strided(y_layout.shape(), &[y_layout.strides(), x_layout.strides()]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        let f = cuda_rt::func(self.device_index, "elementwise.cu", dtype_code(self.dtype).unwrap(), "atan2_f64")?;
        Args::new().ptr(self.base(y_layout)).ptr(x.base(x_layout)).ptr(out.buf.device_ptr()).u64(n).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// Binary operation on two same-dtype tensors of one (already broadcast) shape.
    pub fn binary_gpu(&self, lhs_l: &Layout, rhs: &Self, rhs_l: &Layout, op: BinaryOp) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || self.dtype != rhs.dtype || lhs_l.shape() != rhs_l.shape() || self.dtype == DType::Bool {
            return Ok(None);
        }
        let float = matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16);
        let code = match op {
            BinaryOp::Add => 0,
            BinaryOp::Sub => 1,
            BinaryOp::Mul => 2,
            BinaryOp::Div if float => 3,
            BinaryOp::Maximum => 4,
            BinaryOp::Minimum => 5,
            BinaryOp::Pow if float => 6,
            BinaryOp::Fmod if float => 7,
            BinaryOp::Remainder if float => 8,
            BinaryOp::FloorDiv if float => 9,
            _ => return Ok(None), // integer division / remainder / pow report errors on the CPU path
        };
        let Some((sd, n)) = strided(lhs_l.shape(), &[lhs_l.strides(), rhs_l.strides()]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        let f = cuda_rt::func(self.device_index, "elementwise.cu", dt, "binary")?;
        Args::new().ptr(self.base(lhs_l)).ptr(rhs.base(rhs_l)).ptr(out.buf.device_ptr()).u64(n).i32(code).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// Comparison producing a Bool tensor.
    pub fn cmp_gpu(&self, lhs_l: &Layout, rhs: &Self, rhs_l: &Layout, op: CmpOp) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || self.dtype != rhs.dtype || lhs_l.shape() != rhs_l.shape() {
            return Ok(None);
        }
        let code = match op {
            CmpOp::Eq => 0,
            CmpOp::Ne => 1,
            CmpOp::Lt => 2,
            CmpOp::Le => 3,
            CmpOp::Gt => 4,
            CmpOp::Ge => 5,
        };
        let Some((sd, n)) = strided(lhs_l.shape(), &[lhs_l.strides(), rhs_l.strides()]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, DType::Bool, n as usize)?;
        let f = cuda_rt::func(self.device_index, "elementwise.cu", dt, "cmp")?;
        Args::new().ptr(self.base(lhs_l)).ptr(rhs.base(rhs_l)).ptr(out.buf.device_ptr()).u64(n).i32(code).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// Element-wise logical and / or / xor (`!= 0` truthiness) of two same-dtype operands of one shape, as Bool.
    pub fn logic_gpu(&self, lhs_l: &Layout, rhs: &Self, rhs_l: &Layout, op: super::LogicOp) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || self.dtype != rhs.dtype || lhs_l.shape() != rhs_l.shape() {
            return Ok(None);
        }
        let code = match op {
            super::LogicOp::And => 0,
            super::LogicOp::Or => 1,
            super::LogicOp::Xor => 2,
        };
        let Some((sd, n)) = strided(lhs_l.shape(), &[lhs_l.strides(), rhs_l.strides()]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, DType::Bool, n as usize)?;
        let f = cuda_rt::func(self.device_index, "elementwise.cu", dt, "logic")?;
        Args::new().ptr(self.base(lhs_l)).ptr(rhs.base(rhs_l)).ptr(out.buf.device_ptr()).u64(n).i32(code).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// `cond ? a : b` for a Bool condition and two same-dtype branches of one shape.
    pub fn where_gpu(cond: &Self, cond_l: &Layout, a: &Self, a_l: &Layout, b: &Self, b_l: &Layout) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(a.dtype) else { return Ok(None) };
        if !a.rt_ready() || cond.dtype != DType::Bool || a.dtype != b.dtype || cond_l.shape() != a_l.shape() || a_l.shape() != b_l.shape() {
            return Ok(None);
        }
        let Some((sd, n)) = strided(a_l.shape(), &[cond_l.strides(), a_l.strides(), b_l.strides()]) else { return Ok(None) };
        let out = Self::alloc(a.device_index, a.dtype, n as usize)?;
        let f = cuda_rt::func(a.device_index, "elementwise.cu", dt, "where_sel")?;
        Args::new().ptr(cond.base(cond_l)).ptr(a.base(a_l)).ptr(b.base(b_l)).ptr(out.buf.device_ptr()).u64(n).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// Variance of this float tensor along `ax` in double, divided by `denom` (see `var_rows` / `var_cols` in `reduce.cu`);
    /// the result has the axis removed. `None` when it does not apply.
    pub fn var_gpu(&self, layout: &Layout, ax: usize, denom: f64) -> Result<Option<Self>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let shape = layout.shape();
        let (outer, n, inner): (u64, u64, u64) = (shape[..ax].iter().map(|&d| d as u64).product(), shape[ax] as u64, shape[ax + 1..].iter().map(|&d| d as u64).product());
        if n == 0 || outer * inner == 0 || outer * inner > 0x7fff_ffff {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, (outer * inner) as usize)?;
        let dt = dtype_code(self.dtype).unwrap();
        if inner == 1 {
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "var_rows")?;
            // a row that fits in shared memory is read from memory once (the second pass reads the copy)
            let row_bytes = n * self.dtype.size_in_bytes() as u64;
            let cached = row_bytes <= 32 * 1024;
            Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(n).f64(denom).i32(cached as i32).launch(&f, [outer as u32, 1, 1], [256, 1, 1], if cached { row_bytes as u32 } else { 0 })?;
        } else {
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "var_cols")?;
            Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(outer).u64(n).u64(inner).f64(denom).launch_1d(&f, outer * inner)?;
        }
        drop(src);
        Ok(Some(out))
    }

    /// `tril` / `triu` of every `r x c` matrix (`tri_apply` in `elementwise.cu`). `None` when it does not apply.
    pub fn tri_gpu(&self, layout: &Layout, r: usize, c: usize, diagonal: isize, lower: bool) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || r == 0 || c == 0 {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let n = layout.numel() as u64;
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        if n > 0 {
            let f = cuda_rt::func(self.device_index, "elementwise.cu", dt, "tri_apply")?;
            Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(n).u64(r as u64).u64(c as u64).i64(diagonal as i64).i32(lower as i32).launch_1d(&f, n)?;
        }
        drop(src);
        Ok(Some(out))
    }

    /// A tensor of `len` elements all equal to `value` (floats use `value`, integers its truncation).
    pub fn full_gpu(device_index: usize, dtype: DType, len: usize, value: f64) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(dtype) else { return Ok(None) };
        if !cuda_rt::available() {
            return Ok(None);
        }
        let out = Self::alloc(device_index, dtype, len)?;
        if value.to_bits() == 0 {
            out.buf.memset(0)?; // +0 is the all-zero bit pattern of every dtype
            return Ok(Some(out));
        }
        let f = cuda_rt::func(device_index, "elementwise.cu", dt, "fill")?;
        let iv = if value.is_finite() { value as i64 } else { i64::MIN };
        Args::new().ptr(out.buf.device_ptr()).u64(len as u64).f64(value).i64(iv).launch_1d(&f, len as u64)?;
        Ok(Some(out))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Copies, casts, indexing
// ---------------------------------------------------------------------------------------------------------------------

impl CudaStorage {
    /// Contiguous copy of the elements a layout selects.
    pub fn contiguous_gpu(&self, layout: &Layout) -> Result<Option<Self>> {
        if !self.rt_ready() || dtype_code(self.dtype).is_none() {
            return Ok(None);
        }
        let n = layout.numel();
        if layout.is_contiguous() && layout.offset() == 0 && n == self.len {
            return Ok(Some(self.clone()));
        }
        let cs = contiguous_strides(layout.shape());
        let Some((sd, n)) = strided(layout.shape(), &[layout.strides(), &cs]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        let f = cuda_rt::func(self.device_index, "copy.cu", size_class_code(self.dtype), "copy")?;
        Args::new().ptr(self.base(layout)).ptr(out.buf.device_ptr()).u64(n).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// dtype conversion with the CPU backend's rounding / wrapping rules.
    pub fn cast_gpu(&self, layout: &Layout, dst: DType) -> Result<Option<Self>> {
        let (Some(sc), Some(dc)) = (dtype_code(self.dtype), dtype_code(dst)) else { return Ok(None) };
        if !self.rt_ready() {
            return Ok(None);
        }
        let Some((sd, n)) = strided(layout.shape(), &[layout.strides()]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, dst, n as usize)?;
        let f = cuda_rt::func(self.device_index, "copy.cu", 8, "cast")?;
        Args::new().ptr(self.base(layout)).ptr(out.buf.device_ptr()).u64(n).i32(sc).i32(dc).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// `index_select` along `ax` with host-validated indices (negative indices wrap, like the CPU path).
    pub fn index_select_gpu(&self, layout: &Layout, ax: usize, idx: &[i64]) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() {
            return Ok(None);
        }
        let shape = layout.shape();
        let dim = shape[ax] as i64;
        let mut norm = Vec::with_capacity(idx.len());
        for &r in idx {
            let v = if r < 0 { r + dim } else { r };
            if v < 0 || v >= dim {
                return Err(Error::Msg(format!("index_select: index {r} is out of range for dimension of size {dim}")));
            }
            norm.push(v);
        }
        let src = match self.contiguous_gpu(layout)? {
            Some(s) => s,
            None => return Ok(None),
        };
        let outer: u64 = shape[..ax].iter().map(|&d| d as u64).product();
        let inner: u64 = shape[ax + 1..].iter().map(|&d| d as u64).product();
        let n = outer * norm.len() as u64 * inner;
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        if n == 0 {
            return Ok(Some(out));
        }
        let idx_dev = CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(norm, i64))?;
        let f = cuda_rt::func(self.device_index, "copy.cu", dt, "index_select")?;
        Args::new().ptr(src.buf.device_ptr()).ptr(idx_dev.device_ptr()).ptr(out.buf.device_ptr()).u64(outer).u64(dim as u64).u64(inner).u64(norm.len() as u64).ptr(0).launch_1d(&f, n)?;
        Ok(Some(out))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------------------------------------------------

impl CudaStorage {
    /// A device copy laid out contiguously for `layout`, and the address of its first element. Contiguous layouts are used
    /// in place.
    pub(crate) fn contiguous_ptr(&self, layout: &Layout) -> Result<Option<(Self, u64)>> {
        if layout.is_contiguous() {
            return Ok(Some((self.clone(), self.base(layout))));
        }
        Ok(self.contiguous_gpu(layout)?.map(|c| {
            let p = c.buf.device_ptr();
            (c, p)
        }))
    }

    /// Reduction over `axes` (sum, mean, max, min, prod, argmax, argmin). The result holds the kept dimensions in order.
    pub fn reduce_gpu(&self, layout: &Layout, axes: &[usize], op: ReduceOp) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || axes.is_empty() {
            return Ok(None);
        }
        let float = matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16);
        let arg = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
        let supported = match self.dtype {
            DType::Bool => false,
            _ if float => true,
            DType::I64 => !matches!(op, ReduceOp::Mean),
            _ => matches!(op, ReduceOp::Max | ReduceOp::Min | ReduceOp::ArgMax | ReduceOp::ArgMin),
        };
        if !supported {
            return Ok(None);
        }
        let shape = layout.shape();
        let mut ax: Vec<usize> = axes.to_vec();
        ax.sort_unstable();
        ax.dedup();
        if ax.iter().any(|&a| a >= shape.len()) || (arg && ax.len() != 1) {
            return Ok(None);
        }
        let consecutive = ax.windows(2).all(|w| w[1] == w[0] + 1);
        let (lo, hi) = (ax[0], *ax.last().unwrap());
        // [outer, red, inner] view of a contiguous tensor
        let (src, ptr, outer, red, inner) = if consecutive && layout.is_contiguous() {
            let outer: u64 = shape[..lo].iter().map(|&d| d as u64).product();
            let red: u64 = shape[lo..=hi].iter().map(|&d| d as u64).product();
            let inner: u64 = shape[hi + 1..].iter().map(|&d| d as u64).product();
            let (src, ptr) = self.contiguous_ptr(layout)?.expect("contiguous layouts need no copy");
            (src, ptr, outer, red, inner)
        } else {
            // move the reduced axes last and copy: [kept..., reduced...] -> [outer, red]
            let kept: Vec<usize> = (0..shape.len()).filter(|d| !ax.contains(d)).collect();
            let perm: Vec<usize> = kept.iter().chain(&ax).copied().collect();
            let moved = layout.permute(&perm)?;
            let Some((src, ptr)) = self.contiguous_ptr(&moved)? else { return Ok(None) };
            let outer: u64 = kept.iter().map(|&d| shape[d] as u64).product();
            let red: u64 = ax.iter().map(|&d| shape[d] as u64).product();
            (src, ptr, outer, red, 1)
        };
        let out_len = (outer * inner) as usize;
        let out_dtype = if arg { DType::I64 } else { self.dtype };
        let out = Self::alloc(self.device_index, out_dtype, out_len)?;
        if out_len == 0 {
            return Ok(Some(out));
        }
        let csize: u32 = if matches!(self.dtype, DType::F64 | DType::I64 | DType::U64) || (!float && self.dtype.size_in_bytes() <= 8 && !matches!(self.dtype, DType::F32)) { 8 } else { 4 };
        let csize = if float && self.dtype != DType::F64 { 4 } else { csize };
        let dev = self.device_index;
        let op_code = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Max => 2,
            ReduceOp::Min => 3,
            ReduceOp::Prod => 4,
            ReduceOp::ArgMax | ReduceOp::ArgMin => 0,
        };
        let scale = 1.0 / red as f64;

        if arg {
            let is_max = i32::from(op == ReduceOp::ArgMax);
            if red == 0 {
                return Ok(None);
            }
            if inner == 1 {
                let bs = red.next_power_of_two().clamp(32, 1024) as u32;
                let f = cuda_rt::func(dev, "reduce.cu", dt, "argreduce_rows")?;
                Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(outer).u64(red).i32(is_max).launch(&f, [outer as u32, 1, 1], [bs, 1, 1], bs * 16)?;
            } else {
                if outer > 65535 {
                    return Ok(None);
                }
                let f = cuda_rt::func(dev, "reduce.cu", dt, "argreduce_cols")?;
                Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(outer).u64(red).u64(inner).i32(is_max).launch(&f, [inner.div_ceil(128) as u32, outer as u32, 1], [128, 1, 1], 0)?;
            }
            drop(src);
            return Ok(Some(out));
        }

        if inner == 1 {
            // about 8 elements per thread before the shared-memory tree, at most 256 threads: a 1024-thread block per
            // 2048-wide row spent its time in ten synchronised tree steps (sum(dim=1) at 3.5x a full sum of the same data)
            let bs = red.div_ceil(8).next_power_of_two().clamp(32, 256) as u32;
            let splits: u64 = if outer < 64 && red > 8192 { 128u64.div_ceil(outer).min(red.div_ceil(4096)).clamp(1, 256) } else { 1 };
            let f = cuda_rt::func(dev, "reduce.cu", dt, "reduce_rows")?;
            if splits == 1 {
                Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(outer).u64(red).u64(red.max(1)).i32(op_code).f64(scale).launch(&f, [outer as u32, 1, 1], [bs, 1, 1], bs * csize)?;
            } else {
                let chunk = red.div_ceil(splits);
                let partial = Self::alloc(dev, self.dtype, (outer * splits) as usize)?;
                let pass1 = if op == ReduceOp::Mean { 0 } else { op_code };
                Args::new().ptr(ptr).ptr(partial.buf.device_ptr()).u64(outer).u64(red).u64(chunk).i32(pass1).f64(1.0).launch(&f, [outer as u32, splits as u32, 1], [bs, 1, 1], bs * csize)?;
                let bs2 = splits.next_power_of_two().clamp(32, 1024) as u32;
                Args::new().ptr(partial.buf.device_ptr()).ptr(out.buf.device_ptr()).u64(outer).u64(splits).u64(splits).i32(op_code).f64(scale).launch(&f, [outer as u32, 1, 1], [bs2, 1, 1], bs2 * csize)?;
            }
        } else {
            if outer > 65535 {
                return Ok(None);
            }
            let blocks = inner.div_ceil(32) * outer;
            let splits: u64 = if blocks < 128 && red > 2048 { 128u64.div_ceil(blocks).min(red.div_ceil(2048)).clamp(1, 64) } else { 1 };
            let f = cuda_rt::func(dev, "reduce.cu", dt, "reduce_cols")?;
            let grid = [inner.div_ceil(32) as u32, outer as u32, splits as u32];
            if splits == 1 {
                Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(outer).u64(red).u64(inner).u64(red.max(1)).i32(op_code).f64(scale).launch(&f, grid, [32, 8, 1], 0)?;
            } else {
                let chunk = red.div_ceil(splits);
                let partial = Self::alloc(dev, self.dtype, (outer * splits * inner) as usize)?;
                let pass1 = if op == ReduceOp::Mean { 0 } else { op_code };
                Args::new().ptr(ptr).ptr(partial.buf.device_ptr()).u64(outer).u64(red).u64(inner).u64(chunk).i32(pass1).f64(1.0).launch(&f, grid, [32, 8, 1], 0)?;
                Args::new().ptr(partial.buf.device_ptr()).ptr(out.buf.device_ptr()).u64(outer).u64(splits).u64(inner).u64(splits).i32(op_code).f64(scale).launch(&f, [grid[0], grid[1], 1], [32, 8, 1], 0)?;
            }
        }
        drop(src);
        Ok(Some(out))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Matrix multiply
// ---------------------------------------------------------------------------------------------------------------------

static ALLOW_TF32: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Whether f32 matrix products may use TF32 tensor cores (10-bit mantissa: faster, less precise). Off unless enabled with
/// [`set_allow_tf32`] or `OXIDEON_CUDA_TF32=1`.
pub fn allow_tf32() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match ALLOW_TF32.load(Relaxed) {
        -1 => {
            let on = std::env::var("OXIDEON_CUDA_TF32").is_ok_and(|v| v != "0");
            ALLOW_TF32.store(i8::from(on), Relaxed);
            on
        }
        v => v == 1,
    }
}

pub fn set_allow_tf32(on: bool) {
    ALLOW_TF32.store(i8::from(on), std::sync::atomic::Ordering::Relaxed);
}

fn broadcast_batch(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![1usize; n];
    for i in 0..n {
        let x = if i + a.len() >= n { a[i + a.len() - n] } else { 1 };
        let y = if i + b.len() >= n { b[i + b.len() - n] } else { 1 };
        out[i] = match (x, y) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

impl CudaStorage {
    /// `A @ B` for rank >= 2 operands with broadcast batch dimensions; views are multiplied through their strides.
    pub fn matmul_gpu(&self, lhs_l: &Layout, rhs: &Self, rhs_l: &Layout) -> Result<Option<(Self, Vec<usize>)>> {
        if !matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16 | DType::I32 | DType::I64) || self.dtype != rhs.dtype || !self.rt_ready() {
            return Ok(None);
        }
        let (ar, br) = (lhs_l.ndim(), rhs_l.ndim());
        if ar < 2 || br < 2 {
            return Ok(None);
        }
        let (m, k) = (lhs_l.shape()[ar - 2], lhs_l.shape()[ar - 1]);
        let (k2, n) = (rhs_l.shape()[br - 2], rhs_l.shape()[br - 1]);
        if k != k2 || m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
            return Ok(None);
        }
        let Some(batch) = broadcast_batch(&lhs_l.shape()[..ar - 2], &rhs_l.shape()[..br - 2]) else { return Ok(None) };
        let nbatch: usize = batch.iter().product();
        let mut out_shape = batch.clone();
        out_shape.extend([m, n]);
        let out = Self::alloc(self.device_index, self.dtype, nbatch * m * n)?;
        if nbatch * m * n == 0 {
            return Ok(Some((out, out_shape)));
        }
        if nbatch > 65535 || m.div_ceil(32) > 65535 {
            return Ok(None);
        }
        let lb = Layout::new(lhs_l.shape()[..ar - 2].to_vec(), lhs_l.strides()[..ar - 2].to_vec(), 0).broadcast_to(&batch)?;
        let rb = Layout::new(rhs_l.shape()[..br - 2].to_vec(), rhs_l.strides()[..br - 2].to_vec(), 0).broadcast_to(&batch)?;
        let Some((bs, _)) = strided_batch(&batch, &[lb.strides(), rb.strides()]) else { return Ok(None) };
        let (rsa, csa) = (lhs_l.strides()[ar - 2] as i64, lhs_l.strides()[ar - 1] as i64);
        let (rsb, csb) = (rhs_l.strides()[br - 2] as i64, rhs_l.strides()[br - 1] as i64);
        let dt = dtype_code(self.dtype).unwrap();
        // f32 through cuBLAS when it is present (OXIDEON_CUDA_CUBLAS=0 turns it off): a batch that is one strided dimension
        // (or none) and operands with a unit row or column stride; anything else falls through to the .cu kernels below
        if self.dtype == DType::F32 && bs.nd <= 1 && super::cublas::available() {
            let (sa, sb) = if bs.nd == 1 { (bs.stride[0][0], bs.stride[1][0]) } else { (0, 0) };
            let a = super::cublas::Mat { ptr: self.base(lhs_l), rs: rsa, cs: csa, bs: sa };
            let b = super::cublas::Mat { ptr: rhs.base(rhs_l), rs: rsb, cs: csb, bs: sb };
            if super::cublas::sgemm_strided_batched(self.device_index, a, b, out.buf.device_ptr(), m, n, k, nbatch, allow_tf32())? {
                return Ok(Some((out, out_shape)));
            }
        }
        // the 128 x 128 tile only when it still fills the GPU: picked for any m, n >= 64, a 256^3 product ran as 4 blocks
        // on 24 SMs (58 us) and 64 x 512 x 64 as one block walking all of K (110 us, as long as a 512^3 product)
        let sms = cuda_driver::cuda_device_info(self.device_index).map_or(16, |i| i.multi_processor_count.max(1) as usize);
        let large = m >= 64 && n >= 64 && m.div_ceil(128) * n.div_ceil(128) * nbatch >= sms.div_ceil(2);
        // tensor cores (sm_80+): always for f16 / bf16, for f32 only as TF32 when enabled (it lowers the precision)
        let tensor_cores = cuda_driver::cuda_device_info(self.device_index).is_ok_and(|i| i.major >= 8)
            && m >= 32
            && n >= 32
            && k >= 16
            && match self.dtype {
                DType::F16 | DType::BF16 => true,
                DType::F32 => allow_tf32(),
                _ => false,
            };
        let (file, name, bm, bn, threads) = if tensor_cores {
            ("gemm_tc.cu", if self.dtype == DType::F32 { "gemm_tf32" } else { "gemm_tc" }, 64usize, 64usize, 128u32)
        } else if large {
            ("gemm.cu", "gemm_large", 128, 128, 256)
        } else {
            ("gemm.cu", "gemm_small", 32, 32, 256)
        };
        let f = cuda_rt::func(self.device_index, file, dt, name)?;
        Args::new()
            .ptr(self.base(lhs_l))
            .ptr(rhs.base(rhs_l))
            .ptr(out.buf.device_ptr())
            .i32(m as i32)
            .i32(n as i32)
            .i32(k as i32)
            .i64(rsa)
            .i64(csa)
            .i64(rsb)
            .i64(csb)
            .strided(&bs)
            .launch(&f, [n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, nbatch as u32], [threads, 1, 1], 0)?;
        Ok(Some((out, out_shape)))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Softmax and normalization
// ---------------------------------------------------------------------------------------------------------------------

impl CudaStorage {
    fn float_module_ready(&self) -> bool {
        matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) && self.rt_ready()
    }

    /// Softmax or log-softmax over the last axis of a tensor. With `check_finite` the second value says whether some row had
    /// a non-finite maximum (which needs a host read, so ask for it only when gradients are being recorded).
    pub fn softmax_gpu(&self, layout: &Layout, log: bool, check_finite: bool) -> Result<Option<(Self, bool)>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let Some(&cols) = layout.shape().last() else { return Ok(None) };
        if cols == 0 {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let n = layout.numel();
        let rows = (n / cols) as u64;
        let out = Self::alloc(self.device_index, self.dtype, n)?;
        let flag = if check_finite {
            let f = CudaBuffer::alloc(self.device_index, 4)?;
            f.memset(0)?;
            Some(f)
        } else {
            None
        };
        let f = cuda_rt::func(self.device_index, "nn.cu", dtype_code(self.dtype).unwrap(), "softmax_fwd")?;
        let bs = (cols as u64).next_power_of_two().clamp(32, 1024) as u32;
        Args::new()
            .ptr(ptr)
            .ptr(out.buf.device_ptr())
            .u64(rows)
            .u64(cols as u64)
            .i32(i32::from(log))
            .ptr(flag.as_ref().map_or(0, |f| f.device_ptr()))
            .launch(&f, [rows as u32, 1, 1], [bs, 1, 1], 0)?;
        let flagged = match &flag {
            Some(f) => {
                super::cuda_driver::cuda_synchronize(self.device_index)?;
                f.to_host_bytes(4)?.iter().any(|&b| b != 0)
            }
            None => false,
        };
        drop(src);
        Ok(Some((out, flagged)))
    }

    /// Layer norm over the last axis. Returns `(y, xhat, rstd)`; `xhat` and `rstd` only when `keep_stats` (needed for the
    /// backward pass). `w` / `b` are `[cols]` tensors of the same dtype.
    pub fn layer_norm_gpu(&self, layout: &Layout, w: Option<&Self>, b: Option<&Self>, eps: f64, keep_stats: bool) -> Result<Option<LayerNormOut>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let Some(&cols) = layout.shape().last() else { return Ok(None) };
        if cols == 0 || layout.numel() == 0 {
            return Ok(None);
        }
        for t in [w, b].into_iter().flatten() {
            if t.dtype != self.dtype || t.len != cols {
                return Ok(None);
            }
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let n = layout.numel();
        let rows = (n / cols) as u64;
        let y = Self::alloc(self.device_index, self.dtype, n)?;
        let xhat = if keep_stats { Some(Self::alloc(self.device_index, self.dtype, n)?) } else { None };
        let stat_dtype = if self.dtype == DType::F64 { DType::F64 } else { DType::F32 };
        let rstd = if keep_stats { Some(Self::alloc(self.device_index, stat_dtype, rows as usize)?) } else { None };
        let f = cuda_rt::func(self.device_index, "nn.cu", dtype_code(self.dtype).unwrap(), "layernorm_fwd")?;
        let bs = (cols as u64).next_power_of_two().clamp(32, 1024) as u32;
        Args::new()
            .ptr(ptr)
            .ptr(w.map_or(0, |t| t.buf.device_ptr()))
            .ptr(b.map_or(0, |t| t.buf.device_ptr()))
            .ptr(y.buf.device_ptr())
            .ptr(xhat.as_ref().map_or(0, |t| t.buf.device_ptr()))
            .ptr(rstd.as_ref().map_or(0, |t| t.buf.device_ptr()))
            .u64(rows)
            .u64(cols as u64)
            .f64(eps)
            .launch(&f, [rows as u32, 1, 1], [bs, 1, 1], 0)?;
        drop(src);
        Ok(Some((y, xhat, rstd)))
    }

    /// Window means (average pooling, see `window_mean` in `nn.cu`): `starts` / `flat` list each output's plane offsets,
    /// `inv` its reciprocal divisor. With `backward`, `self` is the output gradient (`planes x n_out`) and `starts` /
    /// `flat` are the reverse index (per plane element, the outputs whose windows contain it); the result is
    /// `planes x plane_len`. `None` for non-float dtypes or without NVRTC.
    /// `grid_sample` (bilinear, zeros padding) of this `[n, c, h, w]` input at `grid` (`[n, ho, wo, 2]`, same dtype);
    /// `dims` is `[n, c, h, w, ho, wo]`. `None` when it does not apply.
    /// `modes = Some((mode, padding))` selects the general kernels (`grid_sample2_*`, the tensor-op path's semantics).
    pub fn grid_sample_gpu(&self, layout: &Layout, grid: &Self, grid_layout: &Layout, dims: [usize; 6], align: bool, modes: Option<(i32, i32)>) -> Result<Option<Self>> {
        if !self.float_module_ready() || grid.dtype != self.dtype {
            return Ok(None);
        }
        let (Some((_x, px)), Some((_g, pg))) = (self.contiguous_ptr(layout)?, grid.contiguous_ptr(grid_layout)?) else { return Ok(None) };
        let [n, c, h, w, ho, wo] = dims.map(|v| v as u64);
        let total = n * c * ho * wo;
        let out = Self::alloc(self.device_index, self.dtype, total as usize)?;
        if total > 0 {
            let name = if modes.is_some() { "grid_sample2_fwd" } else { "grid_sample_fwd" };
            let f = cuda_rt::func(self.device_index, "nn.cu", dtype_code(self.dtype).unwrap(), name)?;
            let mut a = Args::new().ptr(px).ptr(pg).ptr(out.buf.device_ptr()).u64(n).u64(c).u64(h).u64(w).u64(ho).u64(wo).i32(align as i32);
            if let Some((mode, pad)) = modes {
                a = a.i32(mode).i32(pad);
            }
            a.launch_1d(&f, total)?;
        }
        Ok(Some(out))
    }

    /// The `grid_sample` gradients for the output gradient `go` (`[n, c, ho, wo]`, same dtype): the input gradient as
    /// an f64 buffer (accumulated with atomics) and the grid gradient in the grid's dtype.
    #[allow(clippy::too_many_arguments)]
    pub fn grid_sample_bwd_gpu(&self, layout: &Layout, grid: &Self, grid_layout: &Layout, go: &Self, go_layout: &Layout, dims: [usize; 6], align: bool, modes: Option<(i32, i32)>) -> Result<Option<(Self, Self)>> {
        if !self.float_module_ready() || grid.dtype != self.dtype || go.dtype != self.dtype {
            return Ok(None);
        }
        let (Some((_x, px)), Some((_g, pg)), Some((_o, po))) = (self.contiguous_ptr(layout)?, grid.contiguous_ptr(grid_layout)?, go.contiguous_ptr(go_layout)?) else { return Ok(None) };
        let [n, c, h, w, ho, wo] = dims.map(|v| v as u64);
        let gin = Self::alloc(self.device_index, DType::F64, (n * c * h * w) as usize)?;
        gin.buf.memset(0)?;
        let gg = Self::alloc(self.device_index, self.dtype, (n * ho * wo * 2) as usize)?;
        let dt = dtype_code(self.dtype).unwrap();
        if n * ho * wo > 0 {
            let f = cuda_rt::func(self.device_index, "nn.cu", dt, if modes.is_some() { "grid_sample2_bwd_grid" } else { "grid_sample_bwd_grid" })?;
            let mut a = Args::new().ptr(px).ptr(pg).ptr(po).ptr(gg.buf.device_ptr()).u64(n).u64(c).u64(h).u64(w).u64(ho).u64(wo).i32(align as i32);
            if let Some((mode, pad)) = modes {
                a = a.i32(mode).i32(pad);
            }
            a.launch_1d(&f, n * ho * wo)?;
        }
        if n * c * ho * wo > 0 && h * w > 0 {
            let f = cuda_rt::func(self.device_index, "nn.cu", dt, if modes.is_some() { "grid_sample2_bwd_input" } else { "grid_sample_bwd_input" })?;
            let mut a = Args::new().ptr(pg).ptr(po).ptr(gin.buf.device_ptr()).u64(n).u64(c).u64(h).u64(w).u64(ho).u64(wo).i32(align as i32);
            if let Some((mode, pad)) = modes {
                a = a.i32(mode).i32(pad);
            }
            a.launch_1d(&f, n * c * ho * wo)?;
        }
        Ok(Some((gin, gg)))
    }

    /// Window argmax (max pooling, see `window_argmax` in `nn.cu`): for every plane and output, the plane offset of its
    /// window's maximum, as int64 `planes x n_out`. Every window must be non-empty. `None` for non-float dtypes or
    /// without NVRTC.
    pub fn window_argmax_gpu(&self, layout: &Layout, starts: &[u64], flat: &[u32], planes: usize, plane_len: usize, n_out: usize) -> Result<Option<Self>> {
        if !self.float_module_ready() || layout.numel() != planes * plane_len || starts.len() != n_out + 1 {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let out = Self::alloc(self.device_index, DType::I64, planes * n_out)?;
        if planes * n_out > 0 {
            let d_starts = CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(starts, u64))?;
            let d_flat = CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(flat, u32))?;
            let f = cuda_rt::func(self.device_index, "nn.cu", dtype_code(self.dtype).unwrap(), "window_argmax")?;
            Args::new()
                .ptr(ptr)
                .ptr(d_starts.device_ptr())
                .ptr(d_flat.device_ptr())
                .ptr(out.buf.device_ptr())
                .u64(planes as u64)
                .u64(plane_len as u64)
                .u64(n_out as u64)
                .launch_1d(&f, (planes * n_out) as u64)?;
        }
        drop(src);
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn window_mean_gpu(&self, layout: &Layout, starts: &[u64], flat: &[u32], inv: &[f64], planes: usize, plane_len: usize, n_out: usize, backward: bool) -> Result<Option<Self>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let (n_in, n_res) = if backward { (planes * n_out, planes * plane_len) } else { (planes * plane_len, planes * n_out) };
        if layout.numel() != n_in || starts.len() != if backward { plane_len + 1 } else { n_out + 1 } || inv.len() != n_out {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, n_res)?;
        if n_res > 0 {
            let d_starts = CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(starts, u64))?;
            let d_flat = CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(flat, u32))?;
            let d_inv = CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(inv, f64))?;
            let name = if backward { "window_mean_bwd" } else { "window_mean" };
            let f = cuda_rt::func(self.device_index, "nn.cu", dtype_code(self.dtype).unwrap(), name)?;
            Args::new()
                .ptr(ptr)
                .ptr(d_starts.device_ptr())
                .ptr(if flat.is_empty() { 0 } else { d_flat.device_ptr() })
                .ptr(d_inv.device_ptr())
                .ptr(out.buf.device_ptr())
                .u64(planes as u64)
                .u64(plane_len as u64)
                .u64(n_out as u64)
                .launch_1d(&f, n_res as u64)?;
        }
        drop(src);
        Ok(Some(out))
    }

    /// The LayerNorm input gradient over the last axis (see `layernorm_bwd_dx` in `nn.cu`): `self` is the upstream
    /// gradient, `xhat` the saved normalized input, `rstd` one value per row (this dtype), `w` the optional weight.
    /// `None` when the shapes or dtypes do not fit.
    pub fn layer_norm_bwd_dx_gpu(&self, layout: &Layout, xhat: &Self, xhat_layout: &Layout, rstd: &Self, rstd_layout: &Layout, w: Option<&Self>) -> Result<Option<Self>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let Some(&cols) = layout.shape().last() else { return Ok(None) };
        let n = layout.numel();
        if cols == 0 || n == 0 || xhat.dtype != self.dtype || rstd.dtype != self.dtype || xhat_layout.numel() != n || rstd_layout.numel() != n / cols {
            return Ok(None);
        }
        if !xhat_layout.is_contiguous() || !rstd_layout.is_contiguous() || w.is_some_and(|t| t.dtype != self.dtype || t.len != cols) {
            return Ok(None);
        }
        let rows = (n / cols) as u64;
        if rows >= (1 << 31) {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let dx = Self::alloc(self.device_index, self.dtype, n)?;
        let f = cuda_rt::func(self.device_index, "nn.cu", dtype_code(self.dtype).unwrap(), "layernorm_bwd_dx")?;
        let bs = (cols as u64).next_power_of_two().clamp(32, 1024) as u32;
        Args::new()
            .ptr(ptr)
            .ptr(xhat.base(xhat_layout))
            .ptr(rstd.base(rstd_layout))
            .ptr(w.map_or(0, |t| t.buf.device_ptr()))
            .ptr(dx.buf.device_ptr())
            .u64(rows)
            .u64(cols as u64)
            .launch(&f, [rows as u32, 1, 1], [bs, 1, 1], 0)?;
        drop(src);
        Ok(Some(dx))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Convolution helpers: im2col / col2im and max pooling
// ---------------------------------------------------------------------------------------------------------------------

/// Mirror of `struct Geo` in `conv.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ConvGeo {
    pub n: i32,
    pub c: i32,
    pub h: i32,
    pub w: i32,
    pub kh: i32,
    pub kw: i32,
    pub sh: i32,
    pub sw: i32,
    pub ph: i32,
    pub pw: i32,
    pub dh: i32,
    pub dw: i32,
    pub oh: i32,
    pub ow: i32,
}

impl ConvGeo {
    #[allow(clippy::too_many_arguments)]
    pub fn new(n: usize, c: usize, h: usize, w: usize, k: (usize, usize), s: (usize, usize), p: (usize, usize), d: (usize, usize), oh: usize, ow: usize) -> Option<Self> {
        let f = |v: usize| i32::try_from(v).ok();
        Some(Self { n: f(n)?, c: f(c)?, h: f(h)?, w: f(w)?, kh: f(k.0)?, kw: f(k.1)?, sh: f(s.0)?, sw: f(s.1)?, ph: f(p.0)?, pw: f(p.1)?, dh: f(d.0)?, dw: f(d.1)?, oh: f(oh)?, ow: f(ow)? })
    }
}

impl CudaStorage {
    /// im2col of a `[N, C, H, W]` tensor: `[N, C*kh*kw, oh*ow]`.
    pub fn im2col_gpu(&self, layout: &Layout, g: &ConvGeo) -> Result<Option<Self>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let total = g.n as u64 * g.c as u64 * g.kh as u64 * g.kw as u64 * g.oh as u64 * g.ow as u64;
        let out = Self::alloc(self.device_index, self.dtype, total as usize)?;
        let rows = g.n as u64 * g.c as u64 * g.kh as u64 * g.kw as u64;
        let l = g.oh as u64 * g.ow as u64;
        if rows > 0 && rows < (1 << 31) && l < (1 << 31) {
            // block per row, threads over the oh*ow positions (32-bit index math)
            let f = cuda_rt::func(self.device_index, "conv.cu", dtype_code(self.dtype).unwrap(), "im2col_rows")?;
            let bs = l.next_power_of_two().clamp(32, 256) as u32;
            Args::new().ptr(ptr).ptr(out.buf.device_ptr()).raw(g).launch(&f, [rows as u32, 1, 1], [bs, 1, 1], 0)?;
        } else {
            let f = cuda_rt::func(self.device_index, "conv.cu", dtype_code(self.dtype).unwrap(), "im2col")?;
            Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(total).raw(g).launch_1d(&f, total)?;
        }
        drop(src);
        Ok(Some(out))
    }

    /// col2im: `[N, C*kh*kw, oh*ow]` back to `[N, C, H, W]`, summing overlapping windows.
    pub fn col2im_gpu(&self, layout: &Layout, g: &ConvGeo) -> Result<Option<Self>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let total = g.n as u64 * g.c as u64 * g.h as u64 * g.w as u64;
        let out = Self::alloc(self.device_index, self.dtype, total as usize)?;
        let f = cuda_rt::func(self.device_index, "conv.cu", dtype_code(self.dtype).unwrap(), "col2im")?;
        Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(total).raw(g).launch_1d(&f, total)?;
        drop(src);
        Ok(Some(out))
    }

    /// Max pooling. Returns the pooled tensor and, when `with_index`, the flat `ih * W + iw` position of each winner.
    pub fn max_pool_gpu(&self, layout: &Layout, g: &ConvGeo, with_index: bool) -> Result<Option<(Self, Option<Self>)>> {
        if !self.float_module_ready() {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let total = g.n as u64 * g.c as u64 * g.oh as u64 * g.ow as u64;
        let out = Self::alloc(self.device_index, self.dtype, total as usize)?;
        let arg = if with_index { Some(Self::alloc(self.device_index, DType::I64, total as usize)?) } else { None };
        let f = cuda_rt::func(self.device_index, "conv.cu", dtype_code(self.dtype).unwrap(), "maxpool_fwd")?;
        Args::new().ptr(ptr).ptr(out.buf.device_ptr()).ptr(arg.as_ref().map_or(0, |a| a.buf.device_ptr())).u64(total).raw(g).launch_1d(&f, total)?;
        drop(src);
        Ok(Some((out, arg)))
    }

    /// Gradient of max pooling: `self` is the gradient of the pooled output.
    pub fn max_pool_bwd_gpu(&self, layout: &Layout, arg: &Self, g: &ConvGeo) -> Result<Option<Self>> {
        if !self.float_module_ready() || arg.dtype != DType::I64 {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let total = g.n as u64 * g.c as u64 * g.h as u64 * g.w as u64;
        let out = Self::alloc(self.device_index, self.dtype, total as usize)?;
        let f = cuda_rt::func(self.device_index, "conv.cu", dtype_code(self.dtype).unwrap(), "maxpool_bwd")?;
        Args::new().ptr(ptr).ptr(arg.buf.device_ptr()).ptr(out.buf.device_ptr()).u64(total).raw(g).launch_1d(&f, total)?;
        drop(src);
        Ok(Some(out))
    }
}

/// `Storage`-level entry points for the tensor ops (they return `None` for host storage or unsupported cases).
impl super::Storage {
    /// [`CudaStorage::optim_elementwise_gpu`] on CUDA storages; `None` for other devices or when it does not apply.
    pub(crate) fn cuda_optim_elementwise(kernel: &str, ins: &[(&super::Storage, &Layout)], n_out: usize, f64s: &[f64], i32s: &[i32]) -> Result<Option<Vec<super::Storage>>> {
        let guards: Vec<_> = ins.iter().map(|(s, _)| s.read()).collect();
        let mut cs = Vec::with_capacity(ins.len());
        for (g, (_, l)) in guards.iter().zip(ins) {
            let super::StorageInner::Cuda(c) = &**g else { return Ok(None) };
            cs.push((c, *l));
        }
        Ok(CudaStorage::optim_elementwise_gpu(kernel, &cs, n_out, f64s, i32s)?.map(|v| v.into_iter().map(super::Storage::new_cuda).collect()))
    }

    /// Gives this CUDA storage a private device buffer before an in-place kernel writes it. `Tensor::assign` hands the
    /// source's buffer over without copying, so two logically independent tensors can share one buffer (an averaged model
    /// after `copy_`, a state loaded from another tensor); an in-place update then changed both. Views share the
    /// `Storage` itself, not just the buffer, and keep seeing the update. No-op for unshared buffers and other devices.
    pub(crate) fn cuda_unshare(&self) -> Result<()> {
        let pinned = self.is_dlpack_pinned();
        let mut w = self.write();
        let super::StorageInner::Cuda(c) = &mut *w else { return Ok(()) };
        if Arc::strong_count(&c.buf) > 1 {
            if pinned {
                // a zero-copy DLPack consumer holds this buffer's address: swapping it would leave the consumer on stale data
                return Err(Error::Msg("cannot give a DLPack-exported CUDA tensor a private buffer while another tensor shares it".into()));
            }
            let copy = CudaStorage::alloc(c.device_index, c.dtype, c.len)?;
            copy.buf.copy_from_device(0, &c.buf, 0, c.len * c.dtype.size_in_bytes())?;
            *c = copy;
        }
        Ok(())
    }

    /// Whether [`Storage::cuda_adam_multi`] can take this parameter: CUDA, f32/f64 alike, contiguous, unaliased.
    pub(crate) fn cuda_adam_multi_ok(&self, p_layout: &Layout, g: &super::Storage, g_layout: &Layout, m: &super::Storage, v: &super::Storage) -> bool {
        let n = p_layout.numel();
        if n == 0 || !p_layout.is_contiguous() || !g_layout.is_contiguous() || g_layout.numel() != n || !cuda_rt::available() {
            return false;
        }
        let all = [self, g, m, v];
        if (0..4).any(|i| (i + 1..4).any(|j| all[i].ptr_eq(all[j]))) {
            return false;
        }
        let (rp, rg, rm, rv) = (self.read(), g.read(), m.read(), v.read());
        let (super::StorageInner::Cuda(p), super::StorageInner::Cuda(g), super::StorageInner::Cuda(m), super::StorageInner::Cuda(v)) = (&*rp, &*rg, &*rm, &*rv) else { return false };
        matches!(p.dtype, DType::F32 | DType::F64)
            && [g, m, v].iter().all(|s| s.dtype == p.dtype && s.device_index == p.device_index)
            && m.len == n
            && v.len == n
    }

    /// Adam / AdamW over many parameters, one launch per [`ADAM_MULTI`] of them (instead of one per parameter, which made
    /// a step over many small layers launch-bound). Every item must have passed [`Storage::cuda_adam_multi_ok`] and share
    /// the dtype and device; items are `(param, its layout, grad, its layout, m, v, bias correction 1, 2)`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn cuda_adam_multi(items: &[(&super::Storage, &Layout, &super::Storage, &Layout, &super::Storage, &super::Storage, f64, f64)], lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64, decoupled: bool) -> Result<()> {
        items.iter().for_each(|item| item.0.mark_edited());
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct Item {
            p: u64,
            g: u64,
            m: u64,
            v: u64,
            n: u64,
            ibc1: f64,
            ibc2: f64,
        }
        for (p, _, _, _, m, v, _, _) in items {
            p.cuda_unshare()?;
            m.cuda_unshare()?;
            v.cuda_unshare()?;
        }
        for chunk in items.chunks(ADAM_MULTI) {
            let mut tab = [Item::default(); ADAM_MULTI];
            let (mut dev, mut dt, mut max_n) = (0, DType::F32, 0u64);
            for (k, (p, pl, g, gl, m, v, bc1, bc2)) in chunk.iter().enumerate() {
                let (rp, rg, rm, rv) = (p.read(), g.read(), m.read(), v.read());
                let (super::StorageInner::Cuda(p), super::StorageInner::Cuda(g), super::StorageInner::Cuda(m), super::StorageInner::Cuda(v)) = (&*rp, &*rg, &*rm, &*rv) else {
                    return Err(Error::Msg("cuda_adam_multi: a non-CUDA tensor".into()));
                };
                let n = pl.numel() as u64;
                if k == 0 {
                    (dev, dt) = (p.device_index, p.dtype);
                } else if p.device_index != dev || p.dtype != dt {
                    return Err(Error::Msg("cuda_adam_multi: mixed devices or dtypes in one launch".into()));
                }
                tab[k] = Item { p: p.base(pl), g: g.base(gl), m: m.buf.device_ptr(), v: v.buf.device_ptr(), n, ibc1: 1.0 / bc1, ibc2: 1.0 / bc2 };
                max_n = max_n.max(n);
            }
            let f = cuda_rt::func(dev, "optim.cu", dtype_code(dt).unwrap(), "adam_step_multi")?;
            Args::new()
                .raw(&tab)
                .f64(lr)
                .f64(beta1)
                .f64(beta2)
                .f64(eps)
                .f64(weight_decay)
                .i32(i32::from(decoupled))
                .launch(&f, [max_n.div_ceil(256).min(1024) as u32, chunk.len() as u32, 1], [256, 1, 1], 0)?;
        }
        Ok(())
    }

    /// SGD over many parameters, one launch per `SGD_MULTI` of them, all on one device and dtype. Items are
    /// `(param, its layout, grad, its layout, momentum buffer or None without momentum, first step)`; each must have
    /// passed [`Storage::cuda_sgd_multi_ok`]. Without momentum the kernel never reads the buffer slot.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn cuda_sgd_multi(items: &[(&super::Storage, &Layout, &super::Storage, &Layout, Option<&super::Storage>, bool)], lr: f64, weight_decay: f64, momentum: f64, dampening: f64, nesterov: bool) -> Result<()> {
        items.iter().for_each(|item| item.0.mark_edited());
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct Item {
            p: u64,
            g: u64,
            buf: u64,
            n: u64,
            first: u64,
        }
        for (p, _, _, _, buf, _) in items {
            p.cuda_unshare()?;
            if let Some(b) = buf {
                b.cuda_unshare()?;
            }
        }
        for chunk in items.chunks(ADAM_MULTI) {
            let mut tab = [Item::default(); ADAM_MULTI];
            let (mut dev, mut dt, mut max_n) = (0, DType::F32, 0u64);
            for (k, (p, pl, g, gl, buf, first)) in chunk.iter().enumerate() {
                let (rp, rg) = (p.read(), g.read());
                let rb = buf.map(|b| b.read());
                let (super::StorageInner::Cuda(p), super::StorageInner::Cuda(g)) = (&*rp, &*rg) else {
                    return Err(Error::Msg("cuda_sgd_multi: a non-CUDA tensor".into()));
                };
                let bptr = match rb.as_deref() {
                    None => 0,
                    Some(super::StorageInner::Cuda(b)) => b.buf.device_ptr(),
                    Some(_) => return Err(Error::Msg("cuda_sgd_multi: a non-CUDA momentum buffer".into())),
                };
                if k == 0 {
                    (dev, dt) = (p.device_index, p.dtype);
                } else if p.device_index != dev || p.dtype != dt {
                    return Err(Error::Msg("cuda_sgd_multi: mixed devices or dtypes in one launch".into()));
                }
                let n = pl.numel() as u64;
                tab[k] = Item { p: p.base(pl), g: g.base(gl), buf: bptr, n, first: u64::from(*first) };
                max_n = max_n.max(n);
            }
            let f = cuda_rt::func(dev, "optim.cu", dtype_code(dt).unwrap(), "sgd_step_multi")?;
            Args::new()
                .raw(&tab)
                .f64(lr)
                .f64(weight_decay)
                .f64(momentum)
                .f64(dampening)
                .i32(i32::from(nesterov))
                .launch(&f, [max_n.div_ceil(256).min(1024) as u32, chunk.len() as u32, 1], [256, 1, 1], 0)?;
        }
        Ok(())
    }

    /// Whether [`Storage::cuda_sgd_multi`] can take this parameter (`buf`: the momentum buffer, when momentum is on).
    pub(crate) fn cuda_sgd_multi_ok(&self, p_layout: &Layout, g: &super::Storage, g_layout: &Layout, buf: Option<&super::Storage>) -> bool {
        let n = p_layout.numel();
        if n == 0 || !p_layout.is_contiguous() || !g_layout.is_contiguous() || g_layout.numel() != n || !cuda_rt::available() || self.ptr_eq(g) {
            return false;
        }
        if buf.is_some_and(|b| b.ptr_eq(self) || b.ptr_eq(g)) {
            return false;
        }
        let (rp, rg) = (self.read(), g.read());
        let (super::StorageInner::Cuda(p), super::StorageInner::Cuda(gs)) = (&*rp, &*rg) else { return false };
        if !matches!(p.dtype, DType::F32 | DType::F64) || gs.dtype != p.dtype || gs.device_index != p.device_index {
            return false;
        }
        match buf.map(|b| b.read()).as_deref() {
            None => true,
            Some(super::StorageInner::Cuda(b)) => b.dtype == p.dtype && b.device_index == p.device_index && b.len == n,
            Some(_) => false,
        }
    }

    /// The joint gradient norm of `items` before the final root: the sum of |x|^p (max |x| for `p = inf`) over every
    /// element, with one launch per `NORM_MULTI` tensors and one read-back. `None` unless every item is a contiguous
    /// CUDA float tensor of one device and dtype.
    pub fn cuda_norm_multi(items: &[(&super::Storage, &Layout)], p: f64) -> Result<Option<f64>> {
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct Item {
            x: u64,
            n: u64,
        }
        let guards: Vec<_> = items.iter().map(|(s, _)| s.read()).collect();
        let mut cs = Vec::with_capacity(items.len());
        for (g, (_, l)) in guards.iter().zip(items) {
            let super::StorageInner::Cuda(c) = &**g else { return Ok(None) };
            cs.push((c, *l));
        }
        let Some((first, _)) = cs.first() else { return Ok(Some(0.0)) };
        let (dev, dt) = (first.device_index, first.dtype);
        if !matches!(dt, DType::F32 | DType::F64 | DType::F16 | DType::BF16) || !first.rt_ready() || cs.iter().any(|(c, l)| c.dtype != dt || c.device_index != dev || !l.is_contiguous()) {
            return Ok(None);
        }
        let mode = if p.is_infinite() { 3 } else if p == 2.0 { 1 } else if p == 1.0 { 2 } else { 0 };
        let f = cuda_rt::func(dev, "optim.cu", dtype_code(dt).unwrap(), "norm_partial_multi")?;
        let chunks: Vec<_> = cs.chunks(NORM_MULTI).collect();
        let gx: Vec<u64> = chunks.iter().map(|ch| ch.iter().map(|(_, l)| l.numel() as u64).max().unwrap_or(0).div_ceil(256).clamp(1, 64)).collect();
        let total: u64 = chunks.iter().zip(&gx).map(|(ch, g)| ch.len() as u64 * g).sum();
        let out = CudaBuffer::alloc(dev, total as usize * 8)?;
        let mut at = 0u64;
        for (ch, &g) in chunks.iter().zip(&gx) {
            let mut tab = [Item::default(); NORM_MULTI];
            for (k, (c, l)) in ch.iter().enumerate() {
                tab[k] = Item { x: c.base(l), n: l.numel() as u64 };
            }
            Args::new().raw(&tab).ptr(out.device_ptr() + at * 8).f64(p).i32(mode).launch(&f, [g as u32, ch.len() as u32, 1], [256, 1, 1], 0)?;
            at += ch.len() as u64 * g;
        }
        let bytes = out.to_host_bytes(total as usize * 8)?;
        let mut parts = bytes.chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().expect("8-byte chunk")));
        Ok(Some(if mode == 3 {
            // a NaN partial wins (the kernel's rule), so a non-finite gradient is reported
            parts.try_fold(0.0f64, |a, b| if b.is_nan() { Err(b) } else { Ok(a.max(b)) }).unwrap_or_else(|nan| nan)
        } else {
            parts.sum()
        }))
    }

    /// `x * c` for every item into fresh buffers, one launch per `NORM_MULTI` tensors (the clipped gradients). `None`
    /// unless every item is a contiguous CUDA float tensor of one device and dtype.
    pub fn cuda_scale_multi(items: &[(&super::Storage, &Layout)], c: f64) -> Result<Option<Vec<super::Storage>>> {
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct Item {
            x: u64,
            y: u64,
            n: u64,
        }
        let guards: Vec<_> = items.iter().map(|(s, _)| s.read()).collect();
        let mut cs = Vec::with_capacity(items.len());
        for (g, (_, l)) in guards.iter().zip(items) {
            let super::StorageInner::Cuda(c) = &**g else { return Ok(None) };
            cs.push((c, *l));
        }
        let Some((first, _)) = cs.first() else { return Ok(Some(Vec::new())) };
        let (dev, dt) = (first.device_index, first.dtype);
        if !matches!(dt, DType::F32 | DType::F64 | DType::F16 | DType::BF16) || !first.rt_ready() || cs.iter().any(|(c, l)| c.dtype != dt || c.device_index != dev || !l.is_contiguous()) {
            return Ok(None);
        }
        let f = cuda_rt::func(dev, "optim.cu", dtype_code(dt).unwrap(), "scale_multi")?;
        let outs = cs.iter().map(|(_, l)| CudaStorage::alloc(dev, dt, l.numel())).collect::<Result<Vec<_>>>()?;
        for (ch, och) in cs.chunks(NORM_MULTI).zip(outs.chunks(NORM_MULTI)) {
            let mut tab = [Item::default(); NORM_MULTI];
            let mut max_n = 0u64;
            for (k, ((c, l), o)) in ch.iter().zip(och).enumerate() {
                tab[k] = Item { x: c.base(l), y: o.buf.device_ptr(), n: l.numel() as u64 };
                max_n = max_n.max(l.numel() as u64);
            }
            if max_n > 0 {
                Args::new().raw(&tab).f64(c).launch(&f, [max_n.div_ceil(256).min(1024) as u32, ch.len() as u32, 1], [256, 1, 1], 0)?;
            }
        }
        Ok(Some(outs.into_iter().map(super::Storage::new_cuda).collect()))
    }

    /// In-place fused SGD step on CUDA storages (see [`CudaStorage::sgd_step_gpu`]); `false` when it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_sgd_step(&self, p_layout: &Layout, g: &super::Storage, g_layout: &Layout, buf: &super::Storage, lr: f64, weight_decay: f64, momentum: f64, dampening: f64, nesterov: bool, first: bool) -> bool {
        self.mark_edited();
        if self.ptr_eq(g) || self.ptr_eq(buf) || (momentum != 0.0 && g.ptr_eq(buf)) {
            return false;
        }
        if self.cuda_unshare().is_err() || (momentum != 0.0 && buf.cuda_unshare().is_err()) {
            return false;
        }
        let (rp, rg) = (self.read(), g.read());
        let (super::StorageInner::Cuda(p), super::StorageInner::Cuda(gs)) = (&*rp, &*rg) else { return false };
        if g.ptr_eq(buf) {
            return p.sgd_step_gpu(p_layout, gs, g_layout, gs, lr, weight_decay, momentum, dampening, nesterov, first).unwrap_or(false);
        }
        let rb = buf.read();
        let super::StorageInner::Cuda(b) = &*rb else { return false };
        p.sgd_step_gpu(p_layout, gs, g_layout, b, lr, weight_decay, momentum, dampening, nesterov, first).unwrap_or(false)
    }
}

impl super::Storage {
    pub(crate) fn cuda_im2col(&self, layout: &Layout, g: &ConvGeo) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.im2col_gpu(layout, g)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_col2im(&self, layout: &Layout, g: &ConvGeo) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.col2im_gpu(layout, g)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_max_pool(&self, layout: &Layout, g: &ConvGeo, with_index: bool) -> Result<Option<(super::Storage, Option<super::Storage>)>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.max_pool_gpu(layout, g, with_index)?.map(|(o, a)| (super::Storage::new_cuda(o), a.map(super::Storage::new_cuda)))),
            _ => Ok(None),
        }
    }

    /// Fused last-axis layer norm of CUDA storage: `(y, xhat, rstd)` (the last two only with `keep_stats`). `w` / `b` must be
    /// contiguous `[cols]` CUDA storages of the same dtype; `None` otherwise (the caller composes the op).
    #[allow(clippy::type_complexity)]
    pub(crate) fn cuda_layer_norm(&self, layout: &Layout, w: Option<&super::Storage>, b: Option<&super::Storage>, eps: f64, keep_stats: bool) -> Result<Option<(super::Storage, Option<super::Storage>, Option<super::Storage>)>> {
        let gx = self.read();
        let super::StorageInner::Cuda(xs) = &*gx else { return Ok(None) };
        let gw = w.map(|t| t.read());
        let gb = b.map(|t| t.read());
        let ws = match gw.as_deref() {
            None => None,
            Some(super::StorageInner::Cuda(s)) => Some(s),
            Some(_) => return Ok(None),
        };
        let bs = match gb.as_deref() {
            None => None,
            Some(super::StorageInner::Cuda(s)) => Some(s),
            Some(_) => return Ok(None),
        };
        Ok(xs.layer_norm_gpu(layout, ws, bs, eps, keep_stats)?.map(|(y, h, r)| {
            (super::Storage::new_cuda(y), h.map(super::Storage::new_cuda), r.map(super::Storage::new_cuda))
        }))
    }

    /// [`CudaStorage::layer_norm_bwd_dx_gpu`] on storages; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_layer_norm_bwd_dx(&self, layout: &Layout, xhat: &super::Storage, xhat_layout: &Layout, rstd: &super::Storage, rstd_layout: &Layout, w: Option<&super::Storage>) -> Result<Option<super::Storage>> {
        let (gg, gh, gr) = (self.read(), xhat.read(), rstd.read());
        let gw = w.map(|t| t.read());
        let (super::StorageInner::Cuda(g), super::StorageInner::Cuda(h), super::StorageInner::Cuda(r)) = (&*gg, &*gh, &*gr) else { return Ok(None) };
        let ws = match gw.as_deref() {
            None => None,
            Some(super::StorageInner::Cuda(s)) => Some(s),
            Some(_) => return Ok(None),
        };
        Ok(g.layer_norm_bwd_dx_gpu(layout, h, xhat_layout, r, rstd_layout, ws)?.map(super::Storage::new_cuda))
    }

    /// [`CudaStorage::grid_sample_gpu`] on storages; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_grid_sample(&self, layout: &Layout, grid: &super::Storage, grid_layout: &Layout, dims: [usize; 6], align: bool, modes: Option<(i32, i32)>) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*grid.read()) {
            (super::StorageInner::Cuda(x), super::StorageInner::Cuda(g)) => Ok(x.grid_sample_gpu(layout, g, grid_layout, dims, align, modes)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::grid_sample_bwd_gpu`] on storages; `None` off CUDA or when it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_grid_sample_bwd(&self, layout: &Layout, grid: &super::Storage, grid_layout: &Layout, go: &super::Storage, go_layout: &Layout, dims: [usize; 6], align: bool, modes: Option<(i32, i32)>) -> Result<Option<(super::Storage, super::Storage)>> {
        match (&*self.read(), &*grid.read(), &*go.read()) {
            (super::StorageInner::Cuda(x), super::StorageInner::Cuda(g), super::StorageInner::Cuda(o)) => {
                Ok(x.grid_sample_bwd_gpu(layout, g, grid_layout, o, go_layout, dims, align, modes)?.map(|(a, b)| (super::Storage::new_cuda(a), super::Storage::new_cuda(b))))
            }
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::window_argmax_gpu`] on a storage; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_window_argmax(&self, layout: &Layout, starts: &[u64], flat: &[u32], planes: usize, plane_len: usize, n_out: usize) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.window_argmax_gpu(layout, starts, flat, planes, plane_len, n_out)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::window_mean_gpu`] on a storage; `None` off CUDA or when it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_window_mean(&self, layout: &Layout, starts: &[u64], flat: &[u32], inv: &[f64], planes: usize, plane_len: usize, n_out: usize, backward: bool) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.window_mean_gpu(layout, starts, flat, inv, planes, plane_len, n_out, backward)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::atan2_gpu`] on storages; `None` off CUDA or when it does not apply.
    pub fn cuda_atan2(&self, y_layout: &Layout, x: &super::Storage, x_layout: &Layout) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*x.read()) {
            (super::StorageInner::Cuda(y), super::StorageInner::Cuda(xs)) => Ok(y.atan2_gpu(y_layout, xs, x_layout)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::unary_f64_gpu`] on a storage; `None` off CUDA or when it does not apply.
    pub fn cuda_unary_f64(&self, layout: &Layout, name: &str) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.unary_f64_gpu(layout, name)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_max_pool_bwd(&self, layout: &Layout, arg: &super::Storage, g: &ConvGeo) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*arg.read()) {
            (super::StorageInner::Cuda(s), super::StorageInner::Cuda(a)) => Ok(s.max_pool_bwd_gpu(layout, a, g)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Concatenation, view scatter, gather / scatter / index_add
// ---------------------------------------------------------------------------------------------------------------------

fn normalize_indices(op: &'static str, idx: &[i64], dim: usize) -> Result<Vec<i64>> {
    idx.iter()
        .map(|&r| {
            let v = if r < 0 { dim as i64 + r } else { r };
            if v < 0 || v as usize >= dim {
                Err(Error::IndexOutOfBounds { op, index: r as isize, dim_size: dim })
            } else {
                Ok(v)
            }
        })
        .collect()
}

fn has_atomic_add(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::U32 | DType::U64)
}

impl CudaStorage {
    /// Concatenation of same-dtype parts along `ax` into a new contiguous tensor of `out_shape`.
    pub fn cat_gpu(parts: &[(&Self, &Layout)], ax: usize, out_shape: &[usize]) -> Result<Option<Self>> {
        let Some((first, _)) = parts.first() else { return Ok(None) };
        let dtype = first.dtype;
        if dtype_code(dtype).is_none() || !first.rt_ready() || parts.iter().any(|(p, _)| p.dtype != dtype || p.device_index != first.device_index) {
            return Ok(None);
        }
        let numel: usize = out_shape.iter().product();
        let out = Self::alloc(first.device_index, dtype, numel)?;
        let ostr = contiguous_strides(out_shape);
        let esize = dtype.size_in_bytes() as u64;
        let f = cuda_rt::func(first.device_index, "copy.cu", size_class_code(dtype), "copy")?;
        let mut start = 0usize;
        for (p, l) in parts {
            let n = l.numel();
            let len_ax = l.shape()[ax];
            if n > 0 {
                let Some((sd, n)) = strided(l.shape(), &[l.strides(), &ostr]) else { return Ok(None) };
                let dst = out.buf.device_ptr() + (start as i64 * ostr[ax] as i64) as u64 * esize;
                Args::new().ptr(p.base(l)).ptr(dst).u64(n).strided(&sd).launch_1d(&f, n)?;
            }
            start += len_ax;
        }
        Ok(Some(out))
    }

    /// Writes `src` (contiguous, `view.numel()` elements, this dtype) into this buffer at the positions of `view` (an
    /// in-place op or setitem on a view: `x[1].mul_(2)`, `x[:, 0] = v`). `false` when the shapes or dtypes do not fit;
    /// the view must lie inside the buffer. Overlapping views (a zero stride) get the last write, like the CPU loop.
    pub fn write_view_gpu(&mut self, view: &Layout, src: &Self) -> Result<bool> {
        let n = view.numel();
        if src.dtype != self.dtype || src.len < n || src.device_index != self.device_index {
            return Ok(false);
        }
        view.check_storage_bounds(self.len, "assign")?;
        if n == 0 {
            return Ok(true);
        }
        if !self.rt_ready() {
            return Err(Error::Msg("assign: writing through a CUDA view needs the CUDA kernels (NVRTC)".into()));
        }
        let cs = contiguous_strides(view.shape());
        let Some((sd, n)) = strided(view.shape(), &[&cs, view.strides()]) else {
            return Err(Error::Msg("assign: this view has too many dimensions for the CUDA copy kernel".into()));
        };
        let f = cuda_rt::func(self.device_index, "copy.cu", size_class_code(self.dtype), "copy")?;
        Args::new().ptr(src.buf.device_ptr()).ptr(self.base(view)).u64(n).strided(&sd).launch_1d(&f, n)?;
        Ok(true)
    }

    /// `view_scatter`: a zero tensor of `spec.src_shape` with `self` (shaped `spec.dst_shape`) written through the view.
    /// Only for views that do not overlap (narrow, slice, flip, select, pad), where scattering is a plain copy.
    pub fn view_scatter_gpu(&self, src_layout: &Layout, spec: &crate::layout::ViewSpec) -> Result<Option<Self>> {
        if dtype_code(self.dtype).is_none() || !self.rt_ready() || src_layout.shape() != spec.dst_shape.as_slice() {
            return Ok(None);
        }
        let dst_layout = Layout::contiguous(spec.src_shape.clone());
        let view = spec.apply_layout(&dst_layout)?;
        view.check_storage_bounds(dst_layout.numel(), "view_scatter")?;
        if view.shape().iter().zip(view.strides()).any(|(&d, &s)| d > 1 && s == 0) {
            return Ok(None); // overlapping view: the CPU path accumulates
        }
        let out = Self::alloc(self.device_index, self.dtype, dst_layout.numel())?;
        out.buf.memset(0)?;
        let n = src_layout.numel();
        if n > 0 {
            let Some((sd, n)) = strided(src_layout.shape(), &[src_layout.strides(), view.strides()]) else { return Ok(None) };
            let dst = out.buf.device_ptr() + (view.offset() * self.dtype.size_in_bytes()) as u64;
            let f = cuda_rt::func(self.device_index, "copy.cu", size_class_code(self.dtype), "copy")?;
            Args::new().ptr(self.base(src_layout)).ptr(dst).u64(n).strided(&sd).launch_1d(&f, n)?;
        }
        Ok(Some(out))
    }

    fn upload_i64(&self, v: &[i64]) -> Result<CudaBuffer> {
        CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(v, i64))
    }

    /// `out[..] = self[.. idx ..]` along `ax`; `idx` (host values, shape `idx_shape`) is validated like the CPU path.
    pub fn gather_gpu(&self, layout: &Layout, ax: usize, idx_shape: &[usize], idx: &[i64]) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || layout.ndim() != idx_shape.len() {
            return Ok(None);
        }
        let norm = normalize_indices("gather", idx, layout.shape()[ax])?;
        let istr = contiguous_strides(idx_shape);
        let Some((sd, n)) = strided_exact(idx_shape, &[layout.strides(), &istr, &istr]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        if n == 0 {
            return Ok(Some(out));
        }
        let ibuf = self.upload_i64(&norm)?;
        let f = cuda_rt::func(self.device_index, "copy.cu", dt, "gather")?;
        Args::new().ptr(self.base(layout)).ptr(ibuf.device_ptr()).ptr(out.buf.device_ptr()).u64(n).i32(ax as i32).i64(layout.strides()[ax] as i64).i64(layout.shape()[ax] as i64).ptr(0).strided(&sd).launch_1d(&f, n)?;
        Ok(Some(out))
    }

    /// Out-of-place `scatter` (`add == false`, last write wins) or `scatter_add` of `src` into a copy of `self`.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_gpu(&self, layout: &Layout, src: &Self, src_layout: &Layout, idx_shape: &[usize], ax: usize, idx: &[i64], add: bool) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || self.dtype != src.dtype || layout.ndim() != idx_shape.len() || (add && !has_atomic_add(self.dtype)) {
            return Ok(None);
        }
        let op = if add { "scatter_add" } else { "scatter" };
        let norm = normalize_indices(op, idx, layout.shape()[ax])?;
        let Some(out) = self.contiguous_gpu(layout)? else { return Ok(None) };
        // never write into the caller's storage when `contiguous_gpu` handed it back unchanged
        let out = if Arc::ptr_eq(&out.buf, &self.buf) {
            let copy = Self::alloc(self.device_index, self.dtype, self.len)?;
            copy.buf.copy_from_device(0, &out.buf, 0, self.len * self.dtype.size_in_bytes())?;
            copy
        } else {
            out
        };
        let dstr = contiguous_strides(layout.shape());
        let istr = contiguous_strides(idx_shape);
        let Some((sd, n)) = strided_exact(idx_shape, &[&dstr, &istr, src_layout.strides()]) else { return Ok(None) };
        if n > 0 {
            let ibuf = self.upload_i64(&norm)?;
            let f = cuda_rt::func(self.device_index, "copy.cu", dt, if add { "scatter_add" } else { "scatter" })?;
            Args::new().ptr(out.buf.device_ptr()).ptr(ibuf.device_ptr()).ptr(src.base(src_layout)).u64(n).i32(ax as i32).i64(dstr[ax] as i64).i64(layout.shape()[ax] as i64).ptr(0).strided(&sd).launch_1d(&f, n)?;
        }
        Ok(Some(out))
    }

    /// Out-of-place `index_add` along `ax` (`src` is `[.., idx.len(), ..]`).
    pub fn index_add_gpu(&self, layout: &Layout, src: &Self, src_layout: &Layout, ax: usize, idx: &[i64]) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || self.dtype != src.dtype || !has_atomic_add(self.dtype) {
            return Ok(None);
        }
        let shape = layout.shape();
        let norm = normalize_indices("index_add", idx, shape[ax])?;
        let Some((srcc, sptr)) = src.contiguous_ptr(src_layout)? else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, layout.numel())?;
        // copy `self` (contiguous) into `out`, then accumulate
        let cs = contiguous_strides(shape);
        if layout.numel() > 0 {
            let Some((sd, n)) = strided(shape, &[layout.strides(), &cs]) else { return Ok(None) };
            let f = cuda_rt::func(self.device_index, "copy.cu", size_class_code(self.dtype), "copy")?;
            Args::new().ptr(self.base(layout)).ptr(out.buf.device_ptr()).u64(n).strided(&sd).launch_1d(&f, n)?;
        }
        let outer: u64 = shape[..ax].iter().map(|&d| d as u64).product();
        let inner: u64 = shape[ax + 1..].iter().map(|&d| d as u64).product();
        let n = outer * norm.len() as u64 * inner;
        if n > 0 {
            let ibuf = self.upload_i64(&norm)?;
            let f = cuda_rt::func(self.device_index, "copy.cu", dt, "index_add")?;
            Args::new().ptr(out.buf.device_ptr()).ptr(ibuf.device_ptr()).ptr(sptr).u64(outer).u64(shape[ax] as u64).u64(inner).u64(norm.len() as u64).ptr(0).launch_1d(&f, n)?;
        }
        drop(srcc);
        Ok(Some(out))
    }
}

// ---- device-resident indices, scans and top-k --------------------------------------------------------------------------

impl CudaStorage {
    fn new_err_buf(&self) -> Result<CudaBuffer> {
        let b = CudaBuffer::alloc(self.device_index, 16)?;
        b.memset(0)?;
        Ok(b)
    }

    /// Reads the kernel's validation flag (this synchronizes with the device) and turns it into the CPU backend's error.
    fn check_err(&self, buf: &CudaBuffer, op: &'static str, dim: usize) -> Result<()> {
        super::cuda_driver::cuda_synchronize(self.device_index)?;
        let b = buf.to_host_bytes(16)?;
        if b[..4].iter().any(|&x| x != 0) {
            let raw = i64::from_ne_bytes(b[8..16].try_into().unwrap());
            return Err(Error::IndexOutOfBounds { op, index: raw as isize, dim_size: dim });
        }
        Ok(())
    }

    /// `gather` with an index tensor that lives on the device (validated there, no download).
    pub fn gather_dev(&self, layout: &Layout, ax: usize, idx: &Self, idx_layout: &Layout) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || idx.dtype != DType::I64 || layout.ndim() != idx_layout.ndim() || idx.device_index != self.device_index {
            return Ok(None);
        }
        let istr = contiguous_strides(idx_layout.shape());
        let Some((sd, n)) = strided_exact(idx_layout.shape(), &[layout.strides(), idx_layout.strides(), &istr]) else { return Ok(None) };
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        if n == 0 {
            return Ok(Some(out));
        }
        let err = self.new_err_buf()?;
        let f = cuda_rt::func(self.device_index, "copy.cu", dt, "gather")?;
        Args::new().ptr(self.base(layout)).ptr(idx.base(idx_layout)).ptr(out.buf.device_ptr()).u64(n).i32(ax as i32).i64(layout.strides()[ax] as i64).i64(layout.shape()[ax] as i64).ptr(err.device_ptr()).strided(&sd).launch_1d(&f, n)?;
        self.check_err(&err, "gather", layout.shape()[ax])?;
        Ok(Some(out))
    }

    /// `scatter` / `scatter_add` with a device index tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_dev(&self, layout: &Layout, src: &Self, src_layout: &Layout, idx: &Self, idx_layout: &Layout, ax: usize, add: bool) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || self.dtype != src.dtype || idx.dtype != DType::I64 || layout.ndim() != idx_layout.ndim() || (add && !has_atomic_add(self.dtype)) || idx.device_index != self.device_index {
            return Ok(None);
        }
        let Some(out) = self.contiguous_gpu(layout)? else { return Ok(None) };
        let out = if Arc::ptr_eq(&out.buf, &self.buf) {
            let copy = Self::alloc(self.device_index, self.dtype, self.len)?;
            copy.buf.copy_from_device(0, &out.buf, 0, self.len * self.dtype.size_in_bytes())?;
            copy
        } else {
            out
        };
        let dstr = contiguous_strides(layout.shape());
        let Some((sd, n)) = strided_exact(idx_layout.shape(), &[&dstr, idx_layout.strides(), src_layout.strides()]) else { return Ok(None) };
        if n > 0 {
            let err = self.new_err_buf()?;
            let f = cuda_rt::func(self.device_index, "copy.cu", dt, if add { "scatter_add" } else { "scatter" })?;
            Args::new().ptr(out.buf.device_ptr()).ptr(idx.base(idx_layout)).ptr(src.base(src_layout)).u64(n).i32(ax as i32).i64(dstr[ax] as i64).i64(layout.shape()[ax] as i64).ptr(err.device_ptr()).strided(&sd).launch_1d(&f, n)?;
            self.check_err(&err, if add { "scatter_add" } else { "scatter" }, layout.shape()[ax])?;
        }
        Ok(Some(out))
    }

    /// `index_select` with a device index vector.
    pub fn index_select_dev(&self, layout: &Layout, ax: usize, idx: &Self, idx_layout: &Layout) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || idx.dtype != DType::I64 || idx.device_index != self.device_index {
            return Ok(None);
        }
        let Some((srcc, sptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let Some((idxc, iptr)) = idx.contiguous_ptr(idx_layout)? else { return Ok(None) };
        let shape = layout.shape();
        let (outer, inner): (u64, u64) = (shape[..ax].iter().map(|&d| d as u64).product(), shape[ax + 1..].iter().map(|&d| d as u64).product());
        let nidx = idx_layout.numel() as u64;
        let n = outer * nidx * inner;
        let out = Self::alloc(self.device_index, self.dtype, n as usize)?;
        if n > 0 {
            let err = self.new_err_buf()?;
            let f = cuda_rt::func(self.device_index, "copy.cu", dt, "index_select")?;
            Args::new().ptr(sptr).ptr(iptr).ptr(out.buf.device_ptr()).u64(outer).u64(shape[ax] as u64).u64(inner).u64(nidx).ptr(err.device_ptr()).launch_1d(&f, n)?;
            self.check_err(&err, "index_select", shape[ax])?;
        }
        drop((srcc, idxc));
        Ok(Some(out))
    }

    /// `index_add` with a device index vector.
    pub fn index_add_dev(&self, layout: &Layout, src: &Self, src_layout: &Layout, idx: &Self, idx_layout: &Layout, ax: usize) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !self.rt_ready() || self.dtype != src.dtype || !has_atomic_add(self.dtype) || idx.dtype != DType::I64 || idx.device_index != self.device_index {
            return Ok(None);
        }
        let Some((srcc, sptr)) = src.contiguous_ptr(src_layout)? else { return Ok(None) };
        let Some((idxc, iptr)) = idx.contiguous_ptr(idx_layout)? else { return Ok(None) };
        let shape = layout.shape();
        let out = Self::alloc(self.device_index, self.dtype, layout.numel())?;
        let cs = contiguous_strides(shape);
        if layout.numel() > 0 {
            let Some((sd, n)) = strided(shape, &[layout.strides(), &cs]) else { return Ok(None) };
            let f = cuda_rt::func(self.device_index, "copy.cu", size_class_code(self.dtype), "copy")?;
            Args::new().ptr(self.base(layout)).ptr(out.buf.device_ptr()).u64(n).strided(&sd).launch_1d(&f, n)?;
        }
        let (outer, inner): (u64, u64) = (shape[..ax].iter().map(|&d| d as u64).product(), shape[ax + 1..].iter().map(|&d| d as u64).product());
        let nidx = idx_layout.numel() as u64;
        let n = outer * nidx * inner;
        if n > 0 {
            let err = self.new_err_buf()?;
            let f = cuda_rt::func(self.device_index, "copy.cu", dt, "index_add")?;
            Args::new().ptr(out.buf.device_ptr()).ptr(iptr).ptr(sptr).u64(outer).u64(shape[ax] as u64).u64(inner).u64(nidx).ptr(err.device_ptr()).launch_1d(&f, n)?;
            self.check_err(&err, "index_add", shape[ax])?;
        }
        drop((srcc, idxc));
        Ok(Some(out))
    }

    /// Cumulative sum along `ax` (accumulated in f64 for float types, like the CPU backend).
    pub fn cumsum_gpu(&self, layout: &Layout, ax: usize, prod: bool) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        let ok = matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16 | DType::I64);
        if !ok || !self.rt_ready() {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let shape = layout.shape();
        let (outer, n, inner): (u64, u64, u64) = (shape[..ax].iter().map(|&d| d as u64).product(), shape[ax] as u64, shape[ax + 1..].iter().map(|&d| d as u64).product());
        let out = Self::alloc(self.device_index, self.dtype, layout.numel())?;
        if layout.numel() == 0 {
            return Ok(Some(out));
        }
        // few long rows: 8K-element chunks over many blocks with a carry pass between (one block per row was slower
        // than the CPU for a 4M-element row)
        const CHUNK: u64 = 8192;
        let nch = if outer < 64 && n > 4 * CHUNK { n.div_ceil(CHUNK) } else { 1 };
        if inner == 1 && outer * nch <= 0x7fff_ffff {
            let chunk = if nch > 1 { CHUNK } else { n };
            let bs = chunk.clamp(1, 256).next_power_of_two().clamp(32, 256) as u32;
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "scan_rows")?;
            // ACC is f64 for floats and i64 for int64: 8 bytes either way
            let carry = if nch > 1 { Some(Self::alloc(self.device_index, DType::F64, (outer * nch) as usize)?) } else { None };
            let cp = carry.as_ref().map_or(0, |c| c.buf.device_ptr());
            let launch = |mode: i32| -> Result<()> {
                Args::new()
                    .ptr(ptr)
                    .ptr(out.buf.device_ptr())
                    .u64(outer)
                    .u64(n)
                    .i32(prod as i32)
                    .u64(chunk)
                    .ptr(cp)
                    .i32(mode)
                    .launch(&f, [(outer * nch) as u32, 1, 1], [bs, 1, 1], bs * 8)
            };
            if nch > 1 {
                launch(1)?;
                let fc = cuda_rt::func(self.device_index, "reduce.cu", dt, "scan_carry")?;
                Args::new().ptr(cp).u64(outer).u64(nch).i32(prod as i32).launch_1d(&fc, outer)?;
                launch(2)?;
            } else {
                launch(0)?;
            }
        } else if inner == 1 {
            return Ok(None);
        } else {
            if outer > 65535 {
                return Ok(None);
            }
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "scan_cols")?;
            Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(outer).u64(n).u64(inner).i32(prod as i32).launch(&f, [inner.div_ceil(128) as u32, outer as u32, 1], [128, 1, 1], 0)?;
        }
        drop(src);
        Ok(Some(out))
    }

    /// Running maximum / minimum along `ax` with the index it came from (`cumext` in `reduce.cu`, the CPU scan's tie and
    /// NaN rules), as `(values, int64 indices)`.
    pub fn cumext_gpu(&self, layout: &Layout, ax: usize, is_max: bool) -> Result<Option<(Self, Self)>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16 | DType::I64) || !self.rt_ready() {
            return Ok(None);
        }
        let Some((src, ptr)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let shape = layout.shape();
        let (outer, n, inner): (u64, u64, u64) = (shape[..ax].iter().map(|&d| d as u64).product(), shape[ax] as u64, shape[ax + 1..].iter().map(|&d| d as u64).product());
        let vals = Self::alloc(self.device_index, self.dtype, layout.numel())?;
        let idx = Self::alloc(self.device_index, DType::I64, layout.numel())?;
        // rows: a block per row, or for few long rows a block per chunk with a carry pass between (a thread walking a
        // whole row, and then a block per row of few long rows, lost to the CPU)
        const CHUNK: u64 = 8192;
        let nch = if outer < 64 && n > 4 * CHUNK { n.div_ceil(CHUNK) } else { 1 };
        if layout.numel() > 0 && inner == 1 && outer * nch <= 0x7fff_ffff {
            let chunk = if nch > 1 { CHUNK } else { n };
            let bs = chunk.clamp(1, 256).next_power_of_two().clamp(32, 256) as u32;
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "cumext_rows")?;
            let carries = if nch > 1 {
                Some((Self::alloc(self.device_index, DType::F64, (outer * nch) as usize)?, Self::alloc(self.device_index, DType::I64, (outer * nch) as usize)?))
            } else {
                None
            };
            let (cv, ck) = carries.as_ref().map_or((0, 0), |(v, k)| (v.buf.device_ptr(), k.buf.device_ptr()));
            let launch = |mode: i32| -> Result<()> {
                Args::new()
                    .ptr(ptr)
                    .ptr(vals.buf.device_ptr())
                    .ptr(idx.buf.device_ptr())
                    .u64(outer)
                    .u64(n)
                    .i32(is_max as i32)
                    .u64(chunk)
                    .ptr(cv)
                    .ptr(ck)
                    .i32(mode)
                    .launch(&f, [(outer * nch) as u32, 1, 1], [bs, 1, 1], bs * 16)
            };
            if nch > 1 {
                launch(1)?;
                let fc = cuda_rt::func(self.device_index, "reduce.cu", dt, "cumext_carry")?;
                Args::new().ptr(cv).ptr(ck).u64(outer).u64(nch).i32(is_max as i32).launch_1d(&fc, outer)?;
                launch(2)?;
            } else {
                launch(0)?;
            }
        } else if layout.numel() > 0 {
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "cumext")?;
            Args::new()
                .ptr(ptr)
                .ptr(vals.buf.device_ptr())
                .ptr(idx.buf.device_ptr())
                .u64(outer)
                .u64(n)
                .u64(inner)
                .i32(is_max as i32)
                .launch_1d(&f, outer * inner)?;
        }
        drop(src);
        Ok(Some((vals, idx)))
    }

    /// `searchsorted` of the queries `q` in the sorted rows (length `n`) of `self`; query `v` searches row `v / per_row`.
    /// Both operands share one dtype. `None` when it does not apply.
    pub fn searchsorted_gpu(&self, layout: &Layout, q: &Self, q_layout: &Layout, n: usize, per_row: usize, right: bool) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16 | DType::I64) || q.dtype != self.dtype || !self.rt_ready() {
            return Ok(None);
        }
        let (Some((_s, ps)), Some((_q, pq))) = (self.contiguous_ptr(layout)?, q.contiguous_ptr(q_layout)?) else { return Ok(None) };
        let total = q_layout.numel();
        let out = Self::alloc(self.device_index, DType::I64, total)?;
        if total > 0 && per_row > 0 {
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "searchsorted")?;
            Args::new()
                .ptr(ps)
                .ptr(pq)
                .ptr(out.buf.device_ptr())
                .u64(total as u64)
                .u64(n as u64)
                .u64(per_row as u64)
                .i32(right as i32)
                .launch_1d(&f, total as u64)?;
        }
        Ok(Some(out))
    }

    /// The sorted flat positions of the true entries of this bool mask (`count` of them), given its inclusive int64
    /// running count `cs` (see `mask_compact`). `None` when it does not apply.
    pub fn mask_compact_gpu(&self, layout: &Layout, cs: &Self, cs_layout: &Layout, count: usize) -> Result<Option<Self>> {
        if self.dtype != DType::Bool || cs.dtype != DType::I64 || !self.rt_ready() || layout.numel() != cs_layout.numel() {
            return Ok(None);
        }
        let (Some((_m, pm)), Some((_c, pc))) = (self.contiguous_ptr(layout)?, cs.contiguous_ptr(cs_layout)?) else { return Ok(None) };
        let out = Self::alloc(self.device_index, DType::I64, count)?;
        if count > 0 {
            let n = layout.numel() as u64;
            let f = cuda_rt::func(self.device_index, "reduce.cu", dtype_code(DType::I64).unwrap(), "mask_compact")?;
            Args::new().ptr(pm).ptr(pc).ptr(out.buf.device_ptr()).u64(n).launch_1d(&f, n)?;
        }
        Ok(Some(out))
    }

    /// Unravels the int64 flat positions in `self` over `dims` into a `count x dims.len()` int64 tensor (nonzero).
    pub fn unravel_positions_gpu(&self, layout: &Layout, dims: &[usize]) -> Result<Option<Self>> {
        if self.dtype != DType::I64 || !self.rt_ready() || dims.is_empty() {
            return Ok(None);
        }
        let Some((_p, pp)) = self.contiguous_ptr(layout)? else { return Ok(None) };
        let count = layout.numel();
        let out = Self::alloc(self.device_index, DType::I64, count * dims.len())?;
        if count > 0 {
            let d: Vec<i64> = dims.iter().map(|&v| v as i64).collect();
            let d_dims = CudaBuffer::from_host_bytes(self.device_index, raw_bytes!(d.as_slice(), i64))?;
            let total = (count * dims.len()) as u64;
            let f = cuda_rt::func(self.device_index, "reduce.cu", dtype_code(DType::I64).unwrap(), "unravel_positions")?;
            Args::new().ptr(pp).ptr(d_dims.device_ptr()).ptr(out.buf.device_ptr()).u64(count as u64).u64(dims.len() as u64).launch_1d(&f, total)?;
        }
        Ok(Some(out))
    }

    /// Gradient of an inclusive cumprod along `ax` (x, its cumprod `out` and the incoming gradient `go`), zero-safe.
    pub fn cumprod_bwd_gpu(&self, x_layout: &Layout, out: &Self, out_layout: &Layout, go: &Self, go_layout: &Layout, ax: usize) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        if !matches!(self.dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) || !self.rt_ready() || out.dtype != self.dtype || go.dtype != self.dtype {
            return Ok(None);
        }
        let (Some((_a, px)), Some((_b, po)), Some((_c, pg))) = (self.contiguous_ptr(x_layout)?, out.contiguous_ptr(out_layout)?, go.contiguous_ptr(go_layout)?) else { return Ok(None) };
        let shape = x_layout.shape();
        let (outer, n, inner): (u64, u64, u64) = (shape[..ax].iter().map(|&d| d as u64).product(), shape[ax] as u64, shape[ax + 1..].iter().map(|&d| d as u64).product());
        let gx = Self::alloc(self.device_index, self.dtype, x_layout.numel())?;
        if x_layout.numel() > 0 {
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "cumprod_bwd")?;
            Args::new().ptr(px).ptr(po).ptr(pg).ptr(gx.buf.device_ptr()).u64(outer).u64(n).u64(inner).launch_1d(&f, outer * n * inner)?;
        }
        Ok(Some(gx))
    }

    /// The index a stable ascending sort puts at position `kth` of every row along `ax` (the `topk` total order: NaN
    /// largest, ties by lower index), as an int64 tensor shaped like `layout` with the axis removed (`kth_rows` in
    /// `reduce.cu`, a radix select: no sort). `None` when it does not apply.
    pub fn kth_index_gpu(&self, layout: &Layout, ax: usize, kth: usize) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        let shape = layout.shape();
        let n = shape[ax];
        if self.dtype == DType::Bool || !self.rt_ready() || kth >= n {
            return Ok(None);
        }
        let (outer, inner): (usize, usize) = (shape[..ax].iter().product(), shape[ax + 1..].iter().product());
        let rows = outer * inner;
        if rows == 0 || rows > 0x7fff_ffff {
            return Ok(None);
        }
        // the axis last and contiguous, so each row is one block's input
        let mut perm: Vec<usize> = (0..shape.len()).filter(|&d| d != ax).collect();
        perm.push(ax);
        let moved = layout.permute(&perm)?;
        let Some((src, ptr)) = self.contiguous_ptr(&moved)? else { return Ok(None) };
        let out = Self::alloc(self.device_index, DType::I64, rows)?;
        let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "kth_rows")?;
        // few long rows need wide blocks; many short ones keep 256 threads
        let bs: u32 = if rows < 64 && n >= 4096 { 1024 } else { 256 };
        Args::new().ptr(ptr).ptr(out.buf.device_ptr()).u64(n as u64).u64(kth as u64).launch(&f, [rows as u32, 1, 1], [bs, 1, 1], 0)?;
        drop(src);
        Ok(Some(out))
    }

    /// Indices of the `k` largest / smallest elements along `ax` in the CPU backend's order (total order on values with NaN
    /// largest, ties by original index), as an i64 tensor of shape `[.., k, ..]`.
    pub fn topk_indices_gpu(&self, layout: &Layout, ax: usize, k: usize, largest: bool) -> Result<Option<Self>> {
        let Some(dt) = dtype_code(self.dtype) else { return Ok(None) };
        let shape = layout.shape();
        let n = shape[ax];
        // one block sorts 4096 candidates; reducing more than that in stages only makes progress while each chunk keeps at
        // most half of its candidates
        if self.dtype == DType::Bool || !self.rt_ready() {
            return Ok(None);
        }
        let global = n > 4096 && k > 2048;
        let (outer, inner): (usize, usize) = (shape[..ax].iter().product(), shape[ax + 1..].iter().product());
        let rows = outer * inner;
        let mut out_shape = shape.to_vec();
        out_shape[ax] = k;
        let result = Self::alloc(self.device_index, DType::I64, outer * k * inner)?;
        if rows == 0 || k == 0 || n == 0 {
            return Ok(Some(result));
        }
        if rows > 65535 || n > u32::MAX as usize {
            return Ok(None);
        }
        // the sorted axis last, contiguous: rows = outer * inner
        let mut perm: Vec<usize> = (0..shape.len()).filter(|&d| d != ax).collect();
        perm.push(ax);
        let moved = layout.permute(&perm)?;
        let Some((src, ptr)) = self.contiguous_ptr(&moved)? else { return Ok(None) };
        let sorted = if inner == 1 { None } else { Some(Self::alloc(self.device_index, DType::I64, rows * k)?) };
        let dest = sorted.as_ref().map_or(result.buf.device_ptr(), |s| s.buf.device_ptr());
        // k <= 16 (top-1 .. top-16 of rows of at least 64, over enough rows to fill the GPU): a per-thread selection and k
        // block-wide rounds, not a sort
        if !global && k <= 16 && n >= 64 && rows >= 64 {
            let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "topk_small")?;
            Args::new().ptr(ptr).ptr(dest).u64(n as u64).u64(k as u64).i32(i32::from(largest)).launch(&f, [rows as u32, 1, 1], [256, 1, 1], 0)?;
            drop(src);
            return match sorted {
                None => Ok(Some(result)),
                Some(s) => {
                    // [outer, inner, k] -> [outer, k, inner]
                    let (o, i, kd) = (outer, inner, k);
                    let l = Layout::new(vec![o, kd, i], vec![(i * kd) as isize, 1, kd as isize], 0);
                    let cs = contiguous_strides(&[o, kd, i]);
                    let Some((sd, total)) = strided(&[o, kd, i], &[l.strides(), &cs]) else { return Ok(None) };
                    let cp = cuda_rt::func(self.device_index, "copy.cu", 11, "copy")?;
                    Args::new().ptr(s.buf.device_ptr()).ptr(result.buf.device_ptr()).u64(total).strided(&sd).launch_1d(&cp, total)?;
                    Ok(Some(result))
                }
            };
        }
        if global {
            // sort whole rows with a bitonic network in global memory (any k up to n)
            let npad = n.next_power_of_two();
            if (rows as u64) * (npad as u64) > (1u64 << 28) || npad > (1usize << 31) {
                return Ok(None);
            }
            let ids = CudaBuffer::alloc(self.device_index, rows * npad * 4)?;
            let init = cuda_rt::func(self.device_index, "reduce.cu", dt, "gsort_init")?;
            Args::new().ptr(ids.device_ptr()).u64(n as u64).u64(npad as u64).u64((rows * npad) as u64).launch_1d(&init, (rows * npad) as u64)?;
            let step = cuda_rt::func(self.device_index, "reduce.cu", dt, "gsort_step")?;
            let gx = (npad as u64 / 2).div_ceil(256).min(4096) as u32;
            let mut size = 2u32 as u64;
            while size <= npad as u64 {
                let mut stride = size >> 1;
                while stride > 0 {
                    Args::new().ptr(ptr).ptr(ids.device_ptr()).u64(n as u64).u64(npad as u64).u32(size as u32).u32(stride as u32).i32(i32::from(largest)).launch(&step, [gx, rows as u32, 1], [256, 1, 1], 0)?;
                    stride >>= 1;
                }
                size <<= 1;
            }
            let take = cuda_rt::func(self.device_index, "reduce.cu", dt, "gsort_take")?;
            Args::new().ptr(ids.device_ptr()).ptr(dest).u64(npad as u64).u64(k as u64).u64((rows * k) as u64).launch_1d(&take, (rows * k) as u64)?;
        }
        let f = cuda_rt::func(self.device_index, "reduce.cu", dt, "topk_stage")?;
        const SORT_N: u64 = 4096;
        let kk = (k as u64).min(SORT_N);
        let (mut count, mut cand_in, mut in_stride): (u64, Option<CudaBuffer>, u64) = (n as u64, None, 0);
        loop {
            if global {
                break;
            }
            let chunks = count.div_ceil(SORT_N);
            let last = chunks == 1;
            // the network only needs to cover the candidates of one chunk
            let sn = count.min(SORT_N).next_power_of_two().max(2);
            let cand_out = if last { None } else { Some(CudaBuffer::alloc(self.device_index, rows * (chunks * kk) as usize * 4)?) };
            Args::new()
                .ptr(ptr)
                .ptr(cand_in.as_ref().map_or(0, |b| b.device_ptr()))
                .ptr(cand_out.as_ref().map_or(0, |b| b.device_ptr()))
                .ptr(if last { dest } else { 0 })
                .u64(n as u64)
                .u64(count)
                .u64(in_stride)
                .u64(k as u64)
                .u64(if last { k as u64 } else { chunks * kk })
                .i32(i32::from(largest))
                .u32(sn as u32)
                .launch(&f, [chunks as u32, rows as u32, 1], [1024, 1, 1], (sn * 12) as u32)?;
            if last {
                break;
            }
            let next = (chunks - 1) * kk + kk.min(count - (chunks - 1) * SORT_N);
            if next >= count {
                return Ok(None); // no progress (cannot happen with the limits above); let the CPU path answer
            }
            count = next;
            cand_in = cand_out;
            in_stride = chunks * kk;
        }
        drop(src);
        match sorted {
            None => Ok(Some(result)),
            Some(s) => {
                // [outer, inner, k] -> [outer, k, inner]
                let (o, i, kd) = (outer, inner, k);
                let l = Layout::new(vec![o, kd, i], vec![(i * kd) as isize, 1, kd as isize], 0);
                let cs = contiguous_strides(&[o, kd, i]);
                let Some((sd, total)) = strided(&[o, kd, i], &[l.strides(), &cs]) else { return Ok(None) };
                let cp = cuda_rt::func(self.device_index, "copy.cu", 11, "copy")?;
                Args::new().ptr(s.buf.device_ptr()).ptr(result.buf.device_ptr()).u64(total).strided(&sd).launch_1d(&cp, total)?;
                Ok(Some(result))
            }
        }
    }
}

impl super::Storage {
    pub(crate) fn cuda_gather_dev(&self, layout: &Layout, ax: usize, idx: &super::Storage, idx_layout: &Layout) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*idx.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(i)) => Ok(a.gather_dev(layout, ax, i, idx_layout)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_scatter_dev(&self, layout: &Layout, src: &super::Storage, src_layout: &Layout, idx: &super::Storage, idx_layout: &Layout, ax: usize, add: bool) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*src.read(), &*idx.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(b), super::StorageInner::Cuda(i)) => Ok(a.scatter_dev(layout, b, src_layout, i, idx_layout, ax, add)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_index_select_dev(&self, layout: &Layout, ax: usize, idx: &super::Storage, idx_layout: &Layout) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*idx.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(i)) => Ok(a.index_select_dev(layout, ax, i, idx_layout)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_index_add_dev(&self, layout: &Layout, src: &super::Storage, src_layout: &Layout, idx: &super::Storage, idx_layout: &Layout, ax: usize) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*src.read(), &*idx.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(b), super::StorageInner::Cuda(i)) => Ok(a.index_add_dev(layout, b, src_layout, i, idx_layout, ax)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_cumprod_bwd(&self, x_layout: &Layout, out: &super::Storage, out_layout: &Layout, go: &super::Storage, go_layout: &Layout, ax: usize) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*out.read(), &*go.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(b), super::StorageInner::Cuda(c)) => Ok(a.cumprod_bwd_gpu(x_layout, b, out_layout, c, go_layout, ax)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::searchsorted_gpu`] on storages; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_searchsorted(&self, layout: &Layout, q: &super::Storage, q_layout: &Layout, n: usize, per_row: usize, right: bool) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*q.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(b)) => Ok(a.searchsorted_gpu(layout, b, q_layout, n, per_row, right)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::mask_compact_gpu`] on storages; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_mask_compact(&self, layout: &Layout, cs: &super::Storage, cs_layout: &Layout, count: usize) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*cs.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(b)) => Ok(a.mask_compact_gpu(layout, b, cs_layout, count)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::unravel_positions_gpu`] on a storage; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_unravel_positions(&self, layout: &Layout, dims: &[usize]) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(a) => Ok(a.unravel_positions_gpu(layout, dims)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::var_gpu`] on a storage; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_var(&self, layout: &Layout, ax: usize, denom: f64) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(a) => Ok(a.var_gpu(layout, ax, denom)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::kth_index_gpu`] on a storage; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_kth_index(&self, layout: &Layout, ax: usize, kth: usize) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(a) => Ok(a.kth_index_gpu(layout, ax, kth)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::tri_gpu`] on a storage; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_tri(&self, layout: &Layout, r: usize, c: usize, diagonal: isize, lower: bool) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(a) => Ok(a.tri_gpu(layout, r, c, diagonal, lower)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// [`CudaStorage::cumext_gpu`] on a storage; `None` off CUDA or when it does not apply.
    pub(crate) fn cuda_cumext(&self, layout: &Layout, ax: usize, is_max: bool) -> Result<Option<(super::Storage, super::Storage)>> {
        match &*self.read() {
            super::StorageInner::Cuda(a) => Ok(a.cumext_gpu(layout, ax, is_max)?.map(|(v, i)| (super::Storage::new_cuda(v), super::Storage::new_cuda(i)))),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_cumsum(&self, layout: &Layout, ax: usize, prod: bool) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(a) => Ok(a.cumsum_gpu(layout, ax, prod)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_topk_indices(&self, layout: &Layout, ax: usize, k: usize, largest: bool) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(a) => Ok(a.topk_indices_gpu(layout, ax, k, largest)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }
}

// ---- random numbers on the device ------------------------------------------------------------------------------------------

impl CudaStorage {
    /// `len` uniform samples in `[low, high)` (or standard normal samples when `normal`) drawn from the Philox stream `key`.
    pub fn rand_gpu(device_index: usize, dtype: DType, len: usize, normal: bool, key: u64, low: f64, high: f64) -> Result<Option<Self>> {
        if !matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) || !cuda_rt::available() {
            return Ok(None);
        }
        let out = Self::alloc(device_index, dtype, len)?;
        let dt = dtype_code(dtype).unwrap();
        if normal {
            let f = cuda_rt::func(device_index, "rng.cu", dt, "rand_normal")?;
            Args::new().ptr(out.buf.device_ptr()).u64(len as u64).u64(key).launch_1d(&f, len as u64)?;
        } else {
            let f = cuda_rt::func(device_index, "rng.cu", dt, "rand_uniform")?;
            Args::new().ptr(out.buf.device_ptr()).u64(len as u64).u64(key).f64(low).f64(high).launch_1d(&f, len as u64)?;
        }
        Ok(Some(out))
    }

    /// A dropout mask: `scale` where an element is kept (probability `keep`), 0 elsewhere.
    pub fn bernoulli_mask_gpu(device_index: usize, dtype: DType, len: usize, key: u64, keep: f64, scale: f64) -> Result<Option<Self>> {
        if !matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) || !cuda_rt::available() {
            return Ok(None);
        }
        let out = Self::alloc(device_index, dtype, len)?;
        let f = cuda_rt::func(device_index, "rng.cu", dtype_code(dtype).unwrap(), "bernoulli_mask")?;
        Args::new().ptr(out.buf.device_ptr()).u64(len as u64).u64(key).f64(keep).f64(scale).launch_1d(&f, len as u64)?;
        Ok(Some(out))
    }
}

impl super::Storage {
    /// Random tensor created directly on a CUDA device (`None` for other devices or unsupported dtypes).
    pub(crate) fn cuda_rand(device: &crate::device::Device, dtype: DType, len: usize, normal: bool, key: u64, low: f64, high: f64) -> Result<Option<super::Storage>> {
        match device {
            crate::device::Device::Cuda(idx) if super::cuda_driver::cuda_available() && *idx < super::cuda_driver::cuda_device_count() => Ok(CudaStorage::rand_gpu(*idx, dtype, len, normal, key, low, high)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_bernoulli_mask(device: &crate::device::Device, dtype: DType, len: usize, key: u64, keep: f64, scale: f64) -> Result<Option<super::Storage>> {
        match device {
            crate::device::Device::Cuda(idx) if super::cuda_driver::cuda_available() && *idx < super::cuda_driver::cuda_device_count() => Ok(CudaStorage::bernoulli_mask_gpu(*idx, dtype, len, key, keep, scale)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    /// A constant tensor created directly on a CUDA device.
    pub(crate) fn cuda_full(device: &crate::device::Device, dtype: DType, len: usize, value: f64) -> Result<Option<super::Storage>> {
        match device {
            crate::device::Device::Cuda(idx) if super::cuda_driver::cuda_available() && *idx < super::cuda_driver::cuda_device_count() => Ok(CudaStorage::full_gpu(*idx, dtype, len, value)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }
}

/// Parameters per multi-tensor Adam launch (`ADAM_MULTI` in `optim.cu`; the table must fit the 4 KB argument space).
const ADAM_MULTI: usize = 64;
/// Tensors per multi-tensor norm / scale launch (`NORM_MULTI` in `optim.cu`).
const NORM_MULTI: usize = 128;

// ---- fused optimizer updates -----------------------------------------------------------------------------------------------

impl CudaStorage {
    /// In-place Adam / AdamW update of this (contiguous, f32 / f64) parameter buffer; `false` when it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn adam_step_gpu(&self, p_layout: &Layout, g: &Self, g_layout: &Layout, m: &Self, v: &Self, lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64, decoupled: bool, bc1: f64, bc2: f64) -> Result<bool> {
        let n = p_layout.numel();
        if !matches!(self.dtype, DType::F32 | DType::F64) || g.dtype != self.dtype || m.dtype != self.dtype || v.dtype != self.dtype || !self.rt_ready() {
            return Ok(false);
        }
        if n == 0 || !p_layout.is_contiguous() || !g_layout.is_contiguous() || g_layout.numel() != n || m.len != n || v.len != n {
            return Ok(false);
        }
        let f = cuda_rt::func(self.device_index, "optim.cu", dtype_code(self.dtype).unwrap(), "adam_step")?;
        Args::new()
            .ptr(self.base(p_layout))
            .ptr(g.base(g_layout))
            .ptr(m.buf.device_ptr())
            .ptr(v.buf.device_ptr())
            .u64(n as u64)
            .f64(lr)
            .f64(beta1)
            .f64(beta2)
            .f64(eps)
            .f64(weight_decay)
            .i32(i32::from(decoupled))
            .f64(1.0 / bc1)
            .f64(1.0 / bc2)
            .launch_1d(&f, n as u64)?;
        Ok(true)
    }

    /// In-place SGD update (momentum buffer `buf` updated in place, `first` seeds it with the gradient); `false` when it
    /// does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn sgd_step_gpu(&self, p_layout: &Layout, g: &Self, g_layout: &Layout, buf: &Self, lr: f64, weight_decay: f64, momentum: f64, dampening: f64, nesterov: bool, first: bool) -> Result<bool> {
        let n = p_layout.numel();
        if !matches!(self.dtype, DType::F32 | DType::F64) || g.dtype != self.dtype || buf.dtype != self.dtype || !self.rt_ready() {
            return Ok(false);
        }
        if n == 0 || !p_layout.is_contiguous() || !g_layout.is_contiguous() || g_layout.numel() != n || buf.len != n {
            return Ok(false);
        }
        let f = cuda_rt::func(self.device_index, "optim.cu", dtype_code(self.dtype).unwrap(), "sgd_step")?;
        Args::new()
            .ptr(self.base(p_layout))
            .ptr(g.base(g_layout))
            .ptr(buf.buf.device_ptr())
            .u64(n as u64)
            .f64(lr)
            .f64(weight_decay)
            .f64(momentum)
            .f64(dampening)
            .i32(i32::from(nesterov))
            .i32(i32::from(first))
            .launch_1d(&f, n as u64)?;
        Ok(true)
    }

    /// One launch of an element-wise `optim.cu` kernel: reads `ins` (contiguous, this dtype, the same length), writes
    /// `n_out` fresh buffers, then takes the f64 and i32 scalars. `None` when it does not apply.
    pub fn optim_elementwise_gpu(kernel: &str, ins: &[(&Self, &Layout)], n_out: usize, f64s: &[f64], i32s: &[i32]) -> Result<Option<Vec<Self>>> {
        let Some((first, l0)) = ins.first() else { return Ok(None) };
        let (n, dt, dev) = (l0.numel(), first.dtype, first.device_index);
        if n == 0 || !matches!(dt, DType::F32 | DType::F64) || !first.rt_ready() {
            return Ok(None);
        }
        if ins.iter().any(|(s, l)| s.dtype != dt || s.device_index != dev || !l.is_contiguous() || l.numel() != n) {
            return Ok(None);
        }
        let f = cuda_rt::func(dev, "optim.cu", dtype_code(dt).unwrap(), kernel)?;
        let outs = (0..n_out).map(|_| Self::alloc(dev, dt, n)).collect::<Result<Vec<_>>>()?;
        let mut a = Args::new();
        for (s, l) in ins {
            a = a.ptr(s.base(l));
        }
        for o in &outs {
            a = a.ptr(o.buf.device_ptr());
        }
        a = a.u64(n as u64);
        for &v in f64s {
            a = a.f64(v);
        }
        for &v in i32s {
            a = a.i32(v);
        }
        a.launch_1d(&f, n as u64)?;
        Ok(Some(outs))
    }

    /// Sum of squares of all elements (accumulated in f64 on the device, one small download).
    pub fn sum_squares_gpu(&self, layout: &Layout) -> Result<Option<f64>> {
        if !matches!(self.dtype, DType::F32 | DType::F64) || !self.rt_ready() || !layout.is_contiguous() {
            return Ok(None);
        }
        let n = layout.numel() as u64;
        if n == 0 {
            return Ok(Some(0.0));
        }
        let blocks = n.div_ceil(1024).min(1024) as u32;
        let part = CudaBuffer::alloc(self.device_index, blocks as usize * 8)?;
        let f = cuda_rt::func(self.device_index, "optim.cu", dtype_code(self.dtype).unwrap(), "sumsq_partial")?;
        Args::new().ptr(self.base(layout)).ptr(part.device_ptr()).u64(n).launch(&f, [blocks, 1, 1], [1024, 1, 1], 0)?;
        super::cuda_driver::cuda_synchronize(self.device_index)?;
        let bytes = part.to_host_bytes(blocks as usize * 8)?;
        Ok(Some(bytes.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).sum()))
    }
}

// ---- fused attention -------------------------------------------------------------------------------------------------------

static FUSED_ATTENTION_ALWAYS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Forces the fused attention kernel for every eligible call (it is otherwise used only where it beats the composed path:
/// short queries, as in decoding, or score matrices too large to materialize). For tests and experiments.
pub fn set_fused_attention_always(on: bool) {
    FUSED_ATTENTION_ALWAYS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn fused_attention_always() -> bool {
    FUSED_ATTENTION_ALWAYS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Shape of a fused attention call: `bh` = batch * heads flattened, `h` = heads (for the mask's batch / head strides).
#[derive(Clone, Copy, Debug)]
pub struct AttnDims {
    pub bh: usize,
    pub h: usize,
    pub l: usize,
    pub s: usize,
    pub d: usize,
    pub dv: usize,
}

impl CudaStorage {
    /// `softmax(q k^T * scale + mask) v` without materializing the scores (inference: no gradient is recorded). `mask` is an
    /// additive tensor with its (batch, head, query, key) element strides. `q`, `k`, `v` must be contiguous.
    #[allow(clippy::too_many_arguments)]
    /// `lse` (a device pointer to `bh * l` compute-type values, or 0) receives each row's log-sum-exp for the backward pass.
    pub fn attention_gpu(&self, q_off: usize, k: &Self, k_off: usize, v: &Self, v_off: usize, mask: Option<(&Self, usize, [i64; 4])>, causal: bool, scale: f64, dims: AttnDims, lse: u64) -> Result<Option<Self>> {
        if !self.float_module_ready() || k.dtype != self.dtype || v.dtype != self.dtype || dims.d > 128 || dims.dv > 128 || dims.bh > 65535 {
            return Ok(None);
        }
        if let Some((m, _, _)) = mask
            && m.dtype != self.dtype
        {
            return Ok(None);
        }
        let esize = self.dtype.size_in_bytes();
        let out = Self::alloc(self.device_index, self.dtype, dims.bh * dims.l * dims.dv)?;
        if out.len == 0 {
            return Ok(Some(out));
        }
        let (mptr, strides) = match mask {
            Some((m, off, st)) => (m.buf.device_ptr() + (off * esize) as u64, st),
            None => (0, [0; 4]),
        };
        let f = cuda_rt::func(self.device_index, "attention.cu", dtype_code(self.dtype).unwrap(), "attn_fwd")?;
        Args::new()
            .ptr(self.buf.device_ptr() + (q_off * esize) as u64)
            .ptr(k.buf.device_ptr() + (k_off * esize) as u64)
            .ptr(v.buf.device_ptr() + (v_off * esize) as u64)
            .ptr(out.buf.device_ptr())
            .ptr(mptr)
            .u64(dims.l as u64)
            .u64(dims.s as u64)
            .i32(dims.d as i32)
            .i32(dims.dv as i32)
            .f64(scale)
            .i32(i32::from(causal))
            .u64(dims.h as u64)
            .i64(strides[0])
            .i64(strides[1])
            .i64(strides[2])
            .i64(strides[3])
            .ptr(lse)
            .launch(&f, [dims.l.div_ceil(4) as u32, dims.bh as u32, 1], [128, 1, 1], 0)?;
        Ok(Some(out))
    }

    /// Gradients `(dq, dk, dv)` of [`Self::attention_gpu`] for F32 from the saved output `o`, the output gradient `g` (all
    /// contiguous, offsets in elements) and the forward log-sum-exp `lse` (`bh * l` F32). No `[l, s]` buffer is allocated.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_bwd_gpu(q: (&Self, usize), k: (&Self, usize), v: (&Self, usize), o: (&Self, usize), g: (&Self, usize), lse: &Self, mask: Option<(&Self, usize, [i64; 4])>, causal: bool, scale: f64, dims: AttnDims) -> Result<Option<(Self, Self, Self)>> {
        let me = q.0;
        if me.dtype != DType::F32 || !me.float_module_ready() || dims.d > 128 || dims.dv > 128 || dims.bh > 65535 {
            return Ok(None);
        }
        let dev = me.device_index;
        let at = |(t, off): (&Self, usize)| t.buf.device_ptr() + (off * 4) as u64;
        let dq = Self::alloc(dev, DType::F32, dims.bh * dims.l * dims.d)?;
        let dk = Self::alloc(dev, DType::F32, dims.bh * dims.s * dims.d)?;
        let dv = Self::alloc(dev, DType::F32, dims.bh * dims.s * dims.dv)?;
        if dims.bh * dims.l == 0 || dims.s == 0 {
            for t in [&dq, &dk, &dv] {
                t.buf.memset(0)?;
            }
            return Ok(Some((dq, dk, dv)));
        }
        let drow = Self::alloc(dev, DType::F32, dims.bh * dims.l)?;
        let (mptr, st) = match mask {
            Some((m, off, st)) => (m.buf.device_ptr() + (off * 4) as u64, st),
            None => (0, [0; 4]),
        };
        let tail = |a: Args| {
            a.u64(dims.l as u64)
                .u64(dims.s as u64)
                .i32(dims.d as i32)
                .i32(dims.dv as i32)
                .f64(scale)
                .i32(i32::from(causal))
                .u64(dims.h as u64)
                .i64(st[0])
                .i64(st[1])
                .i64(st[2])
                .i64(st[3])
        };
        let f = cuda_rt::func(dev, "attention.cu", dtype_code(DType::F32).unwrap(), "attn_bwd_dq")?;
        tail(Args::new().ptr(at(q)).ptr(at(k)).ptr(at(v)).ptr(at(o)).ptr(at(g)).ptr(lse.buf.device_ptr()).ptr(mptr).ptr(dq.buf.device_ptr()).ptr(drow.buf.device_ptr()))
            .launch(&f, [dims.l.div_ceil(4) as u32, dims.bh as u32, 1], [128, 1, 1], 0)?;
        let f = cuda_rt::func(dev, "attention.cu", dtype_code(DType::F32).unwrap(), "attn_bwd_dkv")?;
        tail(Args::new().ptr(at(q)).ptr(at(k)).ptr(at(v)).ptr(at(g)).ptr(lse.buf.device_ptr()).ptr(drow.buf.device_ptr()).ptr(mptr).ptr(dk.buf.device_ptr()).ptr(dv.buf.device_ptr()))
            .launch(&f, [dims.s.div_ceil(4) as u32, dims.bh as u32, 1], [128, 1, 1], 0)?;
        Ok(Some((dq, dk, dv)))
    }
}

impl super::Storage {
    /// Fused attention over CUDA storages (see [`CudaStorage::attention_gpu`]); `None` when it does not apply.
    #[allow(clippy::too_many_arguments)]
    /// With `lse` (an F32 CUDA storage of `bh * l`), each row's log-sum-exp is written there too (training).
    pub(crate) fn cuda_attention(q: (&super::Storage, &Layout), k: (&super::Storage, &Layout), v: (&super::Storage, &Layout), mask: Option<(&super::Storage, &Layout)>, causal: bool, scale: f64, dims: AttnDims, lse: Option<&super::Storage>) -> Result<Option<super::Storage>> {
        let (gq, gk, gv) = (q.0.read(), k.0.read(), v.0.read());
        let (super::StorageInner::Cuda(cq), super::StorageInner::Cuda(ck), super::StorageInner::Cuda(cv)) = (&*gq, &*gk, &*gv) else { return Ok(None) };
        if !(q.1.is_contiguous() && k.1.is_contiguous() && v.1.is_contiguous()) {
            return Ok(None);
        }
        let gm = mask.map(|m| m.0.read());
        let mask_arg = match (&gm, mask) {
            (Some(g), Some((_, ml))) => match &**g {
                super::StorageInner::Cuda(cm) => {
                    let st = ml.strides();
                    // the mask has been broadcast to [lead.., L, S]: its trailing strides are the query / key strides
                    let n = st.len();
                    let (m_l, m_s) = (st[n - 2] as i64, st[n - 1] as i64);
                    let (m_b, m_h) = match n {
                        2 => (0, 0),
                        3 => (st[0] as i64, 0),
                        _ => (st[0] as i64, st[1] as i64),
                    };
                    Some((cm, ml.offset(), [m_b, m_h, m_l, m_s]))
                }
                _ => return Ok(None),
            },
            _ => None,
        };
        let gl = lse.map(|l| l.read());
        let lse_ptr = match gl.as_deref() {
            Some(super::StorageInner::Cuda(cl)) => cl.buf.device_ptr(),
            Some(_) => return Ok(None),
            None => 0,
        };
        Ok(cq.attention_gpu(q.1.offset(), ck, k.1.offset(), cv, v.1.offset(), mask_arg, causal, scale, dims, lse_ptr)?.map(super::Storage::new_cuda))
    }

    /// `(dq, dk, dv)` storages for [`CudaStorage::attention_bwd_gpu`]; every operand contiguous, the mask already broadcast to
    /// `[lead.., l, s]` as in the forward call. `None` when it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_attention_bwd(q: (&super::Storage, &Layout), k: (&super::Storage, &Layout), v: (&super::Storage, &Layout), o: (&super::Storage, &Layout), g: (&super::Storage, &Layout), lse: &super::Storage, mask: Option<(&super::Storage, &Layout)>, causal: bool, scale: f64, dims: AttnDims) -> Result<Option<(super::Storage, super::Storage, super::Storage)>> {
        let guards = [q.0.read(), k.0.read(), v.0.read(), o.0.read(), g.0.read(), lse.read()];
        let mut cs = Vec::with_capacity(6);
        for gd in &guards {
            let super::StorageInner::Cuda(c) = &**gd else { return Ok(None) };
            cs.push(c);
        }
        if ![q.1, k.1, v.1, o.1, g.1].iter().all(|l| l.is_contiguous()) {
            return Ok(None);
        }
        let gm = mask.map(|m| m.0.read());
        let mask_arg = match (&gm, mask) {
            (Some(gd), Some((_, ml))) => match &**gd {
                super::StorageInner::Cuda(cm) => {
                    let st = ml.strides();
                    let n = st.len();
                    let (m_b, m_h) = match n {
                        2 => (0, 0),
                        3 => (st[0] as i64, 0),
                        _ => (st[0] as i64, st[1] as i64),
                    };
                    Some((cm, ml.offset(), [m_b, m_h, st[n - 2] as i64, st[n - 1] as i64]))
                }
                _ => return Ok(None),
            },
            _ => None,
        };
        let r = CudaStorage::attention_bwd_gpu((cs[0], q.1.offset()), (cs[1], k.1.offset()), (cs[2], v.1.offset()), (cs[3], o.1.offset()), (cs[4], g.1.offset()), cs[5], mask_arg, causal, scale, dims)?;
        Ok(r.map(|(a, b, c)| (super::Storage::new_cuda(a), super::Storage::new_cuda(b), super::Storage::new_cuda(c))))
    }
}

impl super::Storage {
    pub(crate) fn cuda_cat(parts: &[(&super::Storage, &Layout)], ax: usize, out_shape: &[usize]) -> Result<Option<super::Storage>> {
        let guards: Vec<_> = parts.iter().map(|(s, _)| s.read()).collect();
        let mut cuda = Vec::with_capacity(parts.len());
        for (g, (_, l)) in guards.iter().zip(parts) {
            match &**g {
                super::StorageInner::Cuda(c) => cuda.push((c, *l)),
                _ => return Ok(None),
            }
        }
        Ok(CudaStorage::cat_gpu(&cuda, ax, out_shape)?.map(super::Storage::new_cuda))
    }

    pub(crate) fn cuda_view_scatter(&self, src_layout: &Layout, spec: &crate::layout::ViewSpec) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.view_scatter_gpu(src_layout, spec)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_gather(&self, layout: &Layout, ax: usize, idx_shape: &[usize], idx: &[i64]) -> Result<Option<super::Storage>> {
        match &*self.read() {
            super::StorageInner::Cuda(s) => Ok(s.gather_gpu(layout, ax, idx_shape, idx)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_scatter(&self, layout: &Layout, src: &super::Storage, src_layout: &Layout, idx_shape: &[usize], ax: usize, idx: &[i64], add: bool) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*src.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(b)) => Ok(a.scatter_gpu(layout, b, src_layout, idx_shape, ax, idx, add)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }

    pub(crate) fn cuda_index_add(&self, layout: &Layout, src: &super::Storage, src_layout: &Layout, ax: usize, idx: &[i64]) -> Result<Option<super::Storage>> {
        match (&*self.read(), &*src.read()) {
            (super::StorageInner::Cuda(a), super::StorageInner::Cuda(b)) => Ok(a.index_add_gpu(layout, b, src_layout, ax, idx)?.map(super::Storage::new_cuda)),
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The TF32 switch is global, so the tests that depend on it run one at a time.
    static TF32_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn ready() -> bool {
        let ok = cuda_rt::available();
        if !ok {
            eprintln!("skipped: no CUDA device / NVRTC");
        }
        ok
    }

    /// Element values (as f64) of any host storage, for comparison.
    fn values(c: &CpuStorage) -> Vec<f64> {
        let l = Layout::contiguous(vec![c.len()]);
        c.to_vec::<f64>(&l)
    }

    fn close(what: &str, got: &CpuStorage, want: &CpuStorage, rel: f64) {
        assert_eq!(got.dtype(), want.dtype(), "{what}: dtype");
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in values(got).iter().zip(values(want)).enumerate() {
            let ok = (g.is_nan() && w.is_nan()) || g == &w || (g - w).abs() <= rel * (1.0 + w.abs());
            assert!(ok, "{what}: element {i}: gpu {g} vs cpu {w}");
        }
    }

    fn sample(dtype: DType, n: usize) -> CpuStorage {
        let mut v: Vec<f64> = (0..n).map(|i| (((i as f64) * 0.7311).sin() * 6.0) + if i % 11 == 0 { 0.5 } else { 0.0 }).collect();
        if matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) {
            for (k, special) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, 1e-30, 88.0, -88.0].into_iter().enumerate() {
                if k * 3 < v.len() {
                    v[k * 3] = special;
                }
            }
        }
        if dtype == DType::U64 {
            // negative floats would convert to values near 2^64, where the CPU narrows through f64 (to 0) while the kernel
            // wraps exactly, like C and the reference library do; keep the sample below 2^63 so both sides agree
            v.iter_mut().for_each(|x| *x = x.abs());
        }
        let l = Layout::contiguous(vec![n]);
        CpuStorage::from_slice(&v).unwrap().to_dtype(&l, dtype).unwrap()
    }

    const FLOATS: [DType; 4] = [DType::F32, DType::F64, DType::F16, DType::BF16];
    const INTS: [DType; 8] = [DType::I8, DType::I16, DType::I32, DType::I64, DType::U8, DType::U16, DType::U32, DType::U64];

    fn rel_for(dtype: DType) -> f64 {
        match dtype {
            DType::F64 => 1e-12,
            DType::F32 => 3e-6,
            DType::F16 => 2e-3,
            _ => 1.6e-2, // bf16: one unit in the last place is 2^-8
        }
    }

    #[test]
    fn unary_kernels_match_the_cpu_for_every_op_and_float_type() {
        if !ready() {
            return;
        }
        let ops = [
            UnaryOp::Neg,
            UnaryOp::Abs,
            UnaryOp::Sign,
            UnaryOp::Exp,
            UnaryOp::Ln,
            UnaryOp::Sqrt,
            UnaryOp::Rsqrt,
            UnaryOp::Sin,
            UnaryOp::Cos,
            UnaryOp::Tanh,
            UnaryOp::Sigmoid,
            UnaryOp::Relu,
            UnaryOp::LeakyRelu(0.1),
            UnaryOp::Gelu,
            UnaryOp::Silu,
            UnaryOp::Elu(1.3),
            UnaryOp::Softplus,
            UnaryOp::Square,
            UnaryOp::Recip,
            UnaryOp::Floor,
            UnaryOp::Ceil,
            UnaryOp::Round,
            UnaryOp::Erf,
            UnaryOp::Powf(2.5),
            UnaryOp::AddScalar(1.5),
            UnaryOp::MulScalar(-2.0),
            UnaryOp::Clamp(-1.0, 2.0),
            UnaryOp::LogicalNot,
        ];
        let layout = Layout::contiguous(vec![4099]);
        for dtype in FLOATS {
            let cpu = sample(dtype, 4099);
            let gpu = CudaStorage::from_cpu_any(&cpu, 0).unwrap();
            for op in ops {
                let want = cpu.unary_op(&layout, op).unwrap();
                let got = gpu.unary_gpu(&layout, op).unwrap().unwrap().to_cpu_any().unwrap();
                let slack = if matches!(op, UnaryOp::Gelu | UnaryOp::Erf | UnaryOp::Tanh | UnaryOp::Powf(_)) { 4.0 } else { 1.0 };
                close(&format!("{dtype:?} {op:?}"), &got, &want, rel_for(dtype) * slack);
            }
        }
    }

    #[test]
    fn integer_unary_kernels_follow_the_cpu_f64_round_trip() {
        if !ready() {
            return;
        }
        let layout = Layout::contiguous(vec![1000]);
        for dtype in INTS {
            let cpu = sample(dtype, 1000);
            let gpu = CudaStorage::from_cpu_any(&cpu, 0).unwrap();
            for op in [UnaryOp::Neg, UnaryOp::Abs, UnaryOp::Sign, UnaryOp::Square, UnaryOp::Relu, UnaryOp::AddScalar(3.0), UnaryOp::MulScalar(-2.0), UnaryOp::Clamp(-2.0, 5.0), UnaryOp::Sqrt, UnaryOp::LogicalNot] {
                let want = cpu.unary_op(&layout, op).unwrap();
                let got = gpu.unary_gpu(&layout, op).unwrap().unwrap().to_cpu_any().unwrap();
                close(&format!("{dtype:?} {op:?}"), &got, &want, 0.0);
            }
        }
    }

    #[test]
    fn binary_and_comparison_kernels_match_the_cpu_on_broadcast_and_strided_views() {
        if !ready() {
            return;
        }
        // lhs: a transposed [37, 53] view; rhs: a row broadcast to the same shape
        let (r, c) = (37usize, 53usize);
        let lhs_l = Layout::contiguous(vec![c, r]).transpose(0, 1).unwrap(); // shape [r, c], strides [1, r]
        let rhs_l = Layout::contiguous(vec![1, c]).broadcast_to(&[r, c]).unwrap(); // stride 0 on rows
        for dtype in FLOATS.into_iter().chain(INTS) {
            let a = sample(dtype, r * c);
            let b = sample(dtype, c);
            let (ga, gb) = (CudaStorage::from_cpu_any(&a, 0).unwrap(), CudaStorage::from_cpu_any(&b, 0).unwrap());
            let float = FLOATS.contains(&dtype);
            let ops: &[BinaryOp] = if float {
                &[BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div, BinaryOp::Maximum, BinaryOp::Minimum, BinaryOp::Pow, BinaryOp::Fmod, BinaryOp::Remainder, BinaryOp::FloorDiv]
            } else {
                &[BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Maximum, BinaryOp::Minimum]
            };
            for &op in ops {
                let want = a.binary_op(&lhs_l, &b, &rhs_l, op).unwrap();
                let got = ga.binary_gpu(&lhs_l, &gb, &rhs_l, op).unwrap().unwrap().to_cpu_any().unwrap();
                close(&format!("{dtype:?} {op:?}"), &got, &want, rel_for(dtype) * if op == BinaryOp::Pow { 8.0 } else { 1.0 });
            }
            for op in [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge] {
                let want = a.cmp_op(&lhs_l, &b, &rhs_l, op).unwrap();
                let got = ga.cmp_gpu(&lhs_l, &gb, &rhs_l, op).unwrap().unwrap().to_cpu_any().unwrap();
                close(&format!("{dtype:?} {op:?}"), &got, &want, 0.0);
            }
            // integer division must stay on the CPU path: it reports division by zero as an error
            if !float {
                assert!(ga.binary_gpu(&lhs_l, &gb, &rhs_l, BinaryOp::Div).unwrap().is_none());
            }
        }
    }

    #[test]
    fn select_cast_contiguous_and_index_select_match_the_cpu() {
        if !ready() {
            return;
        }
        let n = 997usize;
        let layout = Layout::contiguous(vec![n]);
        // where
        let cond = CpuStorage::Bool((0..n).map(|i| i % 3 != 0).collect());
        let a = sample(DType::F32, n);
        let b = a.unary_op(&layout, UnaryOp::Neg).unwrap();
        let want = CpuStorage::where_cond(&cond, &layout, &a, &layout, &b, &layout).unwrap();
        let (gc, ga, gb) = (CudaStorage::from_cpu_any(&cond, 0).unwrap(), CudaStorage::from_cpu_any(&a, 0).unwrap(), CudaStorage::from_cpu_any(&b, 0).unwrap());
        let got = CudaStorage::where_gpu(&gc, &layout, &ga, &layout, &gb, &layout).unwrap().unwrap().to_cpu_any().unwrap();
        close("where", &got, &want, 0.0);

        // every dtype pair of cast, edge values included (NaN, infinities, out-of-range)
        let all: Vec<DType> = FLOATS.into_iter().chain(INTS).chain([DType::Bool]).collect();
        for &src in &all {
            let cpu = sample(src, 311);
            let gpu = CudaStorage::from_cpu_any(&cpu, 0).unwrap();
            let l = Layout::contiguous(vec![311]);
            for &dst in &all {
                let want = cpu.to_dtype(&l, dst).unwrap();
                let got = gpu.cast_gpu(&l, dst).unwrap().unwrap().to_cpu_any().unwrap();
                close(&format!("cast {src:?} -> {dst:?}"), &got, &want, if dst == DType::BF16 || dst == DType::F16 { 2e-2 } else { 1e-6 });
            }
        }

        // contiguous copies of a transposed, a sliced and a flipped view
        let data = sample(DType::I32, 6 * 7 * 5);
        let gd = CudaStorage::from_cpu_any(&data, 0).unwrap();
        let base = Layout::contiguous(vec![6, 7, 5]);
        let views = [base.permute(&[2, 0, 1]).unwrap(), base.narrow(1, 2, 4).unwrap(), base.flip(&[0, 2]).unwrap()];
        for (i, v) in views.iter().enumerate() {
            let want = data.to_contiguous(v).unwrap();
            let got = gd.contiguous_gpu(v).unwrap().unwrap().to_cpu_any().unwrap();
            close(&format!("contiguous view {i}"), &got, &want, 0.0);
        }

        // index_select with repeated and negative indices, on every axis
        for (ax, dim) in [(0usize, 6i64), (1, 7), (2, 5)] {
            let idx: Vec<i64> = vec![3, -1, 0, 3, dim - 1];
            let want = data.index_select_vals(&base, ax, &idx).unwrap();
            let got = gd.index_select_gpu(&base, ax, &idx).unwrap().unwrap().to_cpu_any().unwrap();
            close(&format!("index_select axis {ax}"), &got, &want, 0.0);
        }
        assert!(gd.index_select_gpu(&base, 0, &[6]).is_err());
    }

    /// Finite values only (no NaN / infinity), so products stay meaningful.
    fn plain(dtype: DType, n: usize, seed: f64) -> CpuStorage {
        let v: Vec<f64> = (0..n).map(|i| ((i as f64 + seed) * 0.37).sin() * 1.7 + 0.05 * ((i % 7) as f64 - 3.0)).collect();
        CpuStorage::from_slice(&v).unwrap().to_dtype(&Layout::contiguous(vec![n]), dtype).unwrap()
    }

    #[test]
    fn device_random_numbers_are_reproducible_uniform_and_normal() {
        if !ready() {
            return;
        }
        // Philox4x32-10 known answer (Random123 kat_vectors): counter 0 and key 0 give 0x6627e8d5 as the first word
        let first = CudaStorage::rand_gpu(0, DType::F32, 8, false, 0, 0.0, 1.0).unwrap().unwrap().to_cpu_any().unwrap();
        assert_eq!(values(&first)[0], f64::from(0x6627e8u32) / 16_777_216.0);
        let n = 400_000;
        let a = CudaStorage::rand_gpu(0, DType::F32, n, false, 7, -1.0, 3.0).unwrap().unwrap().to_cpu_any().unwrap();
        let b = CudaStorage::rand_gpu(0, DType::F32, n, false, 7, -1.0, 3.0).unwrap().unwrap().to_cpu_any().unwrap();
        let c = CudaStorage::rand_gpu(0, DType::F32, n, false, 8, -1.0, 3.0).unwrap().unwrap().to_cpu_any().unwrap();
        assert_eq!(values(&a), values(&b), "the same key must reproduce the stream");
        assert_ne!(values(&a), values(&c));
        let v = values(&a);
        let mean = v.iter().sum::<f64>() / n as f64;
        assert!((mean - 1.0).abs() < 0.01, "uniform mean {mean}");
        assert!(v.iter().all(|&x| (-1.0..3.0).contains(&x)));
        let mut buckets = [0usize; 20];
        v.iter().for_each(|&x| buckets[(((x + 1.0) / 4.0) * 20.0) as usize] += 1);
        let expect = n as f64 / 20.0;
        let chi2: f64 = buckets.iter().map(|&o| (o as f64 - expect).powi(2) / expect).sum();
        assert!(chi2 < 43.8, "uniformity chi-square {chi2} (19 dof, p = 0.001)");
        let g = values(&CudaStorage::rand_gpu(0, DType::F32, n, true, 9, 0.0, 0.0).unwrap().unwrap().to_cpu_any().unwrap());
        let (m, var) = (g.iter().sum::<f64>() / n as f64, g.iter().map(|x| x * x).sum::<f64>() / n as f64);
        let kurt = g.iter().map(|x| x.powi(4)).sum::<f64>() / n as f64;
        assert!(m.abs() < 0.01 && (var - 1.0).abs() < 0.02 && (kurt - 3.0).abs() < 0.1, "normal moments: mean {m} var {var} kurtosis {kurt}");
        // dropout mask: kept fraction and scale
        let mask = values(&CudaStorage::bernoulli_mask_gpu(0, DType::F32, n, 11, 0.8, 1.25).unwrap().unwrap().to_cpu_any().unwrap());
        let kept = mask.iter().filter(|&&x| x != 0.0).count() as f64 / n as f64;
        assert!((kept - 0.8).abs() < 0.005 && mask.iter().all(|&x| x == 0.0 || x == 1.25));
        // constants made on the device
        let z = CudaStorage::full_gpu(0, DType::F32, 1000, 0.0).unwrap().unwrap().to_cpu_any().unwrap();
        let t = CudaStorage::full_gpu(0, DType::I32, 1000, 7.0).unwrap().unwrap().to_cpu_any().unwrap();
        assert!(values(&z).iter().all(|&x| x == 0.0) && values(&t).iter().all(|&x| x == 7.0));
    }

    #[test]
    fn tf32_matmul_is_opt_in_and_stays_within_tf32_precision() {
        if !ready() {
            return;
        }
        let _serial = TF32_SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let (m, k, n) = (96usize, 200usize, 70usize);
        let (a, b) = (plain(DType::F32, m * k, 1.0), plain(DType::F32, k * n, 2.0));
        let (ga, gb) = (CudaStorage::from_cpu_any(&a, 0).unwrap(), CudaStorage::from_cpu_any(&b, 0).unwrap());
        let (la, lb) = (Layout::contiguous(vec![m, k]), Layout::contiguous(vec![k, n]));
        let (want, _) = a.matmul(&la, &b, &lb).unwrap();
        set_allow_tf32(false);
        let (exact, _) = ga.matmul_gpu(&la, &gb, &lb).unwrap().unwrap();
        close("f32 (tf32 off)", &exact.to_cpu_any().unwrap(), &want, 1e-4);
        set_allow_tf32(true);
        let (fast, _) = ga.matmul_gpu(&la, &gb, &lb).unwrap().unwrap();
        set_allow_tf32(false);
        let (g, w) = (values(&fast.to_cpu_any().unwrap()), values(&want));
        let scale = w.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let worst = g.iter().zip(&w).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        assert!(worst <= 4e-3 * scale, "tf32 error {worst} on values up to {scale}");
        assert!(worst > 1e-6 * scale, "the TF32 kernel should be visibly less precise than f32 (it was not used?)");
    }

    #[test]
    fn softmax_and_layer_norm_kernels_match_the_cpu() {
        if !ready() {
            return;
        }
        for dtype in [DType::F32, DType::F64, DType::F16] {
            let (rows, cols) = (37usize, 301usize);
            let l = Layout::contiguous(vec![rows, cols]);
            let mut cpu = plain(dtype, rows * cols, 3.0);
            let gpu = CudaStorage::from_cpu_any(&cpu, 0).unwrap();
            let tol = match dtype {
                DType::F64 => 1e-12,
                DType::F32 => 3e-6,
                _ => 5e-3,
            };
            // softmax / log-softmax against a straightforward f64 reference
            let vals = values(&cpu);
            for log in [false, true] {
                let (got, flagged) = gpu.softmax_gpu(&l, log, true).unwrap().unwrap();
                assert!(!flagged);
                let mut want = vec![0.0f64; rows * cols];
                for r in 0..rows {
                    let row = &vals[r * cols..(r + 1) * cols];
                    let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let s: f64 = row.iter().map(|x| (x - m).exp()).sum();
                    for c in 0..cols {
                        want[r * cols + c] = if log { (row[c] - m) - s.ln() } else { (row[c] - m).exp() / s };
                    }
                }
                let want = CpuStorage::from_slice(&want).unwrap().to_dtype(&Layout::contiguous(vec![rows * cols]), dtype).unwrap();
                close(&format!("{dtype:?} softmax log={log}"), &got.to_cpu_any().unwrap(), &want, tol);
            }
            // layer norm with and without affine parameters
            let w = plain(dtype, cols, 5.0);
            let b = plain(dtype, cols, 6.0);
            let (gw, gb) = (CudaStorage::from_cpu_any(&w, 0).unwrap(), CudaStorage::from_cpu_any(&b, 0).unwrap());
            for (use_w, use_b) in [(true, true), (true, false), (false, true), (false, false)] {
                let (y, xhat, rstd) = gpu.layer_norm_gpu(&l, use_w.then_some(&gw), use_b.then_some(&gb), 1e-5, true).unwrap().unwrap();
                let mut want = vec![0.0f64; rows * cols];
                let mut want_hat = vec![0.0f64; rows * cols];
                let (wv, bv) = (values(&w), values(&b));
                for r in 0..rows {
                    let row = &vals[r * cols..(r + 1) * cols];
                    let mean = row.iter().sum::<f64>() / cols as f64;
                    let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / cols as f64;
                    let rs = 1.0 / (var + 1e-5).sqrt();
                    for c in 0..cols {
                        let h = (row[c] - mean) * rs;
                        want_hat[r * cols + c] = h;
                        want[r * cols + c] = h * if use_w { wv[c] } else { 1.0 } + if use_b { bv[c] } else { 0.0 };
                    }
                }
                let to = |v: Vec<f64>| CpuStorage::from_slice(&v).unwrap().to_dtype(&Layout::contiguous(vec![rows * cols]), dtype).unwrap();
                close(&format!("{dtype:?} layer_norm w={use_w} b={use_b}"), &y.to_cpu_any().unwrap(), &to(want), tol * 4.0);
                close(&format!("{dtype:?} xhat"), &xhat.unwrap().to_cpu_any().unwrap(), &to(want_hat), tol * 4.0);
                assert_eq!(rstd.unwrap().len, rows);
            }
            // +inf rows become one-hot, a NaN row stays NaN, and the finite-maximum flag reports them
            if dtype == DType::F32 {
                let mut v = values(&cpu);
                v[5] = f64::INFINITY;
                v[cols + 7] = f64::NAN;
                cpu = CpuStorage::from_slice(&v).unwrap().to_dtype(&Layout::contiguous(vec![rows * cols]), dtype).unwrap();
                let g = CudaStorage::from_cpu_any(&cpu, 0).unwrap();
                let (out, flagged) = g.softmax_gpu(&l, false, true).unwrap().unwrap();
                assert!(flagged);
                let o = values(&out.to_cpu_any().unwrap());
                assert_eq!(o[5], 1.0);
                assert_eq!(o[6], 0.0);
                assert!(o[cols..2 * cols].iter().all(|x| x.is_nan()));
            }
        }
    }

    #[test]
    fn matmul_kernels_match_the_cpu_for_shapes_strides_batches_and_types() {
        if !ready() {
            return;
        }
        let _serial = TF32_SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        // (lhs shape, rhs shape, transpose lhs?, transpose rhs?)
        let cases: [(&[usize], &[usize], bool, bool); 9] = [
            (&[37, 45], &[45, 29], false, false),
            (&[300, 257], &[257, 190], false, false),
            (&[130, 70], &[70, 65], false, false),
            (&[45, 37], &[45, 29], true, false),  // lhs is a transposed view
            (&[37, 45], &[29, 45], false, true),  // rhs is a transposed view
            (&[3, 1, 17, 20], &[1, 4, 20, 13], false, false), // broadcast batch dims
            (&[5, 64, 80], &[80, 72], false, false), // rhs without a batch dimension
            (&[1, 33], &[33, 1], false, false),
            (&[2, 3, 70, 66], &[2, 3, 66, 90], false, false),
        ];
        for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
            for (ls, rs, tl, tr) in cases {
                let (a, b) = (plain(dtype, ls.iter().product(), 1.0), plain(dtype, rs.iter().product(), 2.0));
                let (ga, gb) = (CudaStorage::from_cpu_any(&a, 0).unwrap(), CudaStorage::from_cpu_any(&b, 0).unwrap());
                let mk = |shape: &[usize], t: bool| {
                    let l = Layout::contiguous(shape.to_vec());
                    if t { l.transpose(-1, -2).unwrap() } else { l }
                };
                let (la, lb) = (mk(ls, tl), mk(rs, tr));
                let (want, wshape) = a.matmul(&la, &b, &lb).unwrap();
                let (got, gshape) = ga.matmul_gpu(&la, &gb, &lb).unwrap().unwrap();
                assert_eq!(gshape, wshape, "{dtype:?} {ls:?} x {rs:?}: shape");
                let tol = match dtype {
                    DType::F64 => 1e-10,
                    DType::F32 => 2e-4,
                    DType::F16 => 2e-2,
                    _ => 8e-2,
                };
                close(&format!("{dtype:?} {ls:?} x {rs:?} (t {tl} {tr})"), &got.to_cpu_any().unwrap(), &want, tol);
            }
        }
    }

    #[test]
    fn reductions_match_the_cpu_over_every_axis_set_and_op() {
        if !ready() {
            return;
        }
        use ReduceOp::*;
        // shapes chosen to hit: a single huge row (split reduction), a middle axis, a leading axis, a transposed view
        let cases: [(&[usize], &[&[usize]]); 4] = [
            (&[3, 5, 7], &[&[0], &[1], &[2], &[0, 1], &[1, 2], &[0, 1, 2], &[0, 2]]),
            (&[50_000], &[&[0]]),
            (&[200_000, 3], &[&[0], &[1], &[0, 1]]),
            (&[4, 33, 600], &[&[1], &[2], &[1, 2]]),
        ];
        for dtype in [DType::F32, DType::F64, DType::F16, DType::I64, DType::I32] {
            for (shape, axes_list) in cases {
                let n: usize = shape.iter().product();
                let cpu = sample(dtype, n);
                let gpu = CudaStorage::from_cpu_any(&cpu, 0).unwrap();
                let layout = Layout::contiguous(shape.to_vec());
                for axes in axes_list {
                    let ops: &[ReduceOp] = if matches!(dtype, DType::I64) {
                        &[Sum, Max, Min, Prod, ArgMax, ArgMin]
                    } else if matches!(dtype, DType::I32) {
                        &[Max, Min, ArgMax, ArgMin]
                    } else {
                        &[Sum, Mean, Max, Min, Prod, ArgMax, ArgMin]
                    };
                    for &op in ops {
                        if matches!(op, ArgMax | ArgMin) && axes.len() != 1 {
                            continue;
                        }
                        let want = cpu.reduce_op(&layout, axes, op).unwrap();
                        let got = gpu.reduce_gpu(&layout, axes, op).unwrap().unwrap().to_cpu_any().unwrap();
                        // sums of long rows differ in the last bits (tree vs sequential order); products overflow to inf
                        // identically only if the order matches, so they get a wider tolerance
                        let tol = match (op, dtype) {
                            (Sum | Mean, DType::F16) => 5e-2,
                            (Sum | Mean, DType::F32) => 2e-4,
                            (Prod, _) => 1e-3,
                            (_, DType::F64) => 1e-10,
                            _ => 0.0,
                        };
                        close(&format!("{dtype:?} {op:?} {shape:?} axes {axes:?}"), &got, &want, tol);
                    }
                }
            }
        }
        // a transposed view reduced over its first axis goes through the permute-and-copy path
        let cpu = sample(DType::F32, 40 * 30);
        let gpu = CudaStorage::from_cpu_any(&cpu, 0).unwrap();
        let view = Layout::contiguous(vec![40, 30]).transpose(0, 1).unwrap();
        for op in [Sum, Max, ArgMax] {
            let want = cpu.reduce_op(&view, &[0], op).unwrap();
            let got = gpu.reduce_gpu(&view, &[0], op).unwrap().unwrap().to_cpu_any().unwrap();
            close(&format!("view {op:?}"), &got, &want, 1e-4);
        }
    }
}
