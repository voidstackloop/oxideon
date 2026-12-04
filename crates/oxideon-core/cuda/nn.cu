// Row-wise neural-network kernels over a contiguous [rows, cols] tensor: softmax / log-softmax (forward and backward),
// layer norm and RMS norm (forward; the backward pass is composed from tensor operations on the saved statistics, which keeps
// higher-order gradients exact). One block per row; one module per float type (16-bit types compute in f32).
#include "common.cuh"

#if IS_FLOAT

// ---- block reductions over C ---------------------------------------------------------------------------------------------------
__device__ __forceinline__ C wsum(C v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ C wmax_nan(C v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = nan_max(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// `sc` holds 32 values of C. Every thread receives the block total.
__device__ __forceinline__ C bsum(C v, C* sc) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = wsum(v);
    __syncthreads();
    if (lane == 0) sc[wid] = v;
    __syncthreads();
    v = lane < ((blockDim.x + 31) >> 5) ? sc[lane] : (C)0;
    return wsum(v);
}
__device__ __forceinline__ C bmax_nan(C v, C* sc) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = wmax_nan(v);
    __syncthreads();
    if (lane == 0) sc[wid] = v;
    __syncthreads();
    v = lane < ((blockDim.x + 31) >> 5) ? sc[lane] : (C)(-__int_as_float(0x7f800000));
    return wmax_nan(v);
}

// ---- softmax ---------------------------------------------------------------------------------------------------------------------
// log == 0: y = softmax(x); log == 1: y = log_softmax(x). A NaN anywhere in a row gives a NaN row (the row maximum propagates
// it). A row whose maximum is +inf becomes the one-hot (uniform) distribution over its +inf entries, like the CPU backend.
// When `flag` is non-null, bit 0 is set for every row whose maximum is not finite: callers that need gradients take the
// composed (zero-gradient) path for those rows.
extern "C" __global__ void softmax_fwd(const T* x, T* y, u64 rows, u64 cols, int log, int* flag) {
    __shared__ C sc[32];
    const u64 row = blockIdx.x;
    if (row >= rows) return;
    const T* px = x + row * cols;
    T* py = y + row * cols;
    const C inf = (C)__int_as_float(0x7f800000);
    C m = -inf;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) m = nan_max(m, ld(px[i]));
    m = bmax_nan(m, sc);
    if (threadIdx.x == 0 && flag && (m - m != (C)0)) atomicOr(flag, 1);
    if (m == inf) {
        C cnt = (C)0;
        for (u64 i = threadIdx.x; i < cols; i += blockDim.x) cnt += ld(px[i]) == inf ? (C)1 : (C)0;
        cnt = bsum(cnt, sc);
        for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
            const bool hit = ld(px[i]) == inf;
            py[i] = st(log ? (hit ? -m_log(cnt) : -inf) : (hit ? (C)1 / cnt : (C)0));
        }
        return;
    }
    C s = (C)0;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) s += m_exp(ld(px[i]) - m);
    s = bsum(s, sc);
    if (log) {
        const C ls = m_log(s);
        for (u64 i = threadIdx.x; i < cols; i += blockDim.x) py[i] = st((ld(px[i]) - m) - ls);
    } else {
        const C inv = (C)1 / s;
        for (u64 i = threadIdx.x; i < cols; i += blockDim.x) py[i] = st(m_exp(ld(px[i]) - m) * inv);
    }
}

// softmax:      gx = y * (gy - sum(gy * y))
// log_softmax:  gx = gy - exp(y) * sum(gy)
extern "C" __global__ void softmax_bwd(const T* y, const T* gy, T* gx, u64 rows, u64 cols, int log) {
    __shared__ C sc[32];
    const u64 row = blockIdx.x;
    if (row >= rows) return;
    const T* py = y + row * cols;
    const T* pg = gy + row * cols;
    T* po = gx + row * cols;
    C s = (C)0;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) s += log ? ld(pg[i]) : ld(pg[i]) * ld(py[i]);
    s = bsum(s, sc);
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
        const C g = ld(pg[i]), yv = ld(py[i]);
        po[i] = st(log ? g - m_exp(yv) * s : yv * (g - s));
    }
}

// ---- layer norm / RMS norm ------------------------------------------------------------------------------------------------------
// y = (x - mean) * rstd * w + b over each row. `w` / `b` may be null. When `xhat` is non-null it receives the normalized values
// (before the affine transform) and `rstd` the per-row reciprocal standard deviation, both needed by the backward pass.
extern "C" __global__ void layernorm_fwd(const T* x, const T* w, const T* b, T* y, T* xhat, C* rstd_out, u64 rows, u64 cols, double eps) {
    __shared__ C sc[32];
    const u64 row = blockIdx.x;
    if (row >= rows) return;
    const T* px = x + row * cols;
    C s = (C)0;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) s += ld(px[i]);
    const C mean = bsum(s, sc) / (C)cols;
    C v = (C)0;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
        const C d = ld(px[i]) - mean;
        v += d * d;
    }
    const C var = bsum(v, sc) / (C)cols;
    const C rstd = (C)1 / m_sqrt(var + (C)eps);
    if (threadIdx.x == 0 && rstd_out) rstd_out[row] = rstd;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
        const C h = (ld(px[i]) - mean) * rstd;
        if (xhat) xhat[row * cols + i] = st(h);
        C o = h;
        if (w) o *= ld(w[i]);
        if (b) o += ld(b[i]);
        y[row * cols + i] = st(o);
    }
}

// LayerNorm input gradient, one block per row: dx = rstd * (gy - mean(gy) - xhat * mean(gy * xhat)) with gy = g * w
// (w may be null). Replaces ~15 element-wise / reduction launches of the composed backward.
extern "C" __global__ void layernorm_bwd_dx(const T* g, const T* xhat, const T* rstd, const T* w, T* dx, u64 rows, u64 cols) {
    __shared__ C sc[32];
    const u64 row = blockIdx.x;
    if (row >= rows) return;
    const T* pg = g + row * cols;
    const T* ph = xhat + row * cols;
    C s1 = (C)0, s2 = (C)0;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
        const C gy = w ? ld(pg[i]) * ld(w[i]) : ld(pg[i]);
        s1 += gy;
        s2 += gy * ld(ph[i]);
    }
    const C a = bsum(s1, sc) / (C)cols;
    const C b = bsum(s2, sc) / (C)cols;
    const C r = ld(rstd[row]);
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
        const C gy = w ? ld(pg[i]) * ld(w[i]) : ld(pg[i]);
        dx[row * cols + i] = st((gy - a - ld(ph[i]) * b) * r);
    }
}

// Average pooling over precomputed windows (`mean_by_windows` in conv_ext.rs): output o of every plane sums the plane
// elements flat[starts[o] .. starts[o + 1]] in f64 and scales by inv[o], like the CPU loop.
extern "C" __global__ void window_mean(const T* x, const u64* starts, const unsigned* flat, const double* inv, T* y, u64 planes, u64 plane_len, u64 n_out) {
    GRID_STRIDE_LOOP(i, planes * n_out) {
        const u64 p = i / n_out, o = i % n_out;
        const T* px = x + p * plane_len;
        double acc = 0.0;
        for (u64 k = starts[o]; k < starts[o + 1]; ++k) acc += (double)ld(px[flat[k]]);
        y[i] = st((C)(acc * inv[o]));
    }
}

// Max pooling over precomputed windows (`pool_by_windows` in conv_ext.rs): the plane offset of each window's maximum.
// Like the CPU scan, the first of equal maxima wins and a NaN replaces the best (so the last NaN wins).
extern "C" __global__ void window_argmax(const T* x, const u64* starts, const unsigned* flat, i64* idx, u64 planes, u64 plane_len, u64 n_out) {
    GRID_STRIDE_LOOP(i, planes * n_out) {
        const u64 p = i / n_out, o = i % n_out;
        const T* px = x + p * plane_len;
        unsigned at = flat[starts[o]];
        C best = ld(px[at]);
        for (u64 k = starts[o] + 1; k < starts[o + 1]; ++k) {
            const C v = ld(px[flat[k]]);
            if (v > best || v != v) {
                best = v;
                at = flat[k];
            }
        }
        idx[i] = (i64)at;
    }
}

// grid_sample (bilinear, zeros padding) in double like the CPU loop in vision_ops.rs: the same corner order and
// weights, and a corner outside the input (a NaN or infinite coordinate included) contributes nothing.
__device__ __forceinline__ double gs_unnorm(double c, u64 size, int align, double* scale) {
    if (align) {
        if (size <= 1) { *scale = 0.0; return 0.0; }
        const double s = (double)(size - 1);
        *scale = 0.5 * s;
        return ((c + 1.0) * 0.5) * s;
    }
    const double s = (double)size;
    *scale = 0.5 * s;
    return ((c + 1.0) * s - 1.0) * 0.5;
}
__device__ __forceinline__ bool gs_in(double y, double x, u64 h, u64 w) { return y >= 0.0 && y < (double)h && x >= 0.0 && x < (double)w; }
__device__ __forceinline__ u64 gs_at(double y, double x, u64 w) { return (u64)y * w + (u64)x; }

extern "C" __global__ void grid_sample_fwd(const T* x, const T* grid, T* out, u64 n, u64 c, u64 h, u64 w, u64 ho, u64 wo, int align) {
    GRID_STRIDE_LOOP(i, n * c * ho * wo) {
        const u64 pix = i % (ho * wo), ch = (i / (ho * wo)) % c, b = i / (ho * wo * c);
        const u64 g = (b * ho * wo + pix) * 2;
        double sx, sy;
        const double ix = gs_unnorm((double)ld(grid[g]), w, align, &sx), iy = gs_unnorm((double)ld(grid[g + 1]), h, align, &sy);
        const double x0 = floor(ix), y0 = floor(iy), x1 = x0 + 1.0, y1 = y0 + 1.0;
        const T* p = x + (b * c + ch) * h * w;
        double v = 0.0;
        if (gs_in(y0, x0, h, w)) v += (double)ld(p[gs_at(y0, x0, w)]) * ((x1 - ix) * (y1 - iy));
        if (gs_in(y0, x1, h, w)) v += (double)ld(p[gs_at(y0, x1, w)]) * ((ix - x0) * (y1 - iy));
        if (gs_in(y1, x0, h, w)) v += (double)ld(p[gs_at(y1, x0, w)]) * ((x1 - ix) * (iy - y0));
        if (gs_in(y1, x1, h, w)) v += (double)ld(p[gs_at(y1, x1, w)]) * ((ix - x0) * (iy - y0));
        out[i] = st((C)v);
    }
}

// grid gradient: a thread per output pixel walking the channels in the CPU's order
extern "C" __global__ void grid_sample_bwd_grid(const T* x, const T* grid, const T* go, T* gg, u64 n, u64 c, u64 h, u64 w, u64 ho, u64 wo, int align) {
    GRID_STRIDE_LOOP(i, n * ho * wo) {
        const u64 b = i / (ho * wo), pix = i % (ho * wo);
        double sx, sy;
        const double ix = gs_unnorm((double)ld(grid[2 * i]), w, align, &sx), iy = gs_unnorm((double)ld(grid[2 * i + 1]), h, align, &sy);
        const double x0 = floor(ix), y0 = floor(iy), x1 = x0 + 1.0, y1 = y0 + 1.0;
        double dix = 0.0, diy = 0.0;
        for (u64 ch = 0; ch < c; ++ch) {
            const double g = (double)ld(go[(b * c + ch) * ho * wo + pix]);
            const T* p = x + (b * c + ch) * h * w;
            if (gs_in(y0, x0, h, w)) { const double v = (double)ld(p[gs_at(y0, x0, w)]); dix -= g * v * (y1 - iy); diy -= g * v * (x1 - ix); }
            if (gs_in(y0, x1, h, w)) { const double v = (double)ld(p[gs_at(y0, x1, w)]); dix += g * v * (y1 - iy); diy -= g * v * (ix - x0); }
            if (gs_in(y1, x0, h, w)) { const double v = (double)ld(p[gs_at(y1, x0, w)]); dix -= g * v * (iy - y0); diy += g * v * (x1 - ix); }
            if (gs_in(y1, x1, h, w)) { const double v = (double)ld(p[gs_at(y1, x1, w)]); dix += g * v * (iy - y0); diy += g * v * (ix - x0); }
        }
        gg[2 * i] = st((C)(dix * sx));
        gg[2 * i + 1] = st((C)(diy * sy));
    }
}

// input gradient: a thread per output element adding its four weighted corners into a zeroed double buffer
extern "C" __global__ void grid_sample_bwd_input(const T* grid, const T* go, double* gin, u64 n, u64 c, u64 h, u64 w, u64 ho, u64 wo, int align) {
    GRID_STRIDE_LOOP(i, n * c * ho * wo) {
        const u64 pix = i % (ho * wo), ch = (i / (ho * wo)) % c, b = i / (ho * wo * c);
        const u64 g = (b * ho * wo + pix) * 2;
        double sx, sy;
        const double ix = gs_unnorm((double)ld(grid[g]), w, align, &sx), iy = gs_unnorm((double)ld(grid[g + 1]), h, align, &sy);
        const double x0 = floor(ix), y0 = floor(iy), x1 = x0 + 1.0, y1 = y0 + 1.0;
        const double gv = (double)ld(go[i]);
        double* p = gin + (b * c + ch) * h * w;
        if (gs_in(y0, x0, h, w)) atomicAdd(&p[gs_at(y0, x0, w)], gv * ((x1 - ix) * (y1 - iy)));
        if (gs_in(y0, x1, h, w)) atomicAdd(&p[gs_at(y0, x1, w)], gv * ((ix - x0) * (y1 - iy)));
        if (gs_in(y1, x0, h, w)) atomicAdd(&p[gs_at(y1, x0, w)], gv * ((x1 - ix) * (iy - y0)));
        if (gs_in(y1, x1, h, w)) atomicAdd(&p[gs_at(y1, x1, w)], gv * ((ix - x0) * (iy - y0)));
    }
}

// grid_sample with any mode (0 bilinear, 1 nearest, 2 bicubic, A = -0.75) and padding (0 zeros, 1 border,
// 2 reflection), following the tensor-op path in functional.py (`_grid_sample_tensor`) in double: every tap gathers at
// its clamped index and is scaled by weight * valid, so a NaN coordinate gives NaN as there. Each tap carries the
// derivative of that scale with respect to the unnormalised coordinates (ix, iy).
struct GsTap { u64 at; double wt, dx, dy; };

__device__ __forceinline__ i64 gs2_toi(double v) {  // numpy's astype(int64): truncation, NaN / out of range -> INT64_MIN
    return (v >= -9223372036854775808.0 && v < 9223372036854775808.0) ? (i64)v : (i64)0x8000000000000000ll;
}
__device__ __forceinline__ double gs2_reflect(double v, double tl, double th, double* slope) {
    if (tl == th) { *slope = 0.0; return 0.0; }
    const double lo = tl / 2.0, span = (th - tl) / 2.0, d = v - lo, a = fabs(d);
    const double extra = fmod(a, span);
    const bool even = fmod(floor(a / span), 2.0) == 0.0;
    *slope = (d < 0.0 ? -1.0 : 1.0) * (even ? 1.0 : -1.0);
    return even ? extra + lo : span - extra + lo;
}
__device__ __forceinline__ double gs2_pad(double v, u64 size, int pad, int align, double* slope) {
    *slope = 1.0;
    if (pad == 0) return v;
    if (pad == 2) v = align ? gs2_reflect(v, 0.0, 2.0 * ((double)size - 1.0), slope) : gs2_reflect(v, -1.0, 2.0 * (double)size - 1.0, slope);
    const double hi = (double)size - 1.0;
    *slope *= (v > 0.0 && v < hi) ? 1.0 : 0.0;
    return v < 0.0 ? 0.0 : (v > hi ? hi : v);
}
__device__ __forceinline__ double gs2_unnorm(double g, u64 size, int align, double* scale) {
    if (align) { *scale = ((double)size - 1.0) / 2.0; return (g + 1.0) * *scale; }
    *scale = (double)size / 2.0;
    return ((g + 1.0) * (double)size - 1.0) / 2.0;
}
__device__ __forceinline__ GsTap gs2_tap(i64 xi, i64 yi, u64 h, u64 w, double wt, double dx, double dy) {
    const double ok = (xi >= 0 && xi < (i64)w && yi >= 0 && yi < (i64)h) ? 1.0 : 0.0;
    const u64 cx = xi < 0 ? 0 : (xi > (i64)w - 1 ? w - 1 : (u64)xi), cy = yi < 0 ? 0 : (yi > (i64)h - 1 ? h - 1 : (u64)yi);
    GsTap t;
    t.at = cy * w + cx;
    t.wt = wt * ok;
    t.dx = dx * ok;
    t.dy = dy * ok;
    return t;
}
__device__ __forceinline__ double gs2_near(double t) { return ((t * (-0.75 + 2.0) - (-0.75 + 3.0)) * t * t) + 1.0; }
__device__ __forceinline__ double gs2_far(double t) { const double a = -0.75; return ((t * a - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a; }
__device__ __forceinline__ double gs2_dnear(double t) { return 3.0 * (-0.75 + 2.0) * t * t - 2.0 * (-0.75 + 3.0) * t; }
__device__ __forceinline__ double gs2_dfar(double t) { const double a = -0.75; return 3.0 * a * t * t - 10.0 * a * t + 8.0 * a; }

__device__ int gs2_taps(double ix, double iy, u64 h, u64 w, int mode, int pad, int align, GsTap* t) {
    if (mode == 2) {
        const double x0 = floor(ix), y0 = floor(iy), tx = ix - x0, ty = iy - y0;
        const double cx[4] = {gs2_far(tx + 1.0), gs2_near(tx), gs2_near(1.0 - tx), gs2_far(2.0 - tx)};
        const double cy[4] = {gs2_far(ty + 1.0), gs2_near(ty), gs2_near(1.0 - ty), gs2_far(2.0 - ty)};
        const double dcx[4] = {gs2_dfar(tx + 1.0), gs2_dnear(tx), -gs2_dnear(1.0 - tx), -gs2_dfar(2.0 - tx)};
        const double dcy[4] = {gs2_dfar(ty + 1.0), gs2_dnear(ty), -gs2_dnear(1.0 - ty), -gs2_dfar(2.0 - ty)};
        int k = 0;
        for (int j = 0; j < 4; ++j) {
            double s;
            const i64 yi = gs2_toi(gs2_pad(y0 - 1.0 + j, h, pad, align, &s));
            for (int i = 0; i < 4; ++i) {
                const i64 xi = gs2_toi(gs2_pad(x0 - 1.0 + i, w, pad, align, &s));
                t[k++] = gs2_tap(xi, yi, h, w, cx[i] * cy[j], dcx[i] * cy[j], cx[i] * dcy[j]);
            }
        }
        return 16;
    }
    double sx, sy;
    const double px = gs2_pad(ix, w, pad, align, &sx), py = gs2_pad(iy, h, pad, align, &sy);
    if (mode == 1) {
        t[0] = gs2_tap(gs2_toi(rint(px)), gs2_toi(rint(py)), h, w, 1.0, 0.0, 0.0);
        return 1;
    }
    const double x0 = floor(px), y0 = floor(py), tx = px - x0, ty = py - y0, ux = 1.0 - tx, uy = 1.0 - ty;
    const i64 xi = gs2_toi(x0), yi = gs2_toi(y0);
    // a clipped coordinate (slope 0) has no gradient, even where the weights are NaN
    t[0] = gs2_tap(xi, yi, h, w, ux * uy, sx == 0.0 ? 0.0 : -uy * sx, sy == 0.0 ? 0.0 : -ux * sy);
    t[1] = gs2_tap(xi + 1, yi, h, w, tx * uy, sx == 0.0 ? 0.0 : uy * sx, sy == 0.0 ? 0.0 : -tx * sy);
    t[2] = gs2_tap(xi, yi + 1, h, w, ux * ty, sx == 0.0 ? 0.0 : -ty * sx, sy == 0.0 ? 0.0 : ux * sy);
    t[3] = gs2_tap(xi + 1, yi + 1, h, w, tx * ty, sx == 0.0 ? 0.0 : ty * sx, sy == 0.0 ? 0.0 : tx * sy);
    return 4;
}

extern "C" __global__ void grid_sample2_fwd(const T* x, const T* grid, T* out, u64 n, u64 c, u64 h, u64 w, u64 ho, u64 wo, int align, int mode, int pad) {
    GRID_STRIDE_LOOP(i, n * c * ho * wo) {
        const u64 pix = i % (ho * wo), ch = (i / (ho * wo)) % c, b = i / (ho * wo * c);
        const u64 g = (b * ho * wo + pix) * 2;
        double sx, sy;
        const double ix = gs2_unnorm((double)ld(grid[g]), w, align, &sx), iy = gs2_unnorm((double)ld(grid[g + 1]), h, align, &sy);
        GsTap t[16];
        const int k = gs2_taps(ix, iy, h, w, mode, pad, align, t);
        const T* p = x + (b * c + ch) * h * w;
        double v = 0.0;
        for (int q = 0; q < k; ++q) v += (double)ld(p[t[q].at]) * t[q].wt;
        out[i] = st((C)v);
    }
}

extern "C" __global__ void grid_sample2_bwd_grid(const T* x, const T* grid, const T* go, T* gg, u64 n, u64 c, u64 h, u64 w, u64 ho, u64 wo, int align, int mode, int pad) {
    GRID_STRIDE_LOOP(i, n * ho * wo) {
        const u64 b = i / (ho * wo), pix = i % (ho * wo);
        double sx, sy;
        const double ix = gs2_unnorm((double)ld(grid[2 * i]), w, align, &sx), iy = gs2_unnorm((double)ld(grid[2 * i + 1]), h, align, &sy);
        GsTap t[16];
        const int k = gs2_taps(ix, iy, h, w, mode, pad, align, t);
        double dix = 0.0, diy = 0.0;
        if (mode != 1) {
            for (u64 ch = 0; ch < c; ++ch) {
                const double gv = (double)ld(go[(b * c + ch) * ho * wo + pix]);
                const T* p = x + (b * c + ch) * h * w;
                for (int q = 0; q < k; ++q) {
                    const double v = gv * (double)ld(p[t[q].at]);
                    dix += v * t[q].dx;
                    diy += v * t[q].dy;
                }
            }
        }
        gg[2 * i] = st((C)(dix * sx));
        gg[2 * i + 1] = st((C)(diy * sy));
    }
}

extern "C" __global__ void grid_sample2_bwd_input(const T* grid, const T* go, double* gin, u64 n, u64 c, u64 h, u64 w, u64 ho, u64 wo, int align, int mode, int pad) {
    GRID_STRIDE_LOOP(i, n * c * ho * wo) {
        const u64 pix = i % (ho * wo), ch = (i / (ho * wo)) % c, b = i / (ho * wo * c);
        const u64 g = (b * ho * wo + pix) * 2;
        double sx, sy;
        const double ix = gs2_unnorm((double)ld(grid[g]), w, align, &sx), iy = gs2_unnorm((double)ld(grid[g + 1]), h, align, &sy);
        GsTap t[16];
        const int k = gs2_taps(ix, iy, h, w, mode, pad, align, t);
        const double gv = (double)ld(go[i]);
        double* p = gin + (b * c + ch) * h * w;
        for (int q = 0; q < k; ++q) atomicAdd(&p[t[q].at], gv * t[q].wt);
    }
}

// Its backward through the reverse index (input element e of a plane receives g[o] * inv[o] from every window o in
// routs[rstarts[e] .. rstarts[e + 1]]): a gather per input element, so no atomics and any float dtype.
extern "C" __global__ void window_mean_bwd(const T* g, const u64* rstarts, const unsigned* routs, const double* inv, T* dx, u64 planes, u64 plane_len, u64 n_out) {
    GRID_STRIDE_LOOP(i, planes * plane_len) {
        const u64 p = i / plane_len, e = i % plane_len;
        const T* pg = g + p * n_out;
        double acc = 0.0;
        for (u64 k = rstarts[e]; k < rstarts[e + 1]; ++k) acc += (double)ld(pg[routs[k]]) * inv[routs[k]];
        dx[i] = st((C)acc);
    }
}

// y = x * rstd * w with rstd = 1 / sqrt(mean(x^2) + eps)
extern "C" __global__ void rmsnorm_fwd(const T* x, const T* w, T* y, C* rstd_out, u64 rows, u64 cols, double eps) {
    __shared__ C sc[32];
    const u64 row = blockIdx.x;
    if (row >= rows) return;
    const T* px = x + row * cols;
    C s = (C)0;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
        const C v = ld(px[i]);
        s += v * v;
    }
    const C rstd = (C)1 / m_sqrt(bsum(s, sc) / (C)cols + (C)eps);
    if (threadIdx.x == 0 && rstd_out) rstd_out[row] = rstd;
    for (u64 i = threadIdx.x; i < cols; i += blockDim.x) {
        C o = ld(px[i]) * rstd;
        if (w) o *= ld(w[i]);
        y[row * cols + i] = st(o);
    }
}

#endif  // IS_FLOAT
