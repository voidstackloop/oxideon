// Reductions over one block of axes of a contiguous tensor viewed as [outer, red, inner]. One module per element type.
//
// op codes: 0 sum, 1 mean (sum scaled by `scale`), 2 max, 3 min, 4 prod, 5 argmax, 6 argmin.
// Max / min propagate NaN (like torch.max); argmax / argmin pick the first extremal index and treat NaN as the extreme
// (the first NaN wins), exactly as the CPU backend does. Sums add in a tree, so the last bits can differ from the CPU's
// summation order. A long reduction is split over `splits` blocks per row: each writes a partial result and a second launch
// reduces the partials (the host drives that; see cuda_nn.rs).
#include "common.cuh"

#if IS_FLOAT
#define HAS_ARITH 1
#define LOWEST ((C)(-__int_as_float(0x7f800000)))
#define HIGHEST ((C)__int_as_float(0x7f800000))
#elif DTYPE == DT_I64
#define HAS_ARITH 1
#define LOWEST ((C)(-9223372036854775807ll - 1))
#define HIGHEST ((C)9223372036854775807ll)
#elif IS_SIGNED
#define LOWEST ((C)(-9223372036854775807ll - 1))
#define HIGHEST ((C)9223372036854775807ll)
#else
#define LOWEST ((C)0)
#define HIGHEST ((C)0xffffffffffffffffull)
#endif

__device__ __forceinline__ C identity_of(int op) {
    switch (op) {
        case 0: case 1: return (C)0;
        case 4: return (C)1;
        case 2: return LOWEST;
        default: return HIGHEST;
    }
}

__device__ __forceinline__ C combine(C a, C b, int op) {
    switch (op) {
        case 0: case 1: return a + b;
        case 4: return a * b;
        case 2: return nan_max(a, b);
        default: return nan_min(a, b);
    }
}

// ---- reduction along a contiguous trailing run (inner == 1): block per (row, split) ------------------------------------
// x: [outer, red]; out: [outer, splits]. Dynamic shared memory: blockDim.x * sizeof(C).
#if defined(HAS_ARITH) || (DTYPE != DT_BOOL)
extern "C" __global__ void reduce_rows(const T* x, T* out, u64 outer, u64 red, u64 chunk, int op, double scale) {
    extern __shared__ unsigned char smem_raw[];
    C* sm = (C*)smem_raw;
    const u64 row = blockIdx.x, sp = blockIdx.y, splits = gridDim.y;
    if (row >= outer) return;
    const u64 begin = sp * chunk;
    u64 end = begin + chunk;
    if (end > red) end = red;
    const T* p = x + row * red;
    C acc = identity_of(op);
    for (u64 i = begin + threadIdx.x; i < end; i += blockDim.x) acc = combine(acc, ld(p[i]), op);
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = combine(sm[threadIdx.x], sm[threadIdx.x + s], op);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        C r = sm[0];
        if (op == 1) r = r * (C)scale;
        out[row * splits + sp] = st(r);
    }
}

// ---- reduction over a middle / leading axis (inner > 1): 32 x 8 thread tiles ----------------------------------------------
// x: [outer, red, inner]; out: [outer, splits, inner]. grid = (ceil(inner / 32), outer, splits).
extern "C" __global__ void reduce_cols(const T* x, T* out, u64 outer, u64 red, u64 inner, u64 chunk, int op, double scale) {
    __shared__ C sm[8][33];
    const u64 o = blockIdx.y, sp = blockIdx.z, splits = gridDim.z;
    const u64 j = (u64)blockIdx.x * 32 + threadIdx.x;
    const u64 begin = sp * chunk;
    u64 end = begin + chunk;
    if (end > red) end = red;
    C acc = identity_of(op);
    if (j < inner) {
        const T* p = x + (o * red) * inner + j;
        for (u64 r = begin + threadIdx.y; r < end; r += 8) acc = combine(acc, ld(p[r * inner]), op);
    }
    sm[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && j < inner) {
        C r = sm[0][threadIdx.x];
#pragma unroll
        for (int k = 1; k < 8; ++k) r = combine(r, sm[k][threadIdx.x], op);
        if (op == 1) r = r * (C)scale;
        out[(o * splits + sp) * inner + j] = st(r);
    }
}
#endif

// ---- argmax / argmin ------------------------------------------------------------------------------------------------------------
struct VI {
    C v;
    u64 i;
};

// a wins over b when it is strictly more extreme, a NaN beats a number, and ties keep the smaller index
__device__ __forceinline__ VI arg_combine(VI a, VI b, bool is_max) {
    const bool an = a.v != a.v, bn = b.v != b.v;
    bool a_better = is_max ? (a.v > b.v) : (a.v < b.v);
    bool b_better = is_max ? (b.v > a.v) : (b.v < a.v);
    a_better = a_better || (an && !bn);
    b_better = b_better || (bn && !an);
    if (a_better) return a;
    if (b_better) return b;
    return a.i <= b.i ? a : b;
}

extern "C" __global__ void argreduce_rows(const T* x, i64* out, u64 outer, u64 red, int is_max) {
    extern __shared__ unsigned char smem_raw[];
    VI* sm = (VI*)smem_raw;
    const u64 row = blockIdx.x;
    if (row >= outer) return;
    const T* p = x + row * red;
    VI best;
    best.v = (C)0;
    best.i = 0xffffffffffffffffull;
    bool have = false;
    for (u64 i = threadIdx.x; i < red; i += blockDim.x) {
        VI cur;
        cur.v = ld(p[i]);
        cur.i = i;
        best = have ? arg_combine(best, cur, is_max != 0) : cur;
        have = true;
    }
    // threads that saw nothing carry index = max so they lose every tie, and a value that never beats anything
    if (!have) best.v = is_max ? LOWEST : HIGHEST;
    sm[threadIdx.x] = best;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = arg_combine(sm[threadIdx.x], sm[threadIdx.x + s], is_max != 0);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[row] = (i64)sm[0].i;
}

extern "C" __global__ void argreduce_cols(const T* x, i64* out, u64 outer, u64 red, u64 inner, int is_max) {
    const u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 o = blockIdx.y;
    if (j >= inner) return;
    const T* p = x + o * red * inner + j;
    VI best;
    best.v = ld(p[0]);
    best.i = 0;
    for (u64 r = 1; r < red; ++r) {
        VI cur;
        cur.v = ld(p[r * inner]);
        cur.i = r;
        best = arg_combine(best, cur, is_max != 0);
    }
    out[o * inner + j] = (i64)best.i;
}

// ---- cumulative sum / product ---------------------------------------------------------------------------------------------------
// Both accumulate in double for float types (the CPU backend widens to f64 as well) and in i64 for i64 tensors.
#if IS_FLOAT
typedef double ACC;
#else
typedef i64 ACC;
#endif

__device__ __forceinline__ ACC scan_step(ACC a, ACC b, int prod) { return prod ? a * b : a + b; }

// inner == 1: a block per (row, chunk of `chunk` elements). Each thread scans a contiguous piece, the piece totals are
// scanned in shared memory, then every thread rewrites its piece from its exclusive prefix. mode 0: one chunk per row.
// mode 1: only write each chunk's total to `carry`. mode 2: rescan each chunk starting from its exclusive carry (see
// `scan_carry`); long rows split into chunks fill the GPU (one block per row of a 4M-element row lost to the CPU).
// Dynamic shared memory: blockDim.x * sizeof(ACC).
extern "C" __global__ void scan_rows(const T* x, T* y, u64 outer, u64 n, int prod, u64 chunk, ACC* carry, int mode) {
    extern __shared__ unsigned char smem_raw[];
    ACC* sm = (ACC*)smem_raw;
    const u64 nch = (n + chunk - 1) / chunk;
    const u64 blk = blockIdx.x;
    const u64 row = blk / nch, c0 = (blk % nch) * chunk;
    if (row >= outer) return;
    const u64 c1 = c0 + chunk < n ? c0 + chunk : n;
    const T* px = x + row * n;
    T* py = y + row * n;
    const u64 per = (c1 - c0 + blockDim.x - 1) / blockDim.x;
    const u64 begin = c0 + (u64)threadIdx.x * per;
    const u64 end = begin + per < c1 ? begin + per : c1;
    ACC total = prod ? (ACC)1 : (ACC)0;
    for (u64 i = begin; i < end; ++i) total = scan_step(total, (ACC)ld(px[i]), prod);
    sm[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x == 0) {
        ACC run = mode == 2 ? carry[blk] : (prod ? (ACC)1 : (ACC)0);
        for (unsigned t = 0; t < blockDim.x; ++t) {
            const ACC v = sm[t];
            sm[t] = run;  // exclusive prefix of the piece totals
            run = scan_step(run, v, prod);
        }
        if (mode == 1) carry[blk] = run;
    }
    __syncthreads();
    if (mode == 1) return;
    ACC acc = sm[threadIdx.x];
    for (u64 i = begin; i < end; ++i) {
        acc = scan_step(acc, (ACC)ld(px[i]), prod);
        py[i] = st((C)acc);
    }
}

// chunk totals of each row -> exclusive carries (a thread per row)
extern "C" __global__ void scan_carry(ACC* carry, u64 outer, u64 nch, int prod) {
    GRID_STRIDE_LOOP(row, outer) {
        ACC run = prod ? (ACC)1 : (ACC)0;
        for (u64 c = 0; c < nch; ++c) {
            const ACC v = carry[row * nch + c];
            carry[row * nch + c] = run;
            run = scan_step(run, v, prod);
        }
    }
}

// inner > 1: thread per (outer, inner) position, walking the axis (neighbouring threads touch neighbouring elements)
extern "C" __global__ void scan_cols(const T* x, T* y, u64 outer, u64 n, u64 inner, int prod) {
    const u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 o = blockIdx.y;
    if (j >= inner) return;
    ACC acc = prod ? (ACC)1 : (ACC)0;
    for (u64 r = 0; r < n; ++r) {
        const u64 at = (o * n + r) * inner + j;
        acc = scan_step(acc, (ACC)ld(x[at]), prod);
        y[at] = st((C)acc);
    }
}

// cummax / cummin: thread per (outer, inner) column walking the axis, like the CPU scan. A value replaces the best when
// >= (<= for the minimum; ties move to the later index) or NaN, so once the best is NaN only a later NaN moves the index.
extern "C" __global__ void cumext(const T* x, T* y, i64* idx, u64 outer, u64 n, u64 inner, int is_max) {
    GRID_STRIDE_LOOP(c, outer * inner) {
        const u64 o = c / inner, j = c % inner;
        T bt = x[o * n * inner + j];
        ACC best = (ACC)ld(bt);
        i64 bk = 0;
        for (u64 r = 0; r < n; ++r) {
            const u64 at = (o * n + r) * inner + j;
            const T xt = x[at];
            const ACC v = (ACC)ld(xt);
            if ((is_max ? (v >= best) : (v <= best)) || v != v) {
                best = v;
                bt = xt;
                bk = (i64)r;
            }
            y[at] = bt;
            idx[at] = bk;
        }
    }
}

// inner == 1: a block per (row, chunk of `chunk` elements). The running extremum is a maximum over (NaN on top, then the
// value, or its negation for the minimum, then the index), which is associative, so each thread reduces a contiguous
// piece, thread 0 turns the piece results into exclusive prefixes in shared memory, and every thread rescans its piece
// from its prefix. mode 0: one chunk per row, no carries. mode 1: only write each chunk's result to (cv, ck). mode 2:
// rescan each chunk starting from its exclusive carry in (cv, ck) (see `cumext_carry`). Long rows split into chunks
// fill the GPU (a block per row of few long rows lost to the CPU). Dynamic shared memory: blockDim.x * 16 bytes. An
// index of -1 means "nothing before".
__device__ __forceinline__ bool cumext_take(ACC v, ACC best, int is_max) { return (is_max ? (v >= best) : (v <= best)) || v != v; }

extern "C" __global__ void cumext_rows(const T* x, T* y, i64* idx, u64 outer, u64 n, int is_max, u64 chunk, ACC* cv, i64* ck, int mode) {
    extern __shared__ unsigned char smem_raw[];
    ACC* sv = (ACC*)smem_raw;
    i64* sk = (i64*)(smem_raw + blockDim.x * sizeof(ACC));
    const u64 nch = (n + chunk - 1) / chunk;
    const u64 blk = blockIdx.x;
    const u64 row = blk / nch, c0 = (blk % nch) * chunk;
    if (row >= outer) return;
    const u64 c1 = c0 + chunk < n ? c0 + chunk : n;
    const T* px = x + row * n;
    const u64 per = (c1 - c0 + blockDim.x - 1) / blockDim.x;
    const u64 begin = c0 + (u64)threadIdx.x * per;
    const u64 end = begin + per < c1 ? begin + per : c1;
    ACC best = 0;
    i64 bk = -1;
    for (u64 i = begin; i < end; ++i) {
        const ACC v = (ACC)ld(px[i]);
        if (bk < 0 || cumext_take(v, best, is_max)) { best = v; bk = (i64)i; }
    }
    sv[threadIdx.x] = best;
    sk[threadIdx.x] = bk;
    __syncthreads();
    if (threadIdx.x == 0) {
        ACC rb = mode == 2 ? cv[blk] : (ACC)0;
        i64 rk = mode == 2 ? ck[blk] : -1;
        for (unsigned t = 0; t < blockDim.x; ++t) {
            const ACC v = sv[t];
            const i64 k = sk[t];
            sv[t] = rb;
            sk[t] = rk;
            if (k >= 0 && (rk < 0 || cumext_take(v, rb, is_max))) { rb = v; rk = k; }
        }
        if (mode == 1) { cv[blk] = rb; ck[blk] = rk; }
    }
    __syncthreads();
    if (mode == 1) return;
    T* py = y + row * n;
    i64* pi = idx + row * n;
    best = sv[threadIdx.x];
    bk = sk[threadIdx.x];
    for (u64 i = begin; i < end; ++i) {
        const ACC v = (ACC)ld(px[i]);
        if (bk < 0 || cumext_take(v, best, is_max)) { best = v; bk = (i64)i; }
        py[i] = px[bk];
        pi[i] = bk;
    }
}

// chunk results of each row -> exclusive carries (a thread per row; rows hold few chunks)
extern "C" __global__ void cumext_carry(ACC* cv, i64* ck, u64 outer, u64 nch, int is_max) {
    GRID_STRIDE_LOOP(row, outer) {
        ACC rb = 0;
        i64 rk = -1;
        for (u64 c = 0; c < nch; ++c) {
            const ACC v = cv[row * nch + c];
            const i64 k = ck[row * nch + c];
            cv[row * nch + c] = rb;
            ck[row * nch + c] = rk;
            if (k >= 0 && (rk < 0 || cumext_take(v, rb, is_max))) { rb = v; rk = k; }
        }
    }
}

// searchsorted: a thread per query, binary search in its sequence row (row = query / per_row), comparing in double for
// float types and in i64 for int64 like the CPU path; a NaN query gives n (NaN sorts last)
extern "C" __global__ void searchsorted(const T* seq, const T* q, i64* out, u64 total, u64 n, u64 per_row, int right) {
    GRID_STRIDE_LOOP(v, total) {
        const ACC val = (ACC)ld(q[v]);
        if (val != val) {
            out[v] = (i64)n;
            continue;
        }
        const T* row = seq + (v / per_row) * n;
        u64 lo = 0, hi = n;
        while (lo < hi) {
            const u64 mid = lo + (hi - lo) / 2;
            const ACC x = (ACC)ld(row[mid]);
            if (right ? (x <= val) : (x < val)) lo = mid + 1; else hi = mid;
        }
        out[v] = (i64)lo;
    }
}

// Flat positions of the true entries of a bool mask from its inclusive count `cs` (cs[i] = trues in [0, i]): true entry
// i goes to out[cs[i] - 1], so the positions come out sorted
extern "C" __global__ void mask_compact(const u8* m, const i64* cs, i64* out, u64 n) {
    GRID_STRIDE_LOOP(i, n) {
        if (m[i]) out[cs[i] - 1] = (i64)i;
    }
}

// nonzero rows: flat position pos[r] unravelled over `dims` (row-major), out is count x nd
extern "C" __global__ void unravel_positions(const i64* pos, const i64* dims, i64* out, u64 count, u64 nd) {
    GRID_STRIDE_LOOP(i, count * nd) {
        const u64 r = i / nd, d = i % nd;
        i64 p = pos[r];
        for (u64 k = nd; k-- > d + 1;) p /= dims[k];
        out[i] = p % dims[d];
    }
}

// cumprod backward, zero-safe like the CPU path: gx[k] = sum_{m>=k} go[m] * prod_{j<=m, j!=k} x[j]  (out = inclusive cumprod of x)
extern "C" __global__ void cumprod_bwd(const T* x, const T* out, const T* go, T* gx, u64 outer, u64 n, u64 inner) {
    const u64 total = outer * n * inner;
    GRID_STRIDE_LOOP(t, total) {
        const u64 j = t % inner, k = (t / inner) % n, o = t / (inner * n);
        const u64 base = o * n * inner + j;
        ACC prefix = k == 0 ? (ACC)1 : (ACC)ld(out[base + (k - 1) * inner]);
        ACC suffix = (ACC)1, sum = (ACC)0;
        for (u64 m = k; m < n; ++m) {
            if (m > k) suffix *= (ACC)ld(x[base + m * inner]);
            sum += (ACC)ld(go[base + m * inner]) * prefix * suffix;
        }
        gx[base + k * inner] = st((C)sum);
    }
}

// ---- top-k / sort ------------------------------------------------------------------------------------------------------------------
// Sorts the indices of each row by value with the CPU backend's order: a total order on the values (NaN largest, -0 before +0)
// and ties broken by the original index. One block sorts a chunk of up to SORT_N candidates with a bitonic network and keeps its
// best `k`; the host repeats the stage over the surviving candidates until one chunk is left, which writes the final i64
// indices. Only indices are sorted (keys are re-read from the row), so the stages need no value buffers.
#define SORT_N 4096

__device__ __forceinline__ u64 sort_key(C v) {
#if IS_FLOAT
    const u64 b = (u64)__double_as_longlong((double)v);
    return (b >> 63) ? ~b : (b | 0x8000000000000000ull);
#elif defined(IS_SIGNED) && IS_SIGNED
    return (u64)v ^ 0x8000000000000000ull;
#else
    return (u64)v;
#endif
}

__device__ __forceinline__ bool comes_first(u64 ka, u32 ia, u64 kb, u32 ib, bool largest) {
    if (ia == 0xffffffffu) return false;  // padding sorts last
    if (ib == 0xffffffffu) return true;
    if (ka != kb) return largest ? ka > kb : ka < kb;
    return ia < ib;
}

// `sn` (a power of two, at most SORT_N) is the size of the network: a stage whose chunks hold fewer candidates sorts only the
// next power of two above them, not the whole 4096 (a 1024-long row sorted 4096 slots, four times the work).
extern "C" __global__ void __launch_bounds__(1024) topk_stage(const T* x, const u32* cand_in, u32* cand_out, i64* final_out, u64 n, u64 count_in, u64 in_stride, u64 k, u64 out_stride, int largest, u32 sn) {
    extern __shared__ unsigned char smem_raw[];
    u64* keys = (u64*)smem_raw;
    u32* ids = (u32*)(keys + sn);
    const u64 row = blockIdx.y, chunk = blockIdx.x;
    const u64 base = chunk * SORT_N;
    for (u32 p = threadIdx.x; p < sn; p += 1024) {
        const u64 pos = base + p;
        if (pos < count_in) {
            const u32 id = cand_in ? cand_in[row * in_stride + pos] : (u32)pos;
            keys[p] = sort_key(ld(x[row * n + id]));
            ids[p] = id;
        } else {
            keys[p] = 0;
            ids[p] = 0xffffffffu;
        }
    }
    __syncthreads();
    for (u32 size = 2; size <= sn; size <<= 1) {
        for (u32 stride = size >> 1; stride > 0; stride >>= 1) {
            for (u32 i = threadIdx.x; i < sn / 2; i += 1024) {
                const u32 pos = ((i & ~(stride - 1)) << 1) | (i & (stride - 1));
                const u32 other = pos | stride;
                const bool up = (pos & size) == 0;
                const bool other_first = comes_first(keys[other], ids[other], keys[pos], ids[pos], largest != 0);
                const bool pos_first = comes_first(keys[pos], ids[pos], keys[other], ids[other], largest != 0);
                if (up ? other_first : pos_first) {
                    const u64 tk = keys[pos]; keys[pos] = keys[other]; keys[other] = tk;
                    const u32 ti = ids[pos]; ids[pos] = ids[other]; ids[other] = ti;
                }
            }
            __syncthreads();
        }
    }
    u64 valid = count_in - base;
    if (valid > SORT_N) valid = SORT_N;
    const u64 keep = k < valid ? k : valid;
    for (u64 r = threadIdx.x; r < keep; r += blockDim.x) {
        if (final_out) final_out[row * out_stride + r] = (i64)ids[r];
        else cand_out[row * out_stride + chunk * (k < SORT_N ? k : SORT_N) + r] = ids[r];
    }
}

// ---- variance --------------------------------------------------------------------------------------------------------------------
// Variance over the middle axis of an [outer, n, inner] tensor in double: the mean, then the squared deviations from it, divided
// by `denom` (n or n - 1; a zero denominator gives NaN). One launch instead of the mean, the difference, the square, the sum and
// the division. var_rows: a block per row (inner == 1); var_cols: a thread per column.
extern "C" __global__ void __launch_bounds__(256) var_rows(const T* x, T* y, u64 n, double denom, int cached) {
    extern __shared__ unsigned char smem_raw[];  // the row itself when `cached` (n * sizeof(T) bytes), read once from memory
    T* row = (T*)smem_raw;
    __shared__ double sm[256];
    const T* px = x + (u64)blockIdx.x * n;
    double s = 0.0;
    for (u64 i = threadIdx.x; i < n; i += 256) {
        const T v = px[i];
        if (cached) row[i] = v;
        s += (double)ld(v);
    }
    sm[threadIdx.x] = s;
    __syncthreads();
    for (unsigned off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sm[threadIdx.x] += sm[threadIdx.x + off];
        __syncthreads();
    }
    const double mean = sm[0] / (double)n;
    __syncthreads();
    double ss = 0.0;
    for (u64 i = threadIdx.x; i < n; i += 256) {
        const double d = (double)ld(cached ? row[i] : px[i]) - mean;
        ss += d * d;
    }
    sm[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sm[threadIdx.x] += sm[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[blockIdx.x] = st((C)(sm[0] / denom));
}

extern "C" __global__ void var_cols(const T* x, T* y, u64 outer, u64 n, u64 inner, double denom) {
    GRID_STRIDE_LOOP(c, outer * inner) {
        const u64 base = (c / inner) * n * inner + c % inner;
        double s = 0.0;
        for (u64 r = 0; r < n; ++r) s += (double)ld(x[base + r * inner]);
        const double mean = s / (double)n;
        double ss = 0.0;
        for (u64 r = 0; r < n; ++r) {
            const double d = (double)ld(x[base + r * inner]) - mean;
            ss += d * d;
        }
        y[c] = st((C)(ss / denom));
    }
}

// ---- small-k selection --------------------------------------------------------------------------------------------------------
// k <= 16: a block per row. Every thread keeps the best `k` of its strided elements in a sorted register-sized list (insertion),
// then k rounds each take the block-wide first head (a warp-shuffle reduction, then the warp winners) with the same total order
// as the bitonic path (`comes_first`: key, then lower index) and advance the thread it came from. Far less work than sorting
// the row for the common top-1 .. top-16 case.
#define TOPK_SMALL_MAX 16
#define TOPK_SMALL_THREADS 256

__device__ __forceinline__ void first_of(u64& ka, u32& ia, int& ta, u64 kb, u32 ib, int tb, bool largest) {
    if (comes_first(kb, ib, ka, ia, largest)) { ka = kb; ia = ib; ta = tb; }
}

extern "C" __global__ void __launch_bounds__(TOPK_SMALL_THREADS) topk_small(const T* x, i64* out, u64 n, u64 k, int largest) {
    __shared__ u64 wk[TOPK_SMALL_THREADS / 32];
    __shared__ u32 wi[TOPK_SMALL_THREADS / 32];
    __shared__ int wt[TOPK_SMALL_THREADS / 32];
    __shared__ int winner;
    const bool big = largest != 0;
    const u64 row = blockIdx.x;
    const T* px = x + row * n;
    u64 bk[TOPK_SMALL_MAX];
    u32 bi[TOPK_SMALL_MAX];
    int cnt = 0;
    for (u64 i = threadIdx.x; i < n; i += TOPK_SMALL_THREADS) {
        const u64 key = sort_key(ld(px[i]));
        const u32 id = (u32)i;
        int at;
        if (cnt < (int)k) {
            at = cnt++;
        } else if (comes_first(key, id, bk[k - 1], bi[k - 1], big)) {
            at = (int)k - 1;
        } else {
            continue;
        }
        while (at > 0 && comes_first(key, id, bk[at - 1], bi[at - 1], big)) {
            bk[at] = bk[at - 1];
            bi[at] = bi[at - 1];
            --at;
        }
        bk[at] = key;
        bi[at] = id;
    }
    int ptr = 0;
    for (u64 r = 0; r < k; ++r) {
        u64 hk = ptr < cnt ? bk[ptr] : 0;
        u32 hi = ptr < cnt ? bi[ptr] : 0xffffffffu;
        int ht = threadIdx.x;
        for (int off = 16; off > 0; off >>= 1) {
            const u64 ok = __shfl_down_sync(0xffffffffu, hk, off);
            const u32 oi = __shfl_down_sync(0xffffffffu, hi, off);
            const int ot = __shfl_down_sync(0xffffffffu, ht, off);
            first_of(hk, hi, ht, ok, oi, ot, big);
        }
        if ((threadIdx.x & 31) == 0) { wk[threadIdx.x >> 5] = hk; wi[threadIdx.x >> 5] = hi; wt[threadIdx.x >> 5] = ht; }
        __syncthreads();
        if (threadIdx.x == 0) {
            u64 ck = wk[0];
            u32 ci = wi[0];
            int ct = wt[0];
            for (int w = 1; w < TOPK_SMALL_THREADS / 32; ++w) first_of(ck, ci, ct, wk[w], wi[w], wt[w], big);
            out[row * k + r] = (i64)ci;
            winner = ct;
        }
        __syncthreads();
        if (threadIdx.x == winner) ++ptr;
        __syncthreads();
    }
}

// ---- rank selection ------------------------------------------------------------------------------------------------------------
// The index a stable ascending sort (the order of `comes_first`: key, then lower index) puts at position `kth` of each row, without
// sorting: a block per row finds the kth key by a radix select over the 64-bit `sort_key` (eight passes of a 256-bin shared
// histogram over the elements matching the prefix found so far), then scans the row in index order for the (kth - #smaller)-th
// element equal to that key. Rows may be any length (a flat median of millions of elements is one row).
// the median compares -0 and +0 as equal (ties by index), unlike the total order of top-k
__device__ __forceinline__ u64 kth_key(T v) {
    const C f = ld(v);
    return sort_key(f == (C)0 ? (C)0 : f);
}

extern "C" __global__ void kth_rows(const T* x, i64* out, u64 n, u64 kth) {
    __shared__ u32 hist[256];
    __shared__ u64 s_prefix;
    __shared__ u64 s_rem;
    __shared__ u32 warp_count[32];
    const T* px = x + (u64)blockIdx.x * n;
    if (threadIdx.x == 0) { s_prefix = 0; s_rem = kth; }
    __syncthreads();
    for (int pass = 0; pass < 8; ++pass) {
        for (u32 b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const int shift = 56 - 8 * pass;
        const u64 prefix = s_prefix;
        for (u64 i = threadIdx.x; i < n; i += blockDim.x) {
            const u64 key = kth_key(px[i]);
            // the high bits already decided must match (pass 0: every element takes part)
            if (pass == 0 || (key >> (shift + 8)) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            u64 rem = s_rem;
            u32 d = 0;
            for (; d < 255; ++d) {
                if (rem < hist[d]) break;
                rem -= hist[d];
            }
            s_rem = rem;
            s_prefix = (prefix << 8) | d;
        }
        __syncthreads();
    }
    const u64 target = s_prefix, r = s_rem;
    // the r-th (0-based) element, in index order, whose key is the target
    u64 seen = 0;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;
    for (u64 base = 0; base < n; base += blockDim.x) {
        const u64 i = base + threadIdx.x;
        const bool hit = i < n && kth_key(px[i]) == target;
        const unsigned ballot = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) warp_count[warp] = __popc(ballot);
        __syncthreads();
        u64 before = 0, total = 0;
        for (unsigned w = 0; w < nwarps; ++w) {
            if (w < warp) before += warp_count[w];
            total += warp_count[w];
        }
        if (hit && seen + before + __popc(ballot & ((1u << lane) - 1u)) == r) out[blockIdx.x] = (i64)i;
        seen += total;
        __syncthreads();
        if (seen > r) break;
    }
}

// ---- global bitonic sort (large k on long rows) ------------------------------------------------------------------------------------
// When more than SORT_N candidates must survive (k > SORT_N / 2) the staged block sort cannot shrink the candidate set, so the
// whole row of indices is sorted by a bitonic network over global memory instead: one launch per (size, stride) step, same
// comparison order as above. npad is the row length rounded up to a power of two; padding entries carry id 0xffffffff.
extern "C" __global__ void gsort_init(u32* ids, u64 n, u64 npad, u64 total) {
    GRID_STRIDE_LOOP(i, total) {
        const u64 p = i % npad;
        ids[i] = p < n ? (u32)p : 0xffffffffu;
    }
}

extern "C" __global__ void gsort_step(const T* x, u32* ids, u64 n, u64 npad, u32 size, u32 stride, int largest) {
    const u64 row = blockIdx.y;
    u32* r = ids + row * npad;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (npad >> 1); i += (u64)gridDim.x * blockDim.x) {
        const u64 pos = ((i & ~(u64)(stride - 1)) << 1) | (i & (stride - 1));
        const u64 other = pos | stride;
        const u32 ip = r[pos], io = r[other];
        const u64 kp = ip == 0xffffffffu ? 0 : sort_key(ld(x[row * n + ip]));
        const u64 ko = io == 0xffffffffu ? 0 : sort_key(ld(x[row * n + io]));
        const bool up = (pos & size) == 0;
        const bool other_first = comes_first(ko, io, kp, ip, largest != 0);
        const bool pos_first = comes_first(kp, ip, ko, io, largest != 0);
        if (up ? other_first : pos_first) {
            r[pos] = io;
            r[other] = ip;
        }
    }
}

extern "C" __global__ void gsort_take(const u32* ids, i64* out, u64 npad, u64 k, u64 total) {
    GRID_STRIDE_LOOP(i, total) out[i] = (i64)ids[(i / k) * npad + (i % k)];
}
