// Fused optimizer updates, in place on device buffers (f32 / f64 modules). The arithmetic is the CPU backend's, term by term.
#include "common.cuh"

#if DTYPE == DT_F32 || DTYPE == DT_F64

// Adam / AdamW. `decoupled` selects the AdamW weight decay (scale the parameter) over the L2 form (add wd * p to the gradient);
// ibc1 / ibc2 are the reciprocal bias corrections 1 / (1 - beta^t).
__device__ __forceinline__ void adam_elem(T* p, const T* g, T* m, T* v, u64 i, C lr, C b1, C b2, C eps, C wd, int decoupled, C ibc1, C ibc2) {
    C pv = p[i], gv = g[i];
    if (wd != (C)0) {
        if (decoupled) pv *= (C)1 - lr * wd;
        else gv += pv * wd;
    }
    const C mv = b1 * m[i] + ((C)1 - b1) * gv;
    const C vv = b2 * v[i] + ((C)1 - b2) * gv * gv;
    m[i] = mv;
    v[i] = vv;
    p[i] = pv - lr * (mv * ibc1) / (m_sqrt(vv * ibc2) + eps);
}

extern "C" __global__ void adam_step(T* p, const T* g, T* m, T* v, u64 n, double lr_, double b1_, double b2_, double eps_, double wd_, int decoupled, double ibc1_, double ibc2_) {
    GRID_STRIDE_LOOP(i, n) adam_elem(p, g, m, v, i, (C)lr_, (C)b1_, (C)b2_, (C)eps_, (C)wd_, decoupled, (C)ibc1_, (C)ibc2_);
}

// Multi-tensor Adam: up to ADAM_MULTI parameters per launch, blockIdx.y picks the tensor. The table travels as a kernel
// argument (no upload, so no host sync), which bounds it to the 4 KB parameter space. Same arithmetic as adam_step.
#define ADAM_MULTI 64
struct AdamItem { T* p; const T* g; T* m; T* v; u64 n; double ibc1; double ibc2; };
struct AdamTable { AdamItem it[ADAM_MULTI]; };
extern "C" __global__ void adam_step_multi(AdamTable tab, double lr_, double b1_, double b2_, double eps_, double wd_, int decoupled) {
    const AdamItem& it = tab.it[blockIdx.y];
    GRID_STRIDE_LOOP(i, it.n) adam_elem(it.p, it.g, it.m, it.v, i, (C)lr_, (C)b1_, (C)b2_, (C)eps_, (C)wd_, decoupled, (C)it.ibc1, (C)it.ibc2);
}

// SGD with optional momentum (buffer `buf`, updated in place), weight decay and Nesterov correction.
__device__ __forceinline__ void sgd_elem(T* p, const T* g, T* buf, u64 i, C lr, C wd, C mom, C damp, int nesterov, int first) {
    C gv = g[i];
    const C pv = p[i];
    if (wd != (C)0) gv += pv * wd;
    C upd = gv;
    if (mom != (C)0) {
        const C b = first ? gv : mom * buf[i] + ((C)1 - damp) * gv;
        buf[i] = b;
        upd = nesterov ? gv + mom * b : b;
    }
    p[i] = pv - lr * upd;
}

extern "C" __global__ void sgd_step(T* p, const T* g, T* buf, u64 n, double lr_, double wd_, double momentum_, double dampening_, int nesterov, int first) {
    GRID_STRIDE_LOOP(i, n) sgd_elem(p, g, buf, i, (C)lr_, (C)wd_, (C)momentum_, (C)dampening_, nesterov, first);
}

// Multi-tensor SGD, like adam_step_multi; `first` is per tensor (its momentum buffer is seeded with the gradient).
#define SGD_MULTI 64
struct SgdItem { T* p; const T* g; T* buf; u64 n; u64 first; };
struct SgdTable { SgdItem it[SGD_MULTI]; };
extern "C" __global__ void sgd_step_multi(SgdTable tab, double lr_, double wd_, double momentum_, double dampening_, int nesterov) {
    const SgdItem& it = tab.it[blockIdx.y];
    GRID_STRIDE_LOOP(i, it.n) sgd_elem(it.p, it.g, it.buf, i, (C)lr_, (C)wd_, (C)momentum_, (C)dampening_, nesterov, (int)it.first);
}

// The kernels below back `optim_kernels.rs` (RMSprop, Adagrad, Lion) on CUDA: inputs are read, the new parameter and
// states go to fresh buffers (the host path also returns new tensors), and the arithmetic is the host's f64 arithmetic.

// RMSprop; states square_avg, momentum_buffer, grad_avg
extern "C" __global__ void rmsprop_step(const T* p, const T* g, const T* sq, const T* buf, const T* ga, T* po, T* sqo, T* bufo, T* gao, u64 n, double lr, double alpha, double eps, double momentum, double wd, int centered) {
    GRID_STRIDE_LOOP(i, n) {
        const double pv = (double)p[i];
        double gv = (double)g[i];
        if (wd != 0.0) gv += wd * pv;
        const double s = alpha * (double)sq[i] + (1.0 - alpha) * gv * gv;
        double avg;
        if (centered) {
            const double a = alpha * (double)ga[i] + (1.0 - alpha) * gv;
            gao[i] = (T)a;
            avg = sqrt(s - a * a) + eps;
        } else {
            gao[i] = ga[i];
            avg = sqrt(s) + eps;
        }
        sqo[i] = (T)s;
        if (momentum > 0.0) {
            const double b = momentum * (double)buf[i] + gv / avg;
            bufo[i] = (T)b;
            po[i] = (T)(pv - lr * b);
        } else {
            bufo[i] = buf[i];
            po[i] = (T)(pv - lr * gv / avg);
        }
    }
}

// Adagrad; state sum, clr the decayed learning rate
extern "C" __global__ void adagrad_step(const T* p, const T* g, const T* sum, T* po, T* sumo, u64 n, double clr, double eps, double wd) {
    GRID_STRIDE_LOOP(i, n) {
        const double pv = (double)p[i];
        double gv = (double)g[i];
        if (wd != 0.0) gv += wd * pv;
        const double s = (double)sum[i] + gv * gv;
        sumo[i] = (T)s;
        po[i] = (T)(pv - clr * gv / (sqrt(s) + eps));
    }
}

// Lion; state exp_avg, decoupled weight decay, sign update
extern "C" __global__ void lion_step(const T* p, const T* g, const T* m, T* po, T* mo, u64 n, double lr, double b1, double b2, double wd) {
    GRID_STRIDE_LOOP(i, n) {
        double pv = (double)p[i];
        const double gv = (double)g[i], mv = (double)m[i];
        if (wd != 0.0) pv -= lr * wd * pv;
        const double c = b1 * mv + (1.0 - b1) * gv;
        pv -= lr * (double)((c > 0.0) - (c < 0.0));
        po[i] = (T)pv;
        mo[i] = (T)(b2 * mv + (1.0 - b2) * gv);
    }
}

// sum of squares of a contiguous buffer, one partial per block (for gradient-norm clipping: the host adds the partials)
extern "C" __global__ void sumsq_partial(const T* x, double* out, u64 n) {
    __shared__ double sm[1024];
    double acc = 0.0;
    GRID_STRIDE_LOOP(i, n) {
        const double v = (double)x[i];
        acc += v * v;
    }
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = sm[0];
}

#endif

#if DTYPE == DT_F32 || DTYPE == DT_F64 || DTYPE == DT_F16 || DTYPE == DT_BF16
// Multi-tensor gradient norm (`clip_grad_norm_`): blockIdx.y picks the tensor, each block writes one f64 partial to
// out[y * gridDim.x + x]. mode 0: sum |x|^p, 1: sum x^2, 2: sum |x|, 3: max |x| (a NaN wins, so a non-finite gradient
// is reported). Half types are read as float. The host combines the partials (one read-back per call).
#define NORM_MULTI 128
struct NormItem { const T* x; u64 n; };
struct NormTable { NormItem it[NORM_MULTI]; };
__device__ __forceinline__ double nan_max(double a, double b) { return (b > a || b != b) ? b : a; }
extern "C" __global__ void norm_partial_multi(NormTable tab, double* out, double p, int mode) {
    const NormItem& it = tab.it[blockIdx.y];
    __shared__ double sm[256];
    double acc = 0.0;
    GRID_STRIDE_LOOP(i, it.n) {
        const double v = fabs((double)ld(it.x[i]));
        if (mode == 3) acc = nan_max(acc, v);
        else acc += mode == 1 ? v * v : mode == 2 ? v : pow(v, p);
    }
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = mode == 3 ? nan_max(sm[threadIdx.x], sm[threadIdx.x + s]) : sm[threadIdx.x] + sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[(u64)blockIdx.y * gridDim.x + blockIdx.x] = sm[0];
}

// Multi-tensor scaling into fresh buffers (the clipped gradients): y = x * c in the compute type.
struct ScaleItem { const T* x; T* y; u64 n; };
struct ScaleTable { ScaleItem it[NORM_MULTI]; };
extern "C" __global__ void scale_multi(ScaleTable tab, double c) {
    const ScaleItem& it = tab.it[blockIdx.y];
    GRID_STRIDE_LOOP(i, it.n) it.y[i] = st(ld(it.x[i]) * (C)c);
}
#endif
