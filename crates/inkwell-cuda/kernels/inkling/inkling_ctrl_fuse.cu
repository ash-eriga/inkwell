// Controller fusion, ported from origin/master 2127b21's kernels.cu
// (:10422-10718): the attention/FFN message controllers as two launches per
// group instead of rms2cat + one matvec per weight matrix.
//
//   * `inkwell_rms2down_nosmem_mr<R, B>` — per output row: recompute
//     concat(rms_norm(x0), rms_norm(x1)) on the fly (no gate staging buffer)
//     with the exact 1024-thread association of `inkwell_rms2cat` emulated on
//     256 threads, then the mmvf-256 dot against the [R][2n] bf16 down matrix.
//     B=3 batches the attention triad over blockIdx.y.
//   * `inkwell_gf_apply_batch<B>` / `inkwell_gf_apply2` — gain/forget 64-wide
//     dots + the ctrl_apply tail (cur - tanh(f)*cur + tanh(g)*msg), one warp
//     per output element. V0.2 keeps gain and forget in separate device
//     buffers, so both kernels take the two pointers instead of master's
//     stacked [2n][64] matrix with a `fo` row offset.
//
// Exactness note: master validates these as bit-identical to its unfused
// rms2cat + mmvf + ctrl_apply chain; V0.2's unfused chain uses the same
// rms2cat but a different matvec reduction, so gate bits may differ in the
// last ulp — the golden parity gate arbitrates.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

struct InkCtrlRmsPtrs {
    const float* x0[3];
    const float* x1[3];
    const __nv_bfloat16* w[3];
    float* dst[3];
};

struct InkCtrlGfPtrs2 {
    const __nv_bfloat16* wg[3];
    const __nv_bfloat16* wf[3];
    const float* y[3];
    const float* cur[3];
    const float* msg[3];
    float* dst[3];
};

// Constant-offset select from a by-value param array: a runtime index
// (blockIdx.y) into param space spills the struct to local memory on sm_61.
template <typename T>
__device__ __forceinline__ T ink_sel3(T const (&a)[3], int b) {
    return b == 0 ? a[0] : (b == 1 ? a[1] : a[2]);
}

template <int R, int B>
__global__ void inkwell_rms2down_nosmem_mr(InkCtrlRmsPtrs ps, int n, float eps) {
    __shared__ float s_sum[32];
    __shared__ float s_buf[R][32];
    const int b = (B == 1) ? 0 : blockIdx.y;
    const float* __restrict__ x0 = ink_sel3(ps.x0, b);
    const float* __restrict__ x1 = ink_sel3(ps.x1, b);
    const __nv_bfloat16* __restrict__ w = ink_sel3(ps.w, b);
    float* __restrict__ dst = ink_sel3(ps.dst, b);

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    if (tid >= 24 && tid < 32) s_sum[tid] = 0.0f;

    float scales[2];
#pragma unroll
    for (int bx = 0; bx < 2; ++bx) {
        const float* x = bx ? x1 : x0;
        float p[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int vt = tid + k * 256;
            if (vt < n4) {
                const float4 q = __ldg(&reinterpret_cast<const float4*>(x)[vt]);
                p[k] = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            } else {
                p[k] = 0.0f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float v = p[k];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) s_sum[wid + 8 * k] = v;
        }
        __syncthreads();
        float t = s_sum[lane];
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) t += __shfl_xor_sync(0xffffffffu, t, m);
        scales[bx] = rsqrtf(__fdiv_rn(t, static_cast<float>(n)) + eps);
    }

    if (tid < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) s_buf[r][tid] = 0.0f;
    }
    __syncthreads();

    const int r0 = blockIdx.x * R;
    const size_t stride2 = static_cast<size_t>(n);
    const __nv_bfloat162* wbase = reinterpret_cast<const __nv_bfloat162*>(w) + static_cast<size_t>(r0) * stride2;
    const float2* x0_2 = reinterpret_cast<const float2*>(x0);
    const float2* x1_2 = reinterpret_cast<const float2*>(x1);
    const int half2 = n >> 1;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int c = tid; c < n; c += 256) {
        const bool in0 = (c < half2);
        const float2 raw = in0 ? __ldg(&x0_2[c]) : __ldg(&x1_2[c - half2]);
        const float sc = in0 ? scales[0] : scales[1];
        const float2 tg = make_float2(__fmul_rn(sc, raw.x), __fmul_rn(sc, raw.y));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const __nv_bfloat162 tw = wbase[static_cast<size_t>(r) * stride2 + c];
            acc[r] += __bfloat162float(tw.x) * tg.x;
            acc[r] += __bfloat162float(tw.y) * tg.y;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], m);
        if (lane == 0) s_buf[r][wid] = acc[r];
    }
    __syncthreads();
    if (wid < R) {
        const int r = wid;
        float v = s_buf[r][lane];
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) dst[r0 + r] = v;
    }
}

__global__ void inkwell_gf_apply2(const __nv_bfloat16* __restrict__ wg,
                                  const __nv_bfloat16* __restrict__ wf,
                                  const float* __restrict__ y,
                                  const float* __restrict__ cur,
                                  const float* __restrict__ msg,
                                  float* __restrict__ dst, int n) {
    const int w = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int i = blockIdx.x * 8 + w;
    if (i >= n) return;
    float g = 0.f, f = 0.f;
    const float2 t = __ldg(&reinterpret_cast<const float2*>(y)[lane]);
    const __nv_bfloat162 vg = reinterpret_cast<const __nv_bfloat162*>(wg + static_cast<size_t>(i) * 64)[lane];
    const __nv_bfloat162 vf = reinterpret_cast<const __nv_bfloat162*>(wf + static_cast<size_t>(i) * 64)[lane];
    g += __bfloat162float(vg.x) * t.x; g += __bfloat162float(vg.y) * t.y;
    f += __bfloat162float(vf.x) * t.x; f += __bfloat162float(vf.y) * t.y;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, m);
        f += __shfl_xor_sync(0xffffffffu, f, m);
    }
    if (lane == 0) {
        const float gn = tanhf(g), fg = tanhf(f);
        const float r = __fsub_rn(cur[i], __fmul_rn(fg, cur[i]));
        dst[i] = __fadd_rn(r, __fmul_rn(gn, msg[i]));
    }
}

template <int B>
__global__ void inkwell_gf_apply_batch2(InkCtrlGfPtrs2 ps, int n) {
    const int b = (B == 1) ? 0 : blockIdx.y;
    const __nv_bfloat16* __restrict__ wg = ink_sel3(ps.wg, b);
    const __nv_bfloat16* __restrict__ wf = ink_sel3(ps.wf, b);
    const float* __restrict__ y = ink_sel3(ps.y, b);
    const float* __restrict__ cur = ink_sel3(ps.cur, b);
    const float* __restrict__ msg = ink_sel3(ps.msg, b);
    float* __restrict__ dst = ink_sel3(ps.dst, b);

    const int w = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int i = blockIdx.x * 8 + w;
    if (i >= n) return;
    const float2 t = __ldg(&reinterpret_cast<const float2*>(y)[lane]);
    const __nv_bfloat162 vg = reinterpret_cast<const __nv_bfloat162*>(wg + static_cast<size_t>(i) * 64)[lane];
    const __nv_bfloat162 vf = reinterpret_cast<const __nv_bfloat162*>(wf + static_cast<size_t>(i) * 64)[lane];
    float g = 0.0f, f = 0.0f;
    g += __bfloat162float(vg.x) * t.x; g += __bfloat162float(vg.y) * t.y;
    f += __bfloat162float(vf.x) * t.x; f += __bfloat162float(vf.y) * t.y;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, m);
        f += __shfl_xor_sync(0xffffffffu, f, m);
    }
    if (lane == 0) {
        const float gn = tanhf(g), fg = tanhf(f);
        const float r = __fsub_rn(cur[i], __fmul_rn(fg, cur[i]));
        dst[i] = __fadd_rn(r, __fmul_rn(gn, msg[i]));
    }
}

}  // namespace

// Attention triad: all three controllers' rms2down in one launch (grid
// (nrows/4, 3)), then their gain/forget dots + apply in one launch.
extern "C" void inkwell_ctrl_triad(const float* const* x0, const float* const* x1,
                                   const __nv_bfloat16* const* down,
                                   float* const* gates,
                                   const __nv_bfloat16* const* wg,
                                   const __nv_bfloat16* const* wf,
                                   const float* const* cur, const float* const* msg,
                                   float* const* dst, int n, float eps, void* stream) {
    InkCtrlRmsPtrs rp{};
    InkCtrlGfPtrs2 gp{};
    for (int b = 0; b < 3; ++b) {
        rp.x0[b] = x0[b];
        rp.x1[b] = x1[b];
        rp.w[b] = down[b];
        rp.dst[b] = gates[b];
        gp.wg[b] = wg[b];
        gp.wf[b] = wf[b];
        gp.y[b] = gates[b];
        gp.cur[b] = cur[b];
        gp.msg[b] = msg[b];
        gp.dst[b] = dst[b];
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int nrows = 64;   // down matrices are [64][2n]
    inkwell_rms2down_nosmem_mr<4, 3><<<dim3(16, 3), 256, 0, st>>>(rp, n, eps);
    inkwell_gf_apply_batch2<3><<<dim3((unsigned)(n + 7) / 8, 3), 256, 0, st>>>(gp, n);
}

// Single controller (FFN): one rms2down, one gain/forget dot + apply.
extern "C" void inkwell_ctrl_one(const float* x0, const float* x1,
                                 const __nv_bfloat16* down, float* gate,
                                 const __nv_bfloat16* wg, const __nv_bfloat16* wf,
                                 const float* cur, const float* msg,
                                 float* dst, int n, float eps, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int nrows = 64;
    InkCtrlRmsPtrs rp{};
    rp.x0[0] = x0;
    rp.x1[0] = x1;
    rp.w[0] = down;
    rp.dst[0] = gate;
    inkwell_rms2down_nosmem_mr<4, 1><<<nrows / 4, 256, 0, st>>>(rp, n, eps);
    inkwell_gf_apply2<<<(unsigned)(n + 7) / 8, 256, 0, st>>>(wg, wf, gate, cur, msg, dst, n);
}
