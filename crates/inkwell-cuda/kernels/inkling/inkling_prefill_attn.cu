// 64x64-tiled causal prefill attention for chunks wider than 32 queries.
//
// Same math as pf_attn_kernel (inkling_prefill_chunk.cu): GQA3, FP16 K/V, sink
// logit 0, relative bias, f32 online softmax renormalized every 32 keys. The
// QK sum runs over d in order, and the softmax and PV sums run over keys in
// order in the same 32-key groups, so outputs match that kernel bit for bit.
//
// What changes is the cost per key: K and V convert to f32 once while staging
// instead of in every register tile, the QK and PV tiles are 8x4 and 8x8, all
// 128 threads share the softmax, and the next slice loads during compute.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kHd = 128;
constexpr int kBiasStride = 1025;
constexpr int kRelExtent = 1024;
constexpr int BQ = 64;   // queries per block
constexpr int BK = 64;   // keys per tile
constexpr int SUB = 32;  // keys per softmax renormalization, and staged rows
constexpr int RQ = 8;    // queries per thread
constexpr int RK = 4;    // keys per thread (QK)
constexpr int RD = 8;    // value dims per thread (PV)
constexpr float kMasked = -1e30f;

__device__ __forceinline__ void unpack_halves(const uint4& u, float (&f)[8]) {
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __half2float(__ushort_as_half(static_cast<unsigned short>(w[i] & 0xffffu)));
        f[2 * i + 1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w[i] >> 16)));
    }
}

__global__ void __launch_bounds__(128, 2) pf_attn_wide_kernel(
        const __half* __restrict__ K, const __half* __restrict__ V,
        const float* __restrict__ Q, const float* __restrict__ bias,
        float* __restrict__ out, int C, int pos0, int nh, int kv_cap,
        int swa_win, float scale) {
    // Holds one 32-dim slice as [d][64 queries | 64 keys], then one 32-key
    // slice of V as [key][column slot].
    __shared__ __align__(16) float Buf[SUB][2 * BQ];
    __shared__ __align__(16) float S[BK][BQ];
    __shared__ __align__(16) float Alpha[2][BQ];
    __shared__ float Peak[2][BQ];
    __shared__ float Sum[2][BQ];
    __shared__ float Den[BQ];

    const int tid = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.x);
    const int q0 = static_cast<int>(gridDim.y - 1 - blockIdx.y) * BQ;
    const size_t head = static_cast<size_t>(h / 3) * kv_cap * kHd;
    const __half* Kh = K + head;
    const __half* Vh = V + head;
    const int min_kpos = swa_win > 0 ? max(0, pos0 + q0 - swa_win + 1) : 0;
    const int k_start = (min_kpos / SUB) * SUB;
    const int k_end = pos0 + min(q0 + BQ - 1, C - 1) + 1;

    // Register tiles: a warp covers 32 queries by 32 keys (or 64 dims), so
    // every 128-bit shared load of a warp touches each bank once.
    const int half = tid >> 6;
    const int rn = tid & 7;
    const int rq = ((tid >> 5) & 1) * 32 + ((tid >> 3) & 3) * RQ;
    const int rk = half * SUB + rn * RK;
    const int vslot = half * 64 + rn * 4;
    // Softmax and Q/K staging: one row per thread, two threads per row.
    const int row = tid & 63;

    float4 qreg[4];
    uint4 kreg[2];
    uint4 vreg[4];
    auto load_qk = [&](int k0, int s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = s * SUB + (half + 2 * i) * 4;
            qreg[i] = q0 + row < C
                ? __ldg(reinterpret_cast<const float4*>(
                      Q + (static_cast<size_t>(q0 + row) * nh + h) * kHd + d))
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = s * SUB + (half + 2 * i) * 8;
            kreg[i] = k0 + row < k_end
                ? __ldg(reinterpret_cast<const uint4*>(Kh + static_cast<size_t>(k0 + row) * kHd + d))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto commit_qk = [&]() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = (half + 2 * i) * 4;
            Buf[d][row] = qreg[i].x;
            Buf[d + 1][row] = qreg[i].y;
            Buf[d + 2][row] = qreg[i].z;
            Buf[d + 3][row] = qreg[i].w;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float f[8];
            unpack_halves(kreg[i], f);
#pragma unroll
            for (int j = 0; j < 8; ++j) Buf[(half + 2 * i) * 8 + j][BQ + row] = f[j];
        }
    };
    // V columns 8g..8g+3 sit at slot 4g and 8g+4..8g+7 at 32 + 4g within each
    // 64-column half, so a warp reads and writes contiguous quads.
    const int vg = tid & 15;
    const int vcol = (vg >> 3) * 64 + (vg & 7) * 4;
    auto load_v = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gk = k0 + (tid >> 4) + 8 * i;
            vreg[i] = gk < k_end
                ? __ldg(reinterpret_cast<const uint4*>(Vh + static_cast<size_t>(gk) * kHd + vg * 8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto commit_v = [&]() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float f[8];
            unpack_halves(vreg[i], f);
            float* dst = &Buf[(tid >> 4) + 8 * i][vcol];
            *reinterpret_cast<float4*>(dst) = make_float4(f[0], f[1], f[2], f[3]);
            *reinterpret_cast<float4*>(dst + 32) = make_float4(f[4], f[5], f[6], f[7]);
        }
    };

    float acc[RQ][RD];
#pragma unroll
    for (int i = 0; i < RQ; ++i)
#pragma unroll
        for (int j = 0; j < RD; ++j) acc[i][j] = 0.f;
    auto accumulate = [&](int z) {
        const float4 a0 = *reinterpret_cast<const float4*>(&Alpha[z][rq]);
        const float4 a1 = *reinterpret_cast<const float4*>(&Alpha[z][rq + 4]);
        const float al[RQ] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int i = 0; i < RQ; ++i)
#pragma unroll
            for (int j = 0; j < RD; ++j) acc[i][j] *= al[i];
#pragma unroll 4
        for (int k = 0; k < SUB; ++k) {
            const float4 p0 = *reinterpret_cast<const float4*>(&S[z * SUB + k][rq]);
            const float4 p1 = *reinterpret_cast<const float4*>(&S[z * SUB + k][rq + 4]);
            const float4 v0 = *reinterpret_cast<const float4*>(&Buf[k][vslot]);
            const float4 v1 = *reinterpret_cast<const float4*>(&Buf[k][vslot + 32]);
            const float p[RQ] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            const float v[RD] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < RQ; ++i)
#pragma unroll
                for (int j = 0; j < RD; ++j) acc[i][j] = fmaf(p[i], v[j], acc[i][j]);
        }
    };

    // The sink is a zero logit in the denominator: max 0, sum 1.
    float mstate = 0.f;
    float lstate = 1.f;

    load_qk(k_start, 0);
    for (int k0 = k_start; k0 < k_end; k0 += BK) {
        float dot[RQ][RK];
#pragma unroll
        for (int i = 0; i < RQ; ++i)
#pragma unroll
            for (int j = 0; j < RK; ++j) dot[i][j] = 0.f;
#pragma unroll 1
        for (int s = 0; s < kHd / SUB; ++s) {
            commit_qk();
            __syncthreads();
            if (s + 1 < kHd / SUB) load_qk(k0, s + 1);
            else load_v(k0);
#pragma unroll 4
            for (int d = 0; d < SUB; ++d) {
                const float4 qa = *reinterpret_cast<const float4*>(&Buf[d][rq]);
                const float4 qb = *reinterpret_cast<const float4*>(&Buf[d][rq + 4]);
                const float4 kv = *reinterpret_cast<const float4*>(&Buf[d][BQ + rk]);
                const float qv[RQ] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
                const float ks[RK] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                for (int i = 0; i < RQ; ++i)
#pragma unroll
                    for (int j = 0; j < RK; ++j) dot[i][j] = fmaf(qv[i], ks[j], dot[i][j]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < RK; ++j) {
            const int gk = k0 + rk + j;
            float sc[RQ];
#pragma unroll
            for (int i = 0; i < RQ; ++i) {
                const int gq = q0 + rq + i;
                const int dist = pos0 + gq - gk;
                const bool live = gq < C && gk < k_end && dist >= 0
                                  && (swa_win <= 0 || dist < swa_win);
                const size_t at = (static_cast<size_t>(min(gq, C - 1)) * nh + h) * kBiasStride
                                  + min(max(dist, 0), kRelExtent);
                const float score = fmaf(dot[i][j], scale, __ldg(&bias[at]));
                sc[i] = live ? score : kMasked;
            }
            *reinterpret_cast<float4*>(&S[rk + j][rq]) = make_float4(sc[0], sc[1], sc[2], sc[3]);
            *reinterpret_cast<float4*>(&S[rk + j][rq + 4]) = make_float4(sc[4], sc[5], sc[6], sc[7]);
        }
        commit_v();
        __syncthreads();
        load_v(k0 + SUB);

        // Softmax over two consecutive 32-key groups. A fully masked group
        // leaves the state unchanged (alpha 1, sum 0).
        float mx = kMasked;
        for (int k = 0; k < SUB; ++k) mx = fmaxf(mx, S[half * SUB + k][row]);
        Peak[half][row] = mx;
        __syncthreads();
        const float mn0 = fmaxf(mstate, Peak[0][row]);
        const float mn1 = fmaxf(mn0, Peak[1][row]);
        const float prev = half ? mn0 : mstate;
        const float mn = half ? mn1 : mn0;
        float sum = 0.f;
        for (int k = 0; k < SUB; ++k) {
            const float sc = S[half * SUB + k][row];
            const float p = (sc > -1e29f) ? expf(sc - mn) : 0.f;
            S[half * SUB + k][row] = p;
            sum += p;
        }
        Alpha[half][row] = expf(prev - mn);
        Sum[half][row] = sum;
        mstate = mn1;
        __syncthreads();
        lstate = lstate * Alpha[0][row] + Sum[0][row];
        lstate = lstate * Alpha[1][row] + Sum[1][row];

        accumulate(0);
        __syncthreads();
        if (k0 + SUB < k_end) {
            commit_v();
            __syncthreads();
            if (k0 + BK < k_end) load_qk(k0 + BK, 0);
            accumulate(1);
            __syncthreads();
        }
    }

    if (half == 0) Den[row] = lstate;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < RQ; ++i) {
        const int gq = q0 + rq + i;
        if (gq < C) {
            const float inv = 1.f / Den[rq + i];
            float4* dst = reinterpret_cast<float4*>(
                out + (static_cast<size_t>(gq) * nh + h) * kHd + half * 64 + rn * RD);
            dst[0] = make_float4(acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv, acc[i][3] * inv);
            dst[1] = make_float4(acc[i][4] * inv, acc[i][5] * inv, acc[i][6] * inv, acc[i][7] * inv);
        }
    }
}

}  // namespace

extern "C" int inkwell_attn_v8_launch(const void* k, const void* v, const float* q,
                                      const float* bias, float* out, int C, int pos0,
                                      int nh, int kv_cap, int swa_win, float scale,
                                      void* stream);

// Exact FP32 64x64-tiled baseline for wide chunks (also used as fail-closed
// fallback unless INKWELL_INK_ATTN_DP4A=1 enables v8 and ink_attn_v8_cubin is available).
extern "C" void inkwell_prefill_attn_wide_fp32(const void* k, const void* v, const float* q,
                                               const float* bias, float* out, int C, int pos0,
                                               int nh, int kv_cap, int swa_win, float scale,
                                               void* stream) {
    const dim3 grid(static_cast<unsigned>(nh), static_cast<unsigned>((C + BQ - 1) / BQ));
    pf_attn_wide_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(k), static_cast<const __half*>(v), q, bias, out, C, pos0,
        nh, kv_cap, swa_win, scale);
}

// Same contract as inkwell_prefill_attn, which routes C > 32 here. `q` and
// `out` must be 16-byte aligned.
extern "C" void inkwell_prefill_attn_wide(const void* k, const void* v, const float* q,
                                          const float* bias, float* out, int C, int pos0,
                                          int nh, int kv_cap, int swa_win, float scale,
                                          void* stream) {
    if (inkwell_attn_v8_launch(k, v, q, bias, out, C, pos0, nh, kv_cap, swa_win, scale, stream)) {
        return;
    }
    inkwell_prefill_attn_wide_fp32(k, v, q, bias, out, C, pos0, nh, kv_cap, swa_win, scale, stream);
}
