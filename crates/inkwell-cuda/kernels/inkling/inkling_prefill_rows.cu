// Row-table MoE prefill: one wave of experts per launch.
//
// A batch holds the routed rows of many experts back to back. Each stage reads
// per-row pointer tables, so the whole batch runs as
//   had_in + Q8 (gate | up rows) -> grouped DP4A GEMM -> had_out + SiTU +
//   had_in + Q8 -> grouped DP4A GEMM -> had_out + weighted sum per token
// instead of nine launches and two uploads per expert. Every row goes through
// the same arithmetic as the per-expert chain (exl3 had_in/GEMM/had_out plus
// inkwell_prefill_epilogue_gu_had_in and inkwell_prefill_scatter_wadd_slabs),
// and a token adds its experts in table order, so results are bitwise equal.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../exl3/exl3_pf_had.cuh"
#include "../exl3/exl3_pf_fused.cuh"

namespace {

// Four consecutive fp16 scales starting at element `e` of a device vector.
__device__ __forceinline__ void load_scales(uint64_t base, int e, float (&s)[4]) {
    const uint2 w = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(base)) + e);
    s[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu)));
    s[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x >> 16)));
    s[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y & 0xffffu)));
    s[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y >> 16)));
}

// q[row] = Q8(H128 * (suh .* x) / sqrt(128)), x and suh taken from the tables.
__global__ void __launch_bounds__(128) pf_rows_had_in_q8_kernel(
        const uint64_t* __restrict__ x_rows, const uint64_t* __restrict__ suh_rows,
        int* __restrict__ q, float2* __restrict__ scales, int k) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + static_cast<int>(threadIdx.x >> 5);
    if (seg >= k / 128) return;
    const int e = seg * 128 + lane * 4;
    const float4 in = *reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x_rows[row])) + e);
    float s[4];
    load_scales(suh_rows[row], e, s);
    float v[4] = {__fmul_rn(in.x, s[0]), __fmul_rn(in.y, s[1]),
                  __fmul_rn(in.z, s[2]), __fmul_rn(in.w, s[3])};
    had128_warp(v, lane * 4);
    store_q8_warp(v, static_cast<size_t>(row) * k + e, lane, q, scales);
}

// Gate/up had_out + SiTU + down had_in, stored directly as Q8.
__global__ void __launch_bounds__(128) pf_rows_epilogue_q8_kernel(
        const float* __restrict__ tg, const float* __restrict__ tu,
        const uint64_t* __restrict__ svhg_rows, const uint64_t* __restrict__ svhu_rows,
        const uint64_t* __restrict__ suhd_rows, int* __restrict__ q,
        float2* __restrict__ scales, int n, float beta, float lin_beta) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + static_cast<int>(threadIdx.x >> 5);
    if (seg >= n / 128) return;
    const int e = seg * 128 + lane * 4;
    const size_t at = static_cast<size_t>(row) * n + e;
    const float4 gv = *reinterpret_cast<const float4*>(tg + at);
    const float4 uv = *reinterpret_cast<const float4*>(tu + at);
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float u[4] = {uv.x, uv.y, uv.z, uv.w};
    had128_warp(g, lane * 4);
    had128_warp(u, lane * 4);
    float gs[4], us[4], ds[4];
    load_scales(svhg_rows[row], e, gs);
    load_scales(svhu_rows[row], e, us);
    load_scales(suhd_rows[row], e, ds);
    float out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], PF_INV_SQRT128), gs[i]);
        const float up = __fmul_rn(__fmul_rn(u[i], PF_INV_SQRT128), us[i]);
        const float a = (beta * tanhf(gate / beta)) / (1.f + expf(-gate));
        const float b = lin_beta * tanhf(up / lin_beta);
        out[i] = __fmul_rn(a * b, ds[i]);
    }
    had128_warp(out, lane * 4);
    store_q8_warp(out, at, lane, q, scales);
}

// One output token of a batch: rows[first .. first + count) feed `out`.
struct TokenSpan {
    float* out;
    int first;
    int count;
};
static_assert(sizeof(TokenSpan) == 16, "TokenSpan is built byte for byte by the host");

// out[token] += weight * svh .* (H128 * t[row]) / sqrt(128) over the token's
// rows in table order. Each token is one block row, so no two blocks write the
// same address.
__global__ void __launch_bounds__(128) pf_rows_had_out_wsum_kernel(
        const float* __restrict__ t, const uint64_t* __restrict__ svh_rows,
        const TokenSpan* __restrict__ spans, const int* __restrict__ rows,
        const float* __restrict__ weights, int n) {
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + static_cast<int>(threadIdx.x >> 5);
    if (seg >= n / 128) return;
    const TokenSpan sp = spans[blockIdx.y];
    const int e = seg * 128 + lane * 4;
    float4* dst = reinterpret_cast<float4*>(sp.out + e);
    float4 acc = *dst;
    for (int i = sp.first; i < sp.first + sp.count; ++i) {
        const int row = rows[i];
        const float w = weights[i];
        const float4 tv = *reinterpret_cast<const float4*>(t + static_cast<size_t>(row) * n + e);
        float v[4] = {tv.x, tv.y, tv.z, tv.w};
        had128_warp(v, lane * 4);
        float s[4];
        load_scales(svh_rows[row], e, s);
        acc.x += w * __fmul_rn(__fmul_rn(v[0], PF_INV_SQRT128), s[0]);
        acc.y += w * __fmul_rn(__fmul_rn(v[1], PF_INV_SQRT128), s[1]);
        acc.z += w * __fmul_rn(__fmul_rn(v[2], PF_INV_SQRT128), s[2]);
        acc.w += w * __fmul_rn(__fmul_rn(v[3], PF_INV_SQRT128), s[3]);
    }
    *dst = acc;
}

// q[row] = Q8(H128 * (suh .* (a .* sigmoid(gate))) / sqrt(128)): the arithmetic
// of pf_had_in_gated_kernel followed by exl3_quant_f32_to_q8_k32, without the
// fp32 plane in between.
__global__ void __launch_bounds__(128) pf_had_in_gated_q8_kernel(
        const float* __restrict__ a, const float* __restrict__ gate,
        const uint16_t* __restrict__ suh, int* __restrict__ q,
        float2* __restrict__ scales, int k) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + static_cast<int>(threadIdx.x >> 5);
    if (seg >= k / 128) return;
    const int e = seg * 128 + lane * 4;
    const size_t at = static_cast<size_t>(row) * k + e;
    const float4 av = *reinterpret_cast<const float4*>(a + at);
    const float4 gv = *reinterpret_cast<const float4*>(gate + at);
    float s[4];
    load_scales(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(suh)), e, s);
    float v[4] = {
        __fmul_rn(__fmul_rn(av.x, 1.f / (1.f + expf(-gv.x))), s[0]),
        __fmul_rn(__fmul_rn(av.y, 1.f / (1.f + expf(-gv.y))), s[1]),
        __fmul_rn(__fmul_rn(av.z, 1.f / (1.f + expf(-gv.z))), s[2]),
        __fmul_rn(__fmul_rn(av.w, 1.f / (1.f + expf(-gv.w))), s[3]),
    };
    had128_warp(v, lane * 4);
    store_q8_warp(v, at, lane, q, scales);
}

template <int KA>
void launch_tiles(const exl3_pf::TileDesc* d, int count, int tk, int tn, int bm,
                  cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(tn / 4), 1u, static_cast<unsigned>(count));
    if (bm == 128) {
        exl3_pf::gemm_tile_q8_grouped<128, KA><<<grid, 128, 0, st>>>(d, tk, tn);
    } else {
        exl3_pf::gemm_tile_q8_grouped<64, KA><<<grid, 128, 0, st>>>(d, tk, tn);
    }
}

dim3 row_grid(int width, int rows) {
    return dim3(static_cast<unsigned>((width + 511) / 512), static_cast<unsigned>(rows));
}

}  // namespace

extern "C" {

// `k` and `n` are multiples of 128. Q8 planes are row-major [rows][k] bytes
// with [rows][k / 32] {scale, scale * sum} pairs.
void inkwell_prefill_rows_had_in_q8(const uint64_t* x_rows, const uint64_t* suh_rows, int* q,
                                    float* scales, int rows, int k, void* stream) {
    if (rows <= 0) return;
    pf_rows_had_in_q8_kernel<<<row_grid(k, rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x_rows, suh_rows, q, reinterpret_cast<float2*>(scales), k);
}

// Gated `wo` input of `m` rows, stored as the same row-major Q8 planes.
void inkwell_prefill_had_in_gated_q8(const float* a, const float* gate, const void* suh, int* q,
                                     float* scales, int m, int k, void* stream) {
    if (m <= 0) return;
    pf_had_in_gated_q8_kernel<<<row_grid(k, m), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        a, gate, static_cast<const uint16_t*>(suh), q, reinterpret_cast<float2*>(scales), k);
}

// `ka` is 2..5 when every descriptor has that whole-bit rate and 0 when the
// rates come from the descriptors. `bm` is 64 or 128 and bounds each `m`.
// sm_61+ only: callers check inkwell_exl3_grouped_supported first.
void inkwell_prefill_tiles_q8(const void* descs, int count, int tk, int tn, int bm, int ka,
                              void* stream) {
    if (count <= 0) return;
    const auto* d = static_cast<const exl3_pf::TileDesc*>(descs);
    const auto st = static_cast<cudaStream_t>(stream);
    switch (ka) {
        case 2: launch_tiles<2>(d, count, tk, tn, bm, st); break;
        case 3: launch_tiles<3>(d, count, tk, tn, bm, st); break;
        case 4: launch_tiles<4>(d, count, tk, tn, bm, st); break;
        case 5: launch_tiles<5>(d, count, tk, tn, bm, st); break;
        default: launch_tiles<0>(d, count, tk, tn, bm, st); break;
    }
}

void inkwell_prefill_rows_epilogue_q8(const float* tg, const float* tu,
                                      const uint64_t* svhg_rows, const uint64_t* svhu_rows,
                                      const uint64_t* suhd_rows, int* q, float* scales,
                                      int rows, int n, float beta, float lin_beta,
                                      void* stream) {
    if (rows <= 0) return;
    pf_rows_epilogue_q8_kernel<<<row_grid(n, rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        tg, tu, svhg_rows, svhu_rows, suhd_rows, q, reinterpret_cast<float2*>(scales), n,
        beta, lin_beta);
}

void inkwell_prefill_rows_had_out_wsum(const float* t, const uint64_t* svh_rows,
                                       const void* spans, const int* rows,
                                       const float* weights, int n_spans, int n,
                                       void* stream) {
    if (n_spans <= 0) return;
    pf_rows_had_out_wsum_kernel<<<row_grid(n, n_spans), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        t, svh_rows, static_cast<const TokenSpan*>(spans), rows, weights, n);
}

}  // extern "C"
