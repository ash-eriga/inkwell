// Batched prefill EXL3 mul1 tiled GEMM (DESIGN §5, group 1).
//
// Ported from Inkwell HEAD prefill.cu: the exact fp32 cores only. The INT8
// activation (dp4a/tc) prefill variants are deliberately NOT ported — they
// trade ~10% output error for speed and violate the V0.2 accuracy contract
// (DESIGN §6: exact prefill by default).
//
// Every output accumulates tk-tile outer, r inner in the reference order; the
// decode reuses exl3_common.cuh, including the K=6 pair path. Shapes: M in
// 16..128 (narrow BM=32 / wide BM=64 tiles, both guard M tails), k and n
// multiples of 128 (the Hadamard block size the format guarantees).

#include <cstdint>
#include "exl3_prefill_k.cuh"
#include "exl3_pf_fused.cuh"

extern "C" int inkwell_q4c_pf_fused(const void* trel, const void* x, const void* dx,
                                    void* t, int m, int n, int k, int tn, int ka,
                                    void* stream);
extern "C" void inkwell_f16_dp4a_invalidate_cache();

extern "C" void inkwell_exl3_had_in_pf(const void* x, const void* suh, void* xh, int m, int k,
                                       void* stream) {
    const dim3 grid(static_cast<unsigned>((k - 1) / 512 + 1), static_cast<unsigned>(m));
    had_in_pf_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const uint16_t*>(suh), static_cast<float*>(xh), m,
        k);
}

extern "C" void inkwell_exl3_had_out_pf(const void* t, const void* svh, void* y, int m, int n,
                                        void* stream) {
    const dim3 grid(static_cast<unsigned>((n / 128 + 3) / 4), static_cast<unsigned>(m));
    had_out_pf_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const uint16_t*>(svh), static_cast<float*>(y), m,
        n);
}

extern "C" void inkwell_exl3_pf_swiglu(const float* gt, const float* ut,
    const uint16_t* gs, const uint16_t* us, const uint16_t* ds, float* xh, int rows, void* stream) {
    had_out_swiglu_had_in_kernel<<<rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        gt, ut, gs, us, ds, xh);
}

// One prefill GEMM stage: t = xh @ dec(W) with the affine epilogue. xh is
// [M, k] after had_in_pf; t is [M, n] before had_out_pf.
extern "C" void inkwell_exl3_gemm_pf(const void* trel, const void* xh, void* t, int m, int tk,
                                     int tn, int ka, int halfk, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 g(static_cast<unsigned>(tn + 3) / 4,
                 static_cast<unsigned>((m + 31) / 32));
    if (m <= 32) {
        gemm_narrow_kernel<<<g, 128, 0, st>>>(static_cast<const uint32_t*>(trel),
                                              static_cast<const float*>(xh),
                                              static_cast<float*>(t), m, tk, tn, ka, halfk);
    } else {
        const dim3 gw(static_cast<unsigned>(tn + 3) / 4, static_cast<unsigned>((m + 63) / 64));
        gemm_wide_kernel<<<gw, 128, 0, st>>>(static_cast<const uint32_t*>(trel),
                                             static_cast<const float*>(xh),
                                             static_cast<float*>(t), m, tk, tn, ka, halfk);
    }
}

static int pf_dp4a_capability() {
    static thread_local int capability = -1;
    if (capability < 0) {
        int device = 0, major = 0, minor = 0;
        capability = cudaGetDevice(&device) == cudaSuccess
            && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess
            && cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess
            ? major * 10 + minor : 0;
    }
    return capability;
}

static bool pf_dp4a_supported() { return pf_dp4a_capability() >= 61; }

static void launch_dp4a(const uint32_t* trel, const int* q, const float* scales, float* t,
    int m, int tk, int tn, int ka, int hk, cudaStream_t st) {
    const auto* xs = reinterpret_cast<const float2*>(scales);
    switch (hk == 0 ? ka : 0) {
        case 2: exl3_pf::launch_gemm_tile<2>(trel, q, xs, t, m, tk, tn, ka, hk, st); break;
        case 3: exl3_pf::launch_gemm_tile<3>(trel, q, xs, t, m, tk, tn, ka, hk, st); break;
        case 4: exl3_pf::launch_gemm_tile<4>(trel, q, xs, t, m, tk, tn, ka, hk, st); break;
        case 5: exl3_pf::launch_gemm_tile<5>(trel, q, xs, t, m, tk, tn, ka, hk, st); break;
        default: exl3_pf::launch_gemm_tile<0>(trel, q, xs, t, m, tk, tn, ka, hk, st); break;
    }
}

extern "C" int inkwell_exl3_try_gemm_pf_dp4a(const uint32_t* trel, const float* x,
    float* t, int* q, float* scales, int m, int tk, int tn, int ka, int hk, void* stream) {
    if (!pf_dp4a_supported()) return 0;
    const auto st = static_cast<cudaStream_t>(stream);
    const int blocks = m * (tk / 2);
    exl3_quant_f32_to_q8_k32<<<(blocks + 3) / 4, 128, 0, st>>>(x, q, reinterpret_cast<float2*>(scales), blocks);
    launch_dp4a(trel, q, scales, t, m, tk, tn, ka, hk, st);
    return 1;
}

// GEMM over row-major Q8 planes a fused producer already wrote.
extern "C" int inkwell_exl3_try_gemm_pf_q8(const uint32_t* trel, const int* q,
    const float* scales, float* t, int m, int tk, int tn, int ka, int hk, void* stream) {
    if (!pf_dp4a_supported()) return 0;
    launch_dp4a(trel, q, scales, t, m, tk, tn, ka, hk, static_cast<cudaStream_t>(stream));
    return 1;
}

// had_in_pf + quantization in one kernel, then the DP4A GEMM: the same values
// as had_in_pf followed by inkwell_exl3_try_gemm_pf_dp4a, without the fp32 plane.
extern "C" int inkwell_exl3_try_had_in_gemm_pf_dp4a(const uint32_t* trel, const float* x,
    const uint16_t* suh, float* t, int* q, float* scales, int m, int tk, int tn, int ka, int hk,
    void* stream) {
    if (!pf_dp4a_supported()) return 0;
    const auto st = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((tk + 31) / 32), static_cast<unsigned>(m));
    had_in_pf_kernel_q8<<<grid, 128, 0, st>>>(
        x, suh, q, reinterpret_cast<float2*>(scales), m, tk * 16, false);
    launch_dp4a(trel, q, scales, t, m, tk, tn, ka, hk, st);
    return 1;
}

extern "C" int inkwell_exl3_try_pf_fused(const uint32_t* trel, const float* x,
    const float* up, const uint16_t* s0, const uint16_t* s1, const uint16_t* s2,
    int* q, float* scales, float* t, int m, int tk, int tn, int ka, int hk, uint4* w, void* stream) {
    if (!pf_dp4a_supported()) return 0;
    const auto st = static_cast<cudaStream_t>(stream);
    if (up) {
        had_out_swiglu_had_in_kernel_q8<<<m, 128, 0, st>>>(
            x, up, s0, s1, s2, q, reinterpret_cast<float2*>(scales), m, w != nullptr);
    } else {
        const dim3 grid((tk + 31) / 32, m);
        had_in_pf_kernel_q8<<<grid, 128, 0, st>>>(
            x, s0, q, reinterpret_cast<float2*>(scales), m, tk * 16, w != nullptr);
    }
    if (w) {
        const int n = tn * 16, k = tk * 16;
        const auto* x8 = reinterpret_cast<const int8_t*>(q);
        const auto* dx = reinterpret_cast<const float2*>(scales);
        const bool paired = pf_dp4a_capability() >= 61 && hk == 0 && ka >= 2 && ka <= 5;
        bool fused = false;
        if (m > 64 && paired) {
            if (inkwell_q4c_pf_fused(trel, x8, dx, t, m, n, k, tn, ka, stream)) {
                fused = true;
            } else {
                switch (ka) {
                    case 2: exl3_pf::launch_fused<2>(trel, x8, dx, t, m, n, k, tn, st); fused = true; break;
                    case 3: exl3_pf::launch_fused<3>(trel, x8, dx, t, m, n, k, tn, st); fused = true; break;
                    case 4: exl3_pf::launch_fused<4>(trel, x8, dx, t, m, n, k, tn, st); fused = true; break;
                    case 5: exl3_pf::launch_fused<5>(trel, x8, dx, t, m, n, k, tn, st); fused = true; break;
                    default: break;
                }
            }
        }
        if (!fused) {
            inkwell_f16_dp4a_invalidate_cache();
            bool deq = false;
            if (paired) {
                switch (ka) {
                    case 2: exl3_pf::dequant_q8<2><<<dim3(tn / 4, tk / 2), 128, 0, st>>>(trel, w, tn); deq = true; break;
                    case 3: exl3_pf::dequant_q8<3><<<dim3(tn / 4, tk / 2), 128, 0, st>>>(trel, w, tn); deq = true; break;
                    case 4: exl3_pf::dequant_q8<4><<<dim3(tn / 4, tk / 2), 128, 0, st>>>(trel, w, tn); deq = true; break;
                    case 5: exl3_pf::dequant_q8<5><<<dim3(tn / 4, tk / 2), 128, 0, st>>>(trel, w, tn); deq = true; break;
                    default: break;
                }
            }
            if (!deq)
                exl3_dequant_to_q8_kernel<<<dim3(tn / 4, tk / 2), 128, 0, st>>>(
                    trel, w, tn, ka, hk);
            if (m > 64)
                exl3_q8_gemm_wide_kernel<128, 256><<<dim3(tn / 4, (m + 127) / 128), 256, 0, st>>>(
                    w, x8, dx, t, n, k, m);
            else
                exl3_q8_gemm_wide_kernel<64, 128><<<tn / 4, 128, 0, st>>>(w, x8, dx, t, n, k, m);
        }
    } else {
        launch_dp4a(trel, q, scales, t, m, tk, tn, ka, hk, st);
    }
    return 1;
}

#include "exl3_grouped.cuh"
#include "exl3_grouped_k2.cuh"

extern "C" int inkwell_q4c_grouped_r8_k2(const void* bank, const void* desc, const void* xh,
                                         void* out, const void* geom, int tiles, int down,
                                         void* stream);
extern "C" int inkwell_q4c_grouped_k2(const void* bank, const void* desc, const void* xh,
                                      void* out, const void* geom, int tiles, int down,
                                      void* stream);
extern "C" int inkwell_q4c_grouped_r32_k2(const void* bank, const void* desc, const void* xh,
                                          void* out, const void* geom, int tiles, int down,
                                          void* stream);
extern "C" int inkwell_q4c_grouped_wide_k2(const void* bank, const void* desc, const void* xh,
                                           void* out, const void* geom, int tiles, int down,
                                           void* stream);

extern "C" int inkwell_exl3_grouped_supported() { return pf_dp4a_supported(); }

extern "C" void inkwell_exl3_grouped(const float* x, const char* bank,
    const int* desc, char* xh, float* gu, float* raw, float* dn,
    const GroupedGeom* geom, int tiles, int n_use, int rows, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    const bool dp4a = pf_dp4a_capability() >= 61;
    const bool gu_k2 = dp4a && geom->p[0].ka == 2 && geom->p[0].hk == 0
                              && geom->p[1].ka == 2 && geom->p[1].hk == 0;
    const bool down_k2 = dp4a && geom->p[2].ka == 2 && geom->p[2].hk == 0;
    // rows 8/32 only have the K=2 fast kernels; fail closed rather than
    // launching them with a non-K=2 descriptor.
    if ((rows == 32 || rows == 8) && (!gu_k2 || !down_k2)) return;
    if (rows == 64) {
        grouped_had_in_q8<64><<<dim3(4,16,tiles*2),128,0,st>>>(x,bank,desc,xh,*geom,n_use);
        if (gu_k2) {
            if (!inkwell_q4c_grouped_wide_k2(bank,desc,xh,gu,geom,tiles,0,stream))
                exl3_grouped_k2::grouped_moe_dp4a_wide_k2<false><<<dim3(8,2,tiles),256,0,st>>>(bank,desc,xh,gu,*geom);
        } else {
            grouped_moe_dp4a_wide<false><<<dim3(8,2,tiles),256,0,st>>>(bank,desc,xh,gu,*geom);
        }
        grouped_swiglu_q8<64><<<dim3(16,tiles),128,0,st>>>(gu,bank,desc,xh,*geom);
        if (down_k2) {
            if (!inkwell_q4c_grouped_wide_k2(bank,desc,xh,raw,geom,tiles,1,stream))
                exl3_grouped_k2::grouped_moe_dp4a_wide_k2<true><<<dim3(32,1,tiles),256,0,st>>>(bank,desc,xh,raw,*geom);
        } else {
            grouped_moe_dp4a_wide<true><<<dim3(32,1,tiles),256,0,st>>>(bank,desc,xh,raw,*geom);
        }
        grouped_had_out_scatter<64><<<dim3(4,16,tiles),128,0,st>>>(raw,dn,bank,desc,*geom);
        return;
    }
    if (rows == 32) {
        grouped_had_in_q8<32><<<dim3(4,8,tiles*2),128,0,st>>>(x,bank,desc,xh,*geom,n_use);
        if (!inkwell_q4c_grouped_r32_k2(bank,desc,xh,gu,geom,tiles,0,stream))
            exl3_grouped_k2::grouped_moe_dp4a_r32_k2<false><<<dim3(8,2,tiles),128,0,st>>>(bank,desc,xh,gu,*geom);
        grouped_swiglu_q8<32><<<dim3(8,tiles),128,0,st>>>(gu,bank,desc,xh,*geom);
        if (!inkwell_q4c_grouped_r32_k2(bank,desc,xh,raw,geom,tiles,1,stream))
            exl3_grouped_k2::grouped_moe_dp4a_r32_k2<true><<<dim3(32,1,tiles),128,0,st>>>(bank,desc,xh,raw,*geom);
        grouped_had_out_scatter<32><<<dim3(4,8,tiles),128,0,st>>>(raw,dn,bank,desc,*geom);
        return;
    }
    if (rows == 8) {
        grouped_had_in_q8<8><<<dim3(4,2,tiles*2),128,0,st>>>(x,bank,desc,xh,*geom,n_use);
        if (!inkwell_q4c_grouped_r8_k2(bank,desc,xh,gu,geom,tiles,0,stream))
            exl3_grouped_k2::grouped_moe_dp4a_r8_k2<false><<<dim3(8,2,tiles),64,0,st>>>(bank,desc,xh,gu,*geom);
        grouped_swiglu_q8<8><<<dim3(2,tiles),128,0,st>>>(gu,bank,desc,xh,*geom);
        if (!inkwell_q4c_grouped_r8_k2(bank,desc,xh,raw,geom,tiles,1,stream))
            exl3_grouped_k2::grouped_moe_dp4a_r8_k2<true><<<dim3(32,1,tiles),64,0,st>>>(bank,desc,xh,raw,*geom);
        grouped_had_out_scatter<8><<<dim3(4,2,tiles),128,0,st>>>(raw,dn,bank,desc,*geom);
        return;
    }
    grouped_had_in_q8<16><<<dim3(4,4,tiles*2),128,0,st>>>(x,bank,desc,xh,*geom,n_use);
    if (gu_k2) {
        if (!inkwell_q4c_grouped_k2(bank,desc,xh,gu,geom,tiles,0,stream))
            exl3_grouped_k2::grouped_moe_dp4a_k2<false><<<dim3(8,2,tiles),64,0,st>>>(bank,desc,xh,gu,*geom);
    } else {
        grouped_moe_dp4a<false><<<dim3(4,2,tiles),128,0,st>>>(bank,desc,xh,gu,*geom);
    }
    grouped_swiglu_q8<16><<<dim3(4,tiles),128,0,st>>>(gu,bank,desc,xh,*geom);
    if (down_k2) {
        if (!inkwell_q4c_grouped_k2(bank,desc,xh,raw,geom,tiles,1,stream))
            exl3_grouped_k2::grouped_moe_dp4a_k2<true><<<dim3(32,1,tiles),64,0,st>>>(bank,desc,xh,raw,*geom);
    } else {
        grouped_moe_dp4a<true><<<dim3(16,1,tiles),128,0,st>>>(bank,desc,xh,raw,*geom);
    }
    grouped_had_out_scatter<16><<<dim3(4,4,tiles),128,0,st>>>(raw,dn,bank,desc,*geom);
}
