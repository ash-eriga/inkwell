// Fused routed-expert EXL3 chain kernels shared by the clang runtime build
// and the nvcc q4 cubin module (cubin/exl3_q4_cubin.cu). Extracted verbatim
// from exl3_moe_fused.cu; the .cu keeps only the launchers.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3_common.cuh"
#include "exl3_sgemv.cuh"

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;

// Keep the first five stages in registers. The last two read the four
// warp results in the original operand order, without overwriting them.
__device__ __forceinline__ float butterfly128(float* sm, int t, float v) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, v, s);
        v = (t & s) ? peer - v : v + peer;
    }
    __syncthreads();
    sm[t] = v;
    __syncthreads();
    const int lane = t & 31;
    const float a = sm[lane], b = sm[lane + 32];
    const float c = sm[lane + 64], d = sm[lane + 96];
    const float lo = (t & 32) ? a - b : a + b;
    const float hi = (t & 32) ? c - d : c + d;
    return (t & 64) ? lo - hi : lo + hi;
}

// Keep the four warp-sized quarters in registers so each H128 block can
// complete without sharing intermediate values with another warp.
__device__ __forceinline__ void had_in_pairs(const float* x, const int* pairs,
                                             int n_use, const uint16_t* suh,
                                             float* out, int k, int np) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int j = 0; j < np; ++j) {
        const float* xr = x + static_cast<size_t>(pairs[j] / n_use) * k;
        float* orow = out + static_cast<size_t>(j) * k;
        for (int blk = warp; blk < (k >> 7); blk += (static_cast<int>(blockDim.x) >> 5)) {
            const int e = blk * 128 + lane;
            float v[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int col = e + q * 32;
                v[q] = __ldg(&xr[col]) * __half2float(__ushort_as_half(__ldg(&suh[col])));
            }
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float peer = __shfl_xor_sync(0xffffffffu, v[q], s);
                    v[q] = (lane & s) ? peer - v[q] : v[q] + peer;
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = (q & 1) ? v[0] - v[1] : v[0] + v[1];
                const float hi = (q & 1) ? v[2] - v[3] : v[2] + v[3];
                orow[e + q * 32] = ((q & 2) ? lo - hi : lo + hi) * kInvSqrt128;
            }
        }
    }
}

// sgemv rounds for one expert projection: each warp owns tile column
// tn_i = tile_base + round*8 + warp. The k range splits over `nky` z slices
// (tkc rows each) exactly like the split gemv the engine chain runs: each z
// accumulates its own dot, gets the per-z affine (finish), and the z slices
// sum in ascending order before the output butterfly — the rounding match
// with the per-expert chain keeps fused rows within the 1e-5 chain gate.
// Lane results land in `tstage[j * tstage_stride + (tn_i - tile_base)*16
// + (lane>>2)]` (+8); sx[tt][z] holds each row's per-z sum(x).
template <int NP, int KA = 0, bool PTR = false>
__device__ __forceinline__ void sgemv_rounds(const uint32_t* trel, const float* xs,
                                             float* tstage, int tstage_stride,
                                             int tn, int tk, int ka,
                                             int halfk, int rounds, int tile_base,
                                             int nky, int tkc,
                                             const float (&sx)[NP][2], float kinv,
                                             float koff) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int round = 0; round < rounds; ++round) {
        const int tn_i = tile_base + round * 8 + warp;
        float v0[NP], v1[NP];
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            v0[j] = 0.f;
            v1[j] = 0.f;
        }
        if (tn_i < tn) {
            for (int z = 0; z < nky; ++z) {
                const int tk_lo = z * tkc;
                const int tk_hi = min(tk_lo + tkc, tk);
                float a0[NP], a1[NP];
#pragma unroll
                for (int j = 0; j < NP; ++j) {
                    a0[j] = 0.f;
                    a1[j] = 0.f;
                }
                if constexpr (KA != 0) {
                    exl3::sgemv::run_selected<KA, 0, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs,
                                               tk * 16, tk_lo * 16, a0, a1);
                } else switch (ka * 2 + halfk) {
                    case 3: exl3::sgemv::run_selected<1, 1, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 4: exl3::sgemv::run_selected<2, 0, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 5: exl3::sgemv::run_selected<2, 1, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 6: exl3::sgemv::run_selected<3, 0, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 7: exl3::sgemv::run_selected<3, 1, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 8: exl3::sgemv::run_selected<4, 0, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 10: exl3::sgemv::run_selected<5, 0, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 11: exl3::sgemv::run_selected<5, 1, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    default: exl3::sgemv::run_selected<6, 0, NP, PTR>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                }
#pragma unroll
                for (int j = 0; j < NP; ++j) {
                    a0[j] += __shfl_xor_sync(0xffffffffu, a0[j], 1);
                    a1[j] += __shfl_xor_sync(0xffffffffu, a1[j], 1);
                    a0[j] += __shfl_xor_sync(0xffffffffu, a0[j], 2);
                    a1[j] += __shfl_xor_sync(0xffffffffu, a1[j], 2);
                }
#pragma unroll
                for (int j = 0; j < NP; ++j) {
                    v0[j] += fmaf(kinv, a0[j], koff * sx[j][z]);
                    v1[j] += fmaf(kinv, a1[j], koff * sx[j][z]);
                }
            }
        }
        if (tn_i < tn && (lane & 3) == 0) {
#pragma unroll
            for (int j = 0; j < NP; ++j) {
                float* dst = &tstage[static_cast<size_t>(j) * tstage_stride
                                     + static_cast<size_t>(tn_i - tile_base) * 16
                                     + static_cast<size_t>(lane >> 2)];
                dst[0] = v0[j];
                dst[8] = v1[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// gate/up: grid (items, 2, n/128), block 256.
// ---------------------------------------------------------------------------
template <int NP, int KA>
__device__ __forceinline__ void q4_moe_gate_up_body(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const int* __restrict__ seg,
    const float* __restrict__ x,
    float* __restrict__ gu, float* __restrict__ xh_buf, int rows, int n_use,
    int k, int n, int ka, int halfk, long long off_gt, long long off_gs,
    long long off_gv, long long off_ut, long long off_us, long long off_uv) {
    extern __shared__ __align__(16) float xs[];  // NP planes of k floats
    __shared__ float red[8 * NP];
    __shared__ float sm2[2][128];
    __shared__ float tstage[NP][128];

    // device-pager launch: this class's items occupy [base, base+count); the
    // grid covers the draw upper bound, so blocks past the count exit before
    // touching the trellis
    const int item = seg[2 * (NP - 1)] + static_cast<int>(blockIdx.x);
    if (static_cast<int>(blockIdx.x) >= seg[2 * (NP - 1) + 1]) return;
    const int proj = blockIdx.y;
    const int chunk = blockIdx.z;
    const int tid = static_cast<int>(threadIdx.x);
    const int np = item_np[item];
    if (np == 0) return;
    const int* pairs = item_pairs + item * 5;
    const long long off_t = proj ? off_ut : off_gt;
    const long long off_s = proj ? off_us : off_gs;
    const long long off_v = proj ? off_uv : off_gv;
    const uint8_t* slot_base =
        bank + static_cast<long long>(item_slot[item]) * slot_bytes;
    const uint32_t* trel = reinterpret_cast<const uint32_t*>(slot_base + off_t);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slot_base + off_s);
    const uint16_t* svh = reinterpret_cast<const uint16_t*>(slot_base + off_v);
    const int tk = k >> 4, tn = n >> 4;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    (void)xh_buf;  // Kept in the launch ABI; chunks must not share writable scratch.
    had_in_pairs(x, pairs, n_use, suh, xs, k, np);
    __syncthreads();

    // stage the item's rows as sgemv x planes; per-z sum(x) exactly as the
    // split gemv computes it (nky = 2 when the engine's tk split applies)
    const int nky = (tk >= 128) ? 2 : 1;
    const int tkc = (tk + nky - 1) / nky;
    float sx0[NP], sx1[NP], sx[NP][2];
    {
        const int hi0 = min(tkc, tk);
        exl3::block_sum_rows<NP>(xs, k, 0, hi0 * 4, red, sx0);
        if (nky == 2) {
            const int hi1 = min(2 * tkc, tk);
            exl3::block_sum_rows<NP>(xs, k, tkc * 16, (hi1 - tkc) * 4, red, sx1);
        }
    }
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        sx[j][0] = sx0[j];
        sx[j][1] = (nky == 2) ? sx1[j] : 0.f;
    }
    __syncthreads();

    sgemv_rounds<NP, KA>(trel, xs, &tstage[0][0], 128, tn, tk, ka, halfk,
                     1, chunk * 8, nky, tkc, sx, kinv, koff);
    __syncthreads();

    const int h = tid >> 7, tt = tid & 127;
    const int tb = np + (np & 1);
    for (int j = h; j < tb; j += 2) {
        const float v = butterfly128(sm2[h], tt, j < np ? tstage[j][tt] : 0.f);
        if (j < np) {
            const int col = chunk * 128 + tt;
            float* grow = gu + static_cast<size_t>(pairs[j]) * (2 * n) +
                          static_cast<size_t>(proj) * n;
            grow[col] = v * kInvSqrt128
                * __half2float(__ushort_as_half(svh[col]));
        }
        __syncthreads();
    }
}

template <int NP>
__global__ void __launch_bounds__(256) q4_moe_gate_up_kernel(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const int* __restrict__ seg,
    const float* __restrict__ x,
    float* __restrict__ gu, float* __restrict__ xh_buf, int rows, int n_use,
    int k, int n, int ka, int halfk, long long off_gt, long long off_gs,
    long long off_gv, long long off_ut, long long off_us, long long off_uv) {
    q4_moe_gate_up_body<NP, 0>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh_buf, rows, n_use,
        k, n, ka, halfk, off_gt, off_gs, off_gv, off_ut, off_us, off_uv);
}

}  // namespace

namespace exl3 {

template <int NP, int KA>
__global__ void __launch_bounds__(256) q4_moe_gate_up_rate(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const int* __restrict__ seg,
    const float* __restrict__ x,
    float* __restrict__ gu, float* __restrict__ xh_buf, int rows, int n_use,
    int k, int n, int ka, int halfk, long long off_gt, long long off_gs,
    long long off_gv, long long off_ut, long long off_us, long long off_uv) {
    q4_moe_gate_up_body<NP, KA>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh_buf, rows, n_use,
        k, n, ka, halfk, off_gt, off_gs, off_gv, off_ut, off_us, off_uv);
}

inline int gate_rate_index(int ka, int halfk) {
    return halfk == 0 && ka >= 2 && ka <= 4 ? ka - 2 : -1;
}

}  // namespace exl3

namespace {

// ---------------------------------------------------------------------------
// down: grid (items, n/128), block 256. One 128-output chunk per block (the
// chunk fills one butterfly block); activations are
// the silu'd `act` plane ([rows*n_use][k] f32); k <= 512.
// ---------------------------------------------------------------------------
template <int NP>
__device__ __forceinline__ void q4_moe_down_body(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const int* __restrict__ seg,
    const float* __restrict__ act,
    float* __restrict__ dn, int rows, int n_use, int k, int n, int ka,
    int halfk, long long off_t, long long off_suh, long long off_svh) {
    extern __shared__ __align__(16) float xs[];  // NP planes of k floats
    __shared__ float red[8 * NP];
    __shared__ float sm2[2][128];
    __shared__ float tstage[NP][128];

    const int item = seg[2 * (NP - 1)] + static_cast<int>(blockIdx.x);
    if (static_cast<int>(blockIdx.x) >= seg[2 * (NP - 1) + 1]) return;
    const int chunk = blockIdx.y;
    const int tid = static_cast<int>(threadIdx.x);
    const int np = item_np[item];
    if (np == 0) return;
    const int* pairs = item_pairs + item * 5;
    const uint8_t* slot_base =
        bank + static_cast<long long>(item_slot[item]) * slot_bytes;
    const uint32_t* trel = reinterpret_cast<const uint32_t*>(slot_base + off_t);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slot_base + off_suh);
    const uint16_t* svh = reinterpret_cast<const uint16_t*>(slot_base + off_svh);
    const int tk = k >> 4, tn = n >> 4;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);

    // the item's activations, had-transformed straight into the sgemv x
    // planes (down's k never reaches the engine's tk >= 128 split rule)
    had_in_pairs(act, pairs, 1, suh, xs, k, np);
    __syncthreads();

    float sx0[NP], sx[NP][2];
    exl3::block_sum_rows<NP>(xs, k, 0, tk * 4, red, sx0);
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        sx[j][0] = sx0[j];
        sx[j][1] = 0.f;
    }

    sgemv_rounds<NP>(trel, xs, &tstage[0][0], 128, tn, tk, ka, halfk, 1,
                     chunk * 8, 1, tk, sx, kinv, koff);
    __syncthreads();

    const int h = tid >> 7, tt = tid & 127;
    // both halves iterate in lockstep (the butterfly syncs the whole
    // block); odd np pads with a no-op pass
    const int jb = np + (np & 1);
    for (int j = h; j < jb; j += 2) {
        const float v = butterfly128(sm2[h], tt, j < np ? tstage[j][tt] : 0.f);
        if (j < np) {
            const int col = chunk * 128 + tt;
            dn[static_cast<size_t>(pairs[j]) * n + col] = v * kInvSqrt128
                * __half2float(__ushort_as_half(svh[col]));
        }
        __syncthreads();
    }
}

template <int NP>
__global__ void __launch_bounds__(256) q4_moe_down_kernel(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const int* __restrict__ seg,
    const float* __restrict__ act,
    float* __restrict__ dn, int rows, int n_use, int k, int n, int ka,
    int halfk, long long off_t, long long off_suh, long long off_svh) {
    q4_moe_down_body<NP>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act,
                         dn, rows, n_use, k, n, ka, halfk, off_t, off_suh, off_svh);
}

}  // namespace
