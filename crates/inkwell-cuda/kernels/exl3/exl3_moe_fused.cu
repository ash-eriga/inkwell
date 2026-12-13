// Fused routed-expert EXL3 chains (one launch per MoE half, DESIGN §5).
//
// The engine's per-expert chain costs ~10 launches per (row, expert) pair —
// at M=4 that is ~320 launches per layer, and the launch tax dwarfs the
// trellis math. These kernels run the whole `had_in -> gemv -> had_out`
// chain for one expert (all rows that drew it, decode amortized) inside a
// single block. The GEMV stage is `exl3_sgemv.cuh`'s stream-decode core
// (warp per tile column, the item's rows staged as x planes so each lane
// decodes its 8 windows once per tile row): the same per-row FFMA order as
// the M=1 sgemv kernel, so batched rows stay bit-equal to serial rows, and
// the per-row affine epilogue matches the split gemv's `finish` before the
// output butterfly.
//
//   q4_moe_gate_up_kernel: grid (items, 2) — one expert's gate or up
//     projection (n <= 512) into the pair-adjacent `gu` plane.
//   q4_moe_down_kernel:    grid (items, n/128) — the down projection, one
//     128-output chunk per block (n can exceed smem), activations already
//     silu'd into `act`.
//
// Item inputs are host-built per MoE call, grouped by row count so every
// launch's NP matches its rows exactly (no padded MAC work).

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exl3_common.cuh"
#include "exl3_sgemv.cuh"

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;

// The 128-point butterfly over sm[t] (t in [0,128)); a 256-thread block
// runs two independent halves (h = threadIdx.x >> 7). Every stage syncs the
// whole block, so both halves must iterate in lockstep.
__device__ __forceinline__ void butterfly128(float* sm, int t) {
#pragma unroll
    for (int s = 1; s < 128; s <<= 1) {
        const float u = (t & s) ? sm[t - s] - sm[t] : sm[t] + sm[t + s];
        __syncthreads();
        sm[t] = u;
        __syncthreads();
    }
}

// out[j][e] = H128 * (suh .* x[row_of(pairs[j])]) / sqrt(128) over the
// item's np rows; two 128-blocks per pass (block halves h). `x` is
// row-indexed ([rows][k]), so a pair id divides by `n_use`. Precondition:
// k/128 is even (both halves take the same number of passes).
__device__ __forceinline__ void had_in_pairs(const float* x, const int* pairs,
                                             int n_use, const uint16_t* suh,
                                             float* out, int k, int np,
                                             float (*sm)[128]) {
    const int t = static_cast<int>(threadIdx.x);
    const int h = t >> 7, tt = t & 127;
    for (int j = 0; j < np; ++j) {
        const float* xr = x + static_cast<size_t>(pairs[j] / n_use) * k;
        float* orow = out + static_cast<size_t>(j) * k;
        for (int blk = h; blk < (k >> 7); blk += 2) {
            const int e = blk * 128 + tt;
            sm[h][tt] = xr[e] * __half2float(__ushort_as_half(suh[e]));
            __syncthreads();
            butterfly128(sm[h], tt);
            orow[e] = sm[h][tt] * kInvSqrt128;
            __syncthreads();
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
template <int NP>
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
                switch (ka * 2 + halfk) {
                    case 3: exl3::sgemv::run<1, 1, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 4: exl3::sgemv::run<2, 0, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 5: exl3::sgemv::run<2, 1, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 6: exl3::sgemv::run<3, 0, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 7: exl3::sgemv::run<3, 1, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 8: exl3::sgemv::run<4, 0, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 10: exl3::sgemv::run<5, 0, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    case 11: exl3::sgemv::run<5, 1, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
                    default: exl3::sgemv::run<6, 0, NP>(trel, tn, tn_i, tk_lo, tk_hi, xs, tk * 16, tk_lo * 16, a0, a1); break;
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
// gate/up: grid (items, 2), block 256, n <= 512 (one full output row staged).
// ---------------------------------------------------------------------------
template <int NP>
__global__ void __launch_bounds__(256) q4_moe_gate_up_kernel(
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
    __shared__ float tstage[NP][512];

    // device-pager launch: this class's items occupy [base, base+count); the
    // grid covers the draw upper bound, so blocks past the count exit before
    // touching the trellis
    const int item = seg[2 * (NP - 1)] + static_cast<int>(blockIdx.x);
    if (static_cast<int>(blockIdx.x) >= seg[2 * (NP - 1) + 1]) return;
    const int proj = blockIdx.y;
    const int tid = static_cast<int>(threadIdx.x);
    const int np = item_np[item];
    if (np == 0) return;
    const int* pairs = item_pairs + item * 4;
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
    float* xh_item =
        xh_buf + (static_cast<size_t>(item) * 2 + proj) * NP * k;

    had_in_pairs(x, pairs, n_use, suh, xh_item, k, np, sm2);
    __syncthreads();

    // stage the item's rows as sgemv x planes; per-z sum(x) exactly as the
    // split gemv computes it (nky = 2 when the engine's tk split applies)
    for (int e = tid; e < np * k; e += 256) xs[e] = xh_item[e];
    const int nky = (tk >= 128) ? 2 : 1;
    const int tkc = (tk + nky - 1) / nky;
    float sx0[NP], sx1[NP], sx[NP][2];
    {
        const int hi0 = min(tkc, tk);
        exl3::block_sum_rows<NP>(xh_item, k, 0, hi0 * 4, red, sx0);
        if (nky == 2) {
            const int hi1 = min(2 * tkc, tk);
            exl3::block_sum_rows<NP>(xh_item, k, tkc * 16, (hi1 - tkc) * 4, red, sx1);
        }
    }
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        sx[j][0] = sx0[j];
        sx[j][1] = (nky == 2) ? sx1[j] : 0.f;
    }
    __syncthreads();

    sgemv_rounds<NP>(trel, xs, &tstage[0][0], 512, tn, tk, ka, halfk,
                     (tn + 7) / 8, 0, nky, tkc, sx, kinv, koff);
    __syncthreads();

    // output butterfly + svh, per (row, 128-block); gu rows are pair-indexed
    // with the gate and up halves adjacent (swiglu_pair reads them so).
    // Both halves iterate in lockstep (odd task counts pad with a no-op).
    const int h = tid >> 7, tt = tid & 127;
    const int per = n >> 7;
    const int tasks = np * per;
    const int tb = tasks + (tasks & 1);
    for (int task = h; task < tb; task += 2) {
        const int j = task / per, b = task % per;
        sm2[h][tt] = (task < tasks) ? tstage[j][b * 128 + tt] : 0.f;
        __syncthreads();
        butterfly128(sm2[h], tt);
        if (task < tasks) {
            const int col = b * 128 + tt;
            float* grow = gu + static_cast<size_t>(pairs[j]) * (2 * n) +
                          static_cast<size_t>(proj) * n;
            grow[col] = sm2[h][tt] * kInvSqrt128
                * __half2float(__ushort_as_half(svh[col]));
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// down: grid (items, n/128), block 256. One 128-output chunk per block (the
// chunk's two 64-column rounds fill one butterfly block); activations are
// the silu'd `act` plane ([rows*n_use][k] f32); k <= 512.
// ---------------------------------------------------------------------------
template <int NP>
__global__ void __launch_bounds__(256) q4_moe_down_kernel(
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
    const int* pairs = item_pairs + item * 4;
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
    {
        const int h = tid >> 7, tt = tid & 127;
        for (int j = 0; j < np; ++j) {
            const float* xr = act + static_cast<size_t>(pairs[j]) * k;
            float* xrow = xs + static_cast<size_t>(j) * k;
            for (int blk = h; blk < (k >> 7); blk += 2) {
                const int e = blk * 128 + tt;
                sm2[h][tt] = xr[e] * __half2float(__ushort_as_half(suh[e]));
                __syncthreads();
                butterfly128(sm2[h], tt);
                xrow[e] = sm2[h][tt] * kInvSqrt128;
                __syncthreads();
            }
        }
    }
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
        sm2[h][tt] = (j < np) ? tstage[j][tt] : 0.f;
        __syncthreads();
        butterfly128(sm2[h], tt);
        if (j < np) {
            const int col = chunk * 128 + tt;
            dn[static_cast<size_t>(pairs[j]) * n + col] = sm2[h][tt] * kInvSqrt128
                * __half2float(__ushort_as_half(svh[col]));
        }
        __syncthreads();
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// launchers: NP dispatch per row-count group (Qwen4 expert tiers ka 2 and 4;
// the sgemv core covers every shipped rate, so no WM split is needed).
// ---------------------------------------------------------------------------
namespace {

template <int NP>
void launch_gu(const void* bank, long long slot_bytes,
               const int* item_slot, const int* item_pairs, const int* item_np,
               const int* seg, const float* x, float* gu, float* xh,
               int n_items, int rows,
               int n_use, int k, int n, int ka, int halfk, long long ogt,
               long long ogs, long long ogv, long long out, long long ous,
               long long ouv, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(n_items), 2);
    q4_moe_gate_up_kernel<NP><<<grid, 256, static_cast<size_t>(NP) * k * 4, st>>>(
        (const uint8_t*)bank, slot_bytes, item_slot, item_pairs, item_np, seg, x,
        gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous, ouv);
}

template <int NP>
void launch_dn(const void* bank, long long slot_bytes,
               const int* item_slot, const int* item_pairs, const int* item_np,
               const int* seg, const float* act, float* dn, int n_items, int rows, int n_use,
               int k, int n, int ka, int halfk, long long ot, long long os,
               long long ov, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(n_items),
                    static_cast<unsigned>(n >> 7));
    q4_moe_down_kernel<NP><<<grid, 256, static_cast<size_t>(NP) * k * 4, st>>>(
        (const uint8_t*)bank, slot_bytes, item_slot, item_pairs, item_np, seg, act,
        dn, rows, n_use, k, n, ka, halfk, ot, os, ov);
}

}  // namespace

extern "C" void inkwell_q4_moe_gate_up(const void* bank, long long slot_bytes,
                                       const int* item_slot,
                                       const int* item_pairs, const int* item_np,
                                       const int* seg, int np, const float* x,
                                       float* gu,
                                       float* xh, int n_items, int rows,
                                       int n_use, int k, int n, int ka,
                                       int halfk, long long ogt, long long ogs,
                                       long long ogv, long long out,
                                       long long ous, long long ouv,
                                       void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (np) {
        case 1: launch_gu<1>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                             n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                             ouv, st);
            break;
        case 2: launch_gu<2>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                             n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                             ouv, st);
            break;
        case 3: launch_gu<3>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                             n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                             ouv, st);
            break;
        default: launch_gu<4>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, x, gu, xh,
                              n_items, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv, out, ous,
                              ouv, st);
            break;
    }
}

extern "C" void inkwell_q4_moe_down(const void* bank, long long slot_bytes,
                                    const int* item_slot, const int* item_pairs,
                                    const int* item_np, const int* seg, int np,
                                    const float* act,
                                    float* dn, int n_items, int rows, int n_use,
                                    int k, int n, int ka, int halfk,
                                    long long ot, long long os, long long ov,
                                    void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (np) {
        case 1: launch_dn<1>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                             n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
        case 2: launch_dn<2>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                             n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
        case 3: launch_dn<3>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                             n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
        default: launch_dn<4>(bank, slot_bytes, item_slot, item_pairs, item_np, seg, act, dn,
                              n_items, rows, n_use, k, n, ka, halfk, ot, os, ov, st);
            break;
    }
}
