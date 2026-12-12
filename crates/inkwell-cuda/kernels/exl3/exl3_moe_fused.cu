// Fused routed-expert EXL3 chains (one launch per MoE half, DESIGN §5).
//
// The engine's per-expert chain costs ~10 launches per (row, expert) pair —
// at M=4 that is ~320 launches per layer, and the launch tax dwarfs the
// trellis math. These kernels run the whole `had_in -> gemv -> had_out`
// chain for one expert (all rows that drew it, decode amortized) inside a
// single block, reusing `exl3_common.cuh`'s decode helpers bit-identically:
// the same `tile_row` MAC order, the same per-z affine epilogue, the same
// ascending z-sum before the output butterfly, so every row's result equals
// the per-expert chain's result exactly.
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

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr int kTB = 8;              // trellis tile-rows per batch
constexpr int kXStride = kTB * 16;  // staged activation row width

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
    const int t = threadIdx.x;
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

// Stage the batch's permuted activations: xs[buf][tt][r16*16 + slot] holds
// the four rows lane m dots (rows 2m, 2m+1, 2m+8, 2m+9 of tile-row r16).
template <int NP>
__device__ __forceinline__ void stage_x(float (*xs)[NP][kXStride], int tid,
                                        const float* src, int k, int np,
                                        int tk_lo, int tk_hi, int bi, int buf) {
    for (int idx = tid; idx < NP * kXStride; idx += 256) {
        const int tt = idx / kXStride;
        const int rem = idx % kXStride;
        const int r16 = rem >> 4;
        const int r = rem & 15;
        const int slot = 4 * ((r & 7) >> 1) + (r & 1) + ((r & 8) ? 2 : 0);
        const int g_row = tk_lo + bi * kTB + r16;
        xs[buf][tt][r16 * 16 + slot] =
            (tt < np && g_row < tk_hi)
                ? src[static_cast<size_t>(tt) * k + g_row * 16 + r]
                : 0.f;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// gate/up: grid (items, 2), block 256, n <= 512 (one full output row staged).
// ---------------------------------------------------------------------------
template <int NP, int WM, bool PAIRED>
__global__ void __launch_bounds__(256) q4_moe_gate_up_kernel(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const float* __restrict__ x,
    float* __restrict__ gu, float* __restrict__ xh_buf, int rows, int n_use,
    int k, int n, int ka, int halfk, long long off_gt, long long off_gs,
    long long off_gv, long long off_ut, long long off_us, long long off_uv) {
    constexpr int DEPTH = 2;
    using SL = exl3::Slots<kTB, WM>;
    __shared__ exl3::Ring<kTB, WM> ring;
    __shared__ float xs[2][NP][kXStride];
    __shared__ float red[8 * NP];
    __shared__ float sm2[2][128];
    __shared__ float tstage[NP][512];

    const int item = blockIdx.x;
    const int proj = blockIdx.y;
    const int tid = threadIdx.x;
    const int g = tid >> 6, c = (tid & 63) >> 2, m = tid & 3;
    const int np = item_np[item];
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
    const int w = exl3::words_of(ka, halfk);
    const int nky = (tk >= 128) ? 2 : 1;
    const int tkc = (tk + nky - 1) / nky;
    const exl3::WinGeo geo = exl3::win_geo(c, m, ka, halfk);
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    SL sl;
    sl.init(tid, w);
    float* xh_item =
        xh_buf + (static_cast<size_t>(item) * 2 + proj) * NP * k;

    had_in_pairs(x, pairs, n_use, suh, xh_item, k, np, sm2);
    __syncthreads();

    // per-z sum(xh): the affine epilogue applies per z slice exactly as the
    // split gemv does (t[z] = KINV * s + KOFF * sx[z]), then the z slices
    // sum in ascending order before the output butterfly.
    float sx0[NP], sx1[NP];
    {
        const int hi0 = min(tkc, tk);
        exl3::block_sum_rows<NP>(xh_item, k, 0, hi0 * 4, red, sx0);
        if (nky == 2) {
            const int hi1 = min(2 * tkc, tk);
            exl3::block_sum_rows<NP>(xh_item, k, tkc * 16, (hi1 - tkc) * 4, red,
                                     sx1);
        }
    }

    const auto load = [&](int bi, int z, int round, uint4 (&dst)[SL::NS]) {
        const int tk_lo = z * tkc;
        const int tk_hi = min(tk_lo + tkc, tk);
#pragma unroll
        for (int j = 0; j < SL::NS; ++j) {
            dst[j] = make_uint4(0u, 0u, 0u, 0u);
            if (sl.g[j] >= 0) {
                const int row = tk_lo + bi * kTB + sl.r[j];
                const int gtile = round * 4 + sl.g[j];
                if (gtile < tn && row < tk_hi) {
                    dst[j] = *reinterpret_cast<const uint4*>(
                        trel + (static_cast<size_t>(row) * tn + gtile) *
                                       static_cast<size_t>(w) +
                               sl.q[j] * 4);
                }
            }
        }
    };

    uint4 pf[DEPTH][SL::NS];
    const int nrounds = (tn + 3) / 4;
    for (int round = 0; round < nrounds; ++round) {
        const bool live = (round * 4 + g) < tn;
        float s0[NP], s1[NP];
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            s0[j] = 0.f;
            s1[j] = 0.f;
        }
        for (int z = 0; z < nky; ++z) {
            const int tk_lo = z * tkc;
            const int tk_hi = min(tk_lo + tkc, tk);
            const int nbz = (tk_hi - tk_lo + kTB - 1) / kTB;
            float (&s)[NP] = (z == 0) ? s0 : s1;
            if (nbz > 0) {
                stage_x<NP>(xs, tid, xh_item, k, np, tk_lo, tk_hi, 0, 0);
            }
#pragma unroll
            for (int jj = 0; jj < DEPTH; ++jj) {
                if (jj < nbz) load(jj, z, round, pf[jj]);
            }
            ring.template store<SL::NS>(0, sl, pf[0]);
            __syncthreads();
            for (int b0 = 0; b0 < nbz; b0 += DEPTH) {
#pragma unroll
                for (int jj = 0; jj < DEPTH; ++jj) {
                    const int bi = b0 + jj;
                    if (bi >= nbz) break;
                    if (bi + DEPTH < nbz) load(bi + DEPTH, z, round, pf[jj]);
                    if (live) {
                        const int nrows = tk_hi - tk_lo - bi * kTB;
                        if (nrows >= kTB) {
                            exl3::batch_full<NP, kTB, WM>(ring, bi & 1, g, geo,
                                                          PAIRED,
                                                          &xs[bi & 1][0][0],
                                                          kXStride, m, s);
                        } else {
                            exl3::batch_tail<NP, kTB, WM>(ring, bi & 1, g, geo,
                                                          PAIRED,
                                                          &xs[bi & 1][0][0],
                                                          kXStride, m, s,
                                                          nrows);
                        }
                    }
                    if (bi + 1 < nbz) {
                        stage_x<NP>(xs, tid, xh_item, k, np, tk_lo, tk_hi,
                                    bi + 1, (bi + 1) & 1);
                        ring.template store<SL::NS>((bi + 1) & 1, sl,
                                           pf[(jj + 1) % DEPTH]);
                        __syncthreads();
                    }
                }
            }
            __syncthreads();
        }
        // the 4-lane reduce + per-z affine (exactly the split gemv's
        // `finish`), then the ascending z sum
        exl3::finish<NP>(s0, sx0, kinv, koff);
        if (nky == 2) {
            exl3::finish<NP>(s1, sx1, kinv, koff);
        }
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            float v = s0[j];
            if (nky == 2) {
                v += s1[j];
            }
            if (m == 0) {
                tstage[j][round * 64 + g * 16 + c] = v;
            }
        }
        __syncthreads();
    }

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
template <int NP, int WM, bool PAIRED>
__global__ void __launch_bounds__(256) q4_moe_down_kernel(
    const uint8_t* __restrict__ bank, long long slot_bytes,
    const int* __restrict__ item_slot, const int* __restrict__ item_pairs,
    const int* __restrict__ item_np, const float* __restrict__ act,
    float* __restrict__ dn, int rows, int n_use, int k, int n, int ka,
    int halfk, long long off_t, long long off_suh, long long off_svh) {
    constexpr int DEPTH = 2;
    using SL = exl3::Slots<kTB, WM>;
    __shared__ exl3::Ring<kTB, WM> ring;
    __shared__ float xs[2][NP][kXStride];
    __shared__ float red[8 * NP];
    __shared__ float sm2[2][128];
    __shared__ float xd_s[NP][512];
    __shared__ float tstage[NP][128];

    const int item = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;
    const int g = tid >> 6, c = (tid & 63) >> 2, m = tid & 3;
    const int np = item_np[item];
    const int* pairs = item_pairs + item * 4;
    const uint8_t* slot_base =
        bank + static_cast<long long>(item_slot[item]) * slot_bytes;
    const uint32_t* trel = reinterpret_cast<const uint32_t*>(slot_base + off_t);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(slot_base + off_suh);
    const uint16_t* svh = reinterpret_cast<const uint16_t*>(slot_base + off_svh);
    const int tk = k >> 4, tn = n >> 4;
    const int w = exl3::words_of(ka, halfk);
    const exl3::WinGeo geo = exl3::win_geo(c, m, ka, halfk);
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    SL sl;
    sl.init(tid, w);

    // the item's activations, had-transformed into smem (down's k never
    // reaches the engine's tk >= 128 split rule)
    {
        const int h = tid >> 7, tt = tid & 127;
        for (int j = 0; j < np; ++j) {
            const float* xr = act + static_cast<size_t>(pairs[j]) * k;
            for (int blk = h; blk < (k >> 7); blk += 2) {
                const int e = blk * 128 + tt;
                sm2[h][tt] = xr[e] * __half2float(__ushort_as_half(suh[e]));
                __syncthreads();
                butterfly128(sm2[h], tt);
                xd_s[j][e] = sm2[h][tt] * kInvSqrt128;
                __syncthreads();
            }
        }
    }
    __syncthreads();

    float sx0[NP];
    exl3::block_sum_rows<NP>(&xd_s[0][0], k, 0, tk * 4, red, sx0);

    const auto load = [&](int bi, int round, uint4 (&dst)[SL::NS]) {
#pragma unroll
        for (int j = 0; j < SL::NS; ++j) {
            dst[j] = make_uint4(0u, 0u, 0u, 0u);
            if (sl.g[j] >= 0) {
                const int row = bi * kTB + sl.r[j];
                const int gtile = chunk * 8 + round * 4 + sl.g[j];
                if (gtile < tn && row < tk) {
                    dst[j] = *reinterpret_cast<const uint4*>(
                        trel + (static_cast<size_t>(row) * tn + gtile) *
                                       static_cast<size_t>(w) +
                               sl.q[j] * 4);
                }
            }
        }
    };

    uint4 pf[DEPTH][SL::NS];
    const bool live = (chunk * 8 + g) < tn;
    const int nb = (tk + kTB - 1) / kTB;
    for (int round = 0; round < 2; ++round) {
        float s0[NP];
#pragma unroll
        for (int j = 0; j < NP; ++j) s0[j] = 0.f;
        if (nb > 0) {
            stage_x<NP>(xs, tid, &xd_s[0][0], k, np, 0, tk, 0, 0);
        }
#pragma unroll
        for (int jj = 0; jj < DEPTH; ++jj) {
            if (jj < nb) load(jj, round, pf[jj]);
        }
        ring.template store<SL::NS>(0, sl, pf[0]);
        __syncthreads();
        for (int b0 = 0; b0 < nb; b0 += DEPTH) {
#pragma unroll
            for (int jj = 0; jj < DEPTH; ++jj) {
                const int bi = b0 + jj;
                if (bi >= nb) break;
                if (bi + DEPTH < nb) load(bi + DEPTH, round, pf[jj]);
                if (live) {
                    const int nrows = tk - bi * kTB;
                    if (nrows >= kTB) {
                        exl3::batch_full<NP, kTB, WM>(ring, bi & 1, g, geo,
                                                      PAIRED, &xs[bi & 1][0][0],
                                                      kXStride, m, s0);
                    } else {
                        exl3::batch_tail<NP, kTB, WM>(ring, bi & 1, g, geo,
                                                      PAIRED, &xs[bi & 1][0][0],
                                                      kXStride, m, s0, nrows);
                    }
                }
                if (bi + 1 < nb) {
                    stage_x<NP>(xs, tid, &xd_s[0][0], k, np, 0, tk, bi + 1,
                                (bi + 1) & 1);
                    ring.template store<SL::NS>((bi + 1) & 1, sl, pf[(jj + 1) % DEPTH]);
                    __syncthreads();
                }
            }
        }
        __syncthreads();
        // 4-lane reduce + affine (the M=1 gemv's `finish`; down has one z)
        exl3::finish<NP>(s0, sx0, kinv, koff);
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            if (m == 0) {
                tstage[j][round * 64 + g * 16 + c] = s0[j];
            }
        }
        __syncthreads();
    }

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

// ---------------------------------------------------------------------------
// launchers: NP dispatch per row-count group, WM per bit rate (ka 2 and 4
// cover the Qwen4 expert tiers; other rates stay on the per-expert chain).
// ---------------------------------------------------------------------------
namespace {

template <int WM>
void launch_gu_np(int np, const void* bank, long long slot_bytes,
                  const int* item_slot, const int* item_pairs, const int* item_np,
                  const float* x, float* gu, float* xh, int n_items, int rows,
                  int n_use, int k, int n, int ka, int halfk, long long ogt,
                  long long ogs, long long ogv, long long out, long long ous,
                  long long ouv, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(n_items), 2);
    switch (np) {
        case 1:
            if (exl3::pairable_ka(ka, halfk)) {
                q4_moe_gate_up_kernel<1, WM, true><<<grid, 256, 0, st>>>(
                    (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                    item_np, x, gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs,
                    ogv, out, ous, ouv);
            } else {
                q4_moe_gate_up_kernel<1, WM, false><<<grid, 256, 0, st>>>(
                    (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                    item_np, x, gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs,
                    ogv, out, ous, ouv);
            }
            break;
        case 2:
            q4_moe_gate_up_kernel<2, WM, true><<<grid, 256, 0, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                item_np, x, gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv,
                out, ous, ouv);
            break;
        case 3:
            q4_moe_gate_up_kernel<3, WM, true><<<grid, 256, 0, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                item_np, x, gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv,
                out, ous, ouv);
            break;
        default:
            q4_moe_gate_up_kernel<4, WM, true><<<grid, 256, 0, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                item_np, x, gu, xh, rows, n_use, k, n, ka, halfk, ogt, ogs, ogv,
                out, ous, ouv);
            break;
    }
}

template <int WM>
void launch_dn_np(int np, const void* bank, long long slot_bytes,
                  const int* item_slot, const int* item_pairs,
                  const int* item_np, const float* act, float* dn, int n_items,
                  int rows, int n_use, int k, int n, int ka, int halfk,
                  long long ot, long long os, long long ov, cudaStream_t st) {
    const dim3 grid(static_cast<unsigned>(n_items),
                    static_cast<unsigned>(n >> 7));
    switch (np) {
        case 1:
            q4_moe_down_kernel<1, WM, true><<<grid, 256, 0, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                item_np, act, dn, rows, n_use, k, n, ka, halfk, ot, os, ov);
            break;
        case 2:
            q4_moe_down_kernel<2, WM, true><<<grid, 256, 0, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                item_np, act, dn, rows, n_use, k, n, ka, halfk, ot, os, ov);
            break;
        case 3:
            q4_moe_down_kernel<3, WM, true><<<grid, 256, 0, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                item_np, act, dn, rows, n_use, k, n, ka, halfk, ot, os, ov);
            break;
        default:
            q4_moe_down_kernel<4, WM, true><<<grid, 256, 0, st>>>(
                (const uint8_t*)bank, slot_bytes, item_slot, item_pairs,
                item_np, act, dn, rows, n_use, k, n, ka, halfk, ot, os, ov);
            break;
    }
}

}  // namespace

extern "C" void inkwell_q4_moe_gate_up(const void* bank, long long slot_bytes,
                                       const int* item_slot,
                                       const int* item_pairs, const int* item_np,
                                       int np, const float* x, float* gu,
                                       float* xh, int n_items, int rows,
                                       int n_use, int k, int n, int ka,
                                       int halfk, long long ogt, long long ogs,
                                       long long ogv, long long out,
                                       long long ous, long long ouv,
                                       void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ka + (halfk ? 8 : 0)) {
        case 2:
            launch_gu_np<16>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, x, gu, xh, n_items, rows, n_use, k, n, ka,
                             halfk, ogt, ogs, ogv, out, ous, ouv, st);
            break;
        case 3:
            launch_gu_np<24>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, x, gu, xh, n_items, rows, n_use, k, n, ka,
                             halfk, ogt, ogs, ogv, out, ous, ouv, st);
            break;
        case 4:
            launch_gu_np<32>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, x, gu, xh, n_items, rows, n_use, k, n, ka,
                             halfk, ogt, ogs, ogv, out, ous, ouv, st);
            break;
        default:
            launch_gu_np<48>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, x, gu, xh, n_items, rows, n_use, k, n, ka,
                             halfk, ogt, ogs, ogv, out, ous, ouv, st);
            break;
    }
}

extern "C" void inkwell_q4_moe_down(const void* bank, long long slot_bytes,
                                    const int* item_slot, const int* item_pairs,
                                    const int* item_np, int np, const float* act,
                                    float* dn, int n_items, int rows, int n_use,
                                    int k, int n, int ka, int halfk,
                                    long long ot, long long os, long long ov,
                                    void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ka + (halfk ? 8 : 0)) {
        case 2:
            launch_dn_np<16>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, act, dn, n_items, rows, n_use, k, n, ka,
                             halfk, ot, os, ov, st);
            break;
        case 3:
            launch_dn_np<24>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, act, dn, n_items, rows, n_use, k, n, ka,
                             halfk, ot, os, ov, st);
            break;
        case 4:
            launch_dn_np<32>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, act, dn, n_items, rows, n_use, k, n, ka,
                             halfk, ot, os, ov, st);
            break;
        default:
            launch_dn_np<48>(np, bank, slot_bytes, item_slot, item_pairs,
                             item_np, act, dn, n_items, rows, n_use, k, n, ka,
                             halfk, ot, os, ov, st);
            break;
    }
}
