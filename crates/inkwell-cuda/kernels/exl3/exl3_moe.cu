// EXL3 MoE support kernels (DESIGN §5, group 1).
//
// Ported from Inkwell HEAD kernels.cu: expert staging into a pinned staging
// arena, the per-layer LFU VRAM cache resolve (uniform + variable-size kslot
// variants), the miss copy (ccopy) with direct/bank modes, and the small
// expert epilogues (situ/swiglu pair, weighted sum).
//
// Differences from the donor, both deliberate:
//  - expert blob extents arrive as launch arguments instead of the donor's
//    Inkling-only hardcoded byte counts, so Qwen4's 2048x512 experts stage
//    through the same kernels;
//  - the warp-parallel kslot variant is not ported (pager-side optimization,
//    DESIGN §4 keeps the O(1)-bucket LFU in inkwell-pager); the serial body
//    is the reference implementation.

#include <cstdint>
#include <cuda_runtime.h>

#include "exl3_common.cuh"  // words_of

namespace {

// Prefetch-bank slot marker in map[]; EXL3_DIRECT points sdescs at the
// expert's host-mapped descriptors (gemv streams the blob over PCIe).
constexpr int EXL3_PF_BASE = 0x40000000;
constexpr int EXL3_DIRECT = 0x20000000;
constexpr int KSLOT_GRAN = 6912;   // kslot arena granule (bytes)
constexpr int KSLOT_FLMAX = 256;   // free-extent list capacity

// One block per (slot, proj): copy the expert's trellis+suh+svh blob from its
// descriptors into the staging arena and repoint the staging descriptors.
__global__ void moe_stage_kernel(const uint64_t* __restrict__ descs_g,
                                 const uint64_t* __restrict__ descs_u,
                                 const uint64_t* __restrict__ descs_d,
                                 const int* __restrict__ ids, uint8_t* __restrict__ staging,
                                 uint64_t* __restrict__ sdescs_g, uint64_t* __restrict__ sdescs_u,
                                 uint64_t* __restrict__ sdescs_d, long long trel_tiles,
                                 int suh_b_gu, int svh_b_gu, int suh_b_d, int svh_b_d,
                                 long long stage_proj) {
    const int slot = blockIdx.x / 3;
    const int proj = blockIdx.x % 3;
    const uint64_t* src = proj == 0 ? descs_g : (proj == 1 ? descs_u : descs_d);
    uint64_t* sd = proj == 0 ? sdescs_g : (proj == 1 ? sdescs_u : sdescs_d);
    const uint64_t* d = src + ids[slot] * 4;
    const int ka = static_cast<int>(d[3] & 0xff);
    const int halfk = static_cast<int>((d[3] >> 8) & 1);
    const size_t trel_b = static_cast<size_t>(trel_tiles)
        * static_cast<size_t>(exl3::words_of(ka, halfk)) * 4;
    const size_t suh_b = static_cast<size_t>(proj == 2 ? suh_b_d : suh_b_gu);
    const size_t svh_b = static_cast<size_t>(proj == 2 ? svh_b_d : svh_b_gu);
    uint8_t* dst = staging + static_cast<size_t>(slot * 3 + proj) * static_cast<size_t>(stage_proj);
    const auto* s0 = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(d[0]));
    const auto* s1 = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(d[1]));
    const auto* s2 = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(d[2]));
    const size_t n0 = trel_b / 16, n1 = suh_b / 16, n2 = svh_b / 16;
    auto* t0 = reinterpret_cast<uint4*>(dst);
    auto* t1 = reinterpret_cast<uint4*>(dst + trel_b);
    auto* t2 = reinterpret_cast<uint4*>(dst + trel_b + suh_b);
    const int t = threadIdx.x;
    for (size_t i = t; i < n0; i += blockDim.x) t0[i] = s0[i];
    for (size_t i = t; i < n1; i += blockDim.x) t1[i] = s1[i];
    for (size_t i = t; i < n2; i += blockDim.x) t2[i] = s2[i];
    if (t == 0) {
        uint64_t* o = sd + ids[slot] * 4;
        o[0] = reinterpret_cast<uint64_t>(dst);
        o[1] = reinterpret_cast<uint64_t>(dst + trel_b);
        o[2] = reinterpret_cast<uint64_t>(dst + trel_b + suh_b);
        o[3] = d[3];
    }
}

// Per-layer VRAM expert cache: resolve ids -> K slots, copy only misses.
// tag[v] = expert id (-1 empty); map[s] = slot chosen for ids[s];
// miss[s] = 1 when a copy is required. LFU: cnt[e] counts uses, the
// least-used unclaimed resident is evicted. Serial single-thread by design:
// k slots are few (<= 256) and the scan is trivial next to the copies.
__global__ void cache_resolve_kernel(const int* __restrict__ ids, int* __restrict__ tag,
                                     int* __restrict__ map, int* __restrict__ miss,
                                     int* __restrict__ cnt, int nslots, int k,
                                     const int* __restrict__ ptag, const int* __restrict__ pready,
                                     int* __restrict__ pf_hit, const int* __restrict__ pnexp,
                                     int key_base, int force_direct, int* __restrict__ hm) {
    if (threadIdx.x != 0) return;
    if (pnexp) nslots = *pnexp;
    if (k <= 0 || k > KSLOT_FLMAX) return;
    const int pf = pready ? *pready : 0;
    unsigned int claimed[KSLOT_FLMAX / 32];
    for (int b = 0; b < KSLOT_FLMAX / 32; ++b) claimed[b] = 0u;
    // pass 1: hits (and prefetch-bank hits) — never evict slots needed now
    for (int s = 0; s < nslots; ++s) {
        const int e = ids[s] + key_base;
        ++cnt[e];
        int v = -1;
        for (int j = 0; j < k; ++j)
            if (tag[j] == e) { v = j; break; }
        if (v < 0 && pf) {
            for (int p2 = 0; p2 < nslots; ++p2)
                if (ptag[p2] == e) { v = EXL3_PF_BASE + p2; if (pf_hit) atomicAdd(pf_hit, 1); break; }
        }
        if (v >= 0) {
            miss[s] = 0;
            map[s] = v;
            if (v >= 0 && v < k) claimed[v >> 5] |= 1u << (v & 31);
            if (hm) ++hm[0];
        } else {
            miss[s] = 1;
            map[s] = -1;
            if (hm) ++hm[1];
        }
    }
    // pass 2: evict the least-used unclaimed resident for each miss
    for (int s = 0; s < nslots; ++s) {
        if (!miss[s]) continue;
        const int e = ids[s] + key_base;
        int best = -1, bestc = 0x7fffffff;
        for (int j = 0; j < k; ++j) {
            if (claimed[j >> 5] & (1u << (j & 31))) continue;
            const int t2 = tag[j];
            const int c = (t2 < 0) ? 0 : cnt[t2];
            if (c < bestc) { bestc = c; best = j; }
        }
        if (best < 0 || force_direct) {
            map[s] = EXL3_DIRECT;
            continue;
        }
        const int v = best;
        claimed[v >> 5] |= 1u << (v & 31);
        tag[v] = e;
        map[s] = v;
        if (pf_hit) atomicAdd(pf_hit + 1, 1);
    }
}

// Variable-size kslot resolve (serial reference): the cache buffer is one
// arena of KSLOT_GRAN-byte granules, each expert's proj blob packs tightly
// (gexp[e*3+p] granules), soff[v*3+p] (bytes) is maintained for ccopy.
// fl = free-extent list: fl[0]=n, then (base,len) i32 pairs sorted by base.
__global__ void kslot_resolve_kernel(const int* __restrict__ ids, int* __restrict__ tag,
                                     uint64_t* __restrict__ soff, int* __restrict__ map,
                                     int* __restrict__ miss, int* __restrict__ cnt, int nslots,
                                     int kmax, const int* __restrict__ gexp, int* __restrict__ fl,
                                     const int* __restrict__ ptag, const int* __restrict__ pready,
                                     int* __restrict__ pf_hit, const int* __restrict__ pnexp,
                                     int key_base, int force_direct, int* __restrict__ hm) {
    if (threadIdx.x != 0) return;
    if (pnexp) nslots = *pnexp;
    if (kmax <= 0 || kmax > KSLOT_FLMAX) return;
    const int pf = pready ? *pready : 0;
    unsigned int claimed[KSLOT_FLMAX / 32];
    for (int b = 0; b < KSLOT_FLMAX / 32; ++b) claimed[b] = 0u;
    for (int s = 0; s < nslots; ++s) {
        const int e = ids[s] + key_base;
        ++cnt[e];
        int v = -1;
        for (int j = 0; j < kmax; ++j)
            if (tag[j] == e) { v = j; break; }
        if (v < 0 && pf) {
            for (int p2 = 0; p2 < nslots; ++p2)
                if (ptag[p2] == e) { v = EXL3_PF_BASE + p2; if (pf_hit) atomicAdd(pf_hit, 1); break; }
        }
        if (v >= 0) {
            miss[s] = 0;
            map[s] = v;
            if (v >= 0 && v < kmax) claimed[v >> 5] |= 1u << (v & 31);
            if (hm) ++hm[0];
        } else {
            miss[s] = 1;
            map[s] = -1;
            if (hm) ++hm[1];
        }
    }
    int nfl = fl[0];
    int* fb = fl + 1;
    int* fn = fl + 1 + KSLOT_FLMAX;
#define KS_FIT(need, out) \
    { out = -1; for (int q = 0; q < nfl; ++q) if (fn[q] >= (need)) { out = q; break; } }
#define KS_ALLOC(idx, need, base) \
    { base = fb[idx]; fb[idx] += (need); fn[idx] -= (need); \
      if (fn[idx] == 0) { for (int q = idx; q + 1 < nfl; ++q) { fb[q] = fb[q + 1]; fn[q] = fn[q + 1]; } --nfl; } }
#define KS_FREE(base, len) \
    { int b = (base), l = (len); \
      int q = 0; while (q < nfl && fb[q] < b) ++q; \
      if (q > 0 && fb[q - 1] + fn[q - 1] == b) { b = fb[q - 1]; l += fn[q - 1]; \
        for (int r = q - 1; r + 1 < nfl; ++r) { fb[r] = fb[r + 1]; fn[r] = fn[r + 1]; } --nfl; --q; } \
      if (q < nfl && b + l == fb[q]) { l += fn[q]; \
        for (int r = q; r + 1 < nfl; ++r) { fb[r] = fb[r + 1]; fn[r] = fn[r + 1]; } --nfl; } \
      if (nfl < KSLOT_FLMAX) { \
        for (int r = nfl; r > q; --r) { fb[r] = fb[r - 1]; fn[r] = fn[r - 1]; } \
        fb[q] = b; fn[q] = l; ++nfl; } }
    for (int s = 0; s < nslots; ++s) {
        if (!miss[s]) continue;
        const int e = ids[s] + key_base;
        int v = -1;
        for (int j = 0; j < kmax; ++j)
            if (tag[j] < 0) { v = j; break; }
        int got[3];
        int ng = 0;
        for (;;) {
            while (v >= 0 && ng < 3) {
                const int need = gexp[ids[s] * 3 + ng];
                int fi;
                KS_FIT(need, fi);
                if (fi < 0) break;
                KS_ALLOC(fi, need, got[ng]);
                ++ng;
            }
            if (v >= 0 && ng == 3) break;
            int best = -1, bestc = 0x7fffffff;
            for (int j = 0; j < kmax; ++j) {
                if (claimed[j >> 5] & (1u << (j & 31))) continue;
                const int t2 = tag[j];
                if (t2 < 0) continue;
                const int c = cnt[t2];
                if (c < bestc) { bestc = c; best = j; }
            }
            if (best < 0) break;
            const int tv = tag[best];
            for (int p = 0; p < 3; ++p)
                KS_FREE(static_cast<int>(soff[best * 3 + p] / KSLOT_GRAN), gexp[tv * 3 + p]);
            tag[best] = -1;
            if (v < 0) v = best;
        }
        if (v < 0 || ng < 3 || force_direct) {
            while (ng > 0) { --ng; KS_FREE(got[ng], gexp[ids[s] * 3 + ng]); }
            map[s] = EXL3_DIRECT;
            continue;
        }
        claimed[v >> 5] |= 1u << (v & 31);
        tag[v] = e;
        for (int p = 0; p < 3; ++p) soff[v * 3 + p] = static_cast<uint64_t>(got[p]) * KSLOT_GRAN;
        map[s] = v;
        if (pf_hit) atomicAdd(pf_hit + 1, 1);
    }
    fl[0] = nfl;
#undef KS_FIT
#undef KS_ALLOC
#undef KS_FREE
}

// Miss copy: per (slot, proj) block grid, partial y-split. Direct slots just
// repoint sdescs at the host descriptors (gemv streams the blob over PCIe).
// Modes: 1 = meta + suh + svh tail (main stream, had_in needs suh); 2/4/5 =
// trellis prefix only (bulk, side stream); 3 = meta only (timing debug).
// Mode 4 is G+U only (block x = slot*2+proj); mode 5 is D only (block x = slot).
__global__ void moe_ccopy_kernel(const uint64_t* __restrict__ descs_g,
                                 const uint64_t* __restrict__ descs_u,
                                 const uint64_t* __restrict__ descs_d, const int* __restrict__ ids,
                                 uint8_t* __restrict__ cache, const int* __restrict__ map,
                                 const int* __restrict__ miss, uint8_t* __restrict__ bank,
                                 long long slot_proj, uint64_t* __restrict__ sdescs_g,
                                 uint64_t* __restrict__ sdescs_u, uint64_t* __restrict__ sdescs_d,
                                 int mode, const int* __restrict__ pnexp,
                                 const uint64_t* __restrict__ soff, long long trel_tiles,
                                 int suh_b_gu, int svh_b_gu, int suh_b_d, int svh_b_d) {
    const int slot = mode == 4 ? blockIdx.x / 2 : (mode == 5 ? blockIdx.x : blockIdx.x / 3);
    if (pnexp && slot >= *pnexp) return;
    const int proj = mode == 4 ? blockIdx.x % 2 : (mode == 5 ? 2 : blockIdx.x % 3);
    const int part = blockIdx.y, nparts = gridDim.y;
    const uint64_t* src = proj == 0 ? descs_g : (proj == 1 ? descs_u : descs_d);
    uint64_t* sd = proj == 0 ? sdescs_g : (proj == 1 ? sdescs_u : sdescs_d);
    const uint64_t* d = src + ids[slot] * 4;
    const int ka = static_cast<int>(d[3] & 0xff);
    const int halfk = static_cast<int>((d[3] >> 8) & 1);
    const size_t trel_b = static_cast<size_t>(trel_tiles)
        * static_cast<size_t>(exl3::words_of(ka, halfk)) * 4;
    const size_t suh_b = static_cast<size_t>(proj == 2 ? suh_b_d : suh_b_gu);
    const size_t svh_b = static_cast<size_t>(proj == 2 ? svh_b_d : svh_b_gu);
    int mslot = map[slot];
    if (mslot >= EXL3_DIRECT && mslot < EXL3_PF_BASE) {
        if (threadIdx.x == 0 && part == 0) {
            uint64_t* o = sd + ids[slot] * 4;
            o[0] = d[0];
            o[1] = d[1];
            o[2] = d[2];
            o[3] = d[3];
        }
        return;
    }
    uint8_t* cbase = cache;
    const bool bank_slot = mslot >= EXL3_PF_BASE;
    if (bank_slot) { cbase = bank; mslot -= EXL3_PF_BASE; }
    uint8_t* dst = (!bank_slot && soff)
        ? cbase + soff[mslot * 3 + proj]
        : cbase + static_cast<size_t>(mslot * 3 + proj) * static_cast<size_t>(slot_proj);
    if (threadIdx.x == 0 && part == 0) {
        uint64_t* o = sd + ids[slot] * 4;
        o[0] = reinterpret_cast<uint64_t>(dst);
        o[1] = reinterpret_cast<uint64_t>(dst + trel_b);
        o[2] = reinterpret_cast<uint64_t>(dst + trel_b + suh_b);
        o[3] = d[3];
    }
    if (!miss[slot] || mode == 3) return;
    const auto* s0 = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(d[0]));
    auto* t0 = reinterpret_cast<uint4*>(dst);
    const size_t lo_lim = (mode == 1) ? trel_b / 16 : 0;
    const size_t hi_lim = (mode != 1) ? trel_b / 16 : (trel_b + suh_b + svh_b) / 16;
    const size_t n0 = hi_lim - lo_lim;
    const size_t chunk = (n0 + static_cast<size_t>(nparts) - 1) / static_cast<size_t>(nparts);
    const size_t lo = lo_lim + static_cast<size_t>(part) * chunk;
    const size_t hi = (lo + chunk < hi_lim) ? lo + chunk : hi_lim;
    for (size_t i = lo + threadIdx.x; i < hi; i += blockDim.x) t0[i] = s0[i];
}

}  // namespace

extern "C" void inkwell_exl3_moe_stage(const void* descs_g, const void* descs_u, const void* descs_d,
                                       const int* ids, void* staging, void* sdescs_g,
                                       void* sdescs_u, void* sdescs_d, long long trel_tiles,
                                       int suh_b_gu, int svh_b_gu, int suh_b_d, int svh_b_d,
                                       long long stage_proj, int nslots, void* stream) {
    moe_stage_kernel<<<dim3(static_cast<unsigned>(nslots * 3)), 256, 0,
                       static_cast<cudaStream_t>(stream)>>>(static_cast<const uint64_t*>(descs_g),
                                                   static_cast<const uint64_t*>(descs_u),
                                                   static_cast<const uint64_t*>(descs_d), ids,
                                                   static_cast<uint8_t*>(staging),
                                                   static_cast<uint64_t*>(sdescs_g),
                                                   static_cast<uint64_t*>(sdescs_u),
                                                   static_cast<uint64_t*>(sdescs_d), trel_tiles,
                                                   suh_b_gu, svh_b_gu, suh_b_d, svh_b_d,
                                                   stage_proj);
}

extern "C" void inkwell_exl3_cache_resolve(
    const int* ids, int* tag, int* map, int* miss, int* cnt, int nslots, int k, const int* ptag,
    const int* pready, int* pf_hit, const int* pnexp, int key_base, int force_direct, int* hm,
    void* stream) {
    cache_resolve_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, tag, map, miss, cnt, nslots, k, ptag, pready, pf_hit, pnexp, key_base, force_direct,
        hm);
}

extern "C" void inkwell_exl3_kslot_resolve(
    const int* ids, uint64_t* soff, int* tag, int* map, int* miss, int* cnt, int nslots, int kmax,
    const int* gexp, int* fl, const int* ptag, const int* pready, int* pf_hit, const int* pnexp,
    int key_base, int force_direct, int* hm, void* stream) {
    kslot_resolve_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, tag, soff, map, miss, cnt, nslots, kmax, gexp, fl, ptag, pready, pf_hit, pnexp,
        key_base, force_direct, hm);
}

extern "C" void inkwell_exl3_moe_ccopy(
    const void* descs_g, const void* descs_u, const void* descs_d, const int* ids, void* cache,
    const int* map, const int* miss, void* bank, long long slot_proj, void* sdescs_g,
    void* sdescs_u, void* sdescs_d, int mode, const int* pnexp, const uint64_t* soff,
    long long trel_tiles, int suh_b_gu, int svh_b_gu, int suh_b_d, int svh_b_d, int blocks,
    int nparts, void* stream) {
    // `blocks` is the mode's (slot, proj) packing: 3n for modes 1/2/3, 2n for
    // mode 4 (G+U), n for mode 5 (D); `nparts` y-splits each copy.
    moe_ccopy_kernel<<<dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(nparts)), 256, 0,
                       static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint64_t*>(descs_g), static_cast<const uint64_t*>(descs_u),
        static_cast<const uint64_t*>(descs_d), ids, static_cast<uint8_t*>(cache), map, miss,
        static_cast<uint8_t*>(bank), slot_proj, static_cast<uint64_t*>(sdescs_g),
        static_cast<uint64_t*>(sdescs_u), static_cast<uint64_t*>(sdescs_d), mode, pnexp, soff,
        trel_tiles, suh_b_gu, svh_b_gu, suh_b_d, svh_b_d);
}

// situ activation: hid = (b*tanh(g/b))*sigmoid(g) * (lb*tanh(u/lb)), with
// per-slot scale; gu rows are [gate ; up] scaled by sgu[s].
extern "C" __global__ void inkwell_situ_pair(const float* gu, const float* sgu, float* hid,
                                             float situ_beta, float situ_lin_beta,
                                             long long ncols, long long nslots) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nslots * ncols) return;
    const long long s = i / ncols, c = i % ncols;
    const float sc = sgu ? sgu[s] : 1.f;
    const float g = gu[s * 2 * ncols + c] * sc;
    const float u = gu[s * 2 * ncols + ncols + c] * sc;
    const float a = (situ_beta * tanhf(g / situ_beta)) / (1.f + expf(-g));
    const float b = situ_lin_beta * tanhf(u / situ_lin_beta);
    hid[i] = a * b;
}

// swiglu activation over [nslots, ncols] slot rows: y = silu(g) * u.
extern "C" __global__ void inkwell_swiglu_pair(float* __restrict__ y, const float* __restrict__ gu,
                                               long long nslots, long long ncols) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nslots * ncols) return;
    const long long s = i / ncols, c = i % ncols;
    const float g = gu[s * 2 * ncols + c];
    const float u = gu[s * 2 * ncols + ncols + c];
    y[i] = (g / (1.f + expf(-g))) * u;
}

// swiglu over two contiguous `[nslots, ncols]` blocks of one buffer: the
// gate block at `gu[0..nslots*ncols)`, the up block at
// `gu[un..un+nslots*ncols)` (the batched gate/up projections' layout).
extern "C" __global__ void inkwell_swiglu_split(float* __restrict__ y,
                                                const float* __restrict__ gu,
                                                long long un, long long nslots,
                                                long long ncols) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nslots * ncols) return;
    const float g = gu[i];
    const float u = gu[un + i];
    y[i] = (g / (1.f + expf(-g))) * u;
}

// out[c] = sum_s w[s] * sd[s] * dn[s*ncols + c] (sd == nullptr -> 1.0).
extern "C" __global__ void inkwell_expert_wsum(const float* __restrict__ dn,
                                               const float* __restrict__ w,
                                               const float* __restrict__ sd, float* __restrict__ out,
                                               long long ncols, long long nslots) {
    const long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= ncols) return;
    float acc = 0.f;
    for (long long s = 0; s < nslots; ++s) acc += w[s] * (sd ? sd[s] : 1.f) * dn[s * ncols + c];
    out[c] = acc;
}

extern "C" void inkwell_exl3_situ_pair(const float* gu, const float* sgu, float* hid,
                                       float situ_beta, float situ_lin_beta, long long ncols,
                                       long long nslots, void* stream) {
    const long long n = nslots * ncols;
    inkwell_situ_pair<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                        static_cast<cudaStream_t>(stream)>>>(gu, sgu, hid, situ_beta, situ_lin_beta, ncols,
                                                    nslots);
}

extern "C" void inkwell_exl3_swiglu_pair(float* y, const float* gu, long long nslots,
                                         long long ncols, void* stream) {
    const long long n = nslots * ncols;
    inkwell_swiglu_pair<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                          static_cast<cudaStream_t>(stream)>>>(y, gu, nslots, ncols);
}

extern "C" void inkwell_exl3_swiglu_split(float* y, const float* gu, long long un,
                                          long long nslots, long long ncols, void* stream) {
    const long long n = nslots * ncols;
    inkwell_swiglu_split<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                           static_cast<cudaStream_t>(stream)>>>(y, gu, un, nslots, ncols);
}

extern "C" void inkwell_exl3_expert_wsum(const float* dn, const float* w, const float* sd,
                                         float* out, long long ncols, long long nslots,
                                         void* stream) {
    inkwell_expert_wsum<<<static_cast<unsigned>((ncols + 255) / 256), 256, 0,
                          static_cast<cudaStream_t>(stream)>>>(dn, w, sd, out, ncols, nslots);
}
