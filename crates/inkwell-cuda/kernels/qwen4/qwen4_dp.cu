// Qwen4 trunk device pager: in-stream LFU slot resolve over the routed
// layer's bank region, plus the in-stream miss fill from the pinned host
// expert pool. Port of the Inkling `ink_exl3_dp_*` design (inkling_moe.cu)
// to the fused Qwen4 MoE ABI: the route kernel also dedupes the batch's
// draws into items and writes the class-segmented item descriptor planes
// the fused `q4_moe_gate_up/down` kernels read, so the host never syncs the
// router draws and never stages a miss.
//
// Everything runs on the compute stream, in visit order: a pending slot's
// tag flips only inside the fill kernel that precedes the gemv launches,
// and the next visit's resolve is stream-ordered behind it, so no visit can
// read a half-filled slot and no cross-stream event exists.

#include <cstdint>

#define Q4_DP_MAX_DRAWS 64   // rows * n_use <= 5 * 8, with headroom
#define Q4_DP_NS_MAX 2048    // per-layer region slots in shared memory

// tag encodings: -1 free, >= 0 valid (layer*256+expert key), <= -2 pending
// (the fill is queued; -tag - 2 is the key)
__global__ void __launch_bounds__(32) q4_dp_route_kernel(
        const int* __restrict__ ids, int* __restrict__ tag, int* __restrict__ cnt,
        int* __restrict__ pctl, int* __restrict__ islot, int* __restrict__ ipairs,
        int* __restrict__ inp, int* __restrict__ iexp, int* __restrict__ imiss,
        int* __restrict__ seg, int D, int n_use, int nslots, int slot_base,
        int key_base) {
    if (D <= 0 || D > Q4_DP_MAX_DRAWS || nslots <= 0 || nslots > Q4_DP_NS_MAX) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    __shared__ int s_tag[Q4_DP_NS_MAX];
    __shared__ unsigned s_claim[Q4_DP_NS_MAX / 32];
    __shared__ int s_ids[Q4_DP_MAX_DRAWS];
    // items: unique expert, pair count, up to 4 pair (draw) ids, resolved slot
    __shared__ int s_ie[Q4_DP_MAX_DRAWS];
    __shared__ int s_inp[Q4_DP_MAX_DRAWS];
    __shared__ int s_ip[Q4_DP_MAX_DRAWS * 4];
    __shared__ int s_slot[Q4_DP_MAX_DRAWS];
    __shared__ int s_miss[Q4_DP_MAX_DRAWS];
    // class-segment scatter: item -> plane position, and position -> item
    __shared__ int s_pos[Q4_DP_MAX_DRAWS];
    __shared__ int s_at[Q4_DP_MAX_DRAWS];
    __shared__ int s_cnt4[4];
    __shared__ int s_n;

    for (int j = lane; j < nslots; j += 32) s_tag[j] = tag[j];
    for (int j = lane; j < (nslots + 31) / 32; j += 32) s_claim[j] = 0u;
    for (int d = lane; d < D; d += 32) s_ids[d] = ids[d];
    if (lane == 0) s_n = 0;
    __syncwarp();

    // ---- dedup the draws into items (serial; D <= 64, scan <= 64) ----
    // An expert drawn by more than 4 rows splits into several <=4-pair items
    // (same expert, disjoint pairs), exactly like the host-side builder.
    if (lane == 0) {
        for (int d = 0; d < D; ++d) {
            const int e = s_ids[d];
            int it = -1;
            for (int j = 0; j < s_n && it < 0; ++j) {
                if (s_ie[j] == e && s_inp[j] < 4) it = j;
            }
            if (it < 0) {
                it = s_n++;
                s_ie[it] = e;
                s_inp[it] = 0;
                for (int j = 0; j < 4; ++j) s_ip[it * 4 + j] = -1;
            }
            s_ip[it * 4 + s_inp[it]] = d;
            s_inp[it] += 1;
        }
        // class-segment layout: all np=1 items, then np=2, ...; the fused
        // launches read their segment's [base, count] pair from `seg` and
        // overshoot blocks (grid = the draw upper bound) exit on the count
        int at = 0;
        for (int np = 1; np <= 4; ++np) {
            seg[2 * (np - 1)] = at;
            s_cnt4[np - 1] = 0;
            for (int i = 0; i < s_n; ++i) {
                if (s_inp[i] == np) {
                    s_pos[i] = at;
                    s_at[at] = i;
                    ++at;
                    s_cnt4[np - 1] += 1;
                }
            }
            seg[2 * (np - 1) + 1] = s_cnt4[np - 1];
        }
    }
    __syncwarp();
    const int n = s_n;

    // ---- resolve a slot per item (hits, then free/LFU-evicted slots) ----
    for (int i = 0; i < n; ++i) {
        const int e = s_ie[i] + key_base;
        int v = -1;
        for (int c = 0; c < nslots && v < 0; c += 32) {
            const int j = c + lane;
            const unsigned m = __ballot_sync(0xffffffffu,
                j < nslots && (s_tag[j] == e || s_tag[j] == -e - 2));
            if (m) v = c + __ffs(m) - 1;
        }
        if (v >= 0) {
            if (lane == 0) {
                s_slot[i] = slot_base + v;
                s_miss[i] = 0;
                s_claim[v >> 5] |= 1u << (v & 31);
            }
            __syncwarp();
            continue;
        }
        // miss: first free slot, else evict the least-used unclaimed resident
        for (int c = 0; c < nslots && v < 0; c += 32) {
            const int j = c + lane;
            const bool freej = j < nslots && s_tag[j] == -1
                && !(s_claim[j >> 5] & (1u << (j & 31)));
            const unsigned m = __ballot_sync(0xffffffffu, freej);
            if (m) v = c + __ffs(m) - 1;
        }
        if (v < 0) {
            int best = -1;
            int bestc = 0x7fffffff;
            for (int c = 0; c < nslots; c += 32) {
                const int j = c + lane;
                int jc = 0x7fffffff;
                int jj = -1;
                if (j < nslots && !(s_claim[j >> 5] & (1u << (j & 31)))) {
                    const int t2 = s_tag[j];
                    if (t2 >= 0) { jj = j; jc = cnt[t2]; }
                }
                // total order (count, then slot): equal-count lanes must
                // agree on one winner or two slots could key one expert
                for (int off = 16; off > 0; off >>= 1) {
                    const int oc = __shfl_xor_sync(0xffffffffu, jc, off);
                    const int oj = __shfl_xor_sync(0xffffffffu, jj, off);
                    if (oc < jc || (oc == jc && oj < jj)) { jc = oc; jj = oj; }
                }
                if (jj >= 0 && jc < bestc) { bestc = jc; best = jj; }
            }
            if (best >= 0) {
                if (lane == 0) s_tag[best] = -1;
                v = best;
                __syncwarp();
            }
        }
        if (v < 0) {
            // region exhausted (cannot happen: 48 region slots >= 40 items):
            // keep the item off the fill path reading slot 0's weights
            if (lane == 0) { s_slot[i] = slot_base; s_miss[i] = 0; }
            continue;
        }
        // pending: the in-stream fill kernel flips the tag once its copies
        // complete; the gemv launches are stream-ordered behind it
        if (lane == 0) {
            s_tag[v] = -e - 2;
            pctl[slot_base + v] = 0;
            s_slot[i] = slot_base + v;
            s_miss[i] = 1;
            s_claim[v >> 5] |= 1u << (v & 31);
        }
        __syncwarp();
    }
    // LFU counters: one bump per item, weighted by its draw count
    for (int i = lane; i < n; i += 32) {
        atomicAdd(cnt + s_ie[i] + key_base, s_inp[i]);
    }
    __syncwarp();

    // ---- write the descriptor planes (class-segmented, seeded beyond) ----
    for (int p = lane; p < D; p += 32) {
        if (p < n) {
            const int i = s_at[p];
            islot[p] = s_slot[i];
            inp[p] = s_inp[i];
            iexp[p] = s_ie[i];
            imiss[p] = s_miss[i];
            for (int j = 0; j < 4; ++j) ipairs[p * 5 + j] = s_ip[i * 4 + j];
            ipairs[p * 5 + 4] = -1;
        } else {
            islot[p] = 0;
            inp[p] = 0;
            iexp[p] = 0;
            imiss[p] = 0;
        }
    }
    for (int j = lane; j < nslots; j += 32) tag[j] = s_tag[j];
}

// In-stream miss fill: one block per (item position, part). Copies the
// missed expert's contiguous pinned host blob into its pending bank slot
// with coalesced 4 B loads (measured on this card: 4 B kernel reads of
// pinned host memory saturate the PCIe link; 16 B uint4 reads halve it),
// then the last part to finish publishes the slot by flipping its tag.
extern "C" __global__ void __launch_bounds__(256) q4_dp_fill_kernel(
        const unsigned long long* __restrict__ blob_tab,
        const int* __restrict__ iexp, const int* __restrict__ imiss,
        const int* __restrict__ inp, const int* __restrict__ islot,
        int* __restrict__ tag, int* __restrict__ pctl,
        unsigned char* __restrict__ bank, long long slot_bytes,
        int key_base, int parts, int D) {
    const int pos = static_cast<int>(blockIdx.x);
    if (pos >= D || inp[pos] == 0 || imiss[pos] == 0) return;
    const int part = static_cast<int>(blockIdx.y);
    const int e = iexp[pos];
    const int mslot = islot[pos];
    const unsigned long long src = blob_tab[static_cast<size_t>(key_base + e)];
    unsigned char* dst = bank + static_cast<size_t>(mslot) * static_cast<size_t>(slot_bytes);
    const size_t n = static_cast<size_t>(slot_bytes);
    size_t chunk = (n + static_cast<size_t>(parts) * 4 - 1) / (static_cast<size_t>(parts) * 4) * 4;
    const size_t b0 = static_cast<size_t>(part) * chunk;
    if (b0 < n) {
        const size_t b1 = b0 + chunk > n ? n : b0 + chunk;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src + b0);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst + b0);
        const size_t wcnt = (b1 - b0) >> 2;
        for (size_t w = static_cast<size_t>(threadIdx.x); w < wcnt; w += static_cast<size_t>(blockDim.x)) {
            d4[w] = s4[w];
        }
    }
    // publish: the last part to arrive flips the tag; the fence makes this
    // part's copies visible before the counter bump
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int done = atomicAdd(&pctl[mslot], 1) + 1;
        if (done == parts) tag[mslot] = key_base + e;
    }
}

extern "C" void inkwell_q4_dp_route(const void* ids, void* tag, void* cnt, void* pctl,
                                    void* islot, void* ipairs, void* inp, void* iexp,
                                    void* imiss, void* seg, int D, int n_use, int nslots,
                                    int slot_base, int key_base, void* stream) {
    q4_dp_route_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(ids), static_cast<int*>(tag), static_cast<int*>(cnt),
        static_cast<int*>(pctl), static_cast<int*>(islot), static_cast<int*>(ipairs),
        static_cast<int*>(inp), static_cast<int*>(iexp), static_cast<int*>(imiss),
        static_cast<int*>(seg), D, n_use, nslots, slot_base, key_base);
}

extern "C" void inkwell_q4_dp_fill(const void* blob_tab, const void* iexp, const void* imiss,
                                   const void* inp, const void* islot, void* tag, void* pctl,
                                   void* bank, long long slot_bytes, int key_base,
                                   int parts, int D, void* stream) {
    q4_dp_fill_kernel<<<dim3(static_cast<unsigned>(D), static_cast<unsigned>(parts)), 256, 0,
                        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned long long*>(blob_tab), static_cast<const int*>(iexp),
        static_cast<const int*>(imiss), static_cast<const int*>(inp),
        static_cast<const int*>(islot), static_cast<int*>(tag), static_cast<int*>(pctl),
        static_cast<unsigned char*>(bank), slot_bytes, key_base, parts, D);
}

// Single-row MTP drafter router descriptor builder: every expert is resident
// at slot == expert, so all n_use draws become NP=1 items directly on GPU.
__global__ void __launch_bounds__(32) q4_mtp_route_kernel(
        const int* __restrict__ ids, int* __restrict__ islot,
        int* __restrict__ ipairs, int* __restrict__ inp,
        int* __restrict__ seg, int n_use, int pair_stride) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane < n_use) {
        islot[lane] = ids[lane];
        inp[lane] = 1;
        for (int j = 0; j < pair_stride; ++j) {
            ipairs[lane * pair_stride + j] = (j == 0) ? lane : -1;
        }
    }
    if (lane < 2 * pair_stride) {
        seg[lane] = (lane == 1) ? n_use : 0;
    }
}

extern "C" void inkwell_q4_mtp_route(const void* ids, void* islot, void* ipairs,
                                     void* inp, void* seg, int n_use, int pair_stride,
                                     void* stream) {
    q4_mtp_route_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(ids), static_cast<int*>(islot),
        static_cast<int*>(ipairs), static_cast<int*>(inp),
        static_cast<int*>(seg), n_use, pair_stride);
}
