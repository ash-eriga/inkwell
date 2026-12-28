namespace {
#if __CUDA_ARCH__ >= 610
// K2 trellis decode for grouped_moe_run. The ring is a circular 512-bit string
// and column c of a tile starts at bit (c & 7)*64 + (c & 8) + 498 (mod 512).
// Columns c and c + 8 therefore read the same four words, at shifts 18 and 26,
// so one thread decodes both. T = 128 splits the two rings of a 32-K block
// across thread halves; T = 64 gives each thread both.
template<int T, int TN>
struct GroupedK2Rings {
    static constexpr int H = 128 / T;
    const uint32_t* base;
    int tile, c7, half0;
    unsigned a[H], d[H];
    uint2 bc[H];

    __device__ __forceinline__ void init(const uint32_t* trel, int, int) {
        const int tid = threadIdx.x;
        tile = (tid & 63) >> 3;
        c7 = tid & 7;
        half0 = tid >> 6;   // always 0 when T = 64
        base = trel + (half0 * TN + static_cast<int>(blockIdx.x) * 8 + tile) * 16;
    }
    __device__ __forceinline__ void load(int block) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            // Words 2*c7 - 1 .. 2*c7 + 2 (mod 16); the middle two are an aligned pair.
            const uint32_t* ring = base + static_cast<size_t>(2 * block + h) * (TN * 16);
            a[h] = __ldg(ring + ((2 * c7 + 15) & 15));
            bc[h] = __ldg(reinterpret_cast<const uint2*>(ring + 2 * c7));
            d[h] = __ldg(ring + ((2 * c7 + 2) & 15));
        }
    }
    __device__ __forceinline__ void store(int (&w)[8][128]) const {
#pragma unroll
        for (int h = 0; h < H; ++h)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                // Swapping the order in tiles 2,3 (mod 4) puts the 32 lanes of a
                // warp on 32 distinct banks for every store.
                const int c8 = 8 * (e ^ ((tile >> 1) & 1));
                const int col = tile * 16 + c7 + c8, shift = 18 + c8;
                const unsigned r[4] = {a[h], bc[h].x, bc[h].y, d[h]};
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    // `v` starts at window group 2*pair, `u` 16 bits later.
                    const unsigned v = __funnelshift_l(r[pair+1], r[pair], shift);
                    const unsigned u = __funnelshift_l(r[pair+2], r[pair+1], shift - 16);
                    const int row = (half0 + h) * 4 + pair;
                    w[row][col] = static_cast<int>(
                        exl3_pf::q8_fast(v >> 16) | (exl3_pf::q8_fast(v >> 14) << 8)
                        | (exl3_pf::q8_fast(u >> 16) << 16) | (exl3_pf::q8_fast(u >> 14) << 24));
                    w[row + 2][col] = static_cast<int>(
                        exl3_pf::q8_fast(v >> 12) | (exl3_pf::q8_fast(v >> 10) << 8)
                        | (exl3_pf::q8_fast(u >> 12) << 16) | (exl3_pf::q8_fast(u >> 10) << 24));
                }
            }
    }
};
#endif

template<bool Down>
__global__ void __launch_bounds__(64, 6) grouped_moe_dp4a_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    grouped_moe_run<16, Down, GroupedK2Rings>(bank, descs, xh, out, geom);
#endif
}

template<bool Down>
__global__ void __launch_bounds__(128, 2) grouped_moe_dp4a_wide_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    grouped_moe_run<64, Down, GroupedK2Rings>(bank, descs, xh, out, geom);
#endif
}
}
