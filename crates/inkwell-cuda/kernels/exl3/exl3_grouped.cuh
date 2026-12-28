// One descriptor per R-row tile (R = 16 or 64): bank slot, valid rows, then pair IDs.
namespace {
struct GroupedProj { size_t trel, suh, svh; int ka, hk; };
struct GroupedGeom { GroupedProj p[3]; size_t slot_bytes; };
__device__ __forceinline__ const char* grouped_bank(
    const char* bank, const int* desc, const GroupedGeom& geom) {
    return bank + static_cast<size_t>(desc[0]) * geom.slot_bytes;
}
// Four consecutive F16 scales through one 8-byte load (`p` is 8-byte aligned).
__device__ __forceinline__ void grouped_scale4(const uint16_t* p, float (&f)[4]) {
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(p));
    f[0] = __half2float(__ushort_as_half(static_cast<uint16_t>(w.x & 0xffffu)));
    f[1] = __half2float(__ushort_as_half(static_cast<uint16_t>(w.x >> 16)));
    f[2] = __half2float(__ushort_as_half(static_cast<uint16_t>(w.y & 0xffffu)));
    f[3] = __half2float(__ushort_as_half(static_cast<uint16_t>(w.y >> 16)));
}
template<int R>
__global__ void grouped_had_in_q8(const float* x, const char* bank,
    const int* descs, char* xh, GroupedGeom geom, int n_use) {
    const int p = blockIdx.z & 1, tile = blockIdx.z >> 1, k = 2048;
    const int* desc = descs + tile * (R + 2);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int seg = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= desc[1] || seg >= k / 128) return;
    const auto* suh = reinterpret_cast<const uint16_t*>(
        grouped_bank(bank, desc, geom) + (p ? geom.p[1].suh : geom.p[0].suh));
    auto* q = reinterpret_cast<int*>(xh + tile * (R * 5120) + p * (R * 2560));
    auto* scales = reinterpret_cast<float2*>(q + R * 512);
    const int e = seg * 128 + lane * 4;
    const size_t at = static_cast<size_t>(desc[2+row] / n_use) * k + e;
    const float4 in = __ldg(reinterpret_cast<const float4*>(x + at));
    float s[4];
    grouped_scale4(suh + e, s);
    float v[4] = {__fmul_rn(in.x, s[0]), __fmul_rn(in.y, s[1]),
                  __fmul_rn(in.z, s[2]), __fmul_rn(in.w, s[3])};
    had128_warp(v, lane * 4);
    const size_t dst = (static_cast<size_t>(e / 32) * R + row) * 32 + e % 32;
    store_q8_warp(v, dst, lane, q, scales);
}
template<int R>
__global__ void grouped_swiglu_q8(const float* gu, const char* bank,
    const int* descs, char* xh, GroupedGeom geom) {
    const int tile = blockIdx.y, row = blockIdx.x;
    const int* desc = descs + tile * (R + 2);
    if (row >= desc[1]) return;
    const char* base = grouped_bank(bank, desc, geom);
    const float* gt = gu + tile * R * 1024;
    const float* ut = gt + R * 512;
    auto* q = reinterpret_cast<int*>(xh + tile * (R * 5120));
    auto* scales = reinterpret_cast<float2*>(q + R * 128);
    const int lane = threadIdx.x & 31;
    const int col = (threadIdx.x >> 5) * 128 + lane * 4;
    const size_t at = static_cast<size_t>(row) * 512 + col;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gt + at));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(ut + at));
    float gs[4], us[4], ds[4];
    grouped_scale4(reinterpret_cast<const uint16_t*>(base + geom.p[0].svh) + col, gs);
    grouped_scale4(reinterpret_cast<const uint16_t*>(base + geom.p[1].svh) + col, us);
    grouped_scale4(reinterpret_cast<const uint16_t*>(base + geom.p[2].suh) + col, ds);
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float u[4] = {uv.x, uv.y, uv.z, uv.w};
    had128_warp(g, lane * 4);
    had128_warp(u, lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = __fmul_rn(__fmul_rn(g[i], PF_INV_SQRT128), gs[i]);
        const float up = __fmul_rn(__fmul_rn(u[i], PF_INV_SQRT128), us[i]);
        const float act = __fmul_rn(gate / (1.f + expf(-gate)), up);
        g[i] = __fmul_rn(act, ds[i]);
    }
    had128_warp(g, lane * 4);
    const size_t dst = (static_cast<size_t>(col / 32) * R + row) * 32 + col % 32;
    store_q8_warp(g, dst, lane, q, scales);
}
template<int R>
__global__ void grouped_had_out_scatter(const float* raw, float* y, const char* bank,
    const int* descs, GroupedGeom geom) {
    const int tile = blockIdx.z, n = 2048;
    const int* desc = descs + tile * (R + 2);
    const float* tmat = raw + tile * R * n;
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int seg = blockIdx.x * 4 + wid;
    if (row >= desc[1] || seg >= n / 128) return;
    const auto* svh = reinterpret_cast<const uint16_t*>(grouped_bank(bank, desc, geom) + geom.p[2].svh);
    const int e0 = seg * 128 + lane * 4;
    const float4 tv = __ldg(reinterpret_cast<const float4*>(tmat + static_cast<size_t>(row) * n + e0));
    float s[4];
    grouped_scale4(svh + e0, s);
    float v[4] = {tv.x, tv.y, tv.z, tv.w};
    had128_warp(v, lane * 4);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(desc[2+row]) * n + e0) = make_float4(
        __fmul_rn(__fmul_rn(v[0], PF_INV_SQRT128), s[0]),
        __fmul_rn(__fmul_rn(v[1], PF_INV_SQRT128), s[1]),
        __fmul_rn(__fmul_rn(v[2], PF_INV_SQRT128), s[2]),
        __fmul_rn(__fmul_rn(v[3], PF_INV_SQRT128), s[3]));
}

#if __CUDA_ARCH__ >= 610
// Trellis decode for any shipped rate. T threads cover 128 columns x 2 rings
// per 32-K block; thread `tid` owns column tid (and tid + 64 when T = 64), so
// both columns share one window geometry.
//
// Each of the four extractions per column reads a single circular word pair.
// Its last window ends at bit d + 3*ka + 2*hk + 16, which stays <= 64 for every
// valid rate: paired rates have d <= 31 and a span <= 32, and K6 has
// d in {6, 14, 22, 30} with a span of 34. No second pair fetch is needed.
template<int T, int TN>
struct GroupedRings {
    static constexpr int C = 128 / T;
    const uint32_t* base;
    size_t row_words;       // words in one 16-K row of tiles
    int col, half_cta;      // half_cta: word distance between columns c and c + 64
    int s1, s2;             // window offsets below the extraction top
    int m0[4], m1[4], d[4];
    unsigned hi[C][2][4], lo[C][2][4];

    __device__ __forceinline__ void init(const uint32_t* trel, int ka, int hk) {
        const int h = hk ? 1 : 0, words = exl3::words_of(ka, hk), bits = words * 32;
        col = threadIdx.x;
        base = trel + (static_cast<int>(blockIdx.x) * 8 + (col >> 4)) * words;
        row_words = static_cast<size_t>(TN) * words;
        half_cta = 4 * words;
        s1 = ka + h;
        s2 = 2 * ka + h;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int b = exl3::bstart(
                32 * (col & 7) + 8 * p + 4 * ((col >> 3) & 1), ka, hk, bits);
            m0[p] = b >> 5;
            m1[p] = m0[p] + 1 == words ? 0 : m0[p] + 1;
            d[p] = b & 31;
        }
    }
    __device__ __forceinline__ void load(int block) {
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t* ring = base + static_cast<size_t>(2 * block + h) * row_words
                    + c * half_cta;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    hi[c][h][p] = __ldg(ring + m0[p]);
                    lo[c][h][p] = __ldg(ring + m1[p]);
                }
            }
    }
    // Low half: windows 0,1. High half: windows 2,3.
    __device__ __forceinline__ uint2 unpack(unsigned r0, unsigned r1, int shift) const {
        const unsigned a = __funnelshift_l(r1, r0, shift);
        const unsigned b = __funnelshift_l(r1 << shift, a, s2);
        return make_uint2(exl3_pf::q8_fast(a >> 16) | (exl3_pf::q8_fast(a >> (16 - s1)) << 8),
                          exl3_pf::q8_fast(b >> 16) | (exl3_pf::q8_fast(b >> (16 - s1)) << 8));
    }
    __device__ __forceinline__ void store(int (&w)[8][128]) const {
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int p = 2 * pair;
                    const uint2 f = unpack(hi[c][h][p], lo[c][h][p], d[p]);
                    const uint2 g = unpack(hi[c][h][p+1], lo[c][h][p+1], d[p+1]);
                    w[h*4 + pair][col + c*64] = static_cast<int>(f.x | (g.x << 16));
                    w[h*4 + pair + 2][col + c*64] = static_cast<int>(f.y | (g.y << 16));
                }
    }
};

// One R x 128 output tile. R = 64: 128 threads, 8x8 register tile. R = 16: 64
// threads, 4x8 register tile. A warp is 4 row-lanes x 8 column-lanes; a lane
// owns rows {rm..rm+3} (and {rm+16..rm+19} when R = 64) and columns
// {rn..rn+3, rn+32..rn+35}. Every LDS.128 is then either broadcast or on
// distinct banks: X spans 16 consecutive words per warp, W spans 32.
//
// Block b+1 is fetched into registers before the block-b dot products and is
// decoded into the other shared stage after them.
template<int R, bool Down, template<int, int> class Rings>
__device__ __forceinline__ void grouped_moe_run(const char* bank, const int* descs,
    const char* xh, float* out, const GroupedGeom& geom) {
    static_assert(R == 16 || R == 64, "tile rows");
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512, BLOCKS = K / 32;
    constexpr int T = R == 64 ? 128 : 64, RM = R == 64 ? 8 : 4;
    // The 20-word stride keeps the two X store groups of one warp on distinct banks.
    constexpr int XS = R == 64 ? 64 : 20;
    __shared__ __align__(16) int wx[2][8][128];
    __shared__ __align__(16) int xx[2][8][XS];
    __shared__ __align__(16) float2 sx[2][R];

    const int tile = blockIdx.z, p = Down ? 2 : static_cast<int>(blockIdx.y);
    const int* desc = descs + tile * (R + 2);
    const int m = desc[1];
    // Constant member indices keep the by-value geometry out of local memory.
    const size_t trel_off = Down ? geom.p[2].trel : p ? geom.p[1].trel : geom.p[0].trel;
    const int ka = Down ? geom.p[2].ka : p ? geom.p[1].ka : geom.p[0].ka;
    const int hk = Down ? geom.p[2].hk : p ? geom.p[1].hk : geom.p[0].hk;
    const int* xq = reinterpret_cast<const int*>(
        xh + static_cast<size_t>(tile) * (R * 5120) + (Down ? 0 : p * (R * 2560)));
    const auto* xs = reinterpret_cast<const float2*>(xq + R * K / 4);
    out += static_cast<size_t>(Down ? tile : tile * 2 + p) * (R * N) + blockIdx.x * 128;

    const int tid = threadIdx.x;
    const int rm = (tid >> 6) * 32 + ((tid >> 3) & 3) * 4;
    const int rn = ((tid >> 5) & 1) * 64 + (tid & 7) * 4;
    const int xr = tid & (R - 1), xj = (tid / R) * 4;
    Rings<T, N / 16> rings;
    rings.init(reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + trel_off), ka, hk);

    float acc[RM][8] = {};
    float input_sum[RM] = {};
    // Iteration -1 only primes the first stage.
    for (int b = -1; b < BLOCKS; ++b) {
        const int cur = b & 1, next = b + 1;
        int4 xreg;
        float2 scale_reg;
        if (next < BLOCKS) {
            rings.load(next);
            const size_t at = static_cast<size_t>(next) * R + xr;
            if (tid < 2 * R)
                xreg = xr < m ? __ldg(reinterpret_cast<const int4*>(xq + at * 8 + xj))
                              : make_int4(0, 0, 0, 0);
            if (tid < R) scale_reg = xr < m ? __ldg(xs + at) : make_float2(0.f, 0.f);
        }
        if (b >= 0) {
            int dot[RM][8] = {};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int x[RM];
#pragma unroll
                for (int i = 0; i < RM; i += 4) {
                    const int4 v = *reinterpret_cast<const int4*>(&xx[cur][k][rm + i * 4]);
                    x[i] = v.x; x[i+1] = v.y; x[i+2] = v.z; x[i+3] = v.w;
                }
                const int4 wa = *reinterpret_cast<const int4*>(&wx[cur][k][rn]);
                const int4 wb = *reinterpret_cast<const int4*>(&wx[cur][k][rn + 32]);
                const int w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) dot[i][j] = __dp4a(x[i], w[j], dot[i][j]);
            }
#pragma unroll
            for (int i = 0; i < RM; i += 2) {
                // Two (scale, scale * sum) pairs per load.
                const float4 s = *reinterpret_cast<const float4*>(&sx[cur][rm + i + (i & 4) * 3]);
                input_sum[i] += s.y;
                input_sum[i+1] += s.w;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), s.x, acc[i][j]);
                    acc[i+1][j] = fmaf(static_cast<float>(dot[i+1][j]), s.z, acc[i+1][j]);
                }
            }
        }
        if (next < BLOCKS) {
            const int stage = next & 1;
            rings.store(wx[stage]);
            if (tid < 2 * R) {
                xx[stage][xj][xr] = xreg.x; xx[stage][xj+1][xr] = xreg.y;
                xx[stage][xj+2][xr] = xreg.z; xx[stage][xj+3][xr] = xreg.w;
            }
            if (tid < R) sx[stage][xr] = scale_reg;
        }
        __syncthreads();
    }

    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff), gain = 4.f * kinv;
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int row = rm + i + (i & 4) * 3;
        if (row >= m) continue;
        const float bias = residual * input_sum[i];
#pragma unroll
        for (int j = 0; j < 8; j += 4)
            *reinterpret_cast<float4*>(out + row * N + rn + j * 8) = make_float4(
                fmaf(gain, acc[i][j], bias), fmaf(gain, acc[i][j+1], bias),
                fmaf(gain, acc[i][j+2], bias), fmaf(gain, acc[i][j+3], bias));
    }
}
#endif

template<bool Down>
__global__ void __launch_bounds__(64, 4) grouped_moe_dp4a(const char* bank, const int* descs,
    const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    grouped_moe_run<16, Down, GroupedRings>(bank, descs, xh, out, geom);
#endif
}

template<bool Down>
__global__ void __launch_bounds__(128, 2) grouped_moe_dp4a_wide(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    grouped_moe_run<64, Down, GroupedRings>(bank, descs, xh, out, geom);
#endif
}
}
