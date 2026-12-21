namespace {
__device__ __forceinline__ unsigned grouped_k2_mul16(unsigned state) {
    unsigned r;
    asm("{\n\t.reg .u16 lo, hi;\n\t.reg .u32 t, p;\n\tmov.b32 {lo, hi}, %1;\n\tmul.wide.u16 t, lo, 0xd12d;\n\tmul.wide.u16 p, lo, 0x83dc;\n\tmov.b32 p, {0, p};\n\tadd.u32 %0, p, t;\n\t}"
        : "=r"(r)
        : "r"(state));
    return r;
}

__device__ __forceinline__ unsigned grouped_k2_q8(unsigned state) {
    const int v = static_cast<int>(exl3::bytesum_u32(grouped_k2_mul16(state), 0u)) - 510;
    // The parity bit implements ties-to-even at a half-integer.
    const int q = (v + 1 + ((v >> 2) & 1)) >> 2;
    return static_cast<unsigned>(max(-127,min(127,q))) & 255u;
}

template<bool Down>
__global__ void __launch_bounds__(128, 6) grouped_moe_dp4a_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512;
    const int tile = blockIdx.z, p = Down ? 2 : blockIdx.y;
    const int* desc = descs + tile * 18;
    const auto proj = geom.p[p];
    const auto* trel = reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + proj.trel);
    const int* q = reinterpret_cast<const int*>(xh + tile * GX + (Down ? 0 : p * 40960));
    const auto* scales = reinterpret_cast<const float2*>(q + GR*K/4);
    out += Down ? tile * GR * N : (tile * 2 + p) * GR * N;
    const int tid = threadIdx.x, c = tid & 63, half = tid >> 6;
    const int col = blockIdx.x * 64 + c;
    const int rm = (tid >> 4)*2, rn = (tid & 15)*4;
    constexpr int words = 16;
    const int m = desc[1];
    __shared__ __align__(16) int w[2][8][68], x[2][8][20];
    __shared__ float2 sx[2][GR];
    float acc[2][4] = {}, input_sum[2] = {};

    for (int b=-1; b<K/32; ++b) {
        const int next = b+1, stage = next & 1;
        if (next < K/32) {
            const auto* ring = trel + ((2*next+half)*(N/16) + col/16)*words;
            // K2 uses a circular 512-bit ring; 498 is the wrapped first window start.
            const int b0 = ((c & 7)*64 + (c & 8) + 498) & 511;
            const int word = b0 >> 5, sh = b0 & 31;
            const unsigned a = __ldg(ring+word), b = __ldg(ring+((word+1)&15));
            const unsigned d = __ldg(ring+((word+2)&15));
            const unsigned v0 = __funnelshift_l(b,a,sh);
            const unsigned v1 = __funnelshift_l(d,b,sh);
#pragma unroll
            for (int j=0; j<2; ++j) {
                const unsigned v = j == 0 ? v0 : v1;
                const unsigned t = j == 0 ? v1 : __funnelshift_l(__ldg(ring+((word+3)&15)),d,sh);
                const unsigned h = (v<<16) | (t>>16);
                w[stage][half*4+j][c] = static_cast<int>(
                    grouped_k2_q8(v >> 16) | (grouped_k2_q8(v >> 14) << 8)
                    | (grouped_k2_q8(h >> 16) << 16) | (grouped_k2_q8(h >> 14) << 24));
                w[stage][half*4+j+2][c] = static_cast<int>(
                    grouped_k2_q8(v >> 12) | (grouped_k2_q8(v >> 10) << 8)
                    | (grouped_k2_q8(h >> 12) << 16) | (grouped_k2_q8(h >> 10) << 24));
            }
            const int r = tid / 8, j = tid & 7;
            x[stage][j][r] = r < m ? q[(next*GR+r)*8+j] : 0;
            if (!j) sx[stage][r] = r < m ? scales[next*GR+r] : make_float2(0.f,0.f);
        }
        if (b >= 0) {
            const int cur = b & 1;
            int dot[2][4] = {};
#pragma unroll
            for (int j=0; j<8; ++j) {
                const int4 wv = *reinterpret_cast<const int4*>(&w[cur][j][rn]);
                const int weight[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int r=0; r<2; ++r) {
                    const int a = x[cur][j][rm+r];
#pragma unroll
                    for (int k=0; k<4; ++k) dot[r][k] = __dp4a(a,weight[k],dot[r][k]);
                }
            }
#pragma unroll
            for (int r=0; r<2; ++r) {
                const float2 scale = sx[cur][rm+r];
                input_sum[r] += scale.y;
#pragma unroll
                for (int k=0; k<4; ++k) acc[r][k] = fmaf(static_cast<float>(dot[r][k]),scale.x,acc[r][k]);
            }
        }
        __syncthreads();
    }
    float kinv,koff;
    exl3::affine_consts(kinv,koff);
    const float res = fmaf(510.f,kinv,koff);
#pragma unroll
    for (int r=0; r<2; ++r) {
        if (rm+r >= m) continue;
#pragma unroll
        for (int k=0; k<4; ++k)
            out[(rm+r)*N+blockIdx.x*64+rn+k] = fmaf(4.f*kinv,acc[r][k],res*input_sum[r]);
    }
#endif
}

template<bool Down>
__global__ void __launch_bounds__(256, 3) grouped_moe_dp4a_wide_k2(
    const char* bank, const int* descs, const char* xh, float* out, GroupedGeom geom) {
#if __CUDA_ARCH__ >= 610
    constexpr int K = Down ? 512 : 2048, N = Down ? 2048 : 512;
    const int tile = blockIdx.z, p = Down ? 2 : blockIdx.y;
    const int* desc = descs + tile * 66;
    const auto proj = geom.p[p];
    const auto* trel = reinterpret_cast<const uint32_t*>(grouped_bank(bank, desc, geom) + proj.trel);
    const int* xq = reinterpret_cast<const int*>(xh + tile * 327680 + (Down ? 0 : p * 163840));
    const auto* xs = reinterpret_cast<const float2*>(xq + 64*K/4);
    out += Down ? tile * 64 * N : (tile * 2 + p) * 64 * N;
    const int m = desc[1], tk = K/16, tn = N/16;
    constexpr int BM = 64;
    __shared__ __align__(16) int wx[2][8][68], xx[2][8][BM + 4];
    __shared__ float2 sx[2][BM];
    const int tid = threadIdx.x, col = tid & 63;
    const int half = (tid >> 6) & 1, pair = tid >> 7;
    const int row0 = 0, col0 = blockIdx.x * 64;
    const int rm = (tid >> 4) * 4, rn = (tid & 15) * 4;
    const int blocks = tk / 2, n = tn * 16;
    // K2 uses a circular 512-bit ring; 498 is the wrapped first window start.
    const int b0 = ((col & 7)*64 + (col & 8) + pair*32 + 498) & 511;
    const int word = b0 >> 5, shift = b0 & 31;
    float kinv, koff;
    exl3::affine_consts(kinv, koff);
    const float residual = fmaf(510.f, kinv, koff);
    float acc[4][4] = {};
    float input_sum[4] = {};
    // Prefetch into registers before the dot, then commit to the other stage.
    for (int b = -1; b < blocks; ++b) {
        const int cur = b & 1, next = b + 1;
        unsigned ra, rb, rc;
        int4 xreg;
        float2 scale_reg;
        if (next < blocks) {
            const auto* ring = trel + (static_cast<size_t>(2*next+half)*tn
                + col0/16 + col/16)*16;
            ra = __ldg(ring + word);
            rb = __ldg(ring + ((word + 1) & 15));
            rc = __ldg(ring + ((word + 2) & 15));
            if (tid < 128) {
                const int r = tid % BM;
                const size_t at = static_cast<size_t>(next)*BM+r;
                xreg = r < m ? __ldg(reinterpret_cast<const int4*>(xq + at*8 + (tid / BM)*4))
                             : make_int4(0, 0, 0, 0);
                if (tid < BM) scale_reg = r < m ? __ldg(xs+at) : make_float2(0.f, 0.f);
            }
        }
        if (b >= 0) {
            int dot[4][4] = {};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int4 xv = *reinterpret_cast<const int4*>(&xx[cur][k][rm]);
                const int4 wv = *reinterpret_cast<const int4*>(&wx[cur][k][rn]);
                const int x[4] = {xv.x, xv.y, xv.z, xv.w};
                const int w[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = __dp4a(x[i], w[j], dot[i][j]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 scale = sx[cur][rm+i];
                input_sum[i] += scale.y;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(static_cast<float>(dot[i][j]), scale.x, acc[i][j]);
            }
        }
        if (next < blocks) {
            const int stage = next & 1;
            const unsigned v = __funnelshift_l(rb, ra, shift);
            const unsigned h = __funnelshift_l(rc, rb, shift-16);
            wx[stage][half*4+pair][col] = static_cast<int>(
                grouped_k2_q8(v >> 16) | (grouped_k2_q8(v >> 14) << 8)
                | (grouped_k2_q8(h >> 16) << 16) | (grouped_k2_q8(h >> 14) << 24));
            wx[stage][half*4+pair+2][col] = static_cast<int>(
                grouped_k2_q8(v >> 12) | (grouped_k2_q8(v >> 10) << 8)
                | (grouped_k2_q8(h >> 12) << 16) | (grouped_k2_q8(h >> 10) << 24));
            if (tid < 128) {
                const int r = tid % BM, j = (tid / BM)*4;
                xx[stage][j][r] = xreg.x; xx[stage][j+1][r] = xreg.y;
                xx[stage][j+2][r] = xreg.z; xx[stage][j+3][r] = xreg.w;
                if (tid < BM) sx[stage][r] = scale_reg;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (row0+rm+i >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[static_cast<size_t>(row0+rm+i)*n+col0+rn+j] =
                fmaf(4.f * kinv, acc[i][j], residual * input_sum[i]);
    }
#endif
}
}
