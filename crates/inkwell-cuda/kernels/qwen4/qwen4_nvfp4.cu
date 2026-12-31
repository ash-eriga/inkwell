#include "qwen4_nvfp4.cuh"

namespace {

__global__ void pack_nvfp4(const float* k, const float* v, unsigned char* dst) {
    using namespace q4_nvfp4;
    const int tid = threadIdx.x;
    const int group = (blockIdx.y * blockDim.x + tid) >> 4;
    const bool value = group >= 32;
    const int block = group & 31;
    const int d = tid & 15;
    float x = (value ? v : k)[static_cast<size_t>(blockIdx.x) * channels + block * 16 + d];
    // The asynchronous ABI has no error output; nonfinite channels become zero.
    if (!isfinite(x)) x = 0.f;
    const unsigned mask = 0xffffu << (tid & 16);
    float amax = fabsf(x);
    for (int delta = 8; delta != 0; delta >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, delta, 16));
    unsigned sc = d == 0 && amax != 0.f ? encode_scale(__fdiv_rn(amax, 6.f)) : 0;
    sc = __shfl_sync(mask, sc, 0, 16);
    const unsigned q = encode(x, scale(sc));
    const unsigned peer = __shfl_xor_sync(mask, q, 1, 16);
    unsigned char* cell = dst + static_cast<size_t>(blockIdx.x) * cell_bytes;
    if (!(d & 1)) cell[(value ? 256 : 0) + block * 8 + d / 2] = q | (peer << 4);
    if (d == 0) cell[(value ? 544 : 512) + block] = sc;
}

__global__ void scatter_nvfp4(const uint4* src, const int* slots, uint4* dst, int capacity) {
    constexpr int vectors = q4_nvfp4::cell_bytes / sizeof(uint4);
    const int entrant = blockIdx.x;
    const int slot = __ldg(slots + entrant);
    if (slot < 0 || slot >= capacity) return;
    if (threadIdx.x < vectors) {
        dst[static_cast<size_t>(slot) * vectors + threadIdx.x] =
            __ldg(src + static_cast<size_t>(entrant) * vectors + threadIdx.x);
    }
}

}  // namespace

extern "C" void inkwell_qwen4_kv_pack_nvfp4(
    const float* k, const float* v, void* dst, int rows, void* stream) {
    pack_nvfp4<<<dim3(rows, 4), 256, 0, (cudaStream_t)stream>>>(
        k, v, static_cast<unsigned char*>(dst));
}

extern "C" void inkwell_qwen4_kv_scatter_nvfp4(
    const void* src, const int* slots, void* dst, int entrants, int capacity, void* stream) {
    if (entrants == 0) return;
    scatter_nvfp4<<<entrants, 64, 0, (cudaStream_t)stream>>>(
        static_cast<const uint4*>(src), slots, static_cast<uint4*>(dst), capacity);
}
