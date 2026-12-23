#pragma once

#include <cstddef>
#include <cuda_runtime.h>

constexpr int GR = 16;
constexpr int GX = 81920;
struct GroupedProj { size_t trel, suh, svh; int ka, hk; };
struct GroupedGeom { GroupedProj p[3]; size_t slot_bytes; };

__device__ __forceinline__ const char* grouped_bank(const char* bank, const int* desc, GroupedGeom geom) {
    return bank + static_cast<size_t>(desc[0]) * geom.slot_bytes;
}
