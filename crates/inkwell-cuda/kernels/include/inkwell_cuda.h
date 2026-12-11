// Shared launch ABI for Inkwell V0.2 CUDA kernels.
//
// Every kernel is launched through an `extern "C"` wrapper defined next to
// its definition, so the Rust side has one static symbol per kernel and no
// dynamic lookup on the hot path (DESIGN §5). All wrappers take the
// launching stream as a `void*` (a `cudaStream_t`).

#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

// y[r] = (x[r] / sqrt(mean(x^2) + eps)) * w, one block per row, f32 math.
void inkwell_rmsnorm_f32(const float* x, const float* w, float* y,
                         int rows, int n, float eps, void* stream);

// z = x + y over n elements.
void inkwell_add_f32(const float* x, const float* y, float* z, int n,
                     void* stream);

// z = silu(x) * y over n elements: x / (1 + exp(-x)) * y.
void inkwell_silu_mul_f32(const float* x, const float* y, float* z, int n,
                          void* stream);

// Partial RoPE: for each row of `rows` x (2*n_rot) interleaved pairs, rotate
// the pairs in place. Row `r` uses position `pos_offset + r`.
//   x: [rows, 2*n_rot], interleaved (x0, x1, x2, x3, ...)
void inkwell_rope_partial_f32(float* x, int rows, int n_rot, float base,
                              int pos_offset, void* stream);

}  // extern "C"
