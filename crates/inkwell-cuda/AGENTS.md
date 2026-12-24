# CUDA ownership

Own CUDA translation units, Rust launch bindings, and their build pipeline.

## Build paths

- `build.rs` owns compiler selection and per-TU hash caching.
- `INKWELL_CUDA_CACHE_DIR` selects the shared artifact cache. Point every
  development worktree at one directory: keys use crate-relative paths, so
  identical kernels compile once. The default stays private to each target
  directory. Build release and official-eval binaries with that default,
  because any process that can write a shared cache can replace its objects.
- A translation unit's identity includes its transitive headers, compiler
  identity, flags, architecture, and compilation mode.
- Keep clang and nvcc paths explicit. Do not assume a cubin artifact can
  substitute for a host-linked object or that their options are equivalent.
- Cache only successful outputs and publish them atomically.
- A warm-cache run does not validate a cold rebuild.

## Launch boundaries

- Keep symbol names, layout, parameter order, and ownership aligned
  between Rust wrappers and CUDA exports.
- Check buffer extents, alignment, and stream lifetime at the Rust boundary.
- Do not change synchronization or graph-capture behavior as a side
  effect of a kernel optimization.
- Preserve numerical assumptions in reference and parity fixtures.

## Evidence

- `arch_parity` covers model architecture kernels.
- `exl3_parity` covers EXL3 projection and quantization paths.
- `shared_parity` covers common launch primitives.
- Disassemble relevant objects when changing kernel code or flags.
- Check SASS register use, local-memory spills, and launch geometry against
  the baseline on the target architecture.
- Record parity and speed separately; a compiler cache hit proves neither.
