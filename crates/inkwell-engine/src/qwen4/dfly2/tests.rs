//! Parity tests for DFly2 compact NVFP4 tap capture across forced seat eviction
//! and speculative rollback depths (`a = 0..=kd`).

use super::*;
use crate::qwen4::kv_ram::{self, Attention};
use inkwell_cuda::qwen4 as k;

/// Exact mirror of `q4_nvfp4::scales` in `kernels/qwen4/qwen4_nvfp4.cuh`.
const NVFP4_SCALES: [f32; 128] = [
    0.0, 0.001953125, 0.00390625, 0.005859375, 0.0078125, 0.009765625, 0.01171875, 0.013671875,
    0.015625, 0.017578125, 0.01953125, 0.021484375, 0.0234375, 0.025390625, 0.02734375, 0.029296875,
    0.03125, 0.03515625, 0.0390625, 0.04296875, 0.046875, 0.05078125, 0.0546875, 0.05859375,
    0.0625, 0.0703125, 0.078125, 0.0859375, 0.09375, 0.1015625, 0.109375, 0.1171875,
    0.125, 0.140625, 0.15625, 0.171875, 0.1875, 0.203125, 0.21875, 0.234375,
    0.25, 0.28125, 0.3125, 0.34375, 0.375, 0.40625, 0.4375, 0.46875,
    0.5, 0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375,
    1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875,
    2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75,
    4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
    8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
    16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0,
    32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0, 60.0,
    64.0, 72.0, 80.0, 88.0, 96.0, 104.0, 112.0, 120.0,
    128.0, 144.0, 160.0, 176.0, 192.0, 208.0, 224.0, 240.0,
    256.0, 288.0, 320.0, 352.0, 384.0, 416.0, 448.0, 0.0,
];

fn cpu_nvfp4_decode(nibble: u32, scale: f32) -> f32 {
    let mag = nibble & 7;
    let a = 0.5_f32 * (((0xc864_3210_u32 >> (mag * 4)) & 15) as f32);
    if (nibble & 8) != 0 && a != 0.0 {
        -a * scale
    } else {
        a * scale
    }
}

fn cpu_nvfp4_load(cell: &[u8], head: usize, d: usize, value: bool) -> f32 {
    let at = head * 256 + d;
    let code = u32::from(cell[(if value { 256 } else { 0 }) + at / 2]);
    let sc = usize::from(cell[(if value { 544 } else { 512 }) + at / 16]);
    let scale = if sc < 128 { NVFP4_SCALES[sc] } else { 0.0 };
    cpu_nvfp4_decode((code >> ((at & 1) * 4)) & 15, scale)
}

fn cpu_gather_dequant_fp16(backing: &[u8], cells: &[i32]) -> Vec<u16> {
    let mut out = vec![0_u16; cells.len() * 1024];
    for (t, &c) in cells.iter().enumerate() {
        let cu = usize::try_from(c).expect("nonnegative cell");
        let cell = &backing[cu * k::KV_NVFP4_CELL_BYTES..(cu + 1) * k::KV_NVFP4_CELL_BYTES];
        for idx in 0..512 {
            let head = idx >> 8;
            let d = idx & 255;
            let kv = cpu_nvfp4_load(cell, head, d, false);
            let vv = cpu_nvfp4_load(cell, head, d, true);
            out[t * 1024 + idx] = crate::qwen4::glue::pack_f16_one(kv);
            out[t * 1024 + 512 + idx] = crate::qwen4::glue::pack_f16_one(vv);
        }
    }
    out
}

fn fill_unique_nvfp4_cell(dst: &mut [u8], layer_idx: usize, cell_idx: usize) {
    let mut state = (layer_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (cell_idx as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mut next = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 32) as u32
    };
    for b in &mut dst[..512] {
        *b = next() as u8;
    }
    for b in &mut dst[512..576] {
        *b = 24 + (next() % 72) as u8;
    }
}

/// Build a sorted sparse selection of `2048 + end % 4` cells in `0..end`,
/// shifting pool windows across verify rows so consecutive rows force seat
/// evictions under a minimal `MIN_SEATS = 2056` budget.
fn build_evicting_selection(row_idx: usize, end: usize, pool_offset: usize) -> Vec<i32> {
    let full_pools = end / 4;
    assert!(full_pools >= 512);
    let mut pools = Vec::with_capacity(512);
    for p in 0..512 {
        pools.push((pool_offset + row_idx * 384 + p) % full_pools);
    }
    pools.sort_unstable();
    pools.dedup();
    let mut cand = 0;
    while pools.len() < 512 {
        if pools.binary_search(&cand).is_err() {
            let at = pools.partition_point(|&v| v < cand);
            pools.insert(at, cand);
        }
        cand += 1;
    }
    let mut cells = Vec::with_capacity(2048 + end % 4);
    for p in pools {
        for o in 0..4 {
            cells.push(i32::try_from(p * 4 + o).expect("cell fits i32"));
        }
    }
    for c in (full_pools * 4)..end {
        cells.push(i32::try_from(c).expect("cell fits i32"));
    }
    cells.sort_unstable();
    cells
}

fn fill_kv_f32(buf: &mut [f32], seed: u32) {
    let mut s = seed.wrapping_add(1);
    for x in buf.iter_mut() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((s >> 8) as f32) / ((1_u32 << 24) as f32);
        *x = (u - 0.5) * 2.0;
    }
}

fn read_bytes_d2h(
    src: &DeviceSlice,
    bytes: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<Vec<u8>> {
    const CHUNK: usize = 2 * 1024 * 1024;
    let mut out = vec![0_u8; bytes];
    let mut at = 0;
    while at < bytes {
        let n = (bytes - at).min(CHUNK);
        let block = ring.alloc(n)?;
        // SAFETY: `src` is live for `bytes`; stream sync bounds the read.
        unsafe {
            sys::memcpy_async(
                block.ptr().cast(),
                src.as_const_ptr().add(at).cast(),
                n,
                sys::MEMCPY_D2H,
                stream.raw(),
            )?;
        }
        stream.synchronize()?;
        out[at..at + n].copy_from_slice(&block.as_slice()[..n]);
        ring.reset();
        at += n;
    }
    Ok(out)
}

fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()
}

fn upload_f32(
    dst: &DeviceSlice,
    vals: &[f32],
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let nbytes = vals.len() * 4;
    let mut block = ring.alloc(nbytes)?;
    for (s, v) in block.as_mut_slice()[..nbytes].as_chunks_mut::<4>().0.iter_mut().zip(vals) {
        *s = v.to_le_bytes();
    }
    sys::memcpy_async(dst.as_ptr().cast(), block.ptr().cast(), nbytes, sys::MEMCPY_H2D, stream.raw())?;
    stream.synchronize()?;
    ring.reset();
    Ok(())
}

#[test]
fn compact_tap_geometry_matches_budget() {
    assert_eq!(QSA_DENSE, 2051);
    assert_eq!(TAP_ROWS, 4);
    assert_eq!(MAX_DRAFTS, 3);
    assert_eq!(QSA_DENSE * k::KV_NVFP4_CELL_BYTES, 1_181_376);
    assert_eq!(N_LAYERS * QSA_DENSE * k::KV_NVFP4_CELL_BYTES, 5_906_880);
    assert_eq!(TAP_ROWS * N_LAYERS * QSA_DENSE * k::KV_NVFP4_CELL_BYTES, 23_627_520);
}

#[test]
#[ignore = "requires CUDA GPU; run under flock /tmp/inkwell-gpu.lock"]
fn forced_eviction_compact_tap_matches_cpu_gather_for_all_rollbacks() -> Result<()> {
    let gpu = GpuContext::open(0)?;
    let stream = &gpu.streams.compute;
    let seats = kv_ram::MIN_SEATS; // 2056: guarantees multi-wave eviction across 4 rows.
    let cap = 4096;
    let rows = TAP_ROWS; // kd = 3 => rows = 4 (a = 0..=3)
    let pos0 = 3000;
    let kv_elems = k::N_HEAD_KV * k::HEAD_DIM;
    let q_elems = k::N_HEAD * k::HEAD_DIM;

    let mut arena = VramArena::with_capacity(gpu.device, 96 * 1024 * 1024)?;
    let mut ring = PinnedRing::new(16 * 1024 * 1024, 4 * 1024 * 1024)?;
    let work = kv_ram::Work::new(&mut arena, rows, seats)?;

    let mut compact = CompactTap::empty();
    compact.alloc(&mut arena)?;
    let mut tap_fp16 = Vec::with_capacity(N_LAYERS);
    let mut slabs = Vec::with_capacity(N_LAYERS);
    for _ in 0..N_LAYERS {
        tap_fp16.push(arena.alloc(TAP_CAP * CELL_BYTES)?);
        slabs.push(arena.alloc(seats * k::KV_NVFP4_CELL_BYTES)?);
    }
    let kk = arena.alloc(rows * kv_elems * 4)?;
    let vv = arena.alloc(rows * kv_elems * 4)?;
    let ref_packed = arena.alloc(rows * k::KV_NVFP4_CELL_BYTES)?;
    let q = arena.alloc(rows * q_elems * 4)?;
    let gsig = arena.alloc(rows * q_elems * 4)?;
    let out = arena.alloc(rows * q_elems * 4)?;
    let attn_scr = arena.alloc(crate::qwen4::state::attn_scratch_bytes(QSA_DENSE))?;

    let mut kv_host = vec![0.0_f32; rows * kv_elems];
    let mut q_host = vec![0.0_f32; rows * q_elems];
    fill_kv_f32(&mut q_host, 77);
    upload_f32(&q, &q_host, &mut ring, stream)?;
    q_host.fill(0.5);
    upload_f32(&gsig, &q_host, &mut ring, stream)?;

    let mut layers: Vec<kv_ram::Layer> = (0..N_LAYERS)
        .map(|_| kv_ram::Layer::new(cap, seats))
        .collect::<Result<_>>()?;

    // Test every speculative rejection depth a = 0..=kd (= 0..=3), followed by
    // a rollback (`truncate(pos0 + a + 1)`) and a second colliding verify step
    // checking every subsequent rejection depth b = 0..=3!
    for accept_a in 0..rows {
        for (q_idx, layer) in layers.iter_mut().enumerate() {
            layer.truncate(0);
            for c in 0..pos0 {
                let off = c * k::KV_NVFP4_CELL_BYTES;
                fill_unique_nvfp4_cell(&mut layer.bytes[off..off + k::KV_NVFP4_CELL_BYTES], q_idx, c);
            }
        }
        // Step 1: verify batch of 4 rows forcing eviction across waves.
        compact.reset();
        let selected_1: Vec<Vec<i32>> = (0..rows)
            .map(|r| build_evicting_selection(r, pos0 + r + 1, 17 + accept_a * 13))
            .collect();
        fill_kv_f32(&mut kv_host, 1000 + accept_a as u32);
        upload_f32(&kk, &kv_host, &mut ring, stream)?;
        fill_kv_f32(&mut kv_host, 2000 + accept_a as u32);
        upload_f32(&vv, &kv_host, &mut ring, stream)?;
        k::kv_pack_nvfp4(&kk, &vv, &ref_packed, rows, stream)?;
        let step1_packed = read_bytes_d2h(&ref_packed, rows * k::KV_NVFP4_CELL_BYTES, &mut ring, stream)?;

        for q_idx in 0..N_LAYERS {
            let cap_req = WaveCapture { q_idx, abs_target: None, capture_all: true, tap: &mut compact };
            work.attend(
                &mut layers[q_idx], &slabs[q_idx], pos0, &kk, &vv, &q, &gsig, &out,
                &attn_scr, &selected_1, Attention::Split, Some(cap_req), &mut ring, stream,
            )?;
        }
        work.synchronize()?;
        stream.synchronize()?;
        ring.reset();

        assert_eq!(compact.mask[accept_a] & 0x1f, 0x1f);
        let expected_n1 = 2048 + (pos0 + accept_a + 1) % 4;
        assert_eq!(compact.end_pos[accept_a], pos0 + accept_a + 1);
        for q_idx in 0..N_LAYERS {
            assert_eq!(compact.counts[q_idx][accept_a], expected_n1);
            k::dfly2_dequant_nvfp4_compact(&compact.slot_view(q_idx, accept_a), &tap_fp16[q_idx], expected_n1, stream)?;
        }
        // Roll back immediately after materializing the accepted row's tap.
        for layer in &mut layers {
            layer.truncate(pos0 + accept_a + 1);
        }
        stream.synchronize()?;

        for q_idx in 0..N_LAYERS {
            let got = bytes_to_u16(&read_bytes_d2h(&tap_fp16[q_idx], expected_n1 * CELL_BYTES, &mut ring, stream)?);
            let mut host_backing = layers[q_idx].bytes[..(pos0 + accept_a + 1) * k::KV_NVFP4_CELL_BYTES].to_vec();
            let keep_bytes = (accept_a + 1) * k::KV_NVFP4_CELL_BYTES;
            host_backing[pos0 * k::KV_NVFP4_CELL_BYTES..].copy_from_slice(&step1_packed[..keep_bytes]);
            let expected = cpu_gather_dequant_fp16(&host_backing, &selected_1[accept_a]);
            assert_eq!(got, expected, "step 1 tap mismatch at a={accept_a}, q_idx={q_idx}");
        }

        // Step 2: fresh verify batch at pos1 = pos0 + accept_a + 1 colliding with
        // previously rejected slots/positions.
        let pos1 = pos0 + accept_a + 1;
        compact.reset();
        let selected_2: Vec<Vec<i32>> = (0..rows)
            .map(|r| build_evicting_selection(r, pos1 + r + 1, 211 + accept_a * 29))
            .collect();
        fill_kv_f32(&mut kv_host, 3000 + accept_a as u32);
        upload_f32(&kk, &kv_host, &mut ring, stream)?;
        fill_kv_f32(&mut kv_host, 4000 + accept_a as u32);
        upload_f32(&vv, &kv_host, &mut ring, stream)?;
        k::kv_pack_nvfp4(&kk, &vv, &ref_packed, rows, stream)?;
        let step2_packed = read_bytes_d2h(&ref_packed, rows * k::KV_NVFP4_CELL_BYTES, &mut ring, stream)?;

        for q_idx in 0..N_LAYERS {
            let cap_req = WaveCapture { q_idx, abs_target: None, capture_all: true, tap: &mut compact };
            work.attend(
                &mut layers[q_idx], &slabs[q_idx], pos1, &kk, &vv, &q, &gsig, &out,
                &attn_scr, &selected_2, Attention::Split, Some(cap_req), &mut ring, stream,
            )?;
        }
        work.synchronize()?;
        stream.synchronize()?;
        ring.reset();

        for accept_b in 0..rows {
            let expected_n2 = 2048 + (pos1 + accept_b + 1) % 4;
            assert_eq!(compact.mask[accept_b] & 0x1f, 0x1f);
            assert_eq!(compact.end_pos[accept_b], pos1 + accept_b + 1);
            for q_idx in 0..N_LAYERS {
                assert_eq!(compact.counts[q_idx][accept_b], expected_n2);
                k::dfly2_dequant_nvfp4_compact(&compact.slot_view(q_idx, accept_b), &tap_fp16[q_idx], expected_n2, stream)?;
            }
            stream.synchronize()?;
            for q_idx in 0..N_LAYERS {
                let got = bytes_to_u16(&read_bytes_d2h(&tap_fp16[q_idx], expected_n2 * CELL_BYTES, &mut ring, stream)?);
                let mut host_backing = layers[q_idx].bytes[..(pos1 + accept_b + 1) * k::KV_NVFP4_CELL_BYTES].to_vec();
                let s1_keep = (accept_a + 1) * k::KV_NVFP4_CELL_BYTES;
                let s2_keep = (accept_b + 1) * k::KV_NVFP4_CELL_BYTES;
                host_backing[pos0 * k::KV_NVFP4_CELL_BYTES..pos1 * k::KV_NVFP4_CELL_BYTES]
                    .copy_from_slice(&step1_packed[..s1_keep]);
                host_backing[pos1 * k::KV_NVFP4_CELL_BYTES..]
                    .copy_from_slice(&step2_packed[..s2_keep]);
                let expected = cpu_gather_dequant_fp16(&host_backing, &selected_2[accept_b]);
                assert_eq!(
                    got, expected,
                    "step 2 post-rollback tap mismatch at a={accept_a}, b={accept_b}, q_idx={q_idx}"
                );
            }
        }
    }
    Ok(())
}
