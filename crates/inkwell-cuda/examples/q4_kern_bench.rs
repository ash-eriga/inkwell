//! Micro-timing for the glue kernels the decode profile flags: `hc_post`,
//! `gemv_f16` (m=1 and m=4), `grouped_norm`, `moe_combine`. Median of 200 after a
//! 50-iteration warmup, one stream sync per timed batch.
//!
//! ```text
//! cargo run -p inkwell-cuda --release --example q4_kern_bench
//! ```

use inkwell_cuda::arena::{DeviceSlice, VramArena};
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;

fn main() {
    let s = CudaStream::new().expect("stream");
    let mut arena = VramArena::with_capacity(0, 256 * 1024 * 1024).expect("arena");
    let n = 2048usize;
    let hc = 4usize;
    let rows = 4usize;

    let res = arena.alloc(rows * hc * n * 4).expect("res");
    let block = arena.alloc(rows * n * 4).expect("block");
    let inject = arena.alloc(rows * hc * 4).expect("inject");
    let xn = arena.alloc(rows * hc * n * 4).expect("xn");
    let gate = arena.alloc(rows * hc * n * 4).expect("gate");
    let mixed = arena.alloc(rows * n * 4).expect("mixed");

    // hc_post, rows = 1..4
    for r in 1..=4usize {
        let us = time_us(200, 50, &s, || {
            k::hc_post(&res, &block, &inject, r, n, hc, 0.25, &s).expect("hc_post");
        });
        println!("hc_post        rows={r} {us:8.2} us");
    }
    // grouped_norm (Serial, the residual stream's arm), rows*hc streams
    for r in [1usize, 4] {
        let us = time_us(200, 50, &s, || {
            k::grouped_norm(
                &xn,
                &inject,
                &xn,
                r * hc,
                hc,
                n,
                1e-6,
                k::NormReduce::Serial,
                &s,
            )
            .expect("grouped_norm");
        });
        println!("grouped_norm   rows={r} {us:8.2} us");
    }
    // hc_pre
    for r in [1usize, 4] {
        let us = time_us(200, 50, &s, || {
            k::hc_pre(&xn, &gate, &mixed, r, n, hc, 0.25, &s).expect("hc_pre");
        });
        println!("hc_pre         rows={r} {us:8.2} us");
    }
    hc_bandwidth(&mut arena, &s);
    let _ = DeviceSlice::len(&res);
    let _ = sys::mem_info().is_ok();
}

fn time_us(iters: usize, warmup: usize, s: &CudaStream, f: impl Fn()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    s.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    s.synchronize().expect("sync");
    #[expect(clippy::cast_precision_loss, reason = "microsecond timing")]
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    us
}

unsafe extern "C" {
    fn inkwell_qwen4_hc_down_m5(w: *const core::ffi::c_void, x: *const f32,
        y: *mut f32, stream: sys::cudaStream_t);
}

fn hc_bandwidth(arena: &mut VramArena, stream: &CudaStream) {
    let weights = arena.alloc(8192 * 256 * 2).expect("weights");
    let lo = arena.alloc(5 * 256 * 4).expect("lo");
    let xn = arena.alloc(5 * 8192 * 4).expect("xn");
    let gate = arena.alloc(5 * 8192 * 4).expect("gate");
    let mixed = arena.alloc(5 * 2048 * 4).expect("mixed");
    let norm = arena.alloc(8192 * 4).expect("norm");
    for buf in [&weights, &lo, &xn, &norm] {
        sys::memset_async(buf.as_ptr().cast(), 0, buf.len(), stream.raw()).expect("initialize");
    }
    let report = |name, bytes: f64, us| println!("{name}: {us:.3} us, {:.3} effective GB/s", bytes / (1000.0 * us));
    let down = arena.alloc(5 * 256 * 4).expect("down output");
    report("hc_down_m5", 4_194_304.0, time_us(200, 50, stream, || {
        // SAFETY: each live plane has the fixed kernel's full aligned extent.
        unsafe {
            inkwell_qwen4_hc_down_m5(weights.as_const_ptr().cast(), xn.as_f32(),
                down.as_f32(), stream.raw());
        }
    }));
    report("hc_up_pre_fused_m5", 4_194_304.0, time_us(200, 50, stream, || {
        assert!(k::hc_up_pre_fused(&weights, &lo, &xn, &mixed, 5, stream).expect("fused"));
    }));
    report("hc_up_pre_separate_m5", 4_194_304.0, time_us(200, 50, stream, || {
        inkwell_cuda::kernels::gemv_f16(&weights, &lo, &gate, 5, 8192, 256, stream).expect("up");
        k::hc_pre(&xn, &gate, &mixed, 5, 2048, 4, 0.25, stream).expect("pre");
    }));
    report("grouped_norm_rows20", 360_448.0, time_us(200, 50, stream, || {
        k::grouped_norm(&xn, &norm, &gate, 20, 4, 2048, 1e-6, k::NormReduce::Parallel, stream)
            .expect("norm");
    }));
}
