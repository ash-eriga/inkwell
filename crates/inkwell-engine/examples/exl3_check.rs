//! Differential check: my EXL3 chain (`had_in` -> `gemv_m1` -> `had_out`) with
//! REAL model bytes for layer-0 `wq_du`, against the f64 oracle in
//! `inkwell_cuda::refops`.
//!
//! `cargo run --release -p inkwell-engine --example exl3_check -- <model_dir>`

use std::path::PathBuf;

use inkwell_cuda::exl3;
use inkwell_cuda::refops;
use inkwell_st::ModelDir;

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let md = ModelDir::open(&dir)?;
    let base = args.get(2).map(|s| s.as_str()).unwrap_or("model.llm.layers.0.attn.wq_du");
    let tr = md.tensor(&format!("{base}.trellis")).ok_or("trellis")?;
    let (tk, tn, k16) = (tr.shape[0] as usize, tr.shape[1] as usize, tr.shape[2] as usize);
    let ka = k16 / 16;
    let halfk = k16 % 16 != 0;
    let k = tk * 16;
    let n = tn * 16;
    println!("wq: tk={tk} tn={tn} k16={k16} -> ka={ka} halfk={halfk} k={k} n={n}");
    let trel = u16s(md.data_by_name(&format!("{base}.trellis"))?);
    let suh = u16s(md.data_by_name(&format!("{base}.suh"))?);
    let svh = u16s(md.data_by_name(&format!("{base}.svh"))?);
    println!("bytes: trel={} suh={} svh={}", trel.len(), suh.len(), svh.len());

    let x: Vec<f32> = refops::lcg_f32(0xBEEF, k);

    // oracle
    let xh_ref = refops::exl3_had_in_ref(&x, &suh, k);
    let t_ref = refops::exl3_gemv_ref(&trel, tk, tn, ka, halfk, &xh_ref, false);
    let y_ref = refops::exl3_had_out_ref(&t_ref, &svh, n);

    // device chain (same calls as the engine)
    let stream = inkwell_cuda::CudaStream::new()?;
    inkwell_cuda::sys::init(0)?;
    let dev = |n: usize| -> Result<inkwell_cuda::DeviceSlice, Box<dyn std::error::Error>> {
        let ptr = inkwell_cuda::sys::malloc(n)?;
        Ok(unsafe { inkwell_cuda::DeviceSlice::from_raw(ptr.cast(), n) })
    };
    let trel_d = dev(trel.len() * 2)?;
    let suh_d = dev(suh.len() * 2)?;
    let svh_d = dev(svh.len() * 2)?;
    let x_d = dev(k * 4)?;
    let xh_d = dev(k * 4)?;
    let t_d = dev(2 * n * 4)?;
    let y_d = dev(n * 4)?;
    let mut pin = inkwell_cuda::sys::malloc_host((k * 4).max(trel.len() * 2))?;
    let put = |off: usize, bytes: &[u8]| unsafe {
        std::slice::from_raw_parts_mut(pin.add(off).cast::<u8>(), bytes.len()).copy_from_slice(bytes);
    };
    let up = |dst: *mut core::ffi::c_void, off: usize, n: usize| unsafe {
        inkwell_cuda::sys::memcpy_async(dst, pin.add(off), n, inkwell_cuda::sys::MEMCPY_H2D, stream.raw())?;
        stream.synchronize()
    };
    let xb: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    let tb: Vec<u8> = trel.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sb: Vec<u8> = suh.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vb: Vec<u8> = svh.iter().flat_map(|w| w.to_le_bytes()).collect();
    put(0, &xb);
    up(x_d.as_ptr().cast(), 0, k * 4)?;
    put(0, &tb);
    up(trel_d.as_ptr().cast(), 0, tb.len())?;
    put(0, &sb);
    up(suh_d.as_ptr().cast(), 0, sb.len())?;
    put(0, &vb);
    up(svh_d.as_ptr().cast(), 0, vb.len())?;
    let nky = if tk >= 128 { 2 } else { 1 };
    let rate = inkwell_cuda::exl3::Rate { ka: ka as u8, halfk };
    unsafe {
        exl3::had_in(&x_d, &suh_d, &xh_d, k, &stream)?;
        exl3::gemv_m1(&trel_d, &xh_d, &t_d, k, n, rate, nky, &stream)?;
        exl3::had_out(&t_d, &svh_d, &y_d, n, nky, n, &stream)?;
        stream.synchronize()?;
    }
    let mut y = vec![0f32; n];
    unsafe {
        inkwell_cuda::sys::memcpy_async(
            pin,
            y_d.as_ptr().cast(),
            n * 4,
            inkwell_cuda::sys::MEMCPY_D2H,
            stream.raw(),
        )?;
        stream.synchronize()?;
        y.copy_from_slice(std::slice::from_raw_parts(pin.cast::<f32>(), n));
    }
    let md_d = y.iter().zip(&y_ref).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs()).fold(0.0f64, f64::max);
    println!("oracle y[0..4] = {:?}", &y_ref[..4]);
    println!("device y[0..4] = {:?}", &y[..4]);
    println!("maxdiff = {md_d:.3e}");
    Ok(())
}
