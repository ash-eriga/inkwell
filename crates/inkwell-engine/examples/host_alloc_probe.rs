//! Isolates `cudaHostAlloc` behavior under a tight cgroup: allocate 100 MiB
//! chunks until failure or `--n` chunks, timing each.
fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(70);
    let mut ptrs = Vec::new();
    for i in 0..n {
        let t = std::time::Instant::now();
        match inkwell_cuda::sys::malloc_host(100 << 20) {
            Ok(p) => {
                // touch to force the pages in
                unsafe {
                    std::ptr::write_bytes(p.cast::<u8>(), 0xAB, 100 << 20);
                }
                println!("alloc {i} ok in {:.2?}", t.elapsed());
                ptrs.push(p);
            }
            Err(e) => {
                println!("alloc {i} FAIL after {:.2?}: {e:?}", t.elapsed());
                break;
            }
        }
    }
    println!("total {} x 100MiB", ptrs.len());
}
