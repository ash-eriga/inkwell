//! Print the dims/type/byte size of every `blk.6.*` tensor.
// Diagnostic example: raw panics and lossy numeric casts are intentional here.
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::cast_ptr_alignment,
    clippy::ptr_as_ptr,
    clippy::unreadable_literal,
    clippy::doc_markdown
)]
use inkwell_gguf::GgufFile;
fn main() {
    let g = GgufFile::open(std::env::args().nth(1).unwrap()).unwrap();
    for (n, t) in &g.tensors {
        if n.contains("blk.6.")  {
            println!("{n:50} ty={} dims={:?} nb={}", t.ggml_type, t.dims, t.nbytes);
        }
    }
}
