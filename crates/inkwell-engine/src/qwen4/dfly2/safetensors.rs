//! Minimal single-file safetensors reader for the DFly2-QSA drafter.

use std::collections::HashMap;
use std::path::Path;

use inkwell_core::{Error, Result};
use memmap2::Mmap;

pub(super) struct StFile {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, StTensor>,
}

#[derive(Clone)]
pub(super) struct StTensor {
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    start: usize,
    end: usize,
}

impl StFile {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only mapping of an immutable drafter file.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(Error::Format(format!("{}: truncated safetensors", path.display())));
        }
        let hdr_len = usize::try_from(u64::from_le_bytes(
            mmap[..8].try_into().map_err(|_| Error::Format("dfly2 hdr".into()))?,
        ))
        .map_err(|_| Error::Format("dfly2 hdr len".into()))?;
        let data_start = 8usize
            .checked_add(hdr_len)
            .ok_or_else(|| Error::Format("dfly2 hdr overflow".into()))?;
        if data_start > mmap.len() {
            return Err(Error::Format(format!("{}: header leaves file", path.display())));
        }
        let hdr_str = std::str::from_utf8(&mmap[8..data_start])
            .map_err(|_| Error::Format("dfly2 header utf-8".into()))?;
        let tensors = parse_st_header(hdr_str)?;
        Ok(Self { mmap, data_start, tensors })
    }

    pub(super) fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.tensors.get(name)
    }

    /// Require a tensor of `dtype` and `shape`, returning its raw bytes.
    pub(super) fn raw<'a>(&'a self, name: &str, dtype: &str, shape: &[usize]) -> Result<&'a [u8]> {
        let t = self
            .tensor(name)
            .ok_or_else(|| Error::Format(format!("dfly2 missing tensor {name}")))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(Error::Format(format!(
                "dfly2 {name}: got {} {:?}, want {dtype} {shape:?}",
                t.dtype, t.shape
            )));
        }
        let s = self.data_start.saturating_add(t.start);
        let e = self.data_start.saturating_add(t.end);
        let bytes = self
            .mmap
            .get(s..e)
            .ok_or_else(|| Error::Format(format!("dfly2 {name}: out of range")))?;
        let expect: usize = shape.iter().product::<usize>() * dtype_bytes(dtype)?;
        if bytes.len() != expect {
            return Err(Error::Format(format!(
                "dfly2 {name}: {} bytes, want {expect}",
                bytes.len()
            )));
        }
        Ok(bytes)
    }
}

pub(super) fn dtype_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "F16" => Ok(2),
        "U8" => Ok(1),
        "F32" => Ok(4),
        _ => Err(Error::Format(format!("dfly2 unsupported dtype {dtype}"))),
    }
}

/// F16 bits to the exact finite/NaN value.
pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (u32::from(bits) >> 10) & 0x1f;
    let man = u32::from(bits) & 0x3ff;
    match exp {
        0 if man != 0 => {
            let bl = 32 - man.leading_zeros();
            let bl = bl.cast_signed();
            let frac = man - (1 << (bl - 1));
            let m = frac << (24 - bl);
            let biased = 102 + bl;
            #[expect(clippy::cast_sign_loss, reason = "biased is 103..=112")]
            let biased = biased as u32;
            f32::from_bits(sign | (biased << 23) | m)
        }
        0 => f32::from_bits(sign),
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (man << 13)),
        e => {
            let e = e.cast_signed();
            #[expect(clippy::cast_sign_loss, reason = "result exponent is >= 112 > 0")]
            let biased = (e + 112) as u32;
            f32::from_bits(sign | (biased << 23) | (man << 13))
        }
    }
}

fn parse_st_header(s: &str) -> Result<HashMap<String, StTensor>> {
    struct P<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl P<'_> {
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            }
        }
        fn eat(&mut self, c: u8) -> Result<()> {
            self.ws();
            if self.b.get(self.i) == Some(&c) {
                self.i += 1;
                Ok(())
            } else {
                Err(Error::Format(format!("dfly2 json expected '{}' at {}", c as char, self.i)))
            }
        }
        fn str(&mut self) -> Result<String> {
            self.eat(b'"')?;
            let start = self.i;
            while self.i < self.b.len() && self.b[self.i] != b'"' {
                if self.b[self.i] == b'\\' {
                    self.i += 2;
                } else {
                    self.i += 1;
                }
            }
            let out = std::str::from_utf8(&self.b[start..self.i])
                .map_err(|_| Error::Format("dfly2 json utf8".into()))?
                .to_owned();
            self.eat(b'"')?;
            Ok(out)
        }
        fn num(&mut self) -> Result<usize> {
            self.ws();
            let start = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            std::str::from_utf8(&self.b[start..self.i])
                .map_err(|_| Error::Format("dfly2 json num".into()))?
                .parse::<usize>()
                .map_err(|_| Error::Format("dfly2 json int".into()))
        }
        fn skip_val(&mut self) -> Result<()> {
            self.ws();
            match self.b.get(self.i).copied() {
                Some(b'"') => {
                    let _ = self.str()?;
                }
                Some(b'{') => {
                    self.i += 1;
                    self.ws();
                    if self.b.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(());
                    }
                    loop {
                        let _ = self.str()?;
                        self.eat(b':')?;
                        self.skip_val()?;
                        self.ws();
                        if self.b.get(self.i) == Some(&b',') {
                            self.i += 1;
                        } else {
                            break;
                        }
                    }
                    self.eat(b'}')?;
                }
                Some(b'[') => {
                    self.i += 1;
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(());
                    }
                    loop {
                        self.skip_val()?;
                        self.ws();
                        if self.b.get(self.i) == Some(&b',') {
                            self.i += 1;
                        } else {
                            break;
                        }
                    }
                    self.eat(b']')?;
                }
                _ => {
                    while self.i < self.b.len() && !matches!(self.b[self.i], b',' | b'}' | b']') {
                        self.i += 1;
                    }
                }
            }
            Ok(())
        }
    }
    let mut p = P { b: s.as_bytes(), i: 0 };
    let mut out = HashMap::new();
    p.eat(b'{')?;
    p.ws();
    if p.b.get(p.i) == Some(&b'}') {
        return Ok(out);
    }
    loop {
        let name = p.str()?;
        p.eat(b':')?;
        if name == "__metadata__" {
            p.skip_val()?;
        } else {
            p.eat(b'{')?;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut start = 0usize;
            let mut end = 0usize;
            loop {
                p.ws();
                if p.b.get(p.i) == Some(&b'}') {
                    break;
                }
                let k = p.str()?;
                p.eat(b':')?;
                match k.as_str() {
                    "dtype" => dtype = p.str()?,
                    "shape" => {
                        p.eat(b'[')?;
                        p.ws();
                        if p.b.get(p.i) != Some(&b']') {
                            loop {
                                shape.push(p.num()?);
                                p.ws();
                                if p.b.get(p.i) == Some(&b',') {
                                    p.i += 1;
                                } else {
                                    break;
                                }
                            }
                        }
                        p.eat(b']')?;
                    }
                    "data_offsets" => {
                        p.eat(b'[')?;
                        start = p.num()?;
                        p.eat(b',')?;
                        end = p.num()?;
                        p.eat(b']')?;
                    }
                    _ => p.skip_val()?,
                }
                p.ws();
                if p.b.get(p.i) == Some(&b',') {
                    p.i += 1;
                } else {
                    break;
                }
            }
            p.eat(b'}')?;
            out.insert(name, StTensor { dtype, shape, start, end });
        }
        p.ws();
        if p.b.get(p.i) == Some(&b',') {
            p.i += 1;
        } else {
            break;
        }
    }
    Ok(out)
}
