//! Minimal single-file safetensors reader for `mtp.safetensors`.

use std::collections::HashMap;
use std::path::Path;

use inkwell_core::{Error, Result};
use memmap2::Mmap;

use super::super::weights::{bf16_to_f32, nky_of, rate_of, Exl3W, Up};

/// Mapped single-file safetensors container.
pub(in crate::inkling) struct StFile {
    pub(in crate::inkling) mmap: Mmap,
    pub(in crate::inkling) data_start: usize,
    tensors: HashMap<String, StTensor>,
}

/// Metadata entry for one safetensors tensor.
#[derive(Clone)]
pub(in crate::inkling) struct StTensor {
    pub(in crate::inkling) dtype: String,
    pub(in crate::inkling) shape: Vec<usize>,
    pub(in crate::inkling) start: usize,
    end: usize,
}

impl StFile {
    pub(in crate::inkling) fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only mapping of an immutable checkpoint shard.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(Error::Format(format!("{}: truncated safetensors", path.display())));
        }
        let hdr_len = usize::try_from(u64::from_le_bytes(
            mmap[..8].try_into().map_err(|_| Error::Format("mtp hdr".into()))?,
        ))
        .map_err(|_| Error::Format("mtp hdr len".into()))?;
        let data_start = 8usize
            .checked_add(hdr_len)
            .ok_or_else(|| Error::Format("mtp hdr overflow".into()))?;
        if data_start > mmap.len() {
            return Err(Error::Format(format!("{}: header leaves file", path.display())));
        }
        let hdr_str = std::str::from_utf8(&mmap[8..data_start])
            .map_err(|_| Error::Format("mtp header utf-8".into()))?;
        let tensors = parse_st_header(hdr_str)?;
        Ok(Self { mmap, data_start, tensors })
    }

    pub(in crate::inkling) fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.tensors.get(name)
    }

    pub(in crate::inkling) fn data(&self, t: &StTensor) -> Result<&[u8]> {
        let s = self.data_start.saturating_add(t.start);
        let e = self.data_start.saturating_add(t.end);
        self.mmap
            .get(s..e)
            .ok_or_else(|| Error::Format(format!("mtp tensor out of range: {s}..{e}")))
    }

    pub(in crate::inkling) fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| Error::Format(format!("mtp missing tensor {name}")))?;
        let raw = self.data(t)?;
        match t.dtype.as_str() {
            "F32" => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            "BF16" => Ok(bf16_to_f32(raw)),
            "F16" => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            other => Err(Error::Format(format!("mtp {name}: unsupported dtype {other}"))),
        }
    }

    pub(in crate::inkling) fn read_f32_any(&self, candidates: &[&str]) -> Result<Vec<f32>> {
        for &name in candidates {
            if self.tensors.contains_key(name) {
                return self.read_f32(name);
            }
        }
        Err(Error::Format(format!(
            "mtp missing tensor (tried {candidates:?}; sample keys: {:?})",
            self.non_layer_keys()
        )))
    }

    fn non_layer_keys(&self) -> Vec<&str> {
        let mut keys: Vec<&str> = self
            .tensors
            .keys()
            .filter(|k| !k.starts_with("layers."))
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys.truncate(24);
        keys
    }

    pub(in crate::inkling) fn load_exl3(&self, base: &str, up: &mut Up) -> Result<Exl3W> {
        let t_name = format!("{base}.trellis");
        let t = self
            .tensor(&t_name)
            .ok_or_else(|| Error::Format(format!("mtp missing tensor {t_name}")))?;
        if t.shape.len() != 3 {
            return Err(Error::Format(format!("mtp {base}: trellis rank {}", t.shape.len())));
        }
        let (k, n, k16) = (t.shape[0] * 16, t.shape[1] * 16, t.shape[2]);
        let k16u = u32::try_from(k16).map_err(|_| Error::Format(format!("mtp {base}: bad rate {k16}")))?;
        let ek = inkwell_st::exl3_k(k16u)
            .ok_or_else(|| Error::Format(format!("mtp {base}: unsupported EXL3 rate {k16}")))?;
        let rate = rate_of(ek);
        let nky = nky_of(k);
        let suh_t = self
            .tensor(&format!("{base}.suh"))
            .ok_or_else(|| Error::Format(format!("mtp missing {base}.suh")))?;
        let svh_t = self
            .tensor(&format!("{base}.svh"))
            .ok_or_else(|| Error::Format(format!("mtp missing {base}.svh")))?;
        let trel = up.upload(self.data(t)?)?;
        let suh = up.upload(self.data(suh_t)?)?;
        let svh = up.upload(self.data(svh_t)?)?;
        Ok(Exl3W { trel, suh, svh, k, n, rate, nky, lora: None })
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        #[expect(clippy::cast_sign_loss, reason = "e + 127 > 0 for fp16 subnormals")]
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        f32::from_bits(bits)
    } else if exp == 0x1F {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let bits = sign | ((u32::from(exp) + 112) << 23) | (mant << 13);
        f32::from_bits(bits)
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
                Err(Error::Format(format!("mtp json expected '{}' at {}", c as char, self.i)))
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
                .map_err(|_| Error::Format("mtp json utf8".into()))?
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
                .map_err(|_| Error::Format("mtp json num".into()))?
                .parse::<usize>()
                .map_err(|_| Error::Format("mtp json int".into()))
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
