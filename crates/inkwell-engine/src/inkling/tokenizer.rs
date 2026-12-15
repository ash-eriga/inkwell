use std::path::Path;
use inkwell_core::{Error, Result};
use inkwell_tokenizer::{PreTok, Tokenizer};

/// Minimal GGUF metadata reader: enough to pull the tokenizer string arrays
/// out of the sidecar GGUF without any ggml code.
pub(super) struct GgufMeta {
    pub(super) map: std::collections::HashMap<String, MetaVal>,
}

#[allow(dead_code, reason = "full GGUF metadata surface kept for diagnostics")]
pub(super) enum MetaVal {
    Str(String),
    Num(u64),
    Bool(bool),
    F32(f32),
    StrArr(Vec<String>),
}

pub(super) struct Rd<'a> {
    pub(super) b: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> Rd<'a> {
    pub(super) fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.b.len() {
            return Err(Error::Format("gguf: truncated".into()));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32v(&mut self) -> Result<u32> {
        let v = self.take(4)?;
        Ok(u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
    }
    fn u64v(&mut self) -> Result<u64> {
        let v = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(v);
        Ok(u64::from_le_bytes(a))
    }
    fn strv(&mut self) -> Result<String> {
        let n = usize::try_from(self.u64v()?).map_err(|_| Error::Format("gguf: bad string length".into()))?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

impl GgufMeta {
    fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Rd::new(data);
        if r.take(4)? != b"GGUF" {
            return Err(Error::Format("gguf: bad magic".into()));
        }
        let ver = r.u32v()?;
        if ver != 3 && ver != 2 {
            return Err(Error::Format(format!("gguf: version {ver} unsupported")));
        }
        let _n_tensors = r.u64v()?;
        let n_kv = r.u64v()?;
        let mut map = std::collections::HashMap::new();
        for _ in 0..n_kv.min(1 << 20) {
            let key = r.strv()?;
            let ty = r.u32v()?;
            let val = match ty {
                0 | 4 | 5 => MetaVal::Num(u64::from(r.u32v()?)),
                6 => {
                    let v = r.take(4)?;
                    MetaVal::F32(f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                }
                7 => MetaVal::Bool(r.take(1)?[0] != 0),
                8 => MetaVal::Str(r.strv()?),
                10 | 11 => MetaVal::Num(r.u64v()?),
                9 => {
                    let elem = r.u32v()?;
                    let count = r.u64v()?;
                    if elem == 8 {
                        let mut v = Vec::new();
                        for _ in 0..count {
                            v.push(r.strv()?);
                        }
                        MetaVal::StrArr(v)
                    } else {
                        let sz: usize = match elem {
                            0 | 1 | 7 => 1,
                            2 | 3 => 2,
                            4..=6 => 4,
                            10..=12 => 8,
                            _ => return Err(Error::Format(format!("gguf: elem type {elem}"))),
                        };
                        let count = usize::try_from(count).map_err(|_| Error::Format("gguf: bad count".into()))?;
                        r.take(count * sz)?;
                        continue;
                    }
                }
                _ => return Err(Error::Format(format!("gguf: kv type {ty}"))),
            };
            map.insert(key, val);
        }
        Ok(Self { map })
    }

    fn str_arr(&self, key: &str) -> Option<&[String]> {
        match self.map.get(key) {
            Some(MetaVal::StrArr(v)) => Some(v),
            _ => None,
        }
    }
    fn num(&self, key: &str) -> Option<u32> {
        match self.map.get(key) {
            Some(MetaVal::Num(v)) => u32::try_from(*v).ok(),
            _ => None,
        }
    }
}

/// Load the Inkling tokenizer from the sidecar GGUF (`tokenizer.ggml.*`).
pub(super) fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let json = dir.join("tokenizer.json");
    if json.try_exists()? {
        return Tokenizer::from_hf_json(&json, None)
            .map_err(|e| Error::Format(format!("tokenizer: {e}")));
    }
    let gguf_path = dir.join("Inkling-2-Mini-UD-IQ2_XXS.gguf");
    let file =
        std::fs::File::open(&gguf_path).map_err(|e| Error::Format(format!("tokenizer gguf: {e}")))?;
    let mm = unsafe { memmap2::Mmap::map(&file) }?;
    let meta = GgufMeta::parse(&mm)?;
    let tokens = meta
        .str_arr("tokenizer.ggml.tokens")
        .ok_or_else(|| Error::Format("gguf: no tokenizer.ggml.tokens".into()))?;
    let merges = meta
        .str_arr("tokenizer.ggml.merges")
        .ok_or_else(|| Error::Format("gguf: no tokenizer.ggml.merges".into()))?;
    let tok_ref: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merge_ref: Vec<&str> = merges.iter().map(String::as_str).collect();
    let eos = meta.num("tokenizer.ggml.eos_token_id");
    Tokenizer::from_tables(&tok_ref, &merge_ref, PreTok::Gpt4o, eos)
        .map_err(|e| Error::Format(format!("tokenizer: {e}")))
}
