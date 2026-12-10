//! Debug dump switches and helpers (`INKWELL_DUMP`, `INKWELL_ATTN_DUMP_DIR`, `INKWELL_SR_DUMP_DIR`).

use super::*;

/// `INKWELL_DUMP` / `INKWELL_DUMP_IDS`: read once, so the per-layer
/// `format!` at the dump call sites can be skipped entirely when off.
pub(super) fn dump_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("INKWELL_DUMP").is_some() || dump_ids_path().is_some()
    })
}

/// `INKWELL_DUMP_IDS` output path, read once.
pub(super) fn dump_ids_path() -> Option<&'static std::ffi::OsString> {
    static PATH: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| std::env::var_os("INKWELL_DUMP_IDS")).as_ref()
}

/// `INKWELL_PROF` presence, read once: the users sit on the per-token path.
pub(super) fn prof_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INKWELL_PROF").is_some())
}

/// `INKWELL_ATTN_DUMP_DIR` output root, read once.
pub(super) fn attn_dump_dir() -> Option<&'static std::ffi::OsString> {
    static DIR: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("INKWELL_ATTN_DUMP_DIR")).as_ref()
}

/// `INKWELL_ATTN_DUMP_DIR` presence, read once.
pub(super) fn attn_dump_on() -> bool {
    attn_dump_dir().is_some()
}

/// `INKWELL_SR_DUMP_DIR` config: `(dir, layer, pos)`, read once.
pub(super) fn sr_dump_cfg() -> Option<&'static (std::ffi::OsString, usize, i64)> {
    static CFG: std::sync::OnceLock<Option<(std::ffi::OsString, usize, i64)>> = std::sync::OnceLock::new();
    CFG.get_or_init(|| {
        let dir = std::env::var_os("INKWELL_SR_DUMP_DIR")?;
        let want_l = std::env::var("INKWELL_SR_DUMP_LAYER").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(5);
        let want_pos = std::env::var("INKWELL_SR_DUMP_POS").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(64);
        Some((dir, want_l, want_pos))
    }).as_ref()
}


impl Runner {
    /// register a tensor for post-compute dump (INKWELL_DUMP)
    pub(super) fn dump(&self, name: &str, t0: Ptr) {
        // Read once per process: this runs hundreds of times per graph build.
        if !dump_enabled() { return; }
        t::output(t0); // keep alive: gallocr won't reuse output memory
        unsafe { (*self.dump_list.get()).push((name.to_string(), t0)); }
    }

    pub(super) fn sr_dump(&self, il: usize, pass: usize, pos: i64, name: &str, t0: Ptr) {
        // 3 calls per layer per build: the env config is read once per process.
        let Some((_dir, want_l, want_pos)) = sr_dump_cfg() else { return };
        if il != *want_l || pass != 0 || pos + 1 != *want_pos { return; }
        t::output(t0);
        unsafe { (*self.dump_list.get()).push((format!("sr_pos{}_l{il}p{pass}_{name}", pos + 1), t0)); }
    }
    pub(super) fn dump_list_get(&self) -> &Vec<(String, Ptr)> { unsafe { &*self.dump_list.get() } }
    pub(super) fn attn_dump_enabled(il: usize, pass: usize, nkv: i64) -> bool {
        static FILTER: std::sync::OnceLock<Vec<(Option<usize>, Option<usize>, Option<i64>)>> = std::sync::OnceLock::new();
        let filter = FILTER.get_or_init(|| {
            let parse_opt_u = |s: &str| if s == "*" { None } else { s.parse::<usize>().ok() };
            let parse_opt_i = |s: &str| if s == "*" { None } else { s.parse::<i64>().ok() };
            let Ok(spec) = std::env::var("INKWELL_ATTN_DUMP_FILTER") else {
                return vec![(Some(5), Some(0), None)];
            };
            spec.split(',').filter_map(|ent| {
                let mut p = ent.trim().split(':');
                let l = parse_opt_u(p.next()?);
                let pass = parse_opt_u(p.next()?);
                let nkv = parse_opt_i(p.next()?);
                Some((l, pass, nkv))
            }).collect()
        });
        filter.iter().any(|(l, p, n)| {
            l.is_none_or(|x| x == il) && p.is_none_or(|x| x == pass) && n.is_none_or(|x| x == nkv)
        })
    }
    pub(super) fn dump_attn_bin(&self, name: String, t0: Ptr) {
        if !attn_dump_on() { return; }
        t::output(t0);
        unsafe { (*self.dump_list.get()).push((name, t0)); }
    }
    pub(super) fn dump_all(&self) {
        // Every registered tensor is one of three kinds; with all three switch
        // sources off there is nothing to read back, so skip the walk entirely.
        if !dump_enabled() && sr_dump_cfg().is_none() && !attn_dump_on() { return; }
        for (name, t0) in unsafe { &*self.dump_list.get() } {
            if name.starts_with("sr_") {
                let Some((dir, _, _)) = sr_dump_cfg() else { continue };
                let n = t::ne(*t0,0)*t::ne(*t0,1)*t::ne(*t0,2)*t::ne(*t0,3);
                let mut v = vec![0f32; n as usize];
                unsafe { t::get(*t0, v.as_mut_ptr().cast(), 0, (n*4) as usize) };
                let _ = std::fs::create_dir_all(&dir);
                if let Ok(mut f) = std::fs::File::create(std::path::Path::new(&dir).join(format!("{name}.f32"))) {
                    use std::io::Write as _;
                    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
                    let _ = f.write_all(bytes);
                }
                continue;
            }
            if name.starts_with("attn_pos") {
                let Some(dir) = attn_dump_dir() else { continue };
                let nbytes = t::nbytes(*t0);
                let mut v = vec![0u8; nbytes];
                unsafe { t::get(*t0, v.as_mut_ptr().cast(), 0, nbytes) };
                let mut it = name.split('_');
                let _ = it.next();
                let pos = it.next().and_then(|x| x.strip_prefix("pos")?.parse::<i64>().ok()).unwrap_or(0);
                let lp = it.next().unwrap_or("l5p0");
                let kind = it.next().unwrap_or("x");
                let nkv = pos + 1;
                let ext = if kind == "k" || kind == "v" { "f16" } else { "f32" };
                let outdir = std::path::Path::new(&dir).join(nkv.to_string()).join(lp);
                let _ = std::fs::create_dir_all(&outdir);
                if let Ok(mut f) = std::fs::File::create(outdir.join(format!("{kind}.{ext}"))) {
                    use std::io::Write as _;
                    let _ = f.write_all(&v);
                }
                continue;
            }
            let n = t::ne(*t0,0)*t::ne(*t0,1)*t::ne(*t0,2)*t::ne(*t0,3);
            let mut v = vec![0f32; n as usize];
            unsafe { t::get(*t0, v.as_mut_ptr().cast(), 0, (n*4) as usize) };
            let sum: f32 = v.iter().sum();
            eprintln!("DBG {name} ne={n} sum={sum:.6} first8={:?}", &v[..v.len().min(8)]);
        }
        // INKWELL_DUMP_IDS=<path>: append every `b_ids<il>` router tensor of
        // this block as [il i32][64 i32] — real expert ids for kernel benches.
        if let Some(path) = dump_ids_path() {
            use std::io::Write as _;
            let rec: Vec<(i32, Vec<i32>)> = self.dump_list_get().iter()
                .filter_map(|(name, t0)| {
                    let il = name.strip_prefix("b_ids")?.parse::<i32>().ok()?;
                    let n = t::ne(*t0, 0) * t::ne(*t0, 1);
                    let mut v = vec![0f32; n as usize];
                    unsafe { t::get(*t0, v.as_mut_ptr().cast(), 0, (n * 4) as usize) };
                    Some((il, v.iter().map(|x| x.to_bits() as i32).collect::<Vec<i32>>()))
                })
                .collect();
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                for (il, ids) in &rec {
                    let _ = f.write_all(&il.to_le_bytes());
                    for x in ids { let _ = f.write_all(&x.to_le_bytes()); }
                }
            }
        }
        unsafe { (*self.dump_list.get()).clear(); }
    }
}

impl Runner {
    pub(super) fn dump_head_record(&mut self, pos: i64, token: u32, head_in: Ptr, out: Ptr, logits: Option<&[f32]>) {
        if !crate::head_dump::enabled() { return; }
        let ne = self.cfg.n_embd as usize;
        let mut x = vec![0f32; ne];
        unsafe { t::get(head_in, x.as_mut_ptr().cast(), 0, ne * 4) };
        let owned_logits;
        let logits = if let Some(logits) = logits {
            logits
        } else {
            owned_logits = self.read_logits(out, None, false);
            &owned_logits
        };
        crate::head_dump::write_record(
            u32::try_from(pos).expect("dump step fits u32"), token, &x, logits);
    }
}
