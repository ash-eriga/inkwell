use std::path::{Path, PathBuf};
use inkwell_core::ModelKind;
use super::{detect_model, qwen4_label};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Preset {
    pub(crate) repo: &'static str,
    pub(crate) disk_mib: u64,
    pub(crate) index_sha256: &'static str,
    pub(crate) kind: ModelKind,
}

impl Preset {
    pub(crate) const fn new(repo: &'static str, disk_mib: u64, index_sha256: &'static str, kind: ModelKind) -> Self {
        Self { repo, disk_mib, index_sha256, kind }
    }

    pub(crate) fn label(&self) -> String {
        let name = self.repo.split('/').next_back().unwrap_or(self.repo);
        match self.kind {
            ModelKind::Qwen4_35BA3B => qwen4_label(&name.to_ascii_lowercase()),
            ModelKind::Inkling2Mini => name.to_owned(),
        }
    }
}

pub(crate) const PRESETS: [Preset; 4] = [
    Preset::new("Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB", 22206, "6fec6becc439611f7d595296243c1391e456eb3ec2698e84b09e1a53bf219643", ModelKind::Qwen4_35BA3B),
    Preset::new("vcruz305/Inkling-2-Mini-SAGE-REXL3-2.26bpw", 8500, "2d6289f043f8ba8e99cfcffad03ce3c866f812a2a683ba6cf13e7f31cf5984cc", ModelKind::Inkling2Mini),
    Preset::new("vcruz305/Inkling-2-Mini-SAGE-REXL3-2.92bpw", 10752, "e08f8a1bd22ec73339f434fcf863f730f1345c50da14542ba1de5b9f5f4334a6", ModelKind::Inkling2Mini),
    Preset::new("vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw", 14848, "ff7459c15c3bcfc80fc72a0f167693532cf7ba3e1084f5e9320d61e763806567", ModelKind::Inkling2Mini),
];

pub(crate) fn index_hash(dir: &Path) -> Option<String> {
    std::fs::read(dir.join("model.safetensors.index.json")).ok().map(|b| sha256_hex(&b))
}

pub(crate) fn disk_mib(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: statvfs initializes the output on success.
        let stats = unsafe {
            if libc::statvfs(path.as_ptr(), stats.as_mut_ptr()) != 0 { return None; }
            stats.assume_init()
        };
        Some(stats.f_bavail.saturating_mul(stats.f_frsize) / 1_048_576)
    }
    #[cfg(not(unix))]
    { let _ = path; None }
}

pub(crate) fn download(dir: &Path, preset: &Preset) -> std::io::Result<PathBuf> {
    use std::io::Error;
    let repo = preset.repo;
    let valid = |part: &str| !part.is_empty() && !part.starts_with('.') && !part.starts_with('-')
        && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    let (owner, name) = repo.split_once('/').filter(|(o, n)| valid(o) && valid(n))
        .ok_or_else(|| Error::other("expected a Hugging Face owner/repo"))?;
    std::fs::create_dir_all(dir)?;
    sweep_stale_staging_dirs(dir);
    if disk_mib(dir).is_some_and(|free| free < preset.disk_mib) {
        return Err(Error::other("not enough free model disk space"));
    }
    let slug = format!("{owner}--{name}");
    let target = dir.join(match preset.kind {
        ModelKind::Qwen4_35BA3B => name.to_ascii_lowercase(),
        ModelKind::Inkling2Mini => slug.clone(),
    });
    if target.exists() { return Err(Error::other("checkpoint destination already exists")); }
    let stage = dir.join(format!("{slug}.partial.{}", std::process::id()));
    std::fs::create_dir(&stage)?;
    let result = (|| {
        let run = |cmd| std::process::Command::new(cmd).args(["download", repo, "--local-dir"])
            .arg(&stage).status();
        let status = match run("hf") {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => run("huggingface-cli")?,
            value => value?,
        };
        if !status.success() { return Err(Error::other("Hugging Face download failed")); }
        if index_hash(&stage).as_deref() != Some(preset.index_sha256) {
            return Err(Error::other("downloaded index does not match curated checksum"));
        }
        detect_model(&stage).map_err(Error::other)?;
        std::fs::rename(&stage, &target)?;
        Ok(target)
    })();
    if result.is_err() { let _ = std::fs::remove_dir_all(stage); }
    result
}

fn sweep_stale_staging_dirs(dir: &Path) {
    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) { continue; }
            let name = entry.file_name();
            let Some((slug, pid)) = name.to_str().and_then(|v| v.rsplit_once(".partial.").or_else(|| v.rsplit_once(".old."))) else { continue; };
            if !slug.contains("--") || pid.parse::<u32>().ok().is_none_or(|n| n == 0) { continue; }
            if std::fs::metadata(Path::new("/proc").join(pid)).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound) {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = dir;
}

#[test]
fn sha256_matches_fips_vector() {
    assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

#[expect(clippy::many_single_char_names, reason = "FIPS 180-4 working variables")]
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let rem = data.len() % 64;
    let pad_len = if rem < 56 { 56 - rem } else { 120 - rem };
    let mut buf = Vec::with_capacity(data.len() + pad_len + 8);
    buf.extend_from_slice(data);
    buf.push(0x80);
    buf.resize(data.len() + pad_len, 0);
    buf.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in buf.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}
