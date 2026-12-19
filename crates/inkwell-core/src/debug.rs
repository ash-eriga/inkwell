//! Unified debug flags: the ~10 switches that survive from Inkwell's ~50
//! `INKWELL_*` env killswitches. Read once per process; everything else that
//! used to be an env var is a build-time constant or a config field.

use std::sync::OnceLock;

/// Debug/diagnostic switches, resolved once at first use.
// A flag bag is the point of this type; the ~10 independent switches each
// gate one diagnostic code path.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy)]
pub struct DebugFlags {
    /// dump the MTP drafter's per-step oracle (accepted tokens, logits)
    pub mtp_oracle: bool,
    /// write the captured CUDA graph of the first step to `target/graph-dump`
    pub graph_dump: bool,
    /// profile the model-load phases to stderr (`INKWELL_DEBUG_LOADPROF`)
    pub load_prof: bool,
    /// collect cached-step host timings (`INKWELL_DEBUG_STEPPROF`)
    pub step_prof: bool,
    /// count kernel launches per token to stderr at exit
    pub op_count: bool,
    /// force exact (f32-denominator) attention even where a fast path exists
    pub exact_attn: bool,
    /// disable KV quantization; FP16 exact cache everywhere
    pub kv_exact: bool,
    /// override the expert pool quota with the `INKWELL_DEBUG_POOL` MiB value
    pub pool_override: Option<u32>,
    /// log every expert eviction/admission to stderr
    pub pager_trace: bool,
    /// dump per-stage decode tensors (token 0 only)
    pub decode_dump: bool,
}

impl DebugFlags {
    /// Read the flags from `INKWELL_DEBUG_*` environment variables, once per
    /// process. Absent variables mean off.
    #[must_use]
    #[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
    pub fn from_env() -> Self {
        let f = |k: &str| std::env::var_os(k).is_some();
        DebugFlags {
            mtp_oracle: f("INKWELL_DEBUG_MTP_ORACLE"),
            graph_dump: f("INKWELL_DEBUG_GRAPHDUMP"),
            load_prof: f("INKWELL_DEBUG_LOADPROF"),
            step_prof: f("INKWELL_DEBUG_STEPPROF"),
            op_count: f("INKWELL_DEBUG_OPCNT"),
            exact_attn: f("INKWELL_DEBUG_EXACT_ATTN"),
            kv_exact: f("INKWELL_DEBUG_KV_EXACT"),
            pool_override: std::env::var("INKWELL_DEBUG_POOL")
                .ok()
                .and_then(|v| v.parse().ok()),
            pager_trace: f("INKWELL_DEBUG_PAGER"),
            decode_dump: f("INKWELL_DEBUG_DECODE_DUMP"),
        }
    }

    /// Process-wide flags, read from the environment on first use.
    #[must_use]
    pub fn global() -> &'static Self {
        static FLAGS: OnceLock<DebugFlags> = OnceLock::new();
        FLAGS.get_or_init(Self::from_env)
    }
}
