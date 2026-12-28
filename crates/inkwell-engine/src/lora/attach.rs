//! Attaches the configured adapter to a model while its weights load, and
//! applies the resident delta beside a projection.

use inkwell_core::runtime_config::LoraPolicy;
use inkwell_core::Result;
use inkwell_cuda::{kernels, CudaStream, DeviceSlice};

use super::{LoraAdapter, LoraPairHost, LoraW};

/// The configured adapter plus a running count of what the loader claimed.
/// Without an adapter every claim is `None`.
#[derive(Debug)]
pub(crate) struct LoraAttach {
    adapter: Option<LoraAdapter>,
    matched: usize,
    bytes: usize,
}

impl LoraAttach {
    /// Load the adapter the startup policy names, if any.
    pub(crate) fn from_policy(policy: &LoraPolicy) -> Result<Self> {
        let adapter = policy
            .path
            .as_deref()
            .map(|path| LoraAdapter::load(path, policy.scale))
            .transpose()?;
        Ok(Self { adapter, matched: 0, bytes: 0 })
    }

    /// Claim the pair for the weight `base`, which the caller then uploads.
    pub(crate) fn claim(&mut self, base: &str, k: usize, n: usize) -> Result<Option<LoraPairHost>> {
        let Some(adapter) = &mut self.adapter else {
            return Ok(None);
        };
        let pair = adapter.take_matching(base, k, n)?;
        if let Some(pair) = &pair {
            self.matched += 1;
            self.bytes += (pair.a.len() + pair.b.len()) * 4;
        }
        Ok(pair)
    }

    /// Close the load: reject an adapter that matched nothing, otherwise log
    /// what was attached.
    pub(crate) fn finish(&self, model_name: &str) -> Result<()> {
        if let Some(adapter) = &self.adapter {
            adapter.ensure_matched(self.matched, model_name)?;
        }
        if let Some(line) = self.summary(model_name) {
            eprintln!("{line}");
        }
        Ok(())
    }

    /// The log line, or `None` when nothing was attached. Pairs the model has
    /// no resident projection for (routed experts, say) are counted, since the
    /// output then differs from the fully merged adapter.
    pub(super) fn summary(&self, model_name: &str) -> Option<String> {
        let adapter = self.adapter.as_ref().filter(|_| self.matched > 0)?;
        let (matched, kib) = (self.matched, self.bytes.div_ceil(1024));
        let ignored = match adapter.active_count() {
            0 => String::new(),
            count => format!("; ignored {count} pair(s) with no matching weight"),
        };
        Some(format!("[lora] attached {matched} projection(s) to {model_name} ({kib} KiB VRAM){ignored}"))
    }
}

impl LoraPairHost {
    /// The device view of this pair once `a` and `b` are uploaded.
    pub(crate) fn on_device(&self, a: DeviceSlice, b: DeviceSlice) -> LoraW {
        LoraW { a, b, k: self.k, n: self.n, rank: self.rank, scale: self.scale }
    }
}

impl LoraW {
    /// Add the delta of `rows` inputs `x` onto the projection output `y`.
    /// `tmp` is overwritten with `rows * rank` f32.
    pub(crate) fn apply(
        &self,
        x: &DeviceSlice,
        tmp: &DeviceSlice,
        y: &DeviceSlice,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        kernels::lora_add_f32(
            x, &self.a, &self.b, tmp, y, rows, self.k, self.n, self.rank, self.scale, stream,
        )
    }

    /// The first `n` outputs of this delta, for a head cut to a vocab prefix.
    pub(crate) fn output_prefix(self, n: usize) -> Self {
        Self { b: self.b.range(0, n * self.rank * 4), n, ..self }
    }
}
