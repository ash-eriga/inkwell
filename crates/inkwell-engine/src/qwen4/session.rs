use super::{Engine, Result, DeviceSlice, Pager, Sess, prefill, check_context, profile, argmax, mtp, state, step, MAX_ROWS, Error, k, bf16_to_f32};
use super::ladder::PrefixLadder;

impl Engine {
    pub(super) fn fence_shared_bank(&self) -> Result<()> {
        self.gpu.streams.h2d.synchronize()?;
        self.gpu.streams.compute.synchronize()
    }

    pub(super) fn clear_recurrent_state(&mut self) -> Result<()> {
        let stream = self.gpu.streams.compute.raw();
        let zero = |buf: &DeviceSlice| {
            inkwell_cuda::sys::memset_async(buf.as_ptr().cast(), 0, buf.len(), stream)
        };
        for st in self.plan.rec.iter_mut().flatten() {
            zero(&st.state)?;
            zero(&st.conv)?;
            st.pending_bank = 0;
            st.pending_slots = 0;
        }
        if let Some(ple) = &mut self.plan.ple {
            ple.live = 0;
            zero(&ple.hist[0])?;
        }
        Ok(())
    }

    /// Commit the host KV rows below `end`, dropping the stashed session
    /// first when RAM is short, and all but the newest prefix checkpoint
    /// before giving up.
    pub(super) fn ensure_host_kv(&mut self, end: usize) -> Result<()> {
        check_context(self.plan.ctx_cap, 0, end)?;
        let grown = self.plan.ensure_host_kv(end, &self.sources, &mut self.stash);
        if grown.is_ok() || !self.prefix.as_mut().is_some_and(PrefixLadder::shrink) {
            return grown;
        }
        self.plan.ensure_host_kv(end, &self.sources, &mut self.stash)
    }

    /// Forget everything about earlier requests, including a stashed session.
    pub fn reset(&mut self) {
        self.stash = None;
        self.reset_sequence();
    }

    /// Reset to an empty sequence: every piece of recurrent state returns to
    /// zero, on the device and in the session. A stashed session survives;
    /// [`Self::reset`] drops it too.
    pub fn reset_sequence(&mut self) {
        self.prefix = None;
        let _ = self.clear_recurrent_state();
        for at in self.plan.attn.iter_mut().flatten() {
            if let Some(kv) = &mut at.kv_ram {
                kv.truncate(0);
            }
            at.cells = 0;
            at.acc.iter_mut().for_each(|v| *v = 0.0);
            at.acc_n = 0;
            at.acc_on_device = false;
            at.pools = 0;
        }
        #[cfg(target_os = "linux")]
        self.plan.release_host_kv();
        // Released KV is pending again: the next prompt recommits it.
        self.sources.set_pending_kv_bytes(self.plan.pending_host_kv());
        // Only the host-only path has a single authoritative slot map.
        if self.dp.is_some() {
            self.pager = Pager::new(
                self.w.pager_layout(),
                self.w.config.n_layer as usize,
                self.plan.bank.len(),
            );
        } else if !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().residency_policy.keep_residency) {
            self.pager.clear_rolling();
        }
        self.sess = Sess::default();
        if let Some(policy) = self.mtp_adaptive.as_mut() {
            policy.reset();
        }
    }

    /// One greedy decode token at the session's next position; returns its
    /// logits.
    ///
    /// # Errors
    /// Any kernel failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let pos = self.sess.tokens.len();
        self.step_forward(&[token], pos)?;
        self.sess.tokens.push(token);
        self.sess.last_res = self.read_res(0)?;
        self.read_logits(0)
    }

    /// Prefill a prompt; returns the last token's logits.
    ///
    /// # Errors
    /// Any kernel failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_interruptible(tokens, &|| false)
    }

    pub(crate) fn prefill_interruptible(&mut self, tokens: &[u32], cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        if self.sess.tokens.is_empty() {
            if let Some(policy) = self.mtp_adaptive.as_mut() {
                policy.reset();
            }
        }
        self.sources.sample_memory(crate::smart_mem::Sample::Immediate);
        prefill::run_interruptible(self, tokens, cancelled)
    }

    /// Greedy MTP generation of `n_gen` tokens.
    ///
    /// # Errors
    /// Any kernel failure.
    pub fn generate(&mut self, prompt: &[u32], n_gen: usize) -> Result<Vec<u32>> {
        let pos = self.sess.tokens.len();
        check_context(self.plan.ctx_cap, pos, prompt.len())?;
        check_context(self.plan.ctx_cap, pos + prompt.len(), n_gen)?;
        let mut out = Vec::with_capacity(n_gen);
        let logits = self.prefill(prompt)?;
        profile::start();
        let mut next = u32::try_from(argmax(&logits)).unwrap_or(0);
        while out.len() < n_gen {
            let group = mtp::group(self, next)?;
            out.extend_from_slice(&group.emitted);
            next = group.next;
        }
        profile::tokens(out.len() as u64);
        profile::dump();
        out.truncate(n_gen);
        Ok(out)
    }

    /// Sample one token from host logits with the configured sampler.
    #[must_use]
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let mut l = logits.to_vec();
        inkwell_sampler::apply_penalties(&mut l, &self.sess.tokens, &self.penalties);
        self.sampler
            .sample_into(&l, &mut self.rng, &mut self.samp_scratch)
    }

    /// Copy row `r`'s residual plane to the host (the drafter's entry).
    ///
    /// # Errors
    /// [`Error::Cuda`] on the copy.
    pub fn read_res(&mut self, r: usize) -> Result<Vec<f32>> {
        let n = self.scratch.width("res");
        let plane = self.scratch.row("res", r);
        self.copy_to_host(&plane, n * 4)
    }

    /// Copy row `r`'s logits plane to the host.
    ///
    /// # Errors
    /// [`Error::Cuda`] on the copy.
    pub fn read_logits(&mut self, r: usize) -> Result<Vec<f32>> {
        let n = self.scratch.width("logits");
        let plane = self.scratch.row("logits", r);
        self.copy_to_host(&plane, n * 4)
    }

    /// D2H `bytes` from a device plane through the ring (one sync).
    pub(super) fn copy_to_host(&mut self, plane: &DeviceSlice, bytes: usize) -> Result<Vec<f32>> {
        self.with_host_logits(plane, bytes, |data, _| {
            data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
        })
    }

    pub(super) fn with_host_logits<T>(
        &mut self, plane: &DeviceSlice, bytes: usize,
        consume: impl FnOnce(&[u8], &mut Vec<f32>) -> T,
    ) -> Result<T> {
        let block = self.ring.alloc(bytes)?;
        // `plane` is a live device buffer of at least `bytes`; the sync below
        // bounds the copy before the bytes are read.
        inkwell_cuda::sys::memcpy_async(
            block.ptr().cast(),
            plane.as_const_ptr().cast(),
            bytes,
            inkwell_cuda::sys::MEMCPY_D2H,
            self.gpu.streams.compute.raw(),
        )?;
        self.gpu.streams.compute.synchronize()?;
        let v = consume(&block.as_slice()[..bytes], &mut self.logit_scratch);
        self.ring.reset();
        Ok(v)
    }

    /// Copy a device plane into `out` through the idle ring (one sync).
    pub(super) fn download_plane(&mut self, plane: DeviceSlice, out: &mut [u8]) -> Result<()> {
        debug_assert_eq!(plane.len(), out.len());
        let stream = &self.gpu.streams.compute;
        let len = out.len();
        let stage = self.ring.alloc(len)?;
        inkwell_cuda::sys::memcpy_async(stage.ptr().cast(), plane.as_const_ptr().cast(), len,
            inkwell_cuda::sys::MEMCPY_D2H, stream.raw())?;
        stream.synchronize()?;
        out.copy_from_slice(&stage.as_slice()[..len]);
        self.ring.reset();
        Ok(())
    }

    /// Copy `bytes` onto a device plane through the idle ring (one sync).
    pub(super) fn upload_plane(&mut self, plane: DeviceSlice, bytes: &[u8]) -> Result<()> {
        debug_assert_eq!(plane.len(), bytes.len());
        let stream = &self.gpu.streams.compute;
        let len = bytes.len();
        let mut stage = self.ring.alloc(len)?;
        stage.as_mut_slice()[..len].copy_from_slice(bytes);
        inkwell_cuda::sys::memcpy_async(plane.as_ptr().cast(), stage.ptr().cast(), len,
            inkwell_cuda::sys::MEMCPY_H2D, stream.raw())?;
        stream.synchronize()?;
        self.ring.reset();
        Ok(())
    }

    /// Run the layer stack (and head) for `tokens` at `pos0`, embeddings
    /// already placed. `ple_snaps` receives each row's Engram history when
    /// the caller wants rollback points.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "`with_head` is the decode/verify split, one call site each"
    )]
    pub(crate) fn pass(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        with_head: bool,
    ) -> Result<()> {
        let mut marks = state::RowMarks::new(tokens.len());
        self.pass_marked(tokens, pos0, &mut marks, if with_head { step::HeadMode::Argmax } else { step::HeadMode::Skip })
    }

    /// The pass with explicit row marks (the verify group collects them).
    pub(crate) fn pass_marked(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        marks: &mut state::RowMarks,
        head_mode: step::HeadMode,
    ) -> Result<()> {
        self.pass_marked_inner(tokens, pos0, marks, head_mode, false)
    }

    /// [`Self::pass_marked`] with wait-free embedding staging in `chain_ring`.
    /// The caller must drain `compute` and reset `chain_ring` before reuse.
    pub(crate) fn pass_marked_async(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        marks: &mut state::RowMarks,
        head_mode: step::HeadMode,
    ) -> Result<()> {
        self.pass_marked_inner(tokens, pos0, marks, head_mode, true)
    }

    fn pass_marked_inner(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        marks: &mut state::RowMarks,
        head_mode: step::HeadMode,
        async_emb: bool,
    ) -> Result<()> {
        let rows = tokens.len();
        self.ensure_host_kv(pos0 + rows)?;
        // Borrow idle prefill scratch immediately for decode expert slots;
        // prefill reclaims only the borrowed tail via `pager.resize(permanent)`.
        if let Some(bank) = self.plan.shared_bank {
            let slots = bank.len() / self.plan.slot_bytes;
            if slots != self.pager.n_slots() {
                self.fence_shared_bank()?;
                self.pager.resize(slots);
            }
        }
        if async_emb {
            self.place_embeddings_async(tokens)?;
        } else {
            self.place_embeddings(tokens)?;
        }
        self.group_fills.store(0, std::sync::atomic::Ordering::Relaxed);
        let snaps = self.plan.ple_snaps.clone();
        let fills = &self.group_fills;
        let mut ctx = step::Ctx {
            w: &self.w,
            scratch: &self.scratch,
            ring: &mut self.ring,
            compute: &self.gpu.streams.compute,
            h2d: &self.gpu.streams.h2d,
            h2d_ev: &self.h2d_ev,
            h2d_evs: &self.h2d_evs,
            fills: Some(fills),
            sm_count: usize::try_from(self.gpu.info.sm_count).unwrap_or(10),
        };
        step::run_layers(
            &mut ctx,
            &mut self.plan,
            &mut self.pager,
            &self.sources,
            self.dp.as_ref(),
            rows,
            pos0,
            &self.sess.tokens,
            tokens,
            Some(&snaps),
            Some(marks),
            head_mode,
            &|| false,
        )
    }

    /// The pass without row marks and without the head (prefill's
    /// sub-batches).
    pub(crate) fn pass_no_head(&mut self, tokens: &[u32], pos0: usize, history: &[u32]) -> Result<()> {
        let rows = tokens.len();
        self.ensure_host_kv(pos0 + rows)?;
        self.place_embeddings(tokens)?;
        let snaps = self.plan.ple_snaps.clone();
        let mut ctx = step::Ctx {
            w: &self.w,
            scratch: &self.scratch,
            ring: &mut self.ring,
            compute: &self.gpu.streams.compute,
            h2d: &self.gpu.streams.h2d,
            h2d_ev: &self.h2d_ev,
            h2d_evs: &self.h2d_evs,
            fills: None,
            sm_count: usize::try_from(self.gpu.info.sm_count).unwrap_or(10),
        };
        step::run_layers(
            &mut ctx,
            &mut self.plan,
            &mut self.pager,
            &self.sources,
            self.dp.as_ref(),
            rows,
            pos0,
            history,
            tokens,
            Some(&snaps),
            None,
            step::HeadMode::Skip,
            &|| false,
        )
    }

    pub(super) fn cached_embed_row(&mut self, token: u32) -> Result<&[u8; 4096]> {
        let row_b = self.w.config.n_embd as usize * 2;
        let slot = token as usize % self.mtp_embed_cache.len();
        let cached = &mut self.mtp_embed_cache[slot];
        if cached.as_ref().is_none_or(|(key, _)| *key != token) {
            let data = self.w.dir.data(&self.w.global.embed)?;
            let at = token as usize * row_b;
            let raw = data
                .get(at..at + row_b)
                .and_then(|row| <&[u8; 4096]>::try_from(row).ok())
                .ok_or_else(|| Error::Format(format!("token {token} past the embedding table")))?;
            *cached = Some((token, Box::new(*raw)));
        }
        Ok(cached.as_ref().expect("populated embed cache slot").1.as_ref())
    }

    pub(super) fn prefetch_embed(&self, token: u32) {
        let slot = token as usize % self.mtp_embed_cache.len();
        if self.mtp_embed_cache[slot].as_ref().is_some_and(|(key, _)| *key == token) {
            return;
        }
        let row_b = self.w.config.n_embd as usize * 2;
        let at = token as usize * row_b;
        let _ = self.w.dir.advise_willneed_offset(&self.w.global.embed, at, row_b);
    }

    fn place_embeddings_async(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.len() > MAX_ROWS {
            return Err(Error::Invalid(format!(
                "pass of {} rows exceeds the engine's {MAX_ROWS}",
                tokens.len()
            )));
        }
        if tokens.is_empty() {
            return Ok(());
        }
        let res = self.scratch.all("res");
        let row_b = self.w.config.n_embd as usize * 2;
        let mut block = self.chain_ring.alloc(tokens.len() * 8192 * 4)?;
        let host = block.as_mut_slice();
        for (r, &t) in tokens.iter().enumerate() {
            let raw = self.cached_embed_row(t)?;
            let row = &mut host[r * 8192 * 4..(r + 1) * 8192 * 4];
            for (i, c) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = bf16_to_f32(u16::from_le_bytes(*c));
                row[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for s in 1..k::HC_MULT {
                row.copy_within(..row_b * 2, s * 2048 * 4);
            }
        }
        inkwell_cuda::sys::memcpy_async(
            res.as_ptr().cast(),
            block.ptr().cast(),
            tokens.len() * 8192 * 4,
            inkwell_cuda::sys::MEMCPY_H2D,
            self.gpu.streams.compute.raw(),
        )
    }

    /// Write `tokens`' embedding rows (broadcast over the four streams) into
    /// the `res` plane through the pinned ring.
    fn place_embeddings(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.len() > MAX_ROWS {
            return Err(Error::Invalid(format!(
                "pass of {} rows exceeds the engine's {MAX_ROWS}",
                tokens.len()
            )));
        }
        let res = self.scratch.all("res");
        self.place_embeddings_into(tokens, &res)
    }

    /// [`Self::place_embeddings`] into an arbitrary residual plane (the
    /// tiled prefill's wide scratch).
    pub(super) fn place_embeddings_into(&mut self, tokens: &[u32], res: &DeviceSlice) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let emb = &self.w.global.embed;
        let data = self.w.dir.data(emb)?;
        let row_b = self.w.config.n_embd as usize * 2;
        let mut block = self.ring.alloc(tokens.len() * 8192 * 4)?;
        let host = block.as_mut_slice();
        for (r, t) in tokens.iter().enumerate() {
            let at = *t as usize * row_b;
            if at + row_b > data.len() {
                return Err(Error::Format(format!("token {t} past the embedding table")));
            }
            let row = &mut host[r * 8192 * 4..(r + 1) * 8192 * 4];
            for (i, c) in data[at..at + row_b].as_chunks::<2>().0.iter().enumerate() {
                let v = bf16_to_f32(u16::from_le_bytes(*c));
                row[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for s in 1..k::HC_MULT {
                row.copy_within(..row_b * 2, s * 2048 * 4);
            }
        }
        // The res plane holds the batch's rows. The sync below bounds the
        // copy before the ring rewinds: a later refill of the same pinned
        // bytes must not race the transfer still in flight.
        inkwell_cuda::sys::memcpy_async(
            res.as_ptr().cast(),
            block.ptr().cast(),
            tokens.len() * 8192 * 4,
            inkwell_cuda::sys::MEMCPY_H2D,
            self.gpu.streams.compute.raw(),
        )?;
        self.gpu.streams.compute.synchronize()?;
        self.ring.reset();
        Ok(())
    }

    /// One decode/verify pass over `tokens` at `pos0` (the MTP group's
    /// entry point); every recurrent row but the first withholds its
    /// rank-1 update, so the caller folds what it accepts.
    pub(crate) fn step_forward(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        self.sources.sample_memory(crate::smart_mem::Sample::Throttled);
        self.pass(tokens, pos0, true)
    }
}
