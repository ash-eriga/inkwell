use inkwell_core::Result;
use inkwell_cuda::{inkling as ink, sys, DeviceSlice};
use super::InklingEngine;
use super::ffi::inkwell_rms2cat;
use super::weights::erng;

impl InklingEngine {

    // -- segment graphs -------------------------------------------------------

    /// Launch the segment graph `key`, capturing it with `build` on first
    /// use. Captured work does not execute, so the first call instantiates
    /// and then launches: both paths leave the segment executed exactly once.
    pub(super) fn run_seg(&mut self, key: u32, build: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.graphs) {
            // debug escape hatch: run the segment's launches directly
            return build(self);
        }
        if self.capturing_visit {
            // a full-visit capture is in progress: inline the segment
            return build(self);
        }
        if let Some(&exec) = self.segs.get(&key) {
            return sys::graph_launch(exec, self.stream.raw());
        }
        sys::graph_begin_capture(self.stream.raw())?;
        match build(self) {
            Ok(()) => {}
            Err(e) => {
                // unwind the partial capture; its topology is discarded
                if let Ok(g) = sys::graph_end_capture(self.stream.raw()) {
                    // SAFETY: the captured topology, owned here.
                    unsafe {
                        sys::graph_destroy(g);
                    }
                }
                return Err(e);
            }
        }
        let graph = sys::graph_end_capture(self.stream.raw())?;
        let exec = sys::graph_instantiate(graph)?;
        // SAFETY: the topology is owned by the instantiated executable now.
        unsafe {
            sys::graph_destroy(graph);
        }
        sys::graph_launch(exec, self.stream.raw())?;
        self.segs.insert(key, exec);
        Ok(())
    }

    /// [`Self::run_seg`] over several segments at once: nested `run_seg` calls
    /// inline into this graph, so the whole group replays with one submission.
    /// `build` must not record events or bake per-token host values.
    pub(super) fn run_merged_seg(&mut self, key: u32, build: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().graph_policy.graphs) {
            return build(self);
        }
        self.run_seg(key, |s| {
            let outer = std::mem::replace(&mut s.capturing_visit, true);
            let built = build(s);
            s.capturing_visit = outer;
            built
        })
    }

    /// Loop-controller segment: fused rms2down + gain/forget launches (the
    /// legacy rms2cat -> ctrl gemv chain -> tanh-gain apply survives behind
    /// `INKWELL_NO_CTRL_FUSE=1`) straight into the inputs. `wide` selects the
    /// 3-column (attention) or 1-column (ffn) controller pack. The fused
    /// gain/forget kernel applies the tanh gain itself, and every pointer is
    /// a stable scratch buffer, so the segment stays graph-capturable.
    #[allow(clippy::fn_params_excessive_bools)]
    #[expect(clippy::too_many_lines, reason = "one linear controller pipeline; splitting it would hide the data flow")]
    pub(super) fn seg_ctrl_build(&mut self, layer_ix: usize, wide: bool) -> Result<()> {
        let stream = &self.stream;
        let li = layer_ix - 6;
        let (pack_n, gate_base, g3_off) = if wide {
            (3 * 4608, 0usize, 0usize)
        } else {
            (4608, 192, 3 * 4608)
        };
        // Fused path (INKWELL_NO_CTRL_FUSE=1 restores the rms2cat + matvec
        // chain below): the down projection folds both RMS norms, the
        // gain/forget dots fold the tanh-gain apply. Two launches per
        // controller group, fixed grids, stable scratch pointers.
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().projection_policy.ctrl_fuse) {
            if wide {
                let m0 = erng(&self.sc.msgs, 0, 2304);
                let m1 = erng(&self.sc.msgs, 2304, 2304);
                let m2 = erng(&self.sc.msgs, 2 * 2304, 2304);
                let gq = erng(&self.sc.gate_all, 0, 64);
                let gk = erng(&self.sc.gate_all, 64, 64);
                let gv = erng(&self.sc.gate_all, 128, 64);
                let ios = [
                    ink::CtrlTriadIo {
                        cur: &self.sc.in0,
                        msg: &m0,
                        down: &self.ws.ctrl_down[li][0].dev,
                        gate: &gq,
                        gain: &self.ws.ctrl_gf[li][0].0.dev,
                        forget: &self.ws.ctrl_gf[li][0].1.dev,
                        dst: &self.sc.in0,
                    },
                    ink::CtrlTriadIo {
                        cur: &self.sc.in1,
                        msg: &m1,
                        down: &self.ws.ctrl_down[li][1].dev,
                        gate: &gk,
                        gain: &self.ws.ctrl_gf[li][1].0.dev,
                        forget: &self.ws.ctrl_gf[li][1].1.dev,
                        dst: &self.sc.in1,
                    },
                    ink::CtrlTriadIo {
                        cur: &self.sc.in2,
                        msg: &m2,
                        down: &self.ws.ctrl_down[li][2].dev,
                        gate: &gv,
                        gain: &self.ws.ctrl_gf[li][2].0.dev,
                        forget: &self.ws.ctrl_gf[li][2].1.dev,
                        dst: &self.sc.in2,
                    },
                ];
                ink::ctrl_triad(&ios, 2304, stream)?;
            } else {
                let msg3 = erng(&self.sc.msgs, 3 * 2304, 2304);
                let gate = erng(&self.sc.gate_all, gate_base, 64);
                ink::ctrl_one(
                    &self.sc.fcur,
                    &msg3,
                    &self.ws.ctrl_down[li][3].dev,
                    &gate,
                    &self.ws.ctrl_gf[li][3].0.dev,
                    &self.ws.ctrl_gf[li][3].1.dev,
                    &self.sc.fcur,
                    2304,
                    stream,
                )?;
            }
            return Ok(());
        }
        let pb = erng(&self.sc.ctrl_pack, if wide { 0 } else { 3 * 4608 }, pack_n);
        // pack rows: wide = [in0, msg0, in1, msg1, in2, msg2];
        // narrow = [fcur, msg3]
        let mut rows: [*const f32; 6] =
            [std::ptr::null(); 6];
        if wide {
            for (j, (inp, msg)) in [
                (&self.sc.in0, 0usize),
                (&self.sc.in1, 1usize),
                (&self.sc.in2, 2usize),
            ]
            .into_iter()
            .enumerate()
            {
                rows[2 * j] = inp.as_f32();
                rows[2 * j + 1] = unsafe { self.sc.msgs.as_f32().add(msg * 2304) };
            }
        } else {
            rows[0] = self.sc.fcur.as_f32();
            rows[1] = unsafe { self.sc.msgs.as_f32().add(3 * 2304) };
        }
        let npairs2 = if wide { 6 } else { 2 };
        // SAFETY: the row pointers are live device buffers of 2304 f32; the
        // pack holds npairs2 * 2304 f32.
        unsafe {
            inkwell_rms2cat(rows.as_ptr(), pb.as_f32(), npairs2, 2304, stream.raw());
        }
        let ctrl = |s: &Self, ci: usize, gate: &DeviceSlice| {
            let (gain, forget) = (&s.ws.ctrl_gf[li][ci].0.dev, &s.ws.ctrl_gf[li][ci].1.dev);
            // the ffn controller's gain/forget land at g3[3*4608..]; the
            // attention controllers' at g3[j*4608..]
            let base = g3_off + if wide { ci * 4608 } else { 0 };
            ink::kv_sconv(
                gain,
                forget,
                gate,
                gate,
                &erng(&s.sc.g3, base, 2304),
                &erng(&s.sc.g3, base + 2304, 2304),
                2304,
                32,
                stream,
            )
        };
        if wide {
            let d0 = self.ws.ctrl_down[li][0].dev;
            let d1 = self.ws.ctrl_down[li][1].dev;
            let d2 = self.ws.ctrl_down[li][2].dev;
            let p0 = erng(&pb, 0, 4608);
            let p1 = erng(&pb, 4608, 4608);
            let p2 = erng(&pb, 2 * 4608, 4608);
            let gq = erng(&self.sc.gate_all, 0, 64);
            let gk = erng(&self.sc.gate_all, 64, 64);
            let gv = erng(&self.sc.gate_all, 128, 64);
            ink::kv_sconv(&d0, &d1, &p0, &p1, &gq, &gk, 64, 2304, stream)?;
            ink::kv_sconv(&d2, &d2, &p2, &p2, &gv, &gv, 64, 2304, stream)?;
            for j in 0..3 {
                let gate = erng(&self.sc.gate_all, j * 64, 64);
                ctrl(self, j, &gate)?;
            }
            for j in 0..3 {
                let msg = erng(&self.sc.msgs, j * 2304, 2304);
                let inp = [&self.sc.in0, &self.sc.in1, &self.sc.in2][j];
                ink::ctrl_apply(
                    &erng(&self.sc.g3, j * 4608, 4608),
                    inp,
                    &msg,
                    inp,
                    2304,
                    2304,
                    stream,
                )?;
            }
        } else {
            let dd = self.ws.ctrl_down[li][3].dev;
            let gate = erng(&self.sc.gate_all, gate_base, 64);
            ink::kv_sconv(&dd, &dd, &pb, &pb, &gate, &gate, 64, 2304, stream)?;
            ctrl(self, 3, &gate)?;
            ink::ctrl_apply(
                &erng(&self.sc.g3, 3 * 4608, 4608),
                &self.sc.fcur,
                &erng(&self.sc.msgs, 3 * 2304, 2304),
                &self.sc.fcur,
                2304,
                2304,
                stream,
            )?;
        }
        Ok(())
    }
}
