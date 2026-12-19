use super::{sigmoid, silu, NormGate};

// ---- `DeltaNet` ----

/// Causal depthwise conv1d + silu with the ring state: returns `(out, new_state)`.
/// Tap `j` of position `pos` lives at slot `(pos + j) % (k - 1)`.
pub fn conv1d_ring(
    state: &[f32],
    x: &[f32],
    w: &[f32],
    channels: usize,
    k: usize,
    pos: u32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(k >= 2);
    assert!(state.len() >= (k - 1) * channels && x.len() >= channels);
    let taps = k - 1;
    let mut out = vec![0f32; channels];
    let mut next = state[..taps * channels].to_vec();
    for c in 0..channels {
        let mut acc = 0f64;
        for j in 0..taps {
            let slot = (pos as usize + j) % taps;
            acc += f64::from(w[j + k * c]) * f64::from(state[slot * channels + c]);
        }
        acc += f64::from(w[(k - 1) + k * c]) * f64::from(x[c]);
        out[c] = silu(acc) as f32;
        next[(pos as usize % taps) * channels + c] = x[c];
    }
    (out, next)
}

/// The chunked form: rows `pos0 .. pos0 + rows`, each bit-equal to the
/// single-row launch.
pub fn conv1d_rows(
    state: &[f32],
    x: &[f32],
    w: &[f32],
    channels: usize,
    k: usize,
    pos0: u32,
    rows: usize,
    x_pitch: usize,
    o_pitch: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut cur = state.to_vec();
    let mut out = vec![0f32; rows * o_pitch];
    for t in 0..rows {
        let xr = &x[t * x_pitch..t * x_pitch + channels];
        let (o, next) = conv1d_ring(&cur, xr, w, channels, k, pos0 + t as u32);
        out[t * o_pitch..t * o_pitch + channels].copy_from_slice(&o);
        cur = next;
    }
    (out, cur)
}

/// `beta = sigmoid(ba[v])`, `gate = softplus(ba[n + v] + dt_bias[v]) * a[v]`.
/// Softplus keeps the linear branch past 20, as the kernel does.
pub fn deltanet_gate(
    ba: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    n: usize,
    rows: usize,
    ba_pitch: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut beta = vec![0f32; rows * n];
    let mut gate = vec![0f32; rows * n];
    for r in 0..rows {
        for v in 0..n {
            let bar = &ba[r * ba_pitch..r * ba_pitch + 2 * n];
            beta[r * n + v] = sigmoid(f64::from(bar[v])) as f32;
            let x = f64::from(bar[n + v]) + f64::from(dt_bias[v]);
            let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
            gate[r * n + v] = (sp * f64::from(a[v])) as f32;
        }
    }
    (beta, gate)
}

/// `out = rmsnorm_dh(x) * w * f(z)` per head-block over `rows` rows, `f` being
/// silu when `use_silu` else sigmoid. `z_off` is the head-block offset into `z`.
pub fn gated_rmsnorm(
    x: &[f32],
    z: &[f32],
    w: &[f32],
    n_heads: usize,
    dh: usize,
    rows: usize,
    eps: f32,
    z_off: usize,
    gate_kind: NormGate,
    pitches: [usize; 3],
) -> Vec<f32> {
    let [x_pitch, z_pitch, o_pitch] = pitches;
    let mut out = vec![0f32; rows * o_pitch];
    for r in 0..rows {
        for h in 0..n_heads {
            let xh = &x[r * x_pitch + h * dh..r * x_pitch + (h + 1) * dh];
            let zh = &z[r * z_pitch + z_off + h * dh..r * z_pitch + z_off + (h + 1) * dh];
            let mut acc = 0f64;
            for v in xh {
                acc += f64::from(*v) * f64::from(*v);
            }
            let inv = 1.0 / (acc / dh as f64 + f64::from(eps)).sqrt();
            for i in 0..dh {
                let g = if gate_kind == NormGate::Silu {
                    silu(f64::from(zh[i]))
                } else {
                    sigmoid(f64::from(zh[i]))
                };
                let t = f64::from(xh[i]) * inv;
                out[r * o_pitch + h * dh + i] = (t * f64::from(w[i]) * g) as f32;
            }
        }
    }
    out
}

/// One row of a `DeltaNet` step.
#[derive(Debug, Clone, Copy)]
pub struct DnStep<'a> {
    /// `[n_kh][dk]` q.
    pub q: &'a [f32],
    /// `[n_kh][dk]` k.
    pub k: &'a [f32],
    /// `[n_vh][dv]` v.
    pub v: &'a [f32],
    /// `[n_vh]` decay pre-activation.
    pub gate: &'a [f32],
    /// `[n_vh]` already-sigmoided beta.
    pub beta: &'a [f32],
}

/// One committed delta-rule step, in place on `state`: `(out, state)` after
/// `S = S*exp(g) + k (x) ((v - S^T k) * beta)`, `out = (S_new^T q) / sqrt(dk)`.
///
/// Every row of the state keeps the kernel's rounding: the decayed row is
/// rounded to f32 (that is the value the dot products see), the rank-1 update is
/// rounded to f32, and the readout accumulates the updated state in f64.
pub fn deltanet_step(
    state: &mut [f32],
    row: &DnStep<'_>,
    n_kh: usize,
    n_vh: usize,
    dk: usize,
    dv: usize,
    l2_eps: f32,
) -> Vec<f32> {
    assert_eq!(dk, dv);
    let mut out = vec![0f32; n_vh * dv];
    let scale = 1.0 / (dk as f64).sqrt();
    for vh in 0..n_vh {
        // v slots are grouped rep-per-key-head (HF repeat-interleave order)
        let kh = vh / (n_vh / n_kh);
        let norm = |src: &[f32]| -> Vec<f64> {
            let mut acc = 0f64;
            for i in 0..dk {
                let x = f64::from(src[kh * dk + i]);
                acc += x * x;
            }
            let inv = 1.0 / acc.sqrt().max(f64::from(l2_eps));
            (0..dk).map(|i| f64::from(src[kh * dk + i]) * inv).collect()
        };
        let qn = norm(row.q);
        let kn = norm(row.k);
        let decay = f64::from(row.gate[vh]).exp();
        let b = f64::from(row.beta[vh]);
        for j in 0..dv {
            let base = (vh * dv + j) * dk;
            let mut decayed = vec![0f32; dk];
            let mut kdot = 0f64;
            for i in 0..dk {
                decayed[i] = (f64::from(state[base + i]) * decay) as f32;
                kdot += f64::from(decayed[i]) * kn[i];
            }
            let delta = (f64::from(row.v[vh * dv + j]) - kdot) * b;
            let mut qdot = 0f64;
            for i in 0..dk {
                let u = (f64::from(decayed[i]) + kn[i] * delta) as f32;
                state[base + i] = u;
                qdot += f64::from(u) * qn[i];
            }
            out[vh * dv + j] = (qdot * scale) as f32;
        }
    }
    out
}

/// `M` serial committed steps: the reference for the batched verify kernel, whose
/// rows are dependent and must equal `M` sequential steps.
pub fn deltanet_steps(
    state: &mut [f32],
    rows: &[DnStep<'_>],
    n_kh: usize,
    n_vh: usize,
    dk: usize,
    dv: usize,
    l2_eps: f32,
) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| deltanet_step(state, row, n_kh, n_vh, dk, dv, l2_eps))
        .collect()
}

/// Apply one withheld rank-1 update to the state:
/// `state[vh][j][i] = state * decay + ks[i] * delta[j]`, with `pending` laid out
/// as `decay[n_vh] | delta[n_vh][dv] | ks[n_kh][dk]`.
pub fn deltanet_fold(
    state: &mut [f32],
    pending: &[f32],
    n_kh: usize,
    n_vh: usize,
    dk: usize,
    dv: usize,
) {
    for vh in 0..n_vh {
        // v slots are grouped rep-per-key-head (HF repeat-interleave order)
        let kh = vh / (n_vh / n_kh);
        let decay = pending[vh];
        let dp = &pending[n_vh + vh * dv..n_vh + (vh + 1) * dv];
        let ks = &pending[n_vh + n_vh * dv + kh * dk..n_vh + n_vh * dv + (kh + 1) * dk];
        for j in 0..dv {
            let dj = f64::from(dp[j]);
            let base = (vh * dv + j) * dk;
            for i in 0..dk {
                state[base + i] =
                    (f64::from(state[base + i]) * f64::from(decay) + f64::from(ks[i]) * dj) as f32;
            }
        }
    }
}
