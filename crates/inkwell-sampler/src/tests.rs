use super::{LogitBias, Penalties, Rng, Sampler, TokenBitmask};
use super::distribution::{SampleDist, apply_thresholds, draw, softmax_weights};
use super::scratch::{SamplerScratch, pack, key_logit};
use super::penalties::apply_penalties;
use super::simd::{argmax_finite, exp_fast};
use super::topk0::{collect_ge_cutoff_scalar, min_p_logit_cutoff};
#[cfg(target_arch = "x86_64")]
use super::topk0::collect_ge_cutoff_avx2;
#[cfg(target_arch = "x86_64")]
use super::simd::{argmax_block_avx2, argmax_block_sse2};

#[test]
#[allow(clippy::float_cmp, clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn speculative_verification_preserves_target_marginal() {
    let p = SampleDist(vec![(0, 0.2), (1, 0.3), (2, 0.5)]);
    let q = SampleDist(vec![(0, 0.6), (1, 0.4)]);
    let overlap: f64 = (0..3).map(|i| p.prob(i).min(q.prob(i))).sum();
    let residual: f64 = (0..3).map(|i| (p.prob(i) - q.prob(i)).max(0.0)).sum();
    for i in 0..3 {
        let accepted = p.prob(i).min(q.prob(i));
        let corrected = (1.0 - overlap) * (p.prob(i) - q.prob(i)).max(0.0) / residual;
        assert!((accepted + corrected - p.prob(i)).abs() < 1e-12);
    }
    let mut rng = Rng::new(42);
    let mut counts = [0; 3];
    for _ in 0..100_000 {
        let d = q.sample(&mut rng);
        counts[p.verify(&q, d, &mut rng).err().unwrap_or(d) as usize] += 1;
    }
    for (i, count) in counts.into_iter().enumerate() {
        assert!((f64::from(count) / 100_000.0 - p.prob(u32::try_from(i).expect("fixture ID fits"))).abs() < 0.007);
    }
    assert_eq!(p.verify(&p, 2, &mut rng), Ok(()));
    assert!(p.verify(&q, 2, &mut rng).is_err());
    let disjoint = SampleDist(vec![(3, 1.0)]);
    assert_eq!(disjoint.verify(&q, 0, &mut rng), Err(3));
}

    #[test]
    fn speculative_marginal_with_filters_and_penalties() {
        let target = test_logits(64);
        let mut draft = target.clone();
        draft.rotate_left(3);
        for (temperature, top_k) in [(1.0, 20), (0.7, 40)] {
            for penalties in [Penalties::default(), Penalties {
                repeat: 1.2, presence: 0.25, frequency: 0.15, last_n: 16,
            }] {
                let sampler = Sampler { temperature, top_k, top_p: 0.95, min_p: 0.05 };
                let mut scratch = SamplerScratch::new(top_k);
                let penalized = |mut logits: Vec<f32>| {
                    apply_penalties(&mut logits, &[7, 7, 4, 14, 14, 15], &penalties);
                    logits
                };
                let mut p_logits = penalized(target.clone());
                let mut q_logits = penalized(draft.clone());
                p_logits[7] = 10.0;
                q_logits[4] = 10.0;
                let p = sampler.distribution(&p_logits, &mut scratch);
                let q = sampler.distribution(&q_logits, &mut scratch);
                let overlap: f64 = p.0.iter().map(|&(id, mass)| mass.min(q.prob(id))).sum();
                let residual: f64 = p.0.iter().map(|&(id, mass)| (mass - q.prob(id)).max(0.0)).sum();
                assert!(residual > 0.0);
                for &(id, mass) in &p.0 {
                    let predicted = mass.min(q.prob(id)) + (1.0 - overlap)
                        * (mass - q.prob(id)).max(0.0) / residual;
                    assert!((mass - predicted).abs() < 1e-12);
                }
                let mut rng = Rng::new(129);
                let mut counts = [0; 64];
                for _ in 0..100_000 {
                    let id = q.sample(&mut rng);
                    counts[p.verify(&q, id, &mut rng).err().unwrap_or(id) as usize] += 1;
                }
                let chi: f64 = (0..64_u32).map(|id| {
                    let expected = p.prob(id) * 100_000.0;
                    let observed = f64::from(counts[id as usize]);
                    if expected == 0.0 {
                        assert_eq!(counts[id as usize], 0);
                        0.0
                    } else {
                        (observed - expected).powi(2) / expected
                    }
                }).sum();
                assert!(chi < 4.0 * f64::from(u32::try_from(p.0.len()).unwrap()) + 10.0, "chi-square={chi}");
            }
        }
    }

    #[expect(clippy::cast_precision_loss, reason = "test data, precision loss wanted")]
    fn test_logits(n: usize) -> Vec<f32> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..n)
            .map(|i| {
                let r = (next() >> 11) as f32 / (1u64 << 53) as f32;
                (r - 0.5) * 20.0 + if i == 7 { 30.0 } else { 0.0 }
            })
            .collect()
    }

    #[test]
    #[ignore = "timing measurement, run in isolation"]
    fn sparse_distribution_timing() {
        let sampler = Sampler { temperature: 0.7, top_k: 40, top_p: 0.95, min_p: 0.05 };
        let logits = test_logits(248_320);
        let mut scratch = SamplerScratch::new(40);
        let times: Vec<_> = (0..200).map(|_| {
            let start = std::time::Instant::now();
            let dist = std::hint::black_box(sampler.distribution(&logits, &mut scratch));
            let elapsed = start.elapsed();
            assert!(dist.0.len() <= 40);
            elapsed
        }).collect();
        eprintln!("first={:?}, max={:?}", times[0], times.iter().max().unwrap());
    }

    /// Naive reference chain: sort the whole vocabulary, cut, softmax, draw.
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    fn reference_chain(
        logits: &[f32],
        s: &Sampler,
        rng: &mut Rng,
        window: &[u32],
    ) -> u32 {
        let mut work = logits.to_vec();
        apply_penalties(&mut work, window, &Penalties::default());
        let t = s.temperature;
        if !t.is_finite() || t <= 0.0 {
            let mut best = 0usize;
            for (i, &l) in work.iter().enumerate() {
                if l.is_finite() && work[best].is_finite() && l > work[best]
                    || work[best].is_nan() && l.is_finite()
                {
                    best = i;
                }
            }
            return best as u32;
        }
        let inv_t = (1.0 / t).min(f32::MAX);
        let mut idx: Vec<usize> = (0..work.len())
            .filter(|&i| work[i].is_finite())
            .collect();
        idx.sort_by(|&a, &b| work[b].total_cmp(&work[a]));
        let k = if s.top_k == 0 { idx.len() } else { s.top_k.min(idx.len()) };
        let max = work[idx[0]];
        let mut cand: Vec<(u32, f32)> = idx[..k]
            .iter()
            .map(|&i| (i as u32, exp_fast((work[i] - max) * inv_t)))
            .collect();
        let sum: f32 = cand.iter().map(|c| c.1).sum();
        apply_thresholds(&mut cand, sum, s.top_p_eff(), s.min_p_eff());
        draw(&cand, rng)
    }

    #[test]
    #[allow(clippy::float_cmp, clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn rng_streams_are_distinct_and_uniform_below_one() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        let mut zero = Rng::new(0);
        for _ in 0..100 {
            assert_ne!(a.uniform().to_bits(), b.uniform().to_bits());
            assert!(zero.uniform() < 1.0);
        }
        let mut zero = Rng::new(0);
        assert_ne!(zero.uniform().to_bits(), zero.uniform().to_bits(), "seed 0 is not a fixed point");
    }

    #[test]
    fn exp_fast_matches_std_exp_across_the_softmax_range() {
        let mut x = -90.0f32;
        while x < 1.0 {
            let got = exp_fast(x);
            let want = x.exp();
            if want < 1e-35 {
                // Subnormal territory: the result must round to nothing.
                assert!(got.abs() < 1e-35, "exp({x}): {got} vs {want}");
            } else {
                let rel = ((got - want) / want).abs();
                assert!(rel < 1e-5, "exp({x}): {got} vs {want}");
            }
            x += 0.05;
        }
    }

    #[test]
    fn greedy_takes_the_first_strict_maximum_and_skips_non_finite() {
        let s = Sampler {
            temperature: 0.0,
            ..Sampler::default()
        };
        let mut logits = vec![0.0; 100];
        logits[42] = 5.0;
        logits[77] = 5.0;
        assert_eq!(s.sample(&logits, &mut Rng::new(1)), 42);
        logits[42] = f32::NAN;
        logits[43] = 4.0;
        logits[77] = 5.0;
        assert_eq!(s.sample(&logits, &mut Rng::new(1)), 77);
    }

    #[test]
    fn top_k_matches_a_full_sort_reference() {
        let s = Sampler {
            top_k: 40,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 0.8,
        };
        for n in [100usize, 248_320] {
            let logits = test_logits(n);
            let mut mine = Rng::new(7);
            let mut rref = Rng::new(7);
            for _ in 0..10 {
                let got = s.sample_into(&logits, &mut mine, &mut SamplerScratch::new(40));
                let want = reference_chain(&logits, &s, &mut rref, &[]);
                assert_eq!(got, want, "top-k chain diverges at vocab {n}");
            }
        }
    }

    #[test]
    fn full_vocab_path_samples_the_softmax() {
        let s = Sampler {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 1.0,
        };
        let logits = test_logits(4096);
        // Determinism.
        let mut a = Rng::new(3);
        let mut b = Rng::new(3);
        let mut scratch = SamplerScratch::default();
        for _ in 0..5 {
            assert_eq!(
                s.sample_into(&logits, &mut a, &mut scratch),
                s.sample_into(&logits, &mut b, &mut scratch)
            );
        }
        // The empirical frequency of the top token tracks its softmax mass.
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<f32> = logits.iter().map(|&l| exp_fast(l - max)).collect();
        let total: f32 = weights.iter().sum();
        for w in &mut weights {
            *w /= total;
        }
        let mut top_id = 0usize;
        for (i, &w) in weights.iter().enumerate() {
            if w > weights[top_id] {
                top_id = i;
            }
        }
        let n = 4_000;
        let mut rng = Rng::new(5);
        let mut hits = 0u32;
        for _ in 0..n {
            if s.sample(&logits, &mut rng) as usize == top_id {
                hits += 1;
            }
        }
        let got = f64::from(hits) / f64::from(n);
        let want = f64::from(weights[top_id]);
        assert!((got - want).abs() < 0.02, "frequency {got} vs softmax {want}");
    }

    #[test]
    fn top_p_zero_and_min_p_one_keep_only_the_top_token() {
        let logits = test_logits(1000);
        for (top_p, min_p) in [(0.0f32, 0.0f32), (1.0, 1.0)] {
            let s = Sampler {
                top_k: 40,
                top_p,
                min_p,
                temperature: 1.0,
            };
            let got = s.sample(&logits, &mut Rng::new(9));
            let mut sorted: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            assert_eq!(got as usize, sorted[0].0, "top_p {top_p} min_p {min_p}");
        }
    }

    #[test]
    #[allow(clippy::float_cmp, clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn penalties_count_repeated_tokens_and_ignore_out_of_range() {
        let mut logits = vec![10.0f32; 50];
        let recent = [3u32, 3, 3, 1000, 7];
        apply_penalties(
            &mut logits,
            &recent,
            &Penalties {
                repeat: 2.0,
                frequency: 0.5,
                presence: 0.25,
                last_n: 10,
            },
        );
        // 3 appeared 3 times: divide once, subtract 1.5 + 0.25.
        assert!((logits[3] - (10.0 / 2.0 - 3.0 * 0.5 - 0.25)).abs() < 1e-6);
        // 7 appeared once: divide once, subtract 0.5 + 0.25.
        assert!((logits[7] - (10.0 / 2.0 - 0.75)).abs() < 1e-6);
        // Unseen tokens keep 10.
        assert_eq!(logits[4].to_bits(), 10.0_f32.to_bits());
    }

    #[test]
    fn negative_and_zero_temperature_are_greedy() {
        let logits = test_logits(500);
        for t in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let s = Sampler {
                temperature: t,
                ..Sampler::default()
            };
            let mut sorted: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            assert_eq!(s.sample(&logits, &mut Rng::new(2)) as usize, sorted[0].0, "t {t}");
        }
    }

    #[test]
    fn single_token_vocabulary_always_returns_that_token() {
        let s = Sampler {
            top_k: 40,
            top_p: 0.5,
            min_p: 0.9,
            temperature: 0.7,
        };
        assert_eq!(s.sample(&[1.5], &mut Rng::new(1)), 0);
    }

    #[test]
    fn scratch_reuse_stays_allocation_free_and_stable() {
        let s = Sampler {
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            temperature: 0.8,
        };
        let logits = test_logits(248_320);
        let mut scratch = SamplerScratch::new(40);
        let mut rng = Rng::new(11);
        let first = s.sample_into(&logits, &mut rng, &mut scratch);
        // Same rng state and scratch: identical result; scratch capacity must
        // not grow across calls (no hidden per-call allocation).
        let cap = scratch.heap.capacity();
        let mut rng2 = Rng::new(11);
        assert_eq!(s.sample_into(&logits, &mut rng2, &mut scratch), first);
        assert_eq!(scratch.heap.capacity(), cap);
    }
#[cfg(all(test, target_arch = "x86_64"))]
#[test]
#[allow(clippy::float_cmp, clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn sse2_matches_scalar_and_avx2_across_tails() {
    for n in (4096..4160).chain([248_320]) {
        for zero_max in [false, true] {
            let mut x: Vec<f32> = (0..n).map(|i| match i % 17 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 => -0.0,
                3 => 0.0,
                _ => -f32::from(u16::try_from(i % 257).expect("remainder fits")),
            }).collect();
            if !zero_max {
                x[n - 1] = 30.0;
                x[n - 2] = 30.0;
            }
            let expected = argmax_finite(&x).unwrap();
            assert_eq!(unsafe { argmax_block_sse2(&x) }, expected);
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(unsafe { argmax_block_avx2(&x) }, expected);
            }
            let mut seed = SamplerScratch::new(40);
            let mut start = 0;
            while seed.heap.len() < 40 {
                if x[start].is_finite() { seed.heap.push(pack(x[start], u32::try_from(start).expect("fixture index fits"))); }
                start += 1;
            }
            seed.build_heap();
            let mut scalar = SamplerScratch::new(40);
            scalar.heap.clone_from(&seed.heap);
            for (id, &v) in x.iter().enumerate().skip(start) {
                if v.is_finite() && v > key_logit((scalar.heap[0] >> 32) as u32) {
                    scalar.heap[0] = pack(v, u32::try_from(id).expect("fixture ID fits"));
                    scalar.sift_down(0);
                }
            }
            for avx in [false, true] {
                if avx && !std::arch::is_x86_feature_detected!("avx2") { continue; }
                let mut simd = SamplerScratch::new(40);
                simd.heap.clone_from(&seed.heap);
                let rest = unsafe {
                    if avx { simd.scan_top_k_avx2(&x, start) }
                    else { simd.scan_top_k_sse2(&x, start) }
                };
                for (id, &v) in x.iter().enumerate().skip(rest) {
                    if v.is_finite() && v > key_logit((simd.heap[0] >> 32) as u32) {
                        simd.heap[0] = pack(v, u32::try_from(id).expect("fixture ID fits"));
                        simd.sift_down(0);
                    }
                }
                assert_eq!(simd.heap, scalar.heap);
            }
        }
    }
}

#[test]
fn thresholds_apply_to_unlimited_top_k() {
    for seed in 0..1000 {
        for top_k in [0, 3, 4] {
            let s = Sampler { top_k, top_p: 0.5, min_p: 0.0, temperature: 1.0 };
            assert_eq!(s.sample_into(&[1., 0., -1.], &mut Rng::new(seed), &mut SamplerScratch::new(3)), 0);
        }
        let s = Sampler { top_k: 0, top_p: 1.0, min_p: 0.5, temperature: 1.0 };
        assert_eq!(s.sample_into(&[1., 0., -1.], &mut Rng::new(seed), &mut SamplerScratch::new(3)), 0);
    }
}

/// Deterministic pseudo-random logits centered at zero with configurable spread.
#[expect(clippy::cast_precision_loss, reason = "test data generator")]
fn broad_logits(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..n)
        .map(|_| {
            let r = (next() >> 11) as f32 / (1u64 << 53) as f32;
            (r - 0.5) * 2.0 * scale
        })
        .collect()
}

/// Pre-PR full-sort oracle: packs, heapifies, and sorts every finite logit.
fn oracle_distribution(logits: &[f32], s: &Sampler) -> SampleDist {
    let mut scratch = SamplerScratch::new(logits.len());
    let t = s.temperature;
    let inv_t = (1.0 / t).min(f32::MAX);
    let k = if s.top_k == 0 { logits.len() } else { s.top_k.min(logits.len()) };
    let max = scratch.top_k_pass(logits, k);
    let sum = softmax_weights(&mut scratch.cand, max, inv_t);
    apply_thresholds(&mut scratch.cand, sum, s.top_p_eff(), s.min_p_eff());
    if scratch.cand.is_empty() {
        scratch.cand.push((0, 1.0));
    }
    let total: f64 = scratch.cand.iter().map(|c| f64::from(c.1)).sum();
    let mut probs: Vec<_> = scratch
        .cand
        .iter()
        .filter(|c| c.1 > 0.0)
        .map(|&(id, w)| (id, f64::from(w) / total))
        .collect();
    probs.sort_unstable_by_key(|c| c.0);
    SampleDist(probs)
}

fn assert_dist_matches(got: &SampleDist, want: &SampleDist, label: &str) {
    assert!(!got.0.is_empty(), "{label}: empty distribution");
    let total: f64 = got.0.iter().map(|c| c.1).sum();
    assert!((total - 1.0).abs() < 1e-12, "{label}: probabilities sum to {total}");
    assert!(
        got.0.iter().all(|&(_, p)| p.is_finite() && p > 0.0),
        "{label}: non-finite or non-positive probability"
    );
    let got_ids: Vec<u32> = got.0.iter().map(|c| c.0).collect();
    let want_ids: Vec<u32> = want.0.iter().map(|c| c.0).collect();
    assert_eq!(got_ids, want_ids, "{label}: support mismatch (got {} vs want {})", got_ids.len(), want_ids.len());
    for (&(id, gp), &(_, wp)) in got.0.iter().zip(&want.0) {
        assert!((gp - wp).abs() < 1e-6, "{label}: id {id} prob {gp} vs {wp}");
    }
}

/// The top-p cutoff compares the cumulative mass against `top_p * Z`, where
/// `Z` is the softmax denominator. The old full-sort oracle sums `Z`
/// sequentially after sorting; on a huge flat vocabulary the running sum's ulp
/// grows past the tail terms and loses a few parts in ten thousand of the
/// mass, while the vectorized `exp_sum` stays closer to the exact value. That
/// can move the nucleus boundary by tiny-probability tokens, so compare the
/// distributions by total variation instead of exact support.
fn assert_dist_close(got: &SampleDist, want: &SampleDist, label: &str) {
    assert!(!got.0.is_empty(), "{label}: empty distribution");
    let total: f64 = got.0.iter().map(|c| c.1).sum();
    // f64 summation over a full-vocabulary support accumulates a few 1e-12.
    assert!((total - 1.0).abs() < 1e-9, "{label}: probabilities sum to {total}");
    assert!(
        got.0.iter().all(|&(_, p)| p.is_finite() && p > 0.0),
        "{label}: non-finite or non-positive probability"
    );
    let (mut i, mut j, mut diff) = (0usize, 0usize, 0.0_f64);
    while i < got.0.len() || j < want.0.len() {
        let (gid, gp) = got.0.get(i).copied().unwrap_or((u32::MAX, 0.0));
        let (wid, wp) = want.0.get(j).copied().unwrap_or((u32::MAX, 0.0));
        match gid.cmp(&wid) {
            std::cmp::Ordering::Equal => {
                diff += (gp - wp).abs();
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                diff += gp;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                diff += wp;
                j += 1;
            }
        }
    }
    let tv = 0.5 * diff;
    assert!(tv <= 2e-3, "{label}: total variation {tv} exceeds tolerance");
}

fn assert_dist_bit_identical(got: &SampleDist, want: &SampleDist, label: &str) {
    assert_eq!(got.0.len(), want.0.len(), "{label}: length mismatch");
    for (&(gid, gp), &(wid, wp)) in got.0.iter().zip(&want.0) {
        assert_eq!(gid, wid, "{label}: id mismatch");
        assert_eq!(gp.to_bits(), wp.to_bits(), "{label}: id {gid} bits differ ({gp} vs {wp})");
    }
}

#[test]
fn top_k_zero_matches_full_sort_oracle_across_distributions() {
    let configs = [
        (0.05_f32, 0.95_f32, 1.0_f32),
        (0.05, 1.0, 1.0),
        (0.0, 0.95, 1.0),
        (0.0, 0.9, 0.01),
        (0.05, 0.95, 0.01),
        (0.05, 0.95, 2.0),
        (0.0, 0.95, 2.0),
        (1e-5, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (2.0, 0.95, 1.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.0, 1.0),
        (0.0, 1e-5, 1.0),
    ];
    let fixtures = [
        ("peaked_4096", test_logits(4096)),
        ("random_4096", broad_logits(4096, 17, 4.0)),
        ("flat_4096", broad_logits(4096, 23, 0.05)),
        ("equal_4096", vec![1.25_f32; 4096]),
        ("single", vec![3.5_f32]),
        ("pair", vec![2.0_f32, 1.5]),
        ("block_256", broad_logits(256, 31, 2.5)),
        ("equal_256", vec![0.0_f32; 256]),
    ];
    let mut scratch = SamplerScratch::new(64);
    for (name, logits) in &fixtures {
        for &(min_p, top_p, temperature) in &configs {
            let s = Sampler { top_k: 0, top_p, min_p, temperature };
            let got = s.distribution(logits, &mut scratch);
            let want = oracle_distribution(logits, &s);
            let label = format!("{name} min_p={min_p} top_p={top_p} t={temperature}");
            assert_dist_matches(&got, &want, &label);
        }
    }
}

#[test]
fn top_k_zero_matches_oracle_at_full_vocab_248k() {
    let mut scratch = SamplerScratch::new(64);
    let peaked = test_logits(248_320);
    let broad = broad_logits(248_320, 99, 6.0);
    let equal = vec![0.0_f32; 248_320];
    let cases = [
        ("peaked", &peaked, 0.05_f32, 0.95_f32, 0.7_f32),
        ("equal_topp", &equal, 0.0, 0.95, 1.0),
        ("equal_minp", &equal, 0.05, 0.95, 1.0),
        ("peaked_no_minp", &peaked, 0.0, 0.95, 0.7),
        ("broad_minp", &broad, 0.05, 0.95, 1.0),
        ("broad_minp_only", &broad, 0.05, 1.0, 0.8),
        ("broad_topp", &broad, 0.0, 0.95, 0.8),
        ("broad_cold", &broad, 0.05, 0.95, 0.01),
        ("broad_hot", &broad, 0.05, 0.95, 2.0),
    ];
    for (name, logits, min_p, top_p, temperature) in cases {
        let s = Sampler { top_k: 0, top_p, min_p, temperature };
        let got = s.distribution(logits, &mut scratch);
        let want = oracle_distribution(logits, &s);
        if top_p < 1.0 {
            assert_dist_close(&got, &want, name);
        } else {
            // Without top-p there is no denominator-dependent cutoff, so the
            // support and probabilities must match exactly.
            assert_dist_matches(&got, &want, name);
        }
    }
}

#[test]
fn top_k_zero_handles_non_finite_and_signed_zero() {
    let mut scratch = SamplerScratch::new(64);
    let cases: [(&str, Vec<f32>); 6] = [
        ("all_nan", vec![f32::NAN; 64]),
        ("all_neg_inf", vec![f32::NEG_INFINITY; 64]),
        ("all_pos_inf", vec![f32::INFINITY; 64]),
        ("mixed_non_finite", vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, 0.5, 1.0, -2.0, f32::NAN]),
        ("signed_zero_tie", vec![f32::NAN, -0.0, 0.0, -1.0, f32::INFINITY]),
        ("extreme_finite", vec![-f32::MAX, f32::MAX, f32::MAX - 1.0, f32::NAN]),
    ];
    for (name, logits) in &cases {
        for &(min_p, top_p, temperature) in &[
            (0.05_f32, 0.95_f32, 1.0_f32),
            (0.05, 1.0, 1.0),
            (0.0, 0.95, 1.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.01),
            (0.05, 0.95, 2.0),
        ] {
            let s = Sampler { top_k: 0, top_p, min_p, temperature };
            let got = s.distribution(logits, &mut scratch);
            let want = oracle_distribution(logits, &s);
            let label = format!("{name} min_p={min_p} top_p={top_p} t={temperature}");
            assert_dist_matches(&got, &want, &label);
        }
    }
}

#[test]
fn top_k_zero_distribution_masked_with_bias() {
    let base = broad_logits(2048, 55, 3.0);
    let mut mask = TokenBitmask::new(base.len());
    for id in (0_u32..2048).step_by(3) {
        mask.set(id);
    }
    let bias = LogitBias {
        entries: vec![(0, 4.0), (3, 3.5), (6, -5.0), (9, f32::INFINITY), (12, f32::NAN)],
    };
    let mut biased = base;
    bias.apply_to_logits(&mut biased);

    let mut scratch = SamplerScratch::new(64);
    for &(min_p, top_p, temperature) in &[
        (0.05_f32, 0.95_f32, 0.8_f32),
        (0.05, 1.0, 1.0),
        (0.0, 0.9, 1.2),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 0.5),
    ] {
        let s = Sampler { top_k: 0, top_p, min_p, temperature };
        let mut got_logits = biased.clone();
        let got = s
            .distribution_masked(&mut got_logits, &mask, &mut scratch)
            .expect("mask allows many finite tokens");
        let mut want_logits = biased.clone();
        mask.apply_to_logits(&mut want_logits);
        let want = oracle_distribution(&want_logits, &s);
        let label = format!("masked min_p={min_p} top_p={top_p} t={temperature}");
        assert_dist_matches(&got, &want, &label);
    }
}

#[test]
fn top_k_positive_stays_bit_identical_to_oracle() {
    let logits = broad_logits(4096, 77, 4.0);
    let mut scratch = SamplerScratch::new(40);
    for top_k in [1, 20, 40] {
        for &(min_p, top_p, temperature) in &[(0.05_f32, 0.95_f32, 0.8_f32), (0.0, 1.0, 1.0), (0.2, 0.8, 1.5)] {
            let s = Sampler { top_k, top_p, min_p, temperature };
            let got = s.distribution(&logits, &mut scratch);
            let want = oracle_distribution(&logits, &s);
            let label = format!("top_k={top_k} min_p={min_p} top_p={top_p} t={temperature}");
            assert_dist_bit_identical(&got, &want, &label);
        }
    }
}

#[test]
fn top_k_zero_scratch_reuse_large_and_small() {
    let mut scratch = SamplerScratch::new(64);
    let large_flat = vec![0.0_f32; 8192];
    let small_peaked = test_logits(64);
    let large_peaked = test_logits(248_320);

    let s_top_p = Sampler { top_k: 0, top_p: 0.951, min_p: 0.0, temperature: 1.0 };
    let s_min_p = Sampler { top_k: 0, top_p: 0.95, min_p: 0.05, temperature: 0.8 };

    // Warm up on a flat distribution (forces full growth), then alternate small & large.
    let d_flat = s_top_p.distribution(&large_flat, &mut scratch);
    assert_dist_matches(&d_flat, &oracle_distribution(&large_flat, &s_top_p), "flat warmup");
    let heap_cap = scratch.heap.capacity();
    let cand_cap = scratch.cand.capacity();

    let d_small = s_min_p.distribution(&small_peaked, &mut scratch);
    assert_dist_matches(&d_small, &oracle_distribution(&small_peaked, &s_min_p), "small after flat");
    assert_eq!(scratch.heap.capacity(), heap_cap);
    assert_eq!(scratch.cand.capacity(), cand_cap);

    let d_large = s_min_p.distribution(&large_peaked, &mut scratch);
    assert_dist_matches(&d_large, &oracle_distribution(&large_peaked, &s_min_p), "large peaked");
    assert_eq!(scratch.heap.capacity(), heap_cap);
    assert_eq!(scratch.cand.capacity(), cand_cap);

    // Determinism of sample_into across reuse.
    let mut rng_a = Rng::new(123);
    let mut rng_b = Rng::new(123);
    assert_eq!(
        s_min_p.sample_into(&large_peaked, &mut rng_a, &mut scratch),
        s_min_p.sample_into(&large_peaked, &mut rng_b, &mut scratch),
    );
    assert_eq!(scratch.heap.capacity(), heap_cap);
    assert_eq!(scratch.cand.capacity(), cand_cap);
}

#[test]
fn min_p_logit_cutoff_is_finite_and_conservative() {
    for (max, inv_t, min_p) in [
        (10.0_f32, 1.0_f32, 1.0_f32),
        (10.0, 100.0, 0.05),
        (10.0, f32::MAX, 0.05),
        (-f32::MAX, 1.0, 0.05),
        (f32::MAX, 1e-30, 0.05),
        (0.0, 1.0, 1e-45),
        (10.0, 1.0 / f32::MAX, 1e-30),
    ] {
        let cutoff = min_p_logit_cutoff(max, inv_t, min_p);
        assert!(!cutoff.is_nan(), "cutoff NaN for ({max}, {inv_t}, {min_p})");
        assert!(cutoff <= max, "cutoff {cutoff} exceeded max {max}");
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn collect_ge_cutoff_avx2_matches_scalar_across_tails() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut scalar = Vec::new();
    let mut avx = Vec::new();
    for n in [0_usize, 1, 7, 8, 31, 32, 33, 63, 64, 65, 4127] {
        let logits: Vec<f32> = (0..n)
            .map(|i| match i % 13 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 => f32::INFINITY,
                3 => -0.0,
                4 => 0.0,
                5 => 1.5,
                _ => -2.0,
            })
            .collect();
        for cutoff in [f32::NEG_INFINITY, -2.0, -0.0, 0.0, 1.5, 2.0] {
            scalar.clear();
            avx.clear();
            collect_ge_cutoff_scalar(&logits, cutoff, &mut scalar);
            // SAFETY: AVX2 availability is verified at the start of this test.
            unsafe { collect_ge_cutoff_avx2(&logits, cutoff, &mut avx) };
            assert_eq!(avx, scalar, "n={n} cutoff={cutoff}");
        }
    }
}

#[test]
fn scratch_capacity_is_capped_for_an_absurd_top_k() {
    let capped = SamplerScratch::new(usize::MAX);
    assert!(capped.heap.capacity() <= 1_048_576);
    assert!(capped.cand.capacity() <= 1_048_576);
    let tiny = SamplerScratch::new(1);
    assert!(tiny.heap.capacity() >= 64);
}
