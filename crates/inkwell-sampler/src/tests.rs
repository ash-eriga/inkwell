use super::{Penalties, Rng, Sampler};
use super::distribution::{SampleDist, apply_thresholds, draw};
use super::scratch::{SamplerScratch, pack, key_logit};
use super::penalties::apply_penalties;
use super::simd::{argmax_finite, exp_fast};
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

#[test]
fn scratch_capacity_is_capped_for_an_absurd_top_k() {
    let capped = SamplerScratch::new(usize::MAX);
    assert!(capped.heap.capacity() <= 1_048_576);
    assert!(capped.cand.capacity() <= 1_048_576);
    let tiny = SamplerScratch::new(1);
    assert!(tiny.heap.capacity() >= 64);
}
