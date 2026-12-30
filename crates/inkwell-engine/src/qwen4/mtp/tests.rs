use super::*;
#[test]
fn readback_matches_owned_distributions_and_verdicts() {
    use inkwell_sampler::{Penalties, Rng, Sampler, SamplerScratch, apply_penalties};
    let sampler = Sampler { top_k: 20, top_p: 0.95, min_p: 0.05, temperature: 1.0 };
    let neutral = Penalties { repeat: 1.0, frequency: 0.0, presence: 0.0, last_n: 0 };
    let active = Penalties { repeat: 1.2, frequency: 0.1, presence: 0.2, last_n: 3 };
    let mut row = vec![-32.0_f32; 248_320];
    row[..3].copy_from_slice(&[4.0, 3.5, 3.0]);
    for (penalties, offset) in [(&neutral, 0), (&neutral, 1), (&active, 0)] {
        let mut staging = vec![0_u8; 1 + row.len() * 4];
        assert_eq!(staging.as_ptr().align_offset(4), 0);
        let bytes = &mut staging[offset..offset + row.len() * 4];
        for (dst, &value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&row) {
            *dst = value.to_le_bytes();
        }
        let mut rng = Rng::new(2781);
        let mut oracle_rng = Rng::new(2781);
        let mut scratch = SamplerScratch::new(20);
        let mut oracle_scratch = SamplerScratch::new(20);
        let mut s = Sampling { sampler: &sampler, penalties, rng: &mut rng,
            scratch: &mut scratch, recent: &[0, 0, 2] };
        let mut host = Vec::new();
        let history = penalty_history(&s);
        let mut owned = row.clone();
        apply_penalties(&mut owned, s.recent, penalties);
        let oracle = sampler.distribution(&owned, &mut oracle_scratch);
        let first = sample_row(&mut s, bytes, &mut host, history.as_deref());
        let allocation = host.as_ptr();
        let again = sample_row(&mut s, bytes, &mut host, history.as_deref());
        assert_eq!(allocation, host.as_ptr());
        if offset == 0 && history.is_none() && cfg!(target_endian = "little") {
            assert_eq!(host.capacity(), 0);
        } else {
            assert_eq!(host.len(), row.len());
        }
        for token in 0..248_320 {
            assert_eq!(first.prob(token).to_bits(), oracle.prob(token).to_bits());
            assert_eq!(again.prob(token).to_bits(), oracle.prob(token).to_bits());
        }
        let token = first.sample(s.rng);
        assert_eq!(token, oracle.sample(&mut oracle_rng));
        let mut batch = bytes.to_vec();
        batch.extend_from_slice(bytes);
        let mut bonus = row.clone();
        let mut recent = s.recent.to_vec();
        recent.push(token);
        apply_penalties(&mut bonus, &recent, penalties);
        let expected = sampler.distribution(&bonus, &mut oracle_scratch).sample(&mut oracle_rng);
        assert_eq!(verify_rows(&mut s, &batch, bytes.len(), &mut host,
            &mut history.clone(), &[first], &[token]), (1, expected));
        let mut rejected = vec![-32.0; row.len()];
        rejected[7] = 10.0;
        let q = sampler.distribution(&rejected, &mut oracle_scratch);
        assert_eq!(oracle.verify(&q, 7, &mut oracle_rng).err().map(|next| (0, next)),
            Some(verify_rows(&mut s, bytes, bytes.len(), &mut host, &mut history.clone(), &[q], &[7])));
        assert_eq!(s.rng.uniform().to_bits(), oracle_rng.uniform().to_bits());
    }
}

#[test]
fn retained_anchor_matches_replay() {
    use std::collections::VecDeque;
    const CAP: usize = 8;
    const POS: usize = 100;
    for head in 0..CAP {
        for len in 0..=CAP {
            for kd in 1..=4 {
                for actual_kd in 1..=kd {
                    for accepted in 0..=actual_kd {
                        let original = (POS - len, head, len);
                        let mut cells = [0; CAP];
                        for j in 0..len {
                            cells[(head + j) % CAP] = j + 1;
                        }
                        let mut backup = [0; 4];
                        let ((mut base, mut first, mut live), skip) = after_anchor(original, POS, CAP);
                        for (j, entry) in backup.iter_mut().enumerate().take((len + kd).saturating_sub(CAP)).skip(skip) {
                            *entry = cells[(head + j) % CAP];
                        }
                        let mut index = (head + len) % CAP;
                        for j in 0..actual_kd {
                            cells[index] = if j == 0 { 100 } else { 200 + j };
                            index = (index + 1) % CAP;
                        }
                        for (j, entry) in backup.iter().enumerate().take((len + actual_kd).saturating_sub(CAP)).skip(skip) {
                            let slot = (head + j) % CAP;
                            cells[slot] = *entry;
                        }
                        for j in 0..accepted {
                            if live == CAP {
                                first = (first + 1) % CAP;
                                base += 1;
                                live -= 1;
                            }
                            cells[(first + live) % CAP] = 101 + j;
                            live += 1;
                        }
                        let mut expected: VecDeque<_> = (1..=len).collect();
                        expected.extend(100..=100 + accepted);
                        while expected.len() > CAP { expected.pop_front(); }
                        assert_eq!(base + live, POS + accepted + 1);
                        assert_eq!(live, expected.len());
                        assert!((0..live).map(|j| cells[(first + j) % CAP]).eq(expected));
                    }
                }
            }
        }
    }
}
