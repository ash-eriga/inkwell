use super::*;

fn layout(n_layers: usize, n_expert: usize) -> ExpertLayout {
    ExpertLayout {
        bytes_per_expert: vec![1024; n_layers],
        n_expert,
        n_expert_used: 2,
    }
}

fn pager(n_slots: usize) -> Pager {
    Pager::new(layout(4, 8), 4, n_slots * 1024)
}

#[test]
fn fixed_slots_choose_ranked_demand_and_survive_rolling_eviction() {
    let mut p = Pager::partitioned(layout(4, 8), 4, 12 * 1024, 1);
    assert_eq!(p.resolve(0, &[2, 3, 3]), [4, 0, 0]);
    assert_eq!(p.fixed_resident(), 1);
    assert_eq!((p.hits, p.misses), (1, 2));
    assert_eq!(p.take_fills(), [(0, 3, 0), (0, 2, 4)]);
    for layer in [1, 2, 3, 0, 1, 2, 3] {
        assert!(!p.resolve(layer, &[0, 1, 2, 3, 4, 5, 6, 7]).contains(&NONE));
        p.take_fills();
    }
    assert_eq!(p.fixed_resident(), 4);
    assert_eq!(p.resolve(0, &[3]), [0]);
    assert_eq!(p.take_fills(), [] as [(u32, u32, u32); 0]);
    assert!(!p.take_evictions().contains(&(0, 3)));
    p.clear_rolling();
    assert_eq!(p.resident_keys().count(), 4);
    assert_eq!(p.resolve(0, &[3, 2]), [0, 4]);
    assert_eq!(p.take_fills(), [(0, 2, 4)]);
}

/// `slot_map[layer][expert]`, over the pager's flattened map.
fn slot_at(p: &Pager, l: usize, e: usize) -> u32 {
    p.slot_map[l * p.layout.n_expert + e]
}

#[test]
fn next_prefill_preserves_permanent_residency_but_forgets_borrowed_slots() {
    let mut p = pager(2);
    assert_eq!(p.resolve(0, &[0, 1]), [0, 1]);
    p.take_fills();
    p.resolve(0, &[0, 0]);

    p.resize(4);
    assert_eq!(p.resolve(1, &[0, 1]), [2, 3]);
    p.take_fills();
    p.resolve(1, &[0, 0]);

    // A prefix hit preserves the pager, but prefill overwrites its tail.
    p.resize(2);
    assert_eq!(p.resolve(0, &[0, 1]), [0, 1]);
    assert_eq!(p.take_fills(), [] as [(u32, u32, u32); 0]);
    assert_eq!(slot_at(&p, 1, 0), NONE);
    assert_eq!(slot_at(&p, 1, 1), NONE);
    assert_eq!(p.class_len.iter().sum::<u32>(), 2);
    assert_eq!(p.class_layer.iter().sum::<u32>(), 2);

    p.resize(4);
    assert_eq!(p.resolve(1, &[0, 1]), [2, 3]);
    assert_eq!(p.take_fills(), [(1, 0, 2), (1, 1, 3)]);
}

#[test]
fn shrink_discards_only_pending_fills_for_removed_slots() {
    let mut p = pager(1);
    p.resize(3);
    assert_eq!(p.resolve(0, &[0, 1]), [0, 1]);
    p.resize(1);
    assert_eq!(p.resolve(1, &[2]), [0]);
    assert_eq!(p.take_fills(), [(1, 2, 0)]);
    p.resize(3);
    assert_eq!(p.resolve(2, &[0, 1]), [1, 2]);
}

#[test]
fn free_slots_are_allocated_in_order() {
    let mut p = pager(4);
    assert_eq!(p.free_head, 0);
    assert_eq!(p.resolve(0, &[0, 1]), vec![0, 1]);
    assert_eq!(p.free_head, 2);
    assert_eq!(p.resolve(0, &[2, 3]), vec![2, 3]);
    assert_eq!(p.free_head, NONE);
    assert_eq!(p.n_slots(), 4);
}

#[test]
fn evicts_lru_of_lowest_class() {
    let mut p = pager(2);
    assert_eq!(p.resolve(1, &[0]), vec![0]);
    assert_eq!(p.resolve(1, &[1]), vec![1]);
    // both class 0: slot 0 (layer 1, expert 0) is LRU
    assert_eq!(p.resolve(0, &[2]), vec![0]);
    assert_eq!(slot_at(&p, 1, 0), NONE);
    assert_eq!(slot_at(&p, 0, 2), 0);
    assert_eq!(slot_at(&p, 1, 1), 1);
}

#[test]
fn hits_promote_a_slot_out_of_class_zero() {
    let mut p = pager(2);
    p.resolve(1, &[0]);
    p.resolve(1, &[1]);
    // two hits drive expert 0 into class 1 (uses = 2)
    p.resolve(1, &[0]);
    p.resolve(1, &[0]);
    assert_eq!(class_of(p.slots[0].uses), 1);
    // eviction must now take the class-0 LRU (expert 1), not expert 0
    p.resolve(0, &[2]);
    assert_eq!(slot_at(&p, 1, 0), 0);
    assert_eq!(slot_at(&p, 1, 1), NONE);
    assert_eq!(slot_at(&p, 0, 2), 1);
}

#[test]
fn resolve_never_evicts_its_own_layer() {
    let mut p = pager(1);
    p.resolve(1, &[0]);
    // the only slot belongs to layer 1, which is protected
    assert_eq!(p.resolve(1, &[1]), vec![NONE]);
    assert_eq!(slot_at(&p, 1, 0), 0);
    assert_eq!(slot_at(&p, 1, 1), NONE);
}

#[test]
fn prefetch_fills_free_slots_then_cold_slots() {
    let mut p = pager(2);
    let mut budget = 4096;
    assert_eq!(p.prefetch(1, &[0, 1, 2], &mut budget), 2);
    assert_eq!(budget, 2048);
    assert_eq!(p.prefetch_bytes, 2048);
    assert_eq!(slot_at(&p, 1, 0), 0);
    assert_eq!(slot_at(&p, 1, 1), 1);
    // cache is full of class-0 slots: prefetch may replace the LRU one
    let mut budget = 4096;
    assert_eq!(p.prefetch(0, &[2], &mut budget), 1);
    assert_eq!(slot_at(&p, 1, 0), NONE);
    assert_eq!(slot_at(&p, 0, 2), 0);
}

#[test]
fn prefetch_skips_cached_and_warm_slots() {
    let mut p = pager(1);
    p.resolve(1, &[0]);
    p.resolve(1, &[0]);
    p.resolve(1, &[0]); // uses = 2 -> class 1 (warm)
    let mut budget = 4096;
    // already cached
    assert_eq!(p.prefetch(1, &[0], &mut budget), 0);
    // no cold/free slot left: stop instead of rescanning
    assert_eq!(p.prefetch(0, &[1, 2, 3], &mut budget), 0);
    assert_eq!(budget, 4096);
    assert_eq!(slot_at(&p, 1, 0), 0);
}

#[test]
fn prefetch_respects_byte_budget() {
    let mut p = pager(4);
    let mut budget = 1024;
    assert_eq!(p.prefetch(1, &[0, 1], &mut budget), 1);
    assert_eq!(budget, 0);
}

#[test]
fn uses_saturate_instead_of_overflowing() {
    let mut p = pager(1);
    p.resolve(1, &[0]);
    p.slots[0].uses = u32::MAX;
    p.resolve(1, &[0]);
    assert_eq!(p.slots[0].uses, u32::MAX);
}

#[test]
fn out_of_range_layer_and_expert_are_ignored() {
    let mut p = pager(2);
    assert_eq!(p.resolve(99, &[0, 1]), vec![NONE, NONE]);
    assert_eq!(p.resolve(0, &[0, 200]), vec![0, NONE]);
    assert_eq!(slot_at(&p, 0, 0), 0);
    let mut budget = 4096;
    assert_eq!(p.prefetch(99, &[0], &mut budget), 0);
    assert_eq!(p.prefetch(0, &[200], &mut budget), 0);
    assert_eq!(budget, 4096);
}

#[test]
fn single_slot_cache_thrashes_without_panicking() {
    let mut p = pager(1);
    assert_eq!(p.resolve(1, &[0]), vec![0]);
    assert_eq!(p.resolve(0, &[1]), vec![0]);
    assert_eq!(p.resolve(2, &[2]), vec![0]);
    assert_eq!(p.misses, 3);
    assert_eq!(p.hits, 0);
    // One slot, so the three demand misses collapse into the single
    // live fill for slot 0: layer 2 / expert 2.
    assert_eq!(p.fills_len(), 1);
    assert_eq!(p.take_fills(), vec![(2, 2, 0)]);
    assert_eq!(p.fills_len(), 0);
}

/// Regression: a slot evicted twice before `take_fills` must not leave a
/// stale fill for the expert that was thrown out.
///
/// Prefetch puts expert A into slot S; a demand miss then evicts S for
/// expert B. Uploading A's weights into S would corrupt the cache.
#[test]
fn evicting_a_pending_fill_slot_rewrites_the_fill() {
    let mut p = pager(2);
    let mut budget = 4096;
    assert_eq!(p.prefetch(1, &[0, 1], &mut budget), 2);
    assert_eq!(p.fills_len(), 2);
    // No free slot left: the demand miss takes the class-0 LRU (slot 0).
    assert_eq!(p.resolve(0, &[5]), vec![0]);
    let fills = p.take_fills();
    assert_eq!(fills.len(), 2, "one entry per pending slot: {fills:?}");
    assert_eq!(fills, vec![(0, 5, 0), (1, 1, 1)]);
    // Every entry names the expert actually resident in the slot.
    for &(l, e, s) in &fills {
        assert_eq!(slot_at(&p, l as usize, e as usize), s, "stale fill in {fills:?}");
    }
    assert!(p.pending_fill.iter().all(|&v| v == NONE), "pending_fill not cleared");
}

/// Regression: thrashing a single slot through prefetch and demand must
/// yield exactly one fill per `take_fills`, always the live resident.
#[test]
fn take_fills_returns_at_most_one_entry_per_slot() {
    let mut p = pager(1);
    let mut budget = 1 << 20;
    for round in 0..8u32 {
        assert_eq!(p.prefetch(1, &[round], &mut budget), 1);
        assert_eq!(p.fills_len(), 1, "slot 0 already has a pending fill");
        assert_eq!(p.prefetch(2, &[round], &mut budget), 1);
        assert_eq!(p.fills_len(), 1, "re-evicting slot 0 rewrites in place");
        assert_eq!(p.resolve(3, &[round]), vec![0]);
        let fills = p.take_fills();
        assert_eq!(fills, vec![(3, round, 0)], "round {round}");
        assert_eq!(p.fills_len(), 0);
    }
    assert_eq!(p.misses, 8);
    assert_eq!(p.hits, 0);
}

/// `touch` skips the list surgery when the slot already is the class
/// tail; the order of the other slots must survive that fast path.
#[test]
fn repeated_hits_keep_lru_order_intact() {
    let mut p = pager(3);
    p.resolve(1, &[0, 1, 2]);
    // class-0 order, LRU -> MRU: 0, 1, 2
    for _ in 0..3 {
        p.resolve(1, &[2]);
    }
    assert_eq!(class_of(p.slots[2].uses), 1);
    assert_eq!((p.head[0], p.tail[0]), (0, 1));
    assert_eq!((p.head[1], p.tail[1]), (2, 2));
    // Still evicts the class-0 LRU, not the promoted slot.
    assert_eq!(p.resolve(0, &[7]), vec![0]);
    assert_eq!(slot_at(&p, 1, 0), NONE);
    assert_eq!(slot_at(&p, 1, 2), 2);
}

/// Every slot belongs to the protected layer: `victim` must decide that
/// from the per-class counts, return `NONE`, and leave the cache intact.
#[test]
fn resolve_from_a_fully_protected_cache_returns_none() {
    let mut p = pager(3);
    assert_eq!(p.resolve(1, &[0, 1, 2]), vec![0, 1, 2]);
    // Every slot now belongs to layer 1, so a fourth expert has no victim
    // that is not the protected layer itself.
    assert_eq!(p.resolve(1, &[3]), vec![NONE]);
    assert_eq!(p.misses, 4);
    assert_eq!(p.fills_len(), 3, "a failed resolve must not queue a fill");
    assert_eq!(slot_at(&p, 1, 0), 0);
    // Another layer may still evict the class-0 LRU.
    assert_eq!(p.resolve(0, &[3]), vec![0]);
    assert_eq!(slot_at(&p, 1, 0), NONE);
    assert_eq!(slot_at(&p, 0, 3), 0);
    assert_eq!(p.misses, 5);
}

/// A protected class must be skipped without hiding a victim in a later
/// class: class 0 is all layer 1, class 1 holds a layer-2 slot.
#[test]
fn victim_skips_protected_classes_but_finds_a_later_one() {
    let mut p = pager(3);
    assert_eq!(p.resolve(1, &[0, 1]), vec![0, 1]);
    assert_eq!(p.resolve(2, &[3]), vec![2]);
    p.resolve(2, &[3]); // uses 1
    p.resolve(2, &[3]); // uses 2 -> class 1
    assert_eq!(class_of(p.slots[2].uses), 1);
    assert_eq!((p.head[0], p.head[1]), (0, 2));
    // Class 0 is entirely the protected layer 1, so the only candidate
    // is the promoted slot 2 on layer 2.
    assert_eq!(p.resolve(1, &[4]), vec![2]);
    assert_eq!(slot_at(&p, 2, 3), NONE);
    assert_eq!(slot_at(&p, 1, 4), 2);
}

/// Eviction parity (Prometheus suite): one resolve batch never aliases
/// two experts into one slot, and a layer in flight never evicts a slot
/// it already read — an expert that does not fit is `NONE`, never a
/// stolen slot.
#[test]
fn resolve_batch_never_aliases_slots() {
    let mut p = pager(2);
    let slots = p.resolve(0, &[5, 6, 7]);
    assert_ne!(slots[0], slots[1], "distinct experts, distinct slots");
    assert_eq!(slots[2], NONE, "fully protected pool: no slot to take");
    // The two resident experts are still mapped to their slots.
    assert_eq!(slot_at(&p, 0, 5), slots[0]);
    assert_eq!(slot_at(&p, 0, 6), slots[1]);
    assert_eq!(slot_at(&p, 0, 7), NONE);
    // Duplicate ids in one batch resolve to the same slot, not a second.
    assert_eq!(p.resolve(0, &[5, 5]), vec![slots[0], slots[0]]);
}

/// Eviction parity (Prometheus suite): with two layers sharing a small
/// pool, alternating resolves keep both layers resident — neither layer
/// can starve the other, because a resolve only evicts outside its own
/// layer.
#[test]
fn alternating_layers_share_the_pool_fairly() {
    let mut p = pager(2);
    for _ in 0..10u32 {
        assert_eq!(p.resolve(0, &[0]), vec![0]);
        assert_eq!(p.resolve(1, &[1]), vec![1]);
    }
    assert_eq!(p.hits, 18, "both layers keep hitting their own slots");
    assert_eq!(p.misses, 2, "only the two cold starts");
    assert_eq!(slot_at(&p, 0, 0), 0);
    assert_eq!(slot_at(&p, 1, 1), 1);
}

#[test]
fn class_of_boundary_table() {
    for (uses, want) in [
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 1),
        (4, 2),
        (7, 2),
        (8, 3),
        (255, 7),
        (u32::MAX, 7),
    ] {
        assert_eq!(class_of(uses), want, "class_of({uses})");
    }
}

/// `drain_fills` hands back exactly what `take_fills` would and reuses
/// both the caller's buffer and the pager's own fill plan.
#[test]
fn drain_fills_matches_take_fills_and_reuses_buffers() {
    let mut a = pager(4);
    let mut b = pager(4);
    let mut out: Vec<(u32, u32, u32)> = Vec::new();
    let mut budget = 4096;
    assert_eq!(a.prefetch(1, &[0, 1, 2, 3], &mut budget), 4);
    let mut budget = 4096;
    assert_eq!(b.prefetch(1, &[0, 1, 2, 3], &mut budget), 4);
    a.drain_fills(&mut out);
    assert_eq!(out.len(), 4);
    assert_eq!(out, b.take_fills());
    let out_cap = out.capacity();
    let plan_cap = a.fills.capacity();
    for round in 0..8u32 {
        assert_eq!(a.resolve(0, &[round]), b.resolve(0, &[round]));
        a.drain_fills(&mut out);
        assert_eq!(out, b.take_fills(), "round {round}");
        assert_eq!(out.capacity(), out_cap, "drain_fills reallocated `out`");
        assert_eq!(
            a.fills.capacity(),
            plan_cap,
            "drain_fills reallocated the fill plan"
        );
    }
    assert!(a.pending_fill.iter().all(|&v| v == NONE), "pending_fill not cleared");
    assert_eq!(a.fills_len(), 0);
}

#[test]
#[should_panic(expected = "pager needs >= 1 slot")]
fn zero_slots_panics() {
    let _ = Pager::new(layout(4, 8), 4, 0);
}

#[test]
#[should_panic(expected = "bytes_per_expert must cover every layer")]
fn layout_length_mismatch_panics() {
    let mut l = layout(4, 8);
    l.bytes_per_expert.pop();
    let _ = Pager::new(l, 4, 4096);
}

#[test]
fn resolve_into_matches_resolve_and_reuses_capacity() {
    let mut a = pager(4);
    let mut b = pager(4);
    let mut out: Vec<u32> = Vec::new();
    for (layer, ids) in [
        (0u32, vec![0u32, 1]),
        (0, vec![2, 3, 4]),
        (1, vec![5]),
        (3, vec![0, 7, 200]),
        (9, vec![1, 2]),
    ] {
        let want = a.resolve(layer, &ids);
        let cap = out.capacity();
        b.resolve_into(layer, &ids, &mut out);
        assert_eq!(out, want, "layer {layer} experts {ids:?}");
        if cap >= ids.len() {
            assert_eq!(out.capacity(), cap, "resolve_into reallocated with spare capacity");
        }
    }
    // The two pagers went through the same sequence of state changes.
    assert_eq!((a.hits, a.misses), (b.hits, b.misses));
    assert_eq!(a.fills_len(), b.fills_len());
    assert_eq!(a.take_fills(), b.take_fills());
    // A shorter call clears the previous, longer result.
    let mut out: Vec<u32> = Vec::with_capacity(8);
    let cap = out.capacity();
    let ptr = out.as_ptr();
    b.resolve_into(1, &[0, 1, 2], &mut out);
    b.resolve_into(1, &[0], &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out.capacity(), cap);
    assert_eq!(out.as_ptr(), ptr, "resolve_into moved the buffer");
}

/// BEFORE/AFTER benchmark: 1200 slots, 500 tokens x 48 visits x 8
/// experts with a hot+cold (zipf-ish) distribution.
///
/// The routing is generated up front so the timed loop measures the pager.
/// The three passes differ only in how they hand the results back:
/// `resolve` allocates the slot vector vs `resolve_into` reusing one, and
/// `take_fills` allocating the fill batch vs `drain_fills` reusing one.
#[test]
#[ignore = "benchmark"]
fn bench_pager_1200_slots() {
    let n_layers = 24usize;
    let n_expert = 128usize;
    let layout = ExpertLayout {
        bytes_per_expert: vec![3 * 1024 * 1024; n_layers],
        n_expert,
        n_expert_used: 8,
    };
    // 48 visits: 6 pre, 18 loop (3 x 6..18 would be 12x3 but keep 48
    // total like the real schedule: 6 + 36 + 6).
    let mut order: Vec<u32> = (0..24).collect();
    order.truncate(48);
    while order.len() < 48 {
        order.extend(6..18u32);
    }
    order.truncate(48);

    let n_tokens = 500u32;
    let mut seed = 0x243f_6a88_85a3_08d3_u64;
    let mut rng = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut routing: Vec<(u32, [u32; 8])> = Vec::with_capacity(n_tokens as usize * 48);
    for _ in 0..n_tokens {
        for &l in &order {
            let mut experts = [0u32; 8];
            for e in &mut experts {
                // 60% hot set (8 experts), 40% cold (all 128)
                let hot = rng() % 100 < 60;
                *e = if hot { (rng() % 8) as u32 } else { (rng() % 128) as u32 };
            }
            routing.push((l, experts));
        }
    }

    let mut totals = [0.0f64; 3];
    for (mode, total) in totals.iter_mut().enumerate() {
        let mut p = Pager::new(layout.clone(), n_layers, 1200 * 3 * 1024 * 1024);
        assert_eq!(p.n_slots(), 1200);
        let mut slots = Vec::with_capacity(8);
        let mut fills: Vec<(u32, u32, u32)> = Vec::new();
        // Best of five: the pager reaches steady state after one sweep,
        // and the minimum is far less noisy than a single pass.
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for &(layer, experts) in &routing {
                let mut budget = 4 * 1024 * 1024;
                p.prefetch(layer, &experts, &mut budget);
                if mode == 0 {
                    let _ = p.resolve(layer, &experts);
                } else {
                    p.resolve_into(layer, &experts, &mut slots);
                    std::hint::black_box(&slots);
                }
                if mode == 2 {
                    p.drain_fills(&mut fills);
                    std::hint::black_box(&fills);
                } else {
                    p.take_fills();
                }
            }
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        *total = best;
        println!(
            "bench_pager_1200_slots[{}]: total {:.1} ms, {:.2} us/token, hits {} misses {}",
            ["resolve alloc + take_fills", "resolve_into + take_fills", "resolve_into + drain_fills"][mode],
            *total,
            *total * 1e3 / f64::from(n_tokens),
            p.hits,
            p.misses
        );
    }
    println!(
        "bench_pager_1200_slots: resolve_into is {:.2}x the allocating path",
        totals[0] / totals[1]
    );
    println!(
        "bench_pager_1200_slots: drain_fills is {:.2}x take_fills",
        totals[1] / totals[2]
    );
}

/// Isolate the slot-vector allocation: a warm pager on an all-hit route,
/// 200k calls, so the only difference between the two modes is the vector.
#[test]
#[ignore = "benchmark"]
fn bench_pager_hit_path() {
    let n_layers = 24usize;
    let layout = ExpertLayout {
        bytes_per_expert: vec![3 * 1024 * 1024; n_layers],
        n_expert: 128,
        n_expert_used: 8,
    };
    let ids: Vec<u32> = (0..8).collect();
    let mut per_call = [0.0f64; 2];
    for (mode, cost) in per_call.iter_mut().enumerate() {
        let mut p = Pager::new(layout.clone(), n_layers, 1200 * 3 * 1024 * 1024);
        let mut slots = Vec::with_capacity(8);
        let mut sink = 0u32;
        for _ in 0..1000 {
            sink += p.resolve(0, &ids)[0]; // warm the mapping
        }
        let t = std::time::Instant::now();
        for _ in 0..200_000 {
            if mode == 0 {
                sink += p.resolve(0, &ids)[0];
            } else {
                p.resolve_into(0, &ids, &mut slots);
                sink += slots[0];
            }
        }
        std::hint::black_box(sink);
        *cost = t.elapsed().as_secs_f64() * 1e9 / 200_000.0;
        println!(
            "bench_pager_hit_path[{}]: {:.1} ns/resolve",
            if mode == 0 { "resolve alloc" } else { "resolve_into reused" },
            *cost
        );
    }
    println!(
        "bench_pager_hit_path: resolve_into is {:.2}x the allocating path",
        per_call[0] / per_call[1]
    );
}

#[test]
fn populate_fixed_ranks_counts_then_expert_and_reuses_scratch() {
    let layout = ExpertLayout { bytes_per_expert: vec![16; 2], n_expert: 4, n_expert_used: 2 };
    let mut p = Pager::partitioned(layout, 2, 8 * 16, 2);
    assert_eq!(p.fixed_slots, 4);
    let mut out = Vec::new();
    p.resolve_into(0, &[2, 3, 3, 1, 1], &mut out);
    assert_eq!(p.take_fills(), [(0, 1, 0), (0, 3, 1), (0, 2, 4)]);
    assert_eq!(p.fixed_next[0], 2);
    p.resolve_into(0, &[2], &mut out);
    assert!(p.take_fills().is_empty(), "full fixed layer queues no fills");
    p.resolve_into(1, &[0], &mut out);
    assert_eq!(p.take_fills(), [(1, 0, 2)]);
    assert_eq!(p.fixed_next[1], 3);
    let counts_cap = p.fixed_counts.capacity();
    let ranked_cap = p.fixed_ranked.capacity();
    p.resolve_into(1, &[0], &mut out);
    assert!(p.take_fills().is_empty(), "empty ranking leaves the fixed plan alone");
    assert_eq!(p.fixed_next[1], 3);
    p.resolve_into(1, &[1, 1], &mut out);
    assert_eq!(p.take_fills(), [(1, 1, 3)]);
    assert_eq!(p.fixed_next[1], 4);
    assert_eq!(p.fixed_counts.capacity(), counts_cap, "counts scratch grew");
    assert_eq!(p.fixed_ranked.capacity(), ranked_cap, "ranked scratch grew");
    p.resolve_into(1, &[2], &mut out);
    assert_eq!(p.fixed_next[1], 4);
}

#[test]
fn decay_uses_keeps_residency_and_demotes_classes_preserving_order() {
    let layout = ExpertLayout { bytes_per_expert: vec![16; 2], n_expert: 8, n_expert_used: 1 };
    let mut p = Pager::new(layout, 2, 4 * 16);
    let mut slots = Vec::new();
    p.resolve_into(0, &[0, 1, 2, 3], &mut slots);
    p.drain_fills(&mut Vec::new());
    // Promote experts to distinct frequency classes: 0 -> c0, 1 -> c1, 2 -> c2, 3 -> c3.
    for _ in 0..1 { p.resolve_into(0, &[1], &mut slots); }
    for _ in 0..3 { p.resolve_into(0, &[2], &mut slots); }
    for _ in 0..7 { p.resolve_into(0, &[3], &mut slots); }
    let before = p.resolve(0, &[0, 1, 2, 3]);
    assert!(before.iter().all(|&s| s != NONE));
    p.decay_uses();
    assert_eq!(p.class_len[0], 4);
    assert!(p.class_len[1..].iter().all(|&n| n == 0));
    assert_eq!(p.class_layer[0], 4);
    assert!(p.class_layer[2..].iter().all(|&n| n == 0));
    assert!(p.slots.iter().all(|s| s.uses == 0));
    // Every key remains resident with no new misses.
    let misses_before = p.misses;
    assert_eq!(p.resolve(0, &[0, 1, 2, 3]), before);
    assert_eq!(p.misses, misses_before);
    // Reset order cleanly via another decay, then confirm 2 hits on expert 0
    // promote it above the decayed experts so expert 1 (not 0) is evicted.
    p.decay_uses();
    let s0 = p.slot_map[0];
    let s1 = p.slot_map[1];
    assert_eq!(p.head[0], s0);
    p.resolve_into(0, &[0], &mut slots);
    p.resolve_into(0, &[0], &mut slots);
    assert_eq!(p.class_len[1], 1);
    p.resolve_into(1, &[4], &mut slots);
    assert_eq!(p.slot_map[0], s0);
    assert_eq!(p.slot_map[1], NONE);
    assert_eq!(p.slot_map[8 + 4], s1);
}
