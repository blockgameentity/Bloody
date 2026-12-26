use super::*;

fn want(addr: u64) -> Want {
    Want {
        addr,
        desc: ResourceDesc::from_words([0; 14]),
        words: [1, addr as u32, 0],
        first: 0,
        plane: crate::target::Plane::Default,
        view_dxgi: 0,
        shape: victory_vulkan::view_shape::ViewShape::PLAIN,
        expect_dev_addr: true,
    }
}

#[test]
fn newest_is_made_first_and_a_made_want_is_gone() {
    let _serial = crate::test_serial::lock();
    let mut w = Wants::new(8);
    let now = Instant::now();
    let mut dropped = vec![];
    for i in 1..=3u64 {
        assert_eq!(w.owe(i * 32, want(i), now, &mut dropped), Owe::Queued);
    }
    let (slot, got) = w.take().unwrap();
    assert_eq!((slot, got.addr), (96, 3), "newest first");
    assert_eq!(w.finish(slot, &got, true, now), Finish::Write);
    assert_eq!(w.queued(), 2);
    assert!(w.take().is_some() && w.take().is_some() && w.take().is_none());
}

#[test]
fn asking_again_for_the_same_texture_queues_nothing() {
    let _serial = crate::test_serial::lock();
    let mut w = Wants::new(8);
    let now = Instant::now();
    let mut dropped = vec![];
    assert_eq!(w.owe(32, want(1), now, &mut dropped), Owe::Queued);
    assert_eq!(w.owe(32, want(1), now, &mut dropped), Owe::Pending);
    let (slot, got) = w.take().unwrap();
    assert_eq!(
        w.owe(32, want(1), now, &mut dropped),
        Owe::Pending,
        "being made"
    );
    assert_eq!(w.finish(slot, &got, true, now), Finish::Write);
    assert_eq!(w.queued(), 0);
}

#[test]
fn a_rewritten_descriptor_supersedes_the_want_being_made() {
    let _serial = crate::test_serial::lock();
    let mut w = Wants::new(8);
    let now = Instant::now();
    let mut dropped = vec![];
    w.owe(32, want(1), now, &mut dropped);
    let (slot, old) = w.take().unwrap();
    assert_eq!(
        w.owe(32, want(2), now, &mut dropped),
        Owe::Queued,
        "another texture in the slot"
    );
    assert_eq!(
        w.finish(slot, &old, true, now),
        Finish::Superseded,
        "the old image is not stored"
    );
    let (_, new) = w.take().unwrap();
    assert_eq!(new.addr, 2);
    assert_eq!(w.finish(slot, &new, true, now), Finish::Write);
}

#[test]
fn past_the_cap_the_oldest_wants_are_dropped() {
    let _serial = crate::test_serial::lock();
    let mut w = Wants::new(3);
    let now = Instant::now();
    let mut dropped = vec![];
    for i in 1..=5u64 {
        w.owe(i * 32, want(i), now, &mut dropped);
    }
    assert_eq!(dropped, [32, 64], "the first two asked");
    assert_eq!(w.queued(), 3);
    let mut taken = vec![];
    while let Some((s, _)) = w.take() {
        taken.push(s);
    }
    assert_eq!(taken, [160, 128, 96]);
    // A dropped slot can ask again.
    assert_eq!(w.owe(32, want(1), now, &mut dropped), Owe::Queued);
}

#[test]
fn a_failed_want_waits_in_cooldown_before_it_is_asked_again() {
    let _serial = crate::test_serial::lock();
    let mut w = Wants::new(8);
    let t0 = Instant::now();
    let mut dropped = vec![];
    w.owe(32, want(1), t0, &mut dropped);
    let (slot, got) = w.take().unwrap();
    assert_eq!(w.finish(slot, &got, false, t0), Finish::Failed);
    assert_eq!(w.owe(32, want(1), t0, &mut dropped), Owe::Cooldown);
    assert_eq!(
        w.owe(32, want(1), t0 + RETRY_AFTER, &mut dropped),
        Owe::Queued
    );
    assert_eq!(w.queued(), 1);
}

#[test]
fn a_descriptor_without_an_address_is_never_owed() {
    let _serial = crate::test_serial::lock();
    let before = NO_ADDRESS.load(Relaxed);
    assert_eq!(owe(0x1000, want(1), 0), OweOutcome::Refused, "null address: refused");
    assert_eq!(NO_ADDRESS.load(Relaxed), before + 1);
    assert!(
        STATE.lock().as_ref().is_none_or(|w| w.queued() == 0),
        "nothing was queued for it"
    );
}

#[test]
fn unmapped_host_address_with_zero_dev_addr_requests_retry() {
    let _serial = crate::test_serial::lock();
    let before = NO_ADDRESS.load(Relaxed);
    // High unmapped address: valid non-null host VA, not yet mapped/committed.
    let unmapped = 0x0000_7e00_dead_0000u64;
    assert_eq!(owe(0x1000, want(unmapped), 0), OweOutcome::Retry);
    assert_eq!(NO_ADDRESS.load(Relaxed), before + 1);
}

#[test]
fn readable_host_address_with_zero_dev_addr_is_owed_not_refused() {
    let _serial = crate::test_serial::lock();
    let tex_bytes = vec![0xABu8; 4096];
    let host_addr = tex_bytes.as_ptr() as u64;
    assert!(host_addr_readable(host_addr));

    let mut slot_mem = [0u8; 48];
    let base = (slot_mem.as_mut_ptr() as u64 + 7) & !7;
    let at = (base - slot_mem.as_ptr() as u64) as usize;
    let record = [0x4549_5676u32, 0x1111_2222, 0x3333_4444];
    slot_mem[at..at + 12].copy_from_slice(bytemuck::cast_slice(&record));
    super::super::stamp::seal(base);

    let mut w = want(host_addr);
    w.words = record;
    w.expect_dev_addr = false;

    let before = NO_ADDRESS.load(Relaxed);
    assert_eq!(owe(base, w, 0), OweOutcome::Owed);
    assert_eq!(
        NO_ADDRESS.load(Relaxed),
        before,
        "CPU-readable placed texture must not increment refused_no_address"
    );
    retire_range(base, base + 32);
}

#[test]
fn storing_the_slot_touches_only_its_own_four_bytes() {
    let _serial = crate::test_serial::lock();
    let mut slot = [0xAAu8; 40];
    let base = (slot.as_mut_ptr() as u64 + 7) & !7;
    let start = (base - slot.as_ptr() as u64) as usize;
    super::super::stamp::seal(base);
    let mark = super::super::stamp::seal_for(base).to_le_bytes();
    store_slot(base, 0x1234_5678);
    let words: &[u8] = &slot[start..start + 32];
    assert_eq!(&words[24..28], &0x1234_5678u32.to_le_bytes());
    assert_eq!(&words[28..32], &mark, "the mark stays");
    assert!(words[..24].iter().all(|b| *b == 0xAA), "no other byte changed");
}

#[test]
fn retiring_a_heap_range_drops_only_slots_in_that_range() {
    let _serial = crate::test_serial::lock();
    let mut w = Wants::new(8);
    let now = Instant::now();
    let mut dropped = vec![];
    w.owe(0x1000_0000, want(1), now, &mut dropped);
    w.owe(0x1000_0020, want(2), now, &mut dropped);
    w.owe(0x2000_0000, want(3), now, &mut dropped);
    assert_eq!(w.queued(), 3);
    w.retire_range(0x1000_0000, 0x1000_0100);
    assert_eq!(w.queued(), 1);
    let (slot, got) = w.take().unwrap();
    assert_eq!(slot, 0x2000_0000);
    assert_eq!(w.finish(0x1000_0000, &want(1), true, now), Finish::Superseded);
    assert_eq!(w.finish(slot, &got, true, now), Finish::Write);
}

#[test]
fn pace_defaults_to_two_workers_on_nvidia_and_reverts_when_disabled() {
    assert!(pace_enabled_with(None));
    assert!(pace_enabled_with(Some("1")));
    assert!(!pace_enabled_with(Some("0")));
    assert_eq!(worker_count_with(16, true, true, None), 2, "NVIDIA default cuts 5->2");
    assert_eq!(worker_count_with(16, false, true, None), 5, "=0 restores (16/3).clamp(3,8)");
    assert_eq!(worker_count_with(16, true, false, None), 5, "non-NVIDIA keeps default");
    assert_eq!(worker_count_with(16, true, true, Some("4")), 4, "explicit override wins");
    assert_eq!(worker_count_with(16, true, true, Some("99")), 8, "explicit clamped to 8");
    assert_eq!(worker_count_with(16, true, true, Some("0")), 2, "0/invalid falls back");
}

#[test]
fn making_addrs_defers_duplicate_addr_until_first_finishes_and_cleans_up_on_supersede_or_retire() {
    let mut w = Wants::new(8);
    let now = Instant::now();
    let mut dropped = vec![];
    // Two distinct descriptor slots want addr 0x1000, one wants addr 0x2000.
    w.owe(0x100, want(0x1000), now, &mut dropped);
    w.owe(0x120, want(0x1000), now, &mut dropped);
    w.owe(0x140, want(0x2000), now, &mut dropped);

    let mut batch = Vec::new();
    w.take_batch_into(&mut batch, 8, now, false, 16, |_, _| true, |_| true);
    let picked: Vec<(u64, u64)> = batch.iter().map(|&(s, w)| (s, w.addr)).collect();
    assert_eq!(picked, [(0x140, 0x2000), (0x120, 0x1000)], "duplicate 0x1000 deferred");
    assert_eq!(w.queued(), 1, "deferred slot 0x100 remains queued");
    assert_eq!(w.making_addrs.len(), 2);

    // Asking for another batch while 0x1000 is Making yields nothing and sets deferred_waiting.
    let mut batch2 = Vec::new();
    w.take_batch_into(&mut batch2, 8, now, false, 16, |_, _| true, |_| true);
    assert!(batch2.is_empty());
    assert!(w.take_wake_deferred(), "finish must wake deferred waiter");

    // Superseding slot 0x120 releases its making_addrs count immediately.
    let (_, old_1000) = batch[1];
    assert_eq!(w.owe(0x120, want(0x3000), now, &mut dropped), Owe::Queued);
    assert_eq!(w.finish(0x120, &old_1000, true, now), Finish::Superseded);
    assert!(!w.making_addrs.contains_key(&0x1000));

    // Slot 0x120 (superseded with 0x3000) is newest, then slot 0x100 (addr 0x1000) is unblocked.
    // Retiring 0x140 clears 0x2000 too.
    w.retire_range(0x140, 0x160);
    assert!(!w.making_addrs.contains_key(&0x2000));
    let (s1, got1) = w.take().expect("0x120 newest");
    assert_eq!((s1, got1.addr), (0x120, 0x3000));
    let (s2, got2) = w.take().expect("0x100 unblocked");
    assert_eq!((s2, got2.addr), (0x100, 0x1000));
    assert_eq!(w.finish(s1, &got1, true, now), Finish::Write);
    assert_eq!(w.finish(s2, &got2, true, now), Finish::Write);
    assert!(w.making_addrs.is_empty());
}

#[test]
fn with_dedup_disabled_allows_concurrent_duplicate_addr() {
    let mut w = Wants::with_dedup(8, false);
    let now = Instant::now();
    let mut dropped = vec![];
    w.owe(0x100, want(0x1000), now, &mut dropped);
    w.owe(0x120, want(0x1000), now, &mut dropped);
    let mut batch = Vec::new();
    w.take_batch_into(&mut batch, 8, now, false, 16, |_, _| true, |_| true);
    assert_eq!(batch.len(), 2, "legacy mode (dedup=false) pops both");
    assert!(w.making_addrs.is_empty());
}

#[test]
fn what_a_bake_waits_for_is_made_before_newer_wants() {
    let _serial = crate::test_serial::lock();
    let mut w = Wants::new(8);
    let now = Instant::now();
    let mut dropped = vec![];
    for i in 1..=4u64 {
        w.owe(i * 32, want(i), now, &mut dropped);
    }
    let bake = [32, 64, 999];
    assert_eq!(w.first(&bake), 2, "999 is owed nothing");
    let (a, wa) = w.take().unwrap();
    let (b, wb) = w.take().unwrap();
    assert_eq!((a, b), (64, 32));
    assert_eq!(w.left(&bake), 2, "being made is not made");
    w.finish(a, &wa, true, now);
    w.finish(b, &wb, false, now);
    assert_eq!(w.left(&bake), 0, "a refused one is not waited for");
    assert_eq!(w.queued(), 2);
    let rest: Vec<u64> = std::iter::from_fn(|| w.take().map(|t| t.0)).collect();
    assert_eq!(rest, [128, 96], "each once");
}
