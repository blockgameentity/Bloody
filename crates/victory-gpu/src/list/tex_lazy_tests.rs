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
