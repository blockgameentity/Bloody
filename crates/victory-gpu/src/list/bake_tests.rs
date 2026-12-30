use super::*;

#[test]
fn the_bakes_are_known_by_name() {
    for n in ["PS_BakeDecorations_0000", "MSNC_VS_BakeDecorations", "PS_DecorationBlend_1010", "texturecompression:CS_CompressBC7Mip0"] {
        assert!(named(n), "{n}");
    }
    assert!(!named("PS_DeferredPedTexturedNC") && !named("postfx_splines:CS_BakeLUT_2DBezier_2Segment_LinearShaper"));
}

#[test]
fn the_switch_has_a_default_and_a_cap() {
    assert_eq!(parse(None), Duration::from_millis(DEFAULT_MS));
    assert_eq!(parse(Some("junk")), Duration::from_millis(DEFAULT_MS));
    assert_eq!(parse(Some(" 0 ")), Duration::ZERO);
    assert_eq!(parse(Some("99999")), Duration::from_millis(MOST_MS));
}

#[test]
fn a_list_is_a_bake_until_its_reset_and_only_the_bakes_draws_are_kept() {
    let _serial = crate::test_serial::lock();
    let (list, other) = (0x51_0000usize as This, 0x52_0000usize as This);
    let kept = |l: This| LISTS.lock().as_ref().and_then(|m| m.get(&(l as usize)).map(Vec::len));
    bound(other, false, None);
    work(other, false);
    assert_eq!(kept(other), None);
    bound(list, false, Some("PS_BakeDecorations_0000"));
    work(list, false);
    work(list, true);
    assert_eq!(kept(list), Some(1), "the dispatch is not the bake's");
    bound(list, false, None);
    work(list, false);
    assert_eq!(kept(list), Some(1), "another program is bound: the list still holds the bake");
    forget(list);
    assert_eq!(kept(list), None);
}

#[test]
fn numbers_in_a_constant_buffer_name_heap_slots() {
    let heap = (0x1000_0000, 1000, 32);
    assert_eq!(sources::named_slots(&[70, 3, 0x3f80_0000, 999, 70, 1000], heap), [0x1000_0000 + 999 * 32, 0x1000_0000 + 70 * 32]);
}

#[test]
fn a_wait_ends_when_ready_or_at_the_limit() {
    let mut asked = 0;
    assert!(until(Instant::now() + Duration::from_secs(20), || {
        asked += 1;
        asked == 3
    }));
    let began = Instant::now();
    assert!(!until(began + Duration::from_millis(5), || false));
    assert!(began.elapsed() >= Duration::from_millis(5));
    assert!(until(began, || true), "asked once even without time");
}

#[test]
fn a_source_that_came_or_changed_after_the_bake_is_named() {
    let w = [VIEW_TAG, 5, 1];
    let s = |shown, hash| Source { slot: 0, key: 0, placed: true, words: w, program: "PS_BakeDecorations_0000", shown, at: 0, len: None, hash };
    assert_eq!(verdict(&s(false, Some(1)), Some((w, 9)), Some(1)), (true, false));
    assert_eq!(verdict(&s(true, Some(1)), Some((w, 9)), Some(2)), (false, true));
    assert_eq!(verdict(&s(true, Some(1)), Some((w, 9)), Some(1)), (false, false));
    assert_eq!(verdict(&s(false, Some(1)), Some((w, 0)), Some(1)), (false, false), "never made: no image is wanted");
    assert_eq!(verdict(&s(false, Some(1)), Some(([VIEW_TAG, 6, 1], 9)), Some(2)), (false, false), "the slot was reused");
    assert_eq!(verdict(&s(false, None), None, None), (false, false));
}

#[test]
fn pick_compress_matches_destination_bc_family() {
    let w = |program| Work { program, roots: SmallVec::new(), constants: Vec::new() };
    let works = [
        w("MSNC_VS_BakeDecorations"),
        w("texturecompression:CS_CompressBC3Mip0"),
        w("texturecompression:CS_CompressBC1Mip0"),
        w("texturecompression:CS_CompressBC7Mip0"),
    ];
    assert_eq!(pick_compress(&works, ash::vk::Format::BC1_RGBA_SRGB_BLOCK.as_raw()).map(|x| x.program), Some("texturecompression:CS_CompressBC1Mip0"));
    assert_eq!(pick_compress(&works, ash::vk::Format::BC3_SRGB_BLOCK.as_raw()).map(|x| x.program), Some("texturecompression:CS_CompressBC3Mip0"));
    assert_eq!(pick_compress(&works, ash::vk::Format::BC7_SRGB_BLOCK.as_raw()).map(|x| x.program), Some("texturecompression:CS_CompressBC7Mip0"));
    assert_eq!(pick_compress(&works, ash::vk::Format::BC5_UNORM_BLOCK.as_raw()).map(|x| x.program), Some("texturecompression:CS_CompressBC7Mip0"));
    assert_eq!(pick_compress(&works[..1], ash::vk::Format::BC1_RGBA_UNORM_BLOCK.as_raw()).map(|x| x.program), None);
}

#[test]
fn memory_hash_respects_texture_span() {
    let mut mem = vec![1u8; 64 << 10];
    let at = mem.as_ptr() as u64;
    let h_small = memory_hash(at, Some(4 << 10)).expect("small hash");
    let h_full = memory_hash(at, None).expect("full hash");

    // Mutate an adjacent allocation at +16 KiB: small texture hash must not change.
    mem[16 << 10] = 0xEE;
    assert_eq!(memory_hash(at, Some(4 << 10)), Some(h_small));
    assert_ne!(memory_hash(at, None), Some(h_full));

    // Mutate inside the small texture's own span: hash must change.
    mem[2 << 10] = 0xAA;
    assert_ne!(memory_hash(at, Some(4 << 10)), Some(h_small));
}

#[test]
fn check_deduplicates_rewritten_warnings_per_key_in_one_submission() {
    let _serial = crate::test_serial::lock();
    let mut slot_a = [VIEW_TAG, 1, 1, 0, 0, 0, 7, 0];
    let mut slot_b = [VIEW_TAG, 1, 1, 0, 0, 0, 8, 0];
    let mut tex = vec![3u8; 4 << 10];
    let at = tex.as_ptr() as u64;
    let hash = memory_hash(at, Some(4 << 10));
    tex[0] = 9;
    let mk = |slot: &mut [u32; 8]| Source {
        slot: slot.as_ptr() as u64,
        key: 0xDEAD_BEEF,
        placed: true,
        words: [VIEW_TAG, 1, 1],
        program: "texturecompression:CS_CompressBC3Mip0",
        shown: true,
        at,
        len: Some(4 << 10),
        hash,
    };
    let s1 = mk(&mut slot_a);
    let s2 = mk(&mut slot_b);
    let before = tally::source_rewritten.load(Relaxed);
    let mut seen = rustc_hash::FxHashSet::default();
    check(&s1, 100, &mut seen);
    check(&s2, 100, &mut seen);
    assert_eq!(tally::source_rewritten.load(Relaxed), before + 1);
}

#[test]
fn decoration_blend_source_change_tracks_rewrite_and_caps_repeating_warnings() {
    let _serial = crate::test_serial::lock();
    let slot = [VIEW_TAG, 7, 1, 0, 0, 0, 11, 0];
    let mut tex = vec![5u8; 4 << 10];
    let at = tex.as_ptr() as u64;
    let hash_before = memory_hash(at, Some(4 << 10));
    tex[128] ^= 0xFF;
    let s = Source {
        slot: slot.as_ptr() as u64,
        key: 0x730a_6f00_00usize,
        placed: true,
        words: [VIEW_TAG, 7, 1],
        program: "PS_DecorationBlend_1010",
        shown: true,
        at,
        len: Some(4 << 10),
        hash: hash_before,
    };
    assert_eq!(verdict(&s, look(s.slot), memory_hash(s.at, s.len)), (false, true));
    // Once the descriptor slot is reused for another view, the old source no longer reports rewritten.
    let reused_slot = [VIEW_TAG, 8, 1, 0, 0, 0, 11, 0];
    assert_eq!(verdict(&s, look(reused_slot.as_ptr() as u64), memory_hash(s.at, s.len)), (false, false));

    let before = tally::source_rewritten.load(Relaxed);
    let mut seen = rustc_hash::FxHashSet::default();
    check(&s, 11083, &mut seen);
    assert_eq!(tally::source_rewritten.load(Relaxed), before + 1);

    let mut counts = FxHashMap::default();
    for _ in 0..LOGGED_PER_KEY {
        assert!(allow_warn(&mut counts, 1, s.key, LOGGED_PER_KEY));
    }
    assert!(!allow_warn(&mut counts, 1, s.key, LOGGED_PER_KEY), "repeating dynamic key stops exhausting log budget");
    assert!(allow_warn(&mut counts, 1, 0x730a_7000_00usize, LOGGED_PER_KEY), "other source keys still log");
    assert!(allow_warn(&mut counts, 0, s.key, LOGGED_PER_KEY), "late warnings have their own cap");
}

#[test]
fn settle_stand_ins_skips_slots_that_already_hold_a_texture() {
    let slot = [VIEW_TAG, 5, 1, 0, 0, 0, 42, 0];
    let s = Source {
        slot: slot.as_ptr() as u64,
        key: 0x1234_5678,
        placed: true,
        words: [VIEW_TAG, 5, 1],
        program: "texturecompression:CS_CompressBC3Mip0",
        shown: false,
        at: 0,
        len: None,
        hash: None,
    };
    assert_eq!(sources::settle_stand_ins(&[s], Instant::now() + Duration::from_millis(50)), (0, true));
}

#[test]
fn read_words_prefix_shrinks_down_to_floor() {
    let mut tried = Vec::new();
    let got = sources::read_words_prefix_with(2048, 32, |len| {
        tried.push(len);
        if len <= 128 { vec![1, 2, 3, 4] } else { Vec::new() }
    });
    assert_eq!(got, vec![1, 2, 3, 4]);
    assert_eq!(tried, vec![2048, 512, 128]);

    let mut floor_tried = Vec::new();
    let empty = sources::read_words_prefix_with(512, 256, |len| {
        floor_tried.push(len);
        Vec::new()
    });
    assert!(empty.is_empty());
    assert_eq!(floor_tried, vec![512, 256]);
}

#[test]
fn restamp_slots_retries_contended_slots_and_only_waits_for_owed() {
    use crate::list::stamp::Stamp;
    let w = [VIEW_TAG, 1, 1];
    let slots = [(10, w), (20, w), (30, w), (40, w)];
    let mut attempts = [0u32; 4];
    let mut waited = Vec::new();
    let (count, done) = sources::restamp_slots_with(
        &slots,
        Instant::now() + Duration::from_millis(200),
        |slot, _| {
            let idx = (slot / 10 - 1) as usize;
            attempts[idx] += 1;
            match slot {
                10 => Stamp::Nothing,
                20 => Stamp::Done,
                30 => {
                    if attempts[idx] < 3 {
                        Stamp::Retry
                    } else {
                        Stamp::Owed
                    }
                }
                40 => Stamp::Owed,
                _ => unreachable!(),
            }
        },
        |owed, _| {
            waited.extend_from_slice(owed);
            true
        },
    );
    assert!(done);
    assert_eq!(count, 3, "Nothing is not counted; Done and both Owed are");
    assert_eq!(attempts, [1, 1, 3, 1], "only Retry slot 30 is stamped repeatedly");
    waited.sort_unstable();
    assert_eq!(waited, vec![30, 40], "only Owed slots are passed to tex_lazy::first");
}

#[test]
fn restamp_slots_reports_incomplete_on_deadline() {
    use crate::list::stamp::Stamp;
    let w = [VIEW_TAG, 2, 1];
    let (count, done) = sources::restamp_slots_with(
        &[(100, w)],
        Instant::now() + Duration::from_millis(5),
        |_, _| Stamp::Retry,
        |_, _| true,
    );
    assert!(!done);
    assert_eq!(count, 0, "unfinished Retry must not count as restamped");

    let (owed_count, owed_done) = sources::restamp_slots_with(
        &[(200, w)],
        Instant::now() + Duration::from_millis(50),
        |_, _| Stamp::Owed,
        |_, _| false,
    );
    assert!(!owed_done);
    assert_eq!(owed_count, 1);
}

#[test]
fn root_table_slot_limit_matches_bake_late() {
    assert_eq!(SLOTS, 64);
}

#[test]
fn a_submission_waits_for_a_texture_another_thread_is_making() {
    let _serial = crate::test_serial::lock();
    let (key, list) = (0x53_0000usize, 0x54_0000usize as This);
    let (held, is_held) = std::sync::mpsc::channel();
    let maker = std::thread::spawn(move || {
        let _claim = crate::target::prep::test_claim(key);
        held.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        Instant::now()
    });
    is_held.recv().unwrap();
    bound(list, false, Some("PS_DecorationBlend_0000"));
    before_submit(&[list]);
    let went_on = Instant::now();
    assert!(went_on >= maker.join().unwrap(), "the image was still being made");
    forget(list);
    before_submit(&[list]);
}

#[test]
fn wake_before_wait_step_returns_immediately_without_sleeping() {
    let seen = WAKE_GEN.load(Acquire);
    wake();
    let began = Instant::now();
    wait_step(seen, began + Duration::from_secs(2));
    assert!(began.elapsed() < Duration::from_millis(5), "stale gen must return immediately: {:?}", began.elapsed());
}

#[test]
fn wake_notifies_until_without_waiting_for_poll_timeout() {
    use std::sync::{Arc, atomic::AtomicBool};
    let ready = Arc::new(AtomicBool::new(false));
    let signal_ns = Arc::new(AtomicU64::new(0));
    let epoch = Instant::now();
    let ready_w = Arc::clone(&ready);
    let signal_w = Arc::clone(&signal_ns);
    let notifier = std::thread::spawn(move || {
        // Long enough for the waiter to park on WAKE_CV past the short spin phase.
        std::thread::sleep(Duration::from_millis(5));
        signal_w.store(epoch.elapsed().as_nanos() as u64, Release);
        ready_w.store(true, Release);
        wake();
    });
    let ok = until(Instant::now() + Duration::from_secs(2), || ready.load(Acquire));
    let woke_ns = epoch.elapsed().as_nanos() as u64;
    notifier.join().unwrap();
    assert!(ok);
    let sig = signal_ns.load(Acquire);
    let latency = Duration::from_nanos(woke_ns.saturating_sub(sig));
    assert!(latency < Duration::from_millis(2), "condvar wake latency too high: {latency:?}");
}
