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
    assert_eq!(sources::settle_stand_ins(&[s], Instant::now() + Duration::from_millis(50)), 0);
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
