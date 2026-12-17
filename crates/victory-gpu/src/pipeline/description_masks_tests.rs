use super::*;

#[test]
fn cb_target_mask_splits_into_one_nibble_per_target() {
    assert_eq!(split(0xffff_ffff), [0xf; 8]);
    assert_eq!(split(0), [0; 8]);
    // Six G-buffer targets, every channel.
    assert_eq!(split(0x00ff_ffff), [0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0, 0]);
    // An overlay that keeps RT0 alpha (the material id): RGB on 0, all on 1..3.
    assert_eq!(split(0x0000_fff7), [0x7, 0xf, 0xf, 0xf, 0, 0, 0, 0]);
    // Target 7's alpha alone is the top bit.
    assert_eq!(split(0x8000_0000), [0, 0, 0, 0, 0, 0, 0, 0x8]);
    // Same bit order as D3D12's `RenderTargetWriteMask` and Vulkan's flags.
    use ash::vk::ColorComponentFlags as C;
    assert_eq!(victory_vulkan::dynamic::color_write_mask(split(0x7)[0]), C::R | C::G | C::B);
    assert_eq!(victory_vulkan::dynamic::color_write_mask(split(0x80)[1]), C::A);
}

#[test]
fn the_switch_is_auto_unless_told_otherwise() {
    assert_eq!(parse_mode(None, None), Mode::Auto);
    assert_eq!(parse_mode(Some("auto"), None), Mode::Auto);
    assert_eq!(parse_mode(Some("0"), None), Mode::Off);
    assert_eq!(parse_mode(Some("off"), Some("44")), Mode::Off, "the new name wins");
    assert_eq!(parse_mode(Some("44"), None), Mode::At(44));
    assert_eq!(parse_mode(Some(" 0x2c "), None), Mode::At(44));
    // A typo or an unaligned position reads nothing rather than a guess.
    assert_eq!(parse_mode(Some("42"), None), Mode::Off);
    assert_eq!(parse_mode(Some("atuo"), None), Mode::Off);
    // The old name only names a position.
    assert_eq!(parse_mode(None, Some("44")), Mode::At(44));
    assert_eq!(parse_mode(None, Some("0")), Mode::Auto);
    assert_eq!(parse_mode(None, Some("42")), Mode::Off);
}

#[test]
fn masks_are_read_at_the_named_word_of_the_block() {
    // A vertex PSO's block: tail_end 0x11c, so 44 bytes before it is word 60.
    let mut words = vec![0u32; 97];
    words[(0x11c - 44) / 4] = 0x0000_fff7;
    assert_eq!(masks_at(&words, 0x11c, 44), Some([0x7, 0xf, 0xf, 0xf, 0, 0, 0, 0]));
    // Past the block or before its start: nothing, never a neighbour's word.
    assert_eq!(masks_at(&words, 0x11c, 0x120), None);
    assert_eq!(masks_at(&words[..10], 0x11c, 44), None);
}

#[test]
fn a_pending_pipeline_takes_its_mask_once_its_layout_is_decided() {
    let _serial = crate::test_serial::lock();
    // A layout no other test decides (tail_end 0x1f0).
    let mut words = vec![0x8000_0000u32; 140];
    words[(0x1f0 - 36) / 4] = 0x00ff_fff7;
    let writes = Writes {
        now: [0xf; 8],
        pending: Some(Box::new(Pending { words: words.into(), tail_end: 0x1f0, pixel: None, resolved: OnceLock::new() })),
    };
    assert_eq!(writes.current(), [0xf; 8], "every channel before the census decides");
    decide(0x200, Some(8)); // another layout: no effect here
    assert_eq!(writes.current(), [0xf; 8]);
    decide(0x1f0, Some(36));
    assert_eq!(writes.current(), [0x7, 0xf, 0xf, 0xf, 0xf, 0xf, 0, 0]);
    // The first answer stands.
    decide(0x1f0, Some(40));
    assert_eq!(decided(0x1f0), Some(36));
    assert_eq!(writes.current(), [0x7, 0xf, 0xf, 0xf, 0xf, 0xf, 0, 0]);
}

#[test]
fn a_stream_s_masks_are_kept_as_they_are() {
    let writes: Writes = [0x7, 0x8, 0xf, 0, 0, 0, 0, 0].into();
    assert_eq!(writes.current(), [0x7, 0x8, 0xf, 0, 0, 0, 0, 0]);
}

#[test]
fn the_report_lists_g_buffer_masks_that_keep_rt0_channels() {
    let mut report = report::Report::default();
    // Six targets, every channel: counted, not listed.
    assert_eq!(report.add(0x00ff_ffff, Some("a")), None);
    // RT0 alpha kept: listed once per (pixel, mask).
    let line = report.add(0x00ff_fff7, Some("01da722b7d53aea2(PS_DeferredTextured_c5fd36bb)")).expect("listed");
    assert!(line.contains("RT0 writes 0x7"), "{line}");
    assert_eq!(report.add(0x00ff_fff7, Some("01da722b7d53aea2(PS_DeferredTextured_c5fd36bb)")), None);
    // A single-target pipeline is not G-buffer-shaped.
    assert_eq!(report.add(0x7, Some("b")), None);
    assert_eq!((report.masks, report.gbuffer), (4, 3));
    let summary = report.summary();
    assert!(summary.contains("RT0 [0x7x2 0xfx1]"), "{summary}");
}

#[test]
fn write_masks_stay_every_channel_without_a_block() {
    let _serial = crate::test_serial::lock();
    let mem = vec![0u8; 64];
    let head: [u8; 32] = mem[..32].try_into().unwrap();
    let blocks = vec![Block { at: 0, len: mem.len(), head, kind: super::super::Kind::Other }];
    let read = |at: usize, out: &mut [u8]| match mem.get(at..at + out.len()) {
        Some(s) => {
            out.copy_from_slice(s);
            true
        }
        None => false,
    };
    let writes = write_masks(&blocks, &read, &[]);
    assert_eq!(writes.current(), [0xf; 8]);
    assert!(writes.pending.is_none());
}

/// A described pipeline over a real `0x4005d808` block (vertex layout,
/// `tail_end` `0x11c`) under the default mode: kept while the census has not
/// decided, the mask once it has, every channel and nothing kept once the
/// census gave up on the layout.
#[test]
fn write_masks_follow_the_census_in_auto_mode() {
    let _serial = crate::test_serial::lock();
    // The switch is read once per process; nextest gives every test its own.
    if std::env::var_os("VICTORY_TARGET_MASK").is_some() || std::env::var_os("VICTORY_NATIVE_WRITE_MASK").is_some() {
        return;
    }
    let block = |tail_end: u16, target: u32| {
        let mut mem = vec![0u8; 388];
        mem[0..4].copy_from_slice(&0x4005_d808u32.to_le_bytes());
        mem[40..42].copy_from_slice(&tail_end.to_le_bytes());
        let at = usize::from(tail_end) - 44;
        mem[at..at + 4].copy_from_slice(&target.to_le_bytes());
        mem
    };
    let pixel = crate::pipeline::archived_shader("pixel", b"a pixel program's bytes");
    let masks_of = |mem: &[u8]| {
        let head: [u8; 32] = mem[..32].try_into().unwrap();
        let blocks = vec![Block { at: 0, len: mem.len(), head, kind: super::super::Kind::Key }];
        let read = |at: usize, out: &mut [u8]| match mem.get(at..at + out.len()) {
            Some(s) => {
                out.copy_from_slice(s);
                true
            }
            None => false,
        };
        assert!(state_words(&blocks, &read).is_some());
        write_masks(&blocks, &read, std::slice::from_ref(&pixel))
    };
    let undecided = masks_of(&block(0x120, 0x00ff_fff7));
    assert!(undecided.pending.is_some(), "kept until the census decides");
    assert_eq!(undecided.current(), [0xf; 8]);
    decide(0x120, Some(44));
    assert_eq!(undecided.current(), [0x7, 0xf, 0xf, 0xf, 0xf, 0xf, 0, 0], "resolved at its next bind");
    let decided_now = masks_of(&block(0x120, 0x0000_00ff));
    assert!(decided_now.pending.is_none());
    assert_eq!(decided_now.current(), [0xf, 0xf, 0, 0, 0, 0, 0, 0]);
    // A layout the census gave up on: every channel, no block kept.
    decide(0x118, None);
    let given_up = masks_of(&block(0x118, 0x0000_00f7));
    assert!(given_up.pending.is_none());
    assert_eq!(given_up.current(), [0xf; 8]);
}

#[test]
fn the_title_s_two_layouts_need_no_census() {
    assert_eq!(verdict(0x11c), Some(Some(164)));
    assert_eq!(verdict(0x170), Some(Some(164)));
    assert_eq!(verdict(0x1234), None);
}

#[test]
fn a_channel_is_written_when_both_masks_enable_it() {
    let mut words = vec![0u32; 0x170 / 4];
    let at = |end: usize| (end - TARGET_MASK) / 4;
    assert_eq!(written(0xf, &words, 0x11c), 0, "made without a colour target");
    words[at(0x170)] = 0x8f_3717;
    let decal = written(0x00ff_ffff, &words, 0x170);
    assert_eq!(split(decal), [0x7, 0x1, 0x7, 0x3, 0xf, 0x8, 0, 0], "a decal keeps the material id in rt0's alpha");
    assert_eq!(decided_word(&words, 0x170), Some(0), "nothing exported, nothing written");
    assert_eq!(written(0xf, &words, 0x118), 0xf, "a layout nobody has read is left alone");
}
