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
fn the_switch_names_a_word_before_tail_end_or_nothing() {
    assert_eq!(parse_from_end(None), None);
    assert_eq!(parse_from_end(Some("0")), None);
    assert_eq!(parse_from_end(Some("off")), None);
    assert_eq!(parse_from_end(Some("42")), None, "not word-aligned");
    assert_eq!(parse_from_end(Some("44")), Some(44));
    assert_eq!(parse_from_end(Some(" 0x2c ")), Some(44));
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
fn write_masks_stay_off_without_the_switch() {
    let _serial = crate::test_serial::lock();
    // The switch is read once per process; nextest gives every test its own.
    if std::env::var_os("VICTORY_NATIVE_WRITE_MASK").is_some() {
        return;
    }
    let mut mem = vec![0u8; 388];
    mem[0..4].copy_from_slice(&0x4005_d808u32.to_le_bytes());
    mem[40..42].copy_from_slice(&0x011cu16.to_le_bytes());
    let head: [u8; 32] = mem[..32].try_into().unwrap();
    let blocks = vec![Block { at: 0, len: mem.len(), head, kind: super::super::Kind::Key }];
    let read = |at: usize, out: &mut [u8]| match mem.get(at..at + out.len()) {
        Some(s) => {
            out.copy_from_slice(s);
            true
        }
        None => false,
    };
    assert!(state_words(&blocks, &read).is_some_and(|(w, end)| w.len() == 97 && end == 0x11c));
    assert_eq!(write_masks(&blocks, &read), None);
}

#[test]
fn the_census_finds_the_shader_mask_and_shows_its_neighbours() {
    let mut census = Census::default();
    // Two layouts that agree on where the shader mask sits relative to
    // tail_end (vertex 0x11c, mesh 0x170) and differ in absolute offset.
    for (tail_end, len, target) in [(0x11c, 97, 0x00ff_ffffu32), (0x170, 120, 0x00ff_fff7), (0x11c, 97, 0x00ff_fff7)] {
        let mut words = vec![0x8000_0000u32; len];
        words[(tail_end - 40) / 4] = 0x00ff_ffff; // CB_SHADER_MASK
        words[(tail_end - 44) / 4] = target; // CB_TARGET_MASK
        census.add(&words, tail_end, 0x00ff_ffff);
    }
    let best = census.best();
    assert_eq!(best[0], (40, 3), "{best:?}");
    let summary = census.summary().join("\n");
    assert!(summary.contains("tail_end - [40:3/3"), "{summary}");
    assert!(summary.contains("tail_end - 44 holds 0xfffff7x2 0xffffffx1"), "{summary}");
}

#[test]
fn a_pixel_program_s_exports_give_its_shader_mask() {
    assert_eq!(shader_mask(b"not a container"), None);
}

/// The title's own G-buffer program (`PS_DeferredTextured_c5fd36bb`,
/// `01da722b7d53aea2`, drawn over mesh `e78e530c`) exports `mrt0..mrt5`, so its
/// shader mask is six full nibbles. Skipped where the archive is not installed.
#[test]
fn the_g_buffer_program_s_shader_mask_is_six_targets() {
    let path = std::env::var_os("VICTORY_SHADERS_RPF")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf".into());
    let Ok(file) = std::fs::File::open(&path) else { return };
    // SAFETY: a read-only title asset nothing writes during the test.
    let Ok(map) = (unsafe { memmap2::Mmap::map(&file) }) else { return };
    let record = victory_game::sgd5::record_at(&map, 0x885_d653).expect("PS_DeferredTextured_c5fd36bb at its record");
    let container = record.unpack().expect("the record unpacks");
    assert_eq!(victory_core::hash::hash(&container).to_hex()[..16].to_owned(), "01da722b7d53aea2");
    assert_eq!(shader_mask(&container), Some(0x00ff_ffff));
}
