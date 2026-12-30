use super::*;

fn image(format: ash::vk::Format, size: (u32, u32), mips: u32) -> Shown {
    Shown { image: 1, format: format.as_raw(), size, mips, from_memory: false, slots: 0 }
}

#[test]
fn every_level_of_a_baked_texture_is_read_inside_its_piece() {
    use ash::vk::Format as F;
    let bc7 = image(F::BC7_UNORM_BLOCK, (256, 128), 9);
    assert_eq!(part(&bc7, 0), Some(((96, 32), (64, 64), (0, 0), 4096, 16)));
    assert_eq!(part(&bc7, 7), Some(((0, 0), (2, 1), (0, 0), 16, 16)), "a level smaller than a block is taken whole");
    assert_eq!(part(&bc7, 9), None);
    assert_eq!(part(&image(F::R8G8B8A8_UNORM, (512, 512), 1), 0), Some(((0, 0), (512, 512), (16, 16), 1024, 4)));
    assert_eq!(part(&image(F::R32G32B32A32_SFLOAT, (64, 64), 1), 0).map(|p| p.3), Some(4096));
    assert_eq!(part(&image(F::D32_SFLOAT, (64, 64), 1), 0), None);
}

#[test]
fn black_and_flat_and_missing_reads_are_told_from_a_picture() {
    assert_eq!(judge(&[0; 256], 16).0, Held::Zero);
    assert_eq!(judge(&[UNREAD; 256], 16).0, Held::Unread);
    assert_eq!(judge(&[7; 256], 16), (Held::Flat, vec![7; 16]));
    assert_eq!(judge(&[7; 16], 16).0, Held::Picture, "one block says nothing");
    let picture: Vec<u8> = (0..=255).collect();
    assert_eq!(judge(&picture, 16).0, Held::Picture);
}

#[test]
fn an_image_over_a_baked_textures_memory_is_named_until_the_texture_is_released() {
    let b = Baked { key: 5, memory: (0x1000, 0x3000), image: 1, program: "", frame: 7, copied: Instant::now(), looks: 0, levels: 1 };
    let all = [b];
    assert_eq!(covered(&all, 0x2000, 0x9000), Some((5, (0x1000, 0x3000), 7)));
    assert_eq!(covered(&all, 0x3000, 0x9000), None);
}

#[test]
fn a_copy_into_an_atlas_cell_is_read_inside_that_cell() {
    use ash::vk::Format as F;
    let atlas = image(F::BC1_RGBA_UNORM_BLOCK, (5808, 5808), 1);
    assert_eq!(part_in(&atlas, 0, Some((1320, 2640, 1320, 1320))), Some(((1948, 3268), (64, 64), (0, 0), 2048, 8)));
    assert_eq!(part_in(&atlas, 0, Some((40, 80, 16, 12))), Some(((40, 80), (16, 12), (0, 0), 96, 8)));
    assert_eq!(part_in(&atlas, 0, Some((5804, 5804, 64, 64))), Some(((5804, 5804), (4, 4), (0, 0), 8, 8)));
}

#[test]
fn another_image_at_the_same_memory_is_not_counted_as_replaced() {
    use ash::vk::Format as F;
    let now = Shown { image: 10, format: F::BC3_SRGB_BLOCK.as_raw(), size: (256, 256), mips: 9, from_memory: true, slots: 10 };
    let other_shape = Shown { image: 20, format: F::BC1_RGBA_SRGB_BLOCK.as_raw(), size: (128, 128), mips: 6, from_memory: true, slots: 2 };
    let same_shape = Shown { image: 21, format: F::BC3_SRGB_BLOCK.as_raw(), size: (256, 256), mips: 7, from_memory: true, slots: 2 };
    assert_eq!(classify_later(10, Some(now), Some(now)), LaterState::Same);
    assert_eq!(classify_later(10, Some(now), None), LaterState::Same);
    assert_eq!(classify_later(10, Some(now), Some(other_shape)), LaterState::MemOther { same_shape: false });
    assert_eq!(classify_later(10, Some(now), Some(same_shape)), LaterState::MemOther { same_shape: true });
    assert_eq!(classify_later(10, None, None), LaterState::Replaced);
    assert_eq!(classify_later(10, Some(other_shape), Some(now)), LaterState::Replaced);
}

#[test]
fn one_noisy_texture_cannot_exhaust_the_log_cap_for_others() {
    let mut map = FxHashMap::default();
    let atlas = ("copy", 0x100usize, Held::Zero as u8);
    let ped = ("copy", 0x200usize, Held::Zero as u8);
    assert!(allow_log(&mut map, atlas, 2));
    assert!(allow_log(&mut map, atlas, 2));
    assert!(!allow_log(&mut map, atlas, 2));
    assert!(allow_log(&mut map, ped, 2));
}

#[test]
fn target_level_matches_copied_rect_and_skips_unrelated_textures() {
    use ash::vk::Format as F;
    let rt = image(F::R8G8B8A8_SRGB, (2048, 2048), 12);
    let atlas_src = image(F::R8G8B8A8_UNORM, (1320, 1320), 1);
    let helper_uav = image(F::R32G32B32A32_SFLOAT, (2, 2), 1);
    assert_eq!(target_level(&rt, (256, 256), (0, 0, 256, 256)), Some(3));
    assert_eq!(target_level(&rt, (2048, 2048), (0, 0, 2048, 2048)), Some(0));
    assert_eq!(target_level(&atlas_src, (5808, 5808), (1320, 2640, 1320, 1320)), Some(0));
    assert_eq!(target_level(&helper_uav, (2048, 2048), (0, 0, 2048, 2048)), None);
    assert_eq!(target_level(&helper_uav, (256, 256), (0, 0, 256, 256)), None);
}

#[test]
fn later_suppresses_only_unchanged_non_picture_repeats() {
    assert!(later_is_repeat(Some(Held::Zero), Held::Zero));
    assert!(later_is_repeat(Some(Held::Flat), Held::Flat));
    assert!(!later_is_repeat(Some(Held::Picture), Held::Zero));
    assert!(!later_is_repeat(Some(Held::Picture), Held::Flat));
    assert!(!later_is_repeat(Some(Held::Flat), Held::Zero));
    assert!(!later_is_repeat(None, Held::Zero));
    assert!(!later_is_repeat(None, Held::Flat));
}

#[test]
fn copied_levels_filter_respects_bitmask() {
    assert_eq!(copied_levels(9, 0b1_0001_0101).collect::<Vec<_>>(), vec![0, 2, 4, 8]);
    assert_eq!(copied_levels(9, 1).collect::<Vec<_>>(), vec![0]);
    assert_eq!(copied_levels(9, 0).collect::<Vec<_>>(), Vec::<u32>::new());
}

#[test]
fn pair_source_runs_without_tex_prep_smooth_gate() {
    use ash::vk::Format as F;
    let rt = image(F::R8G8B8A8_SRGB, (2048, 2048), 12);
    let helper = image(F::R32G32B32A32_SFLOAT, (2, 2), 1);
    let got = pair::source(0, (0, 0, 256, 256), (256, 256), [(1, rt), (2, helper)].into_iter());
    assert_eq!(got.map(|(k, _, lvl)| (k, lvl)), Some((1, 3)));
    // Duplicate entries for the same target key still pair cleanly.
    let dup = pair::source(0, (0, 0, 256, 256), (256, 256), [(1, rt), (1, rt)].into_iter());
    assert_eq!(dup.map(|(k, _, lvl)| (k, lvl)), Some((1, 3)));
    // Level 1 full-mip copy pairs against the matching half-resolution target mip.
    let mip1 = pair::source(1, (0, 0, 128, 128), (256, 256), [(1, rt)].into_iter());
    assert_eq!(mip1.map(|(k, _, lvl)| (k, lvl)), Some((1, 4)));
}

#[test]
fn bc1_bc3_bc7_mip_levels_read_exact_center_crops_and_tail_blocks() {
    use ash::vk::Format as F;
    // BC3 256x256 (16 B/block, 9 mips): mip 0/1 center 64x64, mip 2 whole 64x64, mip 7/8 single tail block.
    let bc3 = image(F::BC3_SRGB_BLOCK, (256, 256), 9);
    assert_eq!(part_in(&bc3, 0, Some((0, 0, 256, 256))), Some(((96, 96), (64, 64), (0, 0), 4096, 16)));
    assert_eq!(part_in(&bc3, 1, Some((0, 0, 128, 128))), Some(((32, 32), (64, 64), (0, 0), 4096, 16)));
    assert_eq!(part_in(&bc3, 2, Some((0, 0, 64, 64))), Some(((0, 0), (64, 64), (0, 0), 4096, 16)));
    assert_eq!(part_in(&bc3, 6, Some((0, 0, 4, 4))), Some(((0, 0), (4, 4), (0, 0), 16, 16)));
    assert_eq!(part_in(&bc3, 7, Some((0, 0, 2, 2))), Some(((0, 0), (2, 2), (0, 0), 16, 16)));
    assert_eq!(part_in(&bc3, 8, Some((0, 0, 1, 1))), Some(((0, 0), (1, 1), (0, 0), 16, 16)));

    // BC1 256x256 (8 B/block, 9 mips): mip 0..8 fit inside PIECE, mip 8 is 1 block = 8 bytes.
    let bc1 = image(F::BC1_RGBA_SRGB_BLOCK, (256, 256), 9);
    assert_eq!(part_in(&bc1, 0, Some((0, 0, 256, 256))), Some(((96, 96), (64, 64), (0, 0), 2048, 8)));
    assert_eq!(part_in(&bc1, 1, Some((0, 0, 128, 128))), Some(((32, 32), (64, 64), (0, 0), 2048, 8)));
    assert_eq!(part_in(&bc1, 8, Some((0, 0, 1, 1))), Some(((0, 0), (1, 1), (0, 0), 8, 8)));

    // BC7 256x256 (16 B/block, 9 mips) and BC3 1024x1024 (11 mips) mip 1 full-mip pairing.
    let bc7 = image(F::BC7_SRGB_BLOCK, (256, 256), 9);
    let rt = image(F::R8G8B8A8_SRGB, (2048, 2048), 12);
    assert_eq!(part_in(&bc7, 1, Some((0, 0, 128, 128))), Some(((32, 32), (64, 64), (0, 0), 4096, 16)));
    assert_eq!(pair::source(1, (0, 0, 128, 128), bc7.size, [(9, rt)].into_iter()).map(|(k, _, l)| (k, l)), Some((9, 4)));

    let bc3_1k = image(F::BC3_SRGB_BLOCK, (1024, 1024), 11);
    assert_eq!(part_in(&bc3_1k, 1, Some((0, 0, 512, 512))), Some(((224, 224), (64, 64), (0, 0), 4096, 16)));
    assert_eq!(pair::source(1, (0, 0, 512, 512), bc3_1k.size, [(9, rt)].into_iter()).map(|(k, _, l)| (k, l)), Some((9, 2)));
}

#[test]
fn release_keeps_copy_baselines_for_in_flight_later_reads() {
    let mut seen = FxHashMap::default();
    let old_img = 100u64;
    let done_img = 101u64;
    let other_key = 0x200usize;
    seen.insert((0x100, old_img, 0), Held::Zero);
    seen.insert((0x100, old_img, 1), Held::Zero);
    seen.insert((0x100, done_img, 0), Held::Flat);
    seen.insert((other_key, done_img, 0), Held::Zero);

    let in_flight: FxHashSet<u64> = [old_img].into_iter().collect();
    retain_seen_copy(&mut seen, 0x100, &in_flight);

    assert_eq!(seen.get(&(0x100, old_img, 0)), Some(&Held::Zero), "in-flight image kept for pending later read");
    assert_eq!(seen.get(&(0x100, old_img, 1)), Some(&Held::Zero));
    assert_eq!(seen.get(&(0x100, done_img, 0)), None, "idle released image dropped");
    assert_eq!(seen.get(&(other_key, done_img, 0)), Some(&Held::Zero), "other resource untouched");
}

#[test]
fn cross_family_compress_programs_do_not_match_unrelated_bc_formats() {
    use ash::vk::Format as F;
    // Exact Wave 10 ab-safe mismatches: BC3_UNORM (137) under CS_CompressBC7Mip0,
    // BC1_UNORM (133) under CS_CompressBC3Mip0, and BC7_SRGB (146) under CS_CompressBC3Mip0.
    assert!(!pair::program_matches_format("texturecompression:CS_CompressBC7Mip0", F::BC3_UNORM_BLOCK.as_raw()));
    assert!(!pair::program_matches_format("texturecompression:CS_CompressBC3Mip0", F::BC1_RGBA_UNORM_BLOCK.as_raw()));
    assert!(!pair::program_matches_format("texturecompression:CS_CompressBC3Mip0", F::BC7_SRGB_BLOCK.as_raw()));
    assert!(!pair::program_matches_format("MSNC_VS_BakeDecorations", F::BC3_SRGB_BLOCK.as_raw()));
    // Matching BC families pass.
    assert!(pair::program_matches_format("texturecompression:CS_CompressBC3Mip0", F::BC3_SRGB_BLOCK.as_raw()));
    assert!(pair::program_matches_format("texturecompression:CS_CompressBC3Mip0", F::BC3_UNORM_BLOCK.as_raw()));
    assert!(pair::program_matches_format("texturecompression:CS_CompressBC1Mip0", F::BC1_RGBA_UNORM_BLOCK.as_raw()));
    assert!(pair::program_matches_format("texturecompression:CS_CompressBC7Mip0", F::BC7_SRGB_BLOCK.as_raw()));
    assert_eq!(pair::unmatched_label(F::BC1_RGBA_UNORM_BLOCK.as_raw()), "a copy of a baked texture (unmatched BC1)");
    assert_eq!(pair::unmatched_label(F::BC3_UNORM_BLOCK.as_raw()), "a copy of a baked texture (unmatched BC3)");
}

#[test]
fn colorspace_filter_prevents_srgb_and_unorm_cross_pairing() {
    use ash::vk::Format as F;
    assert!(pair::colorspace_matches(F::BC3_SRGB_BLOCK.as_raw(), F::R8G8B8A8_SRGB.as_raw()));
    assert!(pair::colorspace_matches(F::BC7_SRGB_BLOCK.as_raw(), F::R8G8B8A8_SRGB.as_raw()));
    assert!(pair::colorspace_matches(F::BC3_UNORM_BLOCK.as_raw(), F::R8G8B8A8_UNORM.as_raw()));
    assert!(pair::colorspace_matches(F::BC1_RGBA_UNORM_BLOCK.as_raw(), F::R8G8B8A8_UNORM.as_raw()));
    assert!(pair::colorspace_matches(F::BC4_UNORM_BLOCK.as_raw(), F::R8G8B8A8_UNORM.as_raw()));
    // Wave 8-10 false-positive pairs: UNORM normal/mask vs SRGB albedo target (43).
    assert!(!pair::colorspace_matches(F::BC3_UNORM_BLOCK.as_raw(), F::R8G8B8A8_SRGB.as_raw()));
    assert!(!pair::colorspace_matches(F::BC1_RGBA_UNORM_BLOCK.as_raw(), F::R8G8B8A8_SRGB.as_raw()));
    assert!(!pair::colorspace_matches(F::BC3_SRGB_BLOCK.as_raw(), F::R8G8B8A8_UNORM.as_raw()));
    assert!(!pair::colorspace_matches(F::BC5_UNORM_BLOCK.as_raw(), F::R8G8B8A8_SRGB.as_raw()));
}

#[test]
fn pair_allocation_requires_two_free_ring_slots() {
    assert!(!can_pair_slots(0, true));
    assert!(!can_pair_slots(1, true));
    assert!(can_pair_slots(2, true));
    assert!(!can_pair_slots(2, false));
}

#[test]
fn resolve_attribution_drops_mismatched_bc_family_and_colorspace_targets() {
    use ash::vk::Format as F;
    let srgb_rt = image(F::R8G8B8A8_SRGB, (2048, 2048), 12);
    let unorm_rt = image(F::R8G8B8A8_UNORM, (2048, 2048), 12);
    let look = |k: usize| match k {
        1 => Some(srgb_rt),
        2 => Some(unorm_rt),
        _ => None,
    };

    // Matching BC3_SRGB keeps only the SRGB target (not the leftover UNORM target in the same table).
    let got = pair::resolve_attribution(
        F::BC3_SRGB_BLOCK.as_raw(),
        Some("texturecompression:CS_CompressBC3Mip0"),
        None,
        false,
        vec![1, 2],
        look,
    );
    assert_eq!(got.map(|(p, t)| (p, t.into_iter().map(|(k, _)| k).collect::<Vec<_>>())), Some(("texturecompression:CS_CompressBC3Mip0", vec![1])));

    // Cross-family fallback (BC3_UNORM under CS_CompressBC7Mip0) drops targets and uses unmatched label.
    let mismatch = pair::resolve_attribution(
        F::BC3_UNORM_BLOCK.as_raw(),
        Some("texturecompression:CS_CompressBC7Mip0"),
        None,
        false,
        vec![1, 2],
        look,
    );
    assert_eq!(mismatch, Some(("a copy of a baked texture (unmatched BC3)", vec![])));

    // Untracked copy with no matching compressor is ignored.
    assert_eq!(pair::resolve_attribution(F::BC3_SRGB_BLOCK.as_raw(), None, None, false, vec![1], look), None);
}

#[test]
fn order_pair_preserves_copy_and_target_metadata_in_either_arrival_order() {
    use ash::vk::Format as F;
    let copy_half = pair::Half { held: Held::Flat, key: 0x2009_3641_960, level: 1, format: F::BC1_RGBA_UNORM_BLOCK.as_raw(), size: (256, 256) };
    let target_half = pair::Half { held: Held::Picture, key: 0x2003_b91d_820, level: 4, format: F::R8G8B8A8_UNORM.as_raw(), size: (2048, 2048) };
    assert_eq!(pair::order_pair(pair::BESIDE, target_half, copy_half), (copy_half, target_half));
    assert_eq!(pair::order_pair("copy", copy_half, target_half), (copy_half, target_half));
}

#[test]
fn multi_target_group_returns_flat_source_only_when_every_target_is_flat() {
    use ash::vk::Format as F;
    let mk_read = |what, key, level, format, pair_id, total| Read {
        piece: 0,
        len: 4096,
        block: 16,
        what,
        program: "texturecompression:CS_CompressBC1Mip0",
        key,
        level,
        shown: image(format, (256, 256), 9),
        frame: 14752,
        at: Instant::now(),
        pair: pair_id,
        pair_total: total,
    };
    let rt1 = image(F::R8G8B8A8_UNORM, (2048, 2048), 12);
    let rt2 = image(F::R8G8B8A8_UNORM, (2048, 2048), 12);
    let found = pair::sources(0, (0, 0, 256, 256), (256, 256), [(1, rt1), (2, rt2), (1, rt1)].into_iter());
    assert_eq!(found.len(), 2);

    // Copy arrives first, then two flat targets (matching frame 14752 BC1 with 000000ff & 0032ffff).
    let id = pair::next();
    assert!(pair::submit(mk_read("copy", 0x10, 0, F::BC1_RGBA_UNORM_BLOCK, id, 2), Held::Zero, vec![0; 8], 1).is_none());
    assert!(pair::submit(mk_read(pair::BESIDE, 1, 3, F::R8G8B8A8_UNORM, id, 2), Held::Flat, vec![0, 0, 0, 0xff], 2).is_none());
    let done = pair::submit(mk_read(pair::BESIDE, 2, 3, F::R8G8B8A8_UNORM, id, 2), Held::Flat, vec![0, 0x32, 0xff, 0xff], 3).unwrap();
    assert_eq!(done.verdict, pair::Verdict::FlatSource);

    // Two targets where one has a picture yields AmbiguousLost (never claims false Lost, still reports copy).
    let id2 = pair::next();
    assert!(pair::submit(mk_read(pair::BESIDE, 1, 3, F::R8G8B8A8_UNORM, id2, 2), Held::Flat, vec![0; 4], 1).is_none());
    assert!(pair::submit(mk_read(pair::BESIDE, 2, 3, F::R8G8B8A8_UNORM, id2, 2), Held::Picture, vec![1; 4], 2).is_none());
    let amb = pair::submit(mk_read("copy", 0x11, 0, F::BC1_RGBA_UNORM_BLOCK, id2, 2), Held::Zero, vec![0; 8], 3).unwrap();
    assert_eq!(amb.verdict, pair::Verdict::AmbiguousLost);

    // Single target holding a picture with zero copy is Lost.
    let id3 = pair::next();
    assert!(pair::submit(mk_read("copy", 0x12, 0, F::BC3_UNORM_BLOCK, id3, 1), Held::Zero, vec![0; 16], 1).is_none());
    let lost = pair::submit(mk_read(pair::BESIDE, 3, 3, F::R8G8B8A8_UNORM, id3, 1), Held::Picture, vec![1; 4], 2).unwrap();
    assert_eq!(lost.verdict, pair::Verdict::Lost);
}

#[test]
fn can_pair_group_requires_copy_plus_all_targets() {
    assert!(!can_pair_group(0, 1));
    assert!(!can_pair_group(1, 1));
    assert!(can_pair_group(2, 1));
    assert!(!can_pair_group(2, 2));
    assert!(can_pair_group(3, 2));
    assert!(!can_pair_group(4, 0));
}

#[test]
fn classify_non_picture_filters_flat_source_mips_tails_and_targets() {
    use pair::{ReadAction as A, Verdict as V, classify_non_picture as c};
    assert_eq!(c("copy", Held::Zero, 0, 256, Some(V::FlatSource), false), A::SkipFlatSource);
    assert_eq!(c("copy", Held::Flat, 0, 256, Some(V::FlatSource), false), A::SkipFlatSource);
    assert_eq!(c("copy", Held::Zero, 0, 256, Some(V::Lost), false), A::Report);
    assert_eq!(c("copy", Held::Zero, 0, 256, Some(V::AmbiguousLost), false), A::Report);
    assert_eq!(c("copy", Held::Zero, 2, 256, None, true), A::SkipFlatMip);
    assert_eq!(c("copy", Held::Zero, 2, 256, None, false), A::Report);
    assert_eq!(c("copy", Held::Zero, 8, 1, None, false), A::SkipTailZero);
    assert_eq!(c("copy", Held::Zero, 0, 16, None, false), A::Report);
    assert_eq!(c("target", Held::Flat, 3, 256, None, false), A::InfoTargetFlat);
    assert_eq!(c("target", Held::Zero, 3, 256, None, false), A::InfoTargetFlat);
    assert_eq!(c("target", Held::Unread, 3, 256, None, false), A::Report);
    assert_eq!(c("later", Held::Zero, 0, 256, None, false), A::Report);
}

#[test]
fn flat_level0_tracking_requires_exact_same_held_kind_and_prunes_on_release() {
    let key = 0xDEAD_1234_5678;
    let img = 0xBEEF_0001u64;
    pair::note_flat_level0(key, img, Held::Flat);
    assert!(pair::is_flat_level0(key, img, Held::Flat));
    assert!(!pair::is_flat_level0(key, img, Held::Zero), "Flat -> Zero degradation must still report");
    pair::retain_flat_level0(key, &FxHashSet::default());
    assert!(!pair::is_flat_level0(key, img, Held::Flat));
}
