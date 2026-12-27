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
