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
