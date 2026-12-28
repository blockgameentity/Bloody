//! Check the final tile list of CS_HairTileClassify against the strand visibility image.
//! Use ARCHDIFF_HAIR_IMAGES=<at-dir> and ARCHDIFF_HAIR_VIEWS=<f-dir> with the
//! 5ec293de resolve's r1s3 image and [VIEWS] block. The image is tagged at record
//! time, the list at present. Match by contents, not by equal frame numbers.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::{cs_views, tl_dump};

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

// The three predicates in f8e9acf4, before its DPP and cross-half OR reduction.
fn variant(strand: u64, records: &[u8], materials: &[u8]) -> u8 {
    let r = ((strand >> 27) & 8191) as usize * 336;
    let m = word(records, r + 88) as usize * 176;
    u8::from(word(records, r + 312) & 65535 != 0)
        | (u8::from(word(materials, m + 4) != 0) << 1)
        | (u8::from(records[r + 141] != 0) << 2)
}

#[test]
fn strand_record_index_crosses_the_word_boundary() {
    let mut records = vec![0; 34 * 336];
    let mut materials = vec![0; 352];
    let r = 33 * 336;
    records[r + 88] = 1;
    records[r + 313] = 1;
    records[r + 141] = 2;
    materials[180] = 3;
    assert_eq!(variant((33 << 27) | (1 << 40) | 7, &records, &materials), 7);
    assert_eq!(variant(1, &records, &materials), 0);
}

#[test]
#[ignore = "needs a hair visibility image and matching frame buffer dump"]
fn hair_tiles_match_visibility() {
    let dir = PathBuf::from(std::env::var("ARCHDIFF_HAIR_IMAGES").unwrap());
    let bins = PathBuf::from(std::env::var("ARCHDIFF_HAIR_VIEWS").unwrap());
    let hash = "5ec293de";
    let image = tl_dump::parse_images(&tl_dump::images_dir(&dir).unwrap())
        .into_iter()
        .find(|i| i.label.starts_with(hash) && (i.root, i.slot) == (1, 3))
        .unwrap();
    assert_eq!(image.vkfmt, 101);
    let vis = std::fs::read(image.raw).unwrap();
    let w = image.w as usize;
    let h = image.h as usize;
    assert_eq!(vis.len(), w * h * 8);
    let text = std::fs::read_to_string(bins.join("frame-dump.txt")).unwrap();
    let block = cs_views::block(&text, hash, None).unwrap();
    let views = cs_views::parse_frame_views(block, &bins);
    let read = |root, slot, stride| {
        let v = views
            .iter()
            .find(|v| (v.root, v.slot) == (root, slot))
            .unwrap();
        assert_eq!(v.stride, stride);
        std::fs::read(&v.file).unwrap()
    };
    let records = read(0, 21, 336);
    let materials = read(0, 18, 176);
    let list = read(1, 1, 4);
    let params = read(1, 14, 16);
    assert_eq!(
        (word(&params, 0) as usize, word(&params, 4) as usize),
        (w, h)
    );
    let mut expected = BTreeMap::new();
    for (i, b) in vis.as_chunks::<8>().0.iter().enumerate() {
        let strand = u64::from_le_bytes(*b);
        if strand != 0 {
            let origin = ((((i / w) & !7) << 16) | ((i % w) & !3)) as u32;
            *expected.entry(origin).or_insert(0u8) |= variant(strand, &records, &materials);
        }
    }
    assert!(!expected.is_empty(), "empty visibility image");
    let mut actual = BTreeMap::new();
    let capacity = (list.len() - 32) / (8 * 4);
    for j in 0..8 {
        let count = word(&list, j * 4) as usize;
        assert!(count <= capacity);
        for i in 0..count {
            let origin = word(&list, 32 + 4 * (j * capacity + i));
            assert!(
                actual.insert(origin, j as u8).is_none(),
                "duplicate tile {origin:#x}"
            );
        }
    }
    let wrong = expected
        .iter()
        .filter(|(k, v)| actual.get(k) != Some(v))
        .count();
    println!(
        "{} occupied tiles, {} listed, {wrong} missing or misclassified",
        expected.len(),
        actual.len()
    );
    assert_eq!((wrong, actual.len()), (0, expected.len()));
}

/// Check the result independently of the tile list. A missing linear UAV
/// leaves the underlying skin, sky or clothing material on visible strands.
#[test]
#[ignore = "needs a hair resolve capture with r1s3 and r1s12"]
fn visible_strands_have_hair_material() {
    let dir = PathBuf::from(std::env::var("ARCHDIFF_HAIR_IMAGES").unwrap());
    let images = tl_dump::parse_images(&tl_dump::images_dir(&dir).unwrap());
    let image = |slot| {
        images
            .iter()
            .find(|i| i.label.starts_with("5ec293de") && (i.root, i.slot) == (1, slot))
            .unwrap()
    };
    let (vis, albedo) = (image(3), image(12));
    assert_eq!((vis.w, vis.h, vis.vkfmt), (albedo.w, albedo.h, 101));
    assert_eq!(albedo.vkfmt, 43);
    let strands = std::fs::read(&vis.raw).unwrap();
    let rgba = std::fs::read(&albedo.raw).unwrap();
    assert_eq!(rgba.len(), vis.w as usize * vis.h as usize * 4);
    assert_eq!(strands.len(), rgba.len() * 2);
    let mut counts = [0usize; 32];
    for (strand, color) in strands.as_chunks::<8>().0.iter().zip(rgba.as_chunks::<4>().0.iter()) {
        if *strand != [0; 8] {
            counts[(color[3] & 31) as usize] += 1;
        }
    }
    let visible = counts.iter().sum::<usize>();
    assert_ne!(visible, 0);
    assert_eq!(counts[6], visible, "material histogram {counts:?}");
    println!("{visible} visible strands have material 6");
}
