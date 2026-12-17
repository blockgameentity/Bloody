use super::*;

/// Every field at its documented bit position (`SQ_IMG_SAMP_WORD0-3`).
#[test]
fn every_field_decodes_from_its_bits() {
    let w0 = 6 | 1 << 3 | 3 << 6 | 4 << 9 | 5 << 12 | 1 << 15 | 2 << 29;
    let w1 = 0x123 | 0xC00 << 12;
    let w2 = (-0x180i32 as u32 & 0x3FFF) | 3 << 20 | 1 << 22 | 2 << 24 | 2 << 26;
    let w3 = 2 << 30 | 0x2A;
    let s = Sharp::decode([w0, w1, w2, w3]);
    assert_eq!(s.address, [6, 1, 3]);
    assert_eq!(s.aniso_log2, 4);
    assert_eq!(s.compare_func, 5);
    assert!(s.unnormalized);
    assert_eq!(s.reduction, 2);
    assert_eq!(s.min_lod, 0x123 as f32 / 256.0);
    assert_eq!(s.max_lod, 12.0);
    assert_eq!(s.lod_bias, -1.5);
    assert_eq!((s.mag, s.min, s.z, s.mip), (3, 1, 2, 2));
    assert_eq!(s.border, 2);
}

/// A word the title builds in shader code: clamp x3, bilinear, point mips,
/// LOD 0..12 (the most common literal S# of `wcap-10`'s shaders).
#[test]
fn the_most_common_literal_sampler_of_the_title() {
    let s = Sharp::decode([0x92, 0x00c0_0000, 0x1450_0000, 0]);
    assert_eq!(s.address, [2, 2, 2]);
    assert_eq!((s.mag, s.min, s.mip), (1, 1, 1));
    assert_eq!((s.min_lod, s.max_lod, s.lod_bias), (0.0, 12.0, 0.0));
    assert_eq!(s.compare_func, 0);
    let s = Sharp::decode([0x30b6, 0x00c0_0000, 0x1850_0000, 0]);
    assert_eq!(s.address, [6, 6, 2]);
    assert_eq!(s.compare_func, 3);
    assert_eq!(s.mip, 2);
}

/// A D3D12 description survives the round trip through the S# words.
#[test]
fn d3d12_descriptions_become_the_hardware_words() {
    // D3D12_FILTER_MIN_MAG_MIP_LINEAR, wrap/clamp/border, bias -1, 2..9.5.
    let w = [
        0x15, 1, 3, 4, (-1.0f32).to_bits(), 1, 4, 0, 0, 0, 0x3f80_0000, 2.0f32.to_bits(),
        9.5f32.to_bits(),
    ];
    let s = Sharp::decode(Desc::from_d3d12(&w).to_sharp());
    assert_eq!(s.address, [0, 2, 6]);
    assert_eq!((s.mag, s.min, s.mip), (1, 1, 2));
    assert_eq!((s.min_lod, s.max_lod, s.lod_bias), (2.0, 9.5, -1.0));
    assert_eq!(s.compare_func, 3, "D3D12 4 (less-equal) is the hardware's 3");
    assert_eq!(s.border, 1, "(0,0,0,1) is opaque black");
    // Anisotropic, 16x, point mips (0x54), mirror, comparison filter reduction.
    let mut a = [0u32; 13];
    a[0] = 0x54 | 1 << 7;
    a[1..4].copy_from_slice(&[2, 5, 1]);
    a[5] = 16;
    a[6] = 2;
    a[12] = 1000.0f32.to_bits();
    let s = Sharp::decode(Desc::from_d3d12(&a).to_sharp());
    assert_eq!((s.mag, s.min, s.mip, s.aniso_log2), (3, 3, 1, 4));
    assert_eq!(s.address, [1, 3, 0]);
    assert_eq!(s.compare_func, 1);
    assert_eq!(s.reduction, 0, "a comparison filter is not a min/max reduction");
    assert_eq!(s.max_lod, 4095.0 / 256.0, "saturates at 15.996");
    // Opaque white and black borders.
    let mut b = [0u32; 13];
    b[7..11].fill(1.0f32.to_bits());
    assert_eq!(Sharp::decode(Desc::from_d3d12(&b).to_sharp()).border, 2);
    b[7..10].fill(0);
    assert_eq!(Sharp::decode(Desc::from_d3d12(&b).to_sharp()).border, 1);
}

#[test]
fn the_console_description_reads_the_fields_the_host_reader_does() {
    let mut w = [0u32; 27];
    (w[1], w[2], w[3]) = (1, 0, 2);
    w[6..9].copy_from_slice(&[3, 3, 3]);
    w[10] = 1000.0f32.to_bits();
    w[16] = 4;
    let s = Sharp::decode(Desc::from_console(&w).to_sharp());
    assert_eq!((s.mag, s.min, s.mip), (1, 0, 2));
    assert_eq!(s.address, [2, 2, 2]);
    assert_eq!(s.compare_func, 3);
    w[1] = 3;
    w[2] = 3;
    w[13] = 8;
    w[5] = 2;
    let s = Sharp::decode(Desc::from_console(&w).to_sharp());
    assert_eq!((s.mag, s.min, s.aniso_log2, s.reduction), (3, 3, 3, 2));
}

#[test]
fn console_description_combines_primary_and_secondary_mip_bias() {
    let mut w = [0u32; 27];
    for (primary, secondary, expected_bias) in [
        (0.0f32, -1.5f32, -1.5f32),
        (-0.25, -2.0, -2.25),
        (-0.0, -0.0, -0.0),
        (1.0, 31.0 / 16.0, 2.9375),
        (1.0, 3.0, 2.9375),
        (f32::NAN, -4.0, -2.0),
        (0.5, f32::INFINITY, 0.5),
        (f32::NEG_INFINITY, f32::NAN, 0.0),
        (15.0, 1.0, 15.99),
        (-15.0, -2.0, -16.0),
        (f32::MAX, 0.0, 15.99),
    ] {
        w[11] = primary.to_bits();
        w[12] = secondary.to_bits();
        let d = Desc::from_console(&w);
        assert_eq!(d.bias.to_bits(), expected_bias.to_bits(), "primary={primary} secondary={secondary}");
    }
    w[11] = (-0.5f32).to_bits();
    w[12] = (-1.25f32).to_bits();
    let s = Sharp::decode(Desc::from_console(&w).to_sharp());
    assert_eq!(s.lod_bias, -1.75);
}

/// The index ignores what a host sampler cannot express, and separates what
/// it can.
#[test]
fn the_index_names_the_sampler_not_the_noise() {
    let base = [0x92, 0x00c0_0000, 0x1450_0000, 0];
    let i = index(base, false);
    assert!(i < COMPARE_HALF);
    // Anisotropy threshold/bias, border table index, perf hints, Z filter.
    let noisy = [0x92 | 0x7 << 16 | 0x3f << 21, 0x00c0_0000 | 0xF << 24, 0x1450_0000 | 3 << 24 | 0x3f << 14, 0x123];
    assert_eq!(index(noisy, false), i);
    // The comparison function matters for a comparison sample only.
    let cmp = [0x92 | 3 << 12, 0x00c0_0000, 0x1450_0000, 0];
    assert_eq!(index(cmp, false), i);
    assert_ne!(index(cmp, true), index(base, true));
    assert!(index(cmp, true) >= COMPARE_HALF);
    // Each real field separates.
    for (word, bit) in [(0, 0), (0, 9), (0, 29), (1, 5), (1, 20), (2, 3), (2, 20), (2, 22), (2, 26), (3, 31)] {
        let mut w = base;
        w[word] ^= 1 << bit;
        assert_ne!(index(w, false), i, "word {word} bit {bit}");
    }
}

/// The title's 32 literal S# of `wcap-10` (census) and a spread of heap ones
/// land on distinct buckets: no collision at this population.
#[test]
fn the_title_population_does_not_collide() {
    let lits: [[u32; 4]; 24] = [
        [0x92, 0xc00000, 0x14500000, 0], [0x92, 0xc00000, 0x18500000, 0],
        [0, 0xc00000, 0x18500000, 0], [0, 0xc00000, 0x14500000, 0],
        [0x3092, 0xc00000, 0x18500000, 0], [0x1b6, 0xc00000, 0x18500000, 0],
        [0x1b6, 0xc00000, 0x14500000, 0], [0x3092, 0xc00000, 0x14500000, 0],
        [0x3c257eb5, 0xc00000, 0x14500000, 0], [0x92, 0, 0x14500000, 0],
        [0x92, 0xc00000, 0, 0], [0x42200000, 0xc00000, 0x18500000, 0],
        [0x180, 0xc00000, 0x14500000, 0], [0x4090924f, 0xc00000, 0x18500000, 0],
        [0xbeaf9db2, 0xbf360419, 0x14500000, 0], [0x1b6, 0xc00000, 0, 0],
        [0x3e8a3d71, 0xc00000, 0x18500000, 0], [0x3f3bc212, 0xc00000, 0x18500000, 0],
        [0x3c257eb5, 0xc00000, 0x18500000, 0], [0x92, 0xc00000, 0x3c9f7a3d, 0],
        [0xbccdf082, 0xc00000, 0x14500000, 0], [0, 0, 0x14500000, 0],
        [0, 0xc00000, 0, 0], [0xbccdf082, 0, 0x14500000, 0],
    ];
    let mut seen = std::collections::HashMap::new();
    for w in lits {
        for compare in [false, true] {
            let c = canonical(w, compare);
            let at = seen.entry(index(w, compare)).or_insert(c);
            assert_eq!(*at, c, "collision at {w:x?}");
        }
    }
}
