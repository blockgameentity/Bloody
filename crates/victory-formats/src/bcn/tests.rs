//! The BC1–BC7 decode against the D3D block-compression specification: one
//! fixture block per format and mode, with the texels the specification's
//! arithmetic gives — not a round trip through the code under test.
//!
//! Each row names what a wrong decoder would produce instead: four colours
//! where BC1 has punch-through alpha, interpolations where BC4's second mode
//! has the ends of its range, a signed endpoint read as unsigned, a BC6H block
//! of zeros where a refusal belongs.

use super::{BcFormat, decode_block, decode_to_rgba, unorm};

/// One texel as four UNORM channels.
fn u(r: u8, g: u8, b: u8, a: u8) -> [f32; 4] {
    [unorm(r), unorm(g), unorm(b), unorm(a)]
}

const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// 16 texels that are all `default`, with the listed ones replaced.
fn block_of(default: [f32; 4], overrides: &[(usize, [f32; 4])]) -> [[f32; 4]; 16] {
    let mut texels = [default; 16];
    for (texel, colour) in overrides {
        texels[*texel] = *colour;
    }
    texels
}

struct Case {
    what: &'static str,
    format: BcFormat,
    bytes: &'static [u8],
    texels: [[f32; 4]; 16],
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            what: "BC1 four-colour: 2/3 and 1/3 of the way from c0 to c1",
            format: BcFormat::Bc1Unorm,
            bytes: &[0xff, 0xff, 0x00, 0x00, 0xe4, 0, 0, 0],
            texels: block_of(
                WHITE,
                &[
                    (1, u(0, 0, 0, 255)),
                    (2, u(170, 170, 170, 255)),
                    (3, u(85, 85, 85, 255)),
                ],
            ),
        },
        Case {
            what: "BC1 punch-through: c0 <= c1 makes selector 3 transparent black, not a colour",
            format: BcFormat::Bc1Unorm,
            bytes: &[0x00, 0x00, 0xff, 0xff, 0xe4, 0, 0, 0],
            texels: block_of(
                u(0, 0, 0, 255),
                &[(1, WHITE), (2, u(127, 127, 127, 255)), (3, u(0, 0, 0, 0))],
            ),
        },
        Case {
            what: "BC2: four colours even with c0 < c1, alpha from the low nibble first",
            format: BcFormat::Bc2Unorm,
            bytes: &[
                0xf0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x00, 0xff, 0xff, 0xe4, 0, 0, 0,
            ],
            texels: block_of(
                u(0, 0, 0, 0),
                &[
                    (1, u(255, 255, 255, 255)),
                    (2, u(85, 85, 85, 0)),
                    (3, u(170, 170, 170, 0)),
                ],
            ),
        },
        Case {
            what: "BC3: eight-bit alpha block, and four colours even with c0 < c1",
            format: BcFormat::Bc3Unorm,
            bytes: &[
                0xff, 0x00, 0x88, 0, 0, 0, 0, 0, 0x00, 0x00, 0xff, 0xff, 0xe4, 0, 0, 0,
            ],
            texels: block_of(
                u(0, 0, 0, 255),
                &[
                    (1, u(255, 255, 255, 0)),
                    (2, u(85, 85, 85, 219)),
                    (3, u(170, 170, 170, 255)),
                ],
            ),
        },
        Case {
            what: "BC4 UNORM single channel, eight-value mode: (8 - i)a0 + (i - 1)a1 over 7",
            format: BcFormat::Bc4Unorm,
            bytes: &[0xff, 0x00, 0x88, 0, 0, 0, 0, 0],
            texels: block_of(
                [1.0, 0.0, 0.0, 1.0],
                &[(1, [0.0, 0.0, 0.0, 1.0]), (2, [unorm(219), 0.0, 0.0, 1.0])],
            ),
        },
        Case {
            what: "BC4 UNORM six-value mode: selectors 6 and 7 are 0 and 1, not blends",
            format: BcFormat::Bc4Unorm,
            bytes: &[0x01, 0x04, 0x3e, 0, 0, 0, 0, 0],
            texels: block_of(
                [unorm(1), 0.0, 0.0, 1.0],
                &[(0, [0.0, 0.0, 0.0, 1.0]), (1, [1.0, 0.0, 0.0, 1.0])],
            ),
        },
        Case {
            what: "BC4 SNORM: two's-complement endpoints, and -128 reads as -1.0",
            format: BcFormat::Bc4Snorm,
            bytes: &[0x7f, 0x80, 0x08, 0, 0, 0, 0, 0],
            texels: block_of([1.0, 0.0, 0.0, 1.0], &[(1, [-1.0, 0.0, 0.0, 1.0])]),
        },
        Case {
            what: "BC5 two channels: red from its block, green from its own",
            format: BcFormat::Bc5Unorm,
            bytes: &[
                0xff, 0x00, 0x88, 0, 0, 0, 0, 0, 0x00, 0xff, 0x07, 0, 0, 0, 0, 0,
            ],
            texels: block_of(
                [1.0, 0.0, 0.0, 1.0],
                &[
                    (0, [1.0, 1.0, 0.0, 1.0]),
                    (1, [0.0, 0.0, 0.0, 1.0]),
                    (2, [unorm(219), 0.0, 0.0, 1.0]),
                ],
            ),
        },
    ]
}

#[test]
fn every_format_decodes_the_specifications_texels() {
    for case in cases() {
        let got = decode_block(case.format as u32, case.bytes)
            .unwrap_or_else(|e| panic!("{}: {e}", case.what));
        for texel in 0..16 {
            assert_eq!(
                got[texel], case.texels[texel],
                "{}: texel {texel}",
                case.what
            );
        }
    }
}

/// A BC7 block assembled in the specification's bit order, so the expected
/// texels come from the layout and not from the decoder's own reader.
struct Bits {
    value: u128,
    at: u32,
}

impl Bits {
    fn put(&mut self, value: u128, width: u32) {
        self.value |= (value & ((1u128 << width) - 1)) << self.at;
        self.at += width;
    }
}

/// A mode-6 block: one subset, 7-bit endpoints with a P-bit each, 16 four-bit
/// indices.
fn mode6(e0: [u8; 4], e1: [u8; 4], p: [u8; 2], indices: [u8; 16]) -> [u8; 16] {
    let mut b = Bits { value: 0x40, at: 7 };
    for endpoint in [e0, e1] {
        for channel in endpoint {
            b.put(u128::from(channel >> 1), 7);
        }
    }
    b.put(u128::from(p[0] & 1), 1);
    b.put(u128::from(p[1] & 1), 1);
    for index in indices {
        b.put(u128::from(index), 4);
    }
    b.value.to_le_bytes()
}

#[test]
fn bc7_mode_6_expands_a_four_bit_index_into_a_six_bit_weight() {
    let mut indices = [0u8; 16];
    indices[1] = 15;
    indices[2] = 8;
    let block = mode6([0; 4], [255; 4], [0, 1], indices);
    let texels = decode_block(98, &block).expect("mode 6 decodes");
    assert_eq!(texels[0], [0.0; 4]);
    // Index 15 is weight 63 of 64, so it stops one step short of the far
    // endpoint — a decoder reading the index as `i / 15` would say 255 here.
    assert_eq!(texels[1], [unorm(251); 4]);
    // Index 8 is weight (8 << 2) | (8 >> 2) = 34: (34 * 255 + 32) >> 6 = 135.
    assert_eq!(texels[2], [unorm(135); 4]);
}

#[test]
fn bc7_refuses_every_mode_it_does_not_decode() {
    let mut indices = [0u8; 16];
    indices[0] = 1;
    let good = mode6([1; 4], [2; 4], [0, 0], indices);
    for mode in [0u8, 1, 2, 3, 4, 5, 7] {
        let mut block = good;
        block[0] = 1 << mode;
        let err = decode_block(98, &block).expect_err("a mode this crate lacks is refused");
        assert!(err.contains(&format!("mode {mode}")), "{err}");
    }
    assert!(decode_block(98, &good).is_ok());
}

#[test]
fn bc6h_is_refused_by_name_rather_than_zero_filled() {
    for format in [BcFormat::Bc6hUf16, BcFormat::Bc6hSf16] {
        let err = decode_block(format as u32, &[0u8; 16]).expect_err("BC6H is refused");
        assert!(err.contains("BC6H"), "{err}");
        assert!(err.contains(format.name()), "{err}");
        let err = decode_to_rgba(format as u32, 4, 4, &[0u8; 16]).expect_err("refused");
        assert!(err.contains("BC6H"), "{err}");
    }
}

#[test]
fn a_format_or_a_length_the_decoder_cannot_take_is_an_error() {
    // R8G8B8A8_UNORM is not a block format.
    assert!(decode_block(28, &[0u8; 16]).is_err());
    // BC1 is 8 bytes; 7 is short, and so is a 3-block image given 2 blocks.
    let err = decode_block(71, &[0u8; 7]).expect_err("a short block is an error");
    assert!(err.contains("8 bytes"), "{err}");
    let err = decode_to_rgba(71, 8, 4, &[0u8; 8]).expect_err("a short image is an error");
    assert!(err.contains("16 bytes"), "{err}");
}

#[test]
fn an_image_writes_only_the_texels_inside_it() {
    // 6x2 BC1 is two blocks of 8 bytes; the second block's right column and
    // the blocks' bottom two rows are outside the image.
    let mut data = [0u8; 16];
    for block in 0..2 {
        data[block * 8] = 0xff;
        data[block * 8 + 1] = 0xff;
        data[block * 8 + 2] = 0xff;
        data[block * 8 + 3] = 0xff;
    }
    let rgba = decode_to_rgba(71, 6, 2, &data).expect("6x2 BC1 decodes");
    assert_eq!(rgba.len(), 6 * 2 * 4);
    for texel in rgba.chunks(4) {
        assert_eq!(texel, [255, 255, 255, 255]);
    }
}
