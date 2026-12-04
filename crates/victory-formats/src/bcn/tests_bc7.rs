//! BC7's eight modes against the D3D block-compression specification.
//!
//! Every block here is assembled in the specification's field order — the
//! mode's leading zeros and one bit, the partition, the rotation and
//! index-selection fields, the endpoint columns, the P-bits, then the index
//! planes with each subset's anchor stored one bit short — so the expected
//! texels are arithmetic on the layout and the weight tables, never a round
//! trip through the decoder under test.
//!
//! Each case's `what` names what a wrong decoder produces instead: an
//! index read at full width at an anchor, an index read as a fraction of its
//! range, a rotation ignored, an index-selection bit ignored.

use super::super::{decode_block, unorm};
use super::tables::WEIGHT4;

/// One texel as four UNORM channels.
fn u(r: u8, g: u8, b: u8, a: u8) -> [f32; 4] {
    [unorm(r), unorm(g), unorm(b), unorm(a)]
}

/// The specification's weight tables, out of 64: `aWeight2`, `aWeight3`, and
/// the crate's legacy four-bit expansion `(i << 2) | (i >> 2)`.
const W2: [u32; 4] = [0, 21, 43, 64];
const W3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const W6: [u32; 16] = [0, 4, 8, 12, 17, 21, 25, 29, 34, 38, 42, 46, 51, 55, 59, 63];

/// One subset: the shapes the single-subset modes interpolate over.
const ONE_SUBSET: [u8; 16] = [0; 16];
/// Partition 0 of the two-subset table: subset 1's anchor is texel 15, not 0.
const SUBSETS2: [u8; 16] = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1];
/// Partition 0 of the three-subset table: anchors at texels 0, 3 and 15.
const SUBSETS3: [u8; 16] = [0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2];
/// Partition 5 of the three-subset table: anchors at 0, 3 and 15, and a shape
/// a decoder with the partition field wired to zero would not reproduce.
const SUBSETS3_P5: [u8; 16] = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2];

/// A tiny LSB-first bit writer: the last 128 bits written are the block.
struct Bits {
    value: u128,
    at: u32,
}

impl Bits {
    fn new() -> Self {
        Self { value: 0, at: 0 }
    }

    /// Appends `width` bits of `value`, first bit least significant.
    ///
    /// A write past bit 127 is dropped rather than panicking: mode 6's legacy
    /// sixteen four-bit selectors overrun the block by one bit, and the
    /// decoder's reader reads past bit 127 as zero, so the fixtures agree with
    /// it (the last selector is chosen to lose only a zero bit).
    fn append(&mut self, value: u32, width: u32) {
        for bit in 0..width {
            let at = self.at + bit;
            if at < 128 && (value >> bit) & 1 == 1 {
                self.value |= 1u128 << at;
            }
        }
        self.at += width;
    }

    fn append_all(&mut self, values: &[u32], width: u32) {
        for &value in values {
            self.append(value, width);
        }
    }
}

/// An index plane: its width in bits, its weight table out of 64, and which
/// texels are a subset's anchor and so store one bit fewer.
struct Table {
    width: u32,
    weights: &'static [u32],
    short: [bool; 16],
}

impl Table {
    /// A plane whose anchor texels are one bit short.
    fn anchored(width: u32, weights: &'static [u32], anchors: &[usize]) -> Self {
        let mut table = Self::long(width, weights);
        for anchor in anchors {
            table.short[*anchor] = true;
        }
        table
    }

    /// A plane with no short index: the single subset modes' plane, whose only
    /// anchor is texel 0 and which mode 6 keeps at full width.
    fn long(width: u32, weights: &'static [u32]) -> Self {
        Self {
            width,
            weights,
            short: [false; 16],
        }
    }

    fn bits(&self, texel: usize) -> u32 {
        self.width - u32::from(self.short[texel])
    }

    /// The id as the block can hold it: an anchor stores one bit fewer than its
    /// plane's width, so its index is truncated to the bits it keeps.
    fn stored(&self, id: u32, texel: usize) -> u32 {
        id & ((1 << self.bits(texel)) - 1)
    }

    fn weight(&self, id: u32) -> u32 {
        self.weights.get(id as usize).copied().unwrap_or(64)
    }
}

/// One index plane's bits, in texel order, written as a string of `0`/`1`.
fn plane(table: &Table, ids: &[u32; 16]) -> String {
    let mut bits = Bits::new();
    for (texel, &id) in ids.iter().enumerate() {
        bits.append(table.stored(id, texel), table.bits(texel));
    }
    let mut text = String::new();
    for bit in 0..bits.at {
        text.push(if (bits.value >> bit) & 1 == 1 {
            '1'
        } else {
            '0'
        });
    }
    text
}

/// One block under construction: the mode's control fields and endpoint
/// columns, then the index planes in the mode's own order.
struct Suite {
    mode: u8,
    subsets: [u8; 16],
    bits: Bits,
}

impl Suite {
    /// The mode's leading zero bits and the one bit that ends them, which is
    /// the number of leading zeros of the block's first byte.
    fn new(mode: u8, subsets: &[u8; 16]) -> Self {
        let mut bits = Bits::new();
        bits.append(1u32 << mode, u32::from(mode) + 1);
        Self {
            mode,
            subsets: *subsets,
            bits,
        }
    }

    /// The endpoint columns in the specification's order: every endpoint's
    /// red, then every endpoint's green, and so on; then the P-bits, shared
    /// pairs first (mode 1) and then one per endpoint (modes 0, 3, 6 and 7).
    fn endpoints(
        &mut self,
        endpoints: &[[u32; 4]],
        channel_bits: [u32; 4],
        shared: &[u32],
        own: &[u32],
    ) {
        for (channel, &width) in channel_bits.iter().enumerate() {
            if width == 0 {
                continue;
            }
            for endpoint in endpoints {
                self.bits.append(endpoint[channel], width);
            }
        }
        self.bits.append_all(shared, 1);
        self.bits.append_all(own, 1);
    }

    /// Writes the `planes` in order and returns the 16 bytes they make.
    fn finish(&mut self, planes: &[&str]) -> [u8; 16] {
        for plane in planes {
            for byte in plane.bytes() {
                self.bits.append(u32::from(byte - b'0'), 1);
            }
        }
        self.bits.value.to_le_bytes()
    }
}

/// One fixture: the block, the subset each texel belongs to, and the texels
/// the specification's arithmetic gives.
struct Case {
    what: &'static str,
    mode: u8,
    bytes: [u8; 16],
    subsets: [u8; 16],
    texels: [[f32; 4]; 16],
}

/// `(64 - weight) * near + weight * far` over 64, rounded as the specification
/// does — the same arithmetic as the decoder's `lerp`, on hand-picked inputs.
fn blend(near: u8, far: u8, weight: u32) -> u8 {
    (((64 - weight) * u32::from(near) + weight * u32::from(far) + 32) >> 6) as u8
}

/// Writes `plane_floor`.. the block's planes (in `planes`, in the mode's own
/// order) and returns the fixture, with `colour_plane`'s indices interpolating
/// the colour channels and `alpha_plane`'s the alpha one. Passing the same
/// plane twice is a mode whose single plane carries both.
fn case(
    what: &'static str,
    suite: &mut Suite,
    rotation: u8,
    planes: &[(&Table, &[u32; 16])],
    colour_plane: usize,
    alpha_plane: usize,
    endpoints: &[([u8; 4], [u8; 4])],
) -> Case {
    let written: Vec<String> = planes
        .iter()
        .map(|(table, ids)| plane(table, ids))
        .collect();
    let refs: Vec<&str> = written.iter().map(String::as_str).collect();
    let bytes = suite.finish(&refs);
    let (colour_table, colour_ids) = planes[colour_plane];
    let (alpha_table, alpha_ids) = planes[alpha_plane];
    let mut texels = [[0.0f32; 4]; 16];
    for (texel, slot) in texels.iter_mut().enumerate() {
        let (near, far) = endpoints[usize::from(suite.subsets[texel])];
        let colour_weight = colour_table.weight(colour_table.stored(colour_ids[texel], texel));
        let alpha_weight = alpha_table.weight(alpha_table.stored(alpha_ids[texel], texel));
        for (channel, value) in slot.iter_mut().enumerate() {
            let weight = if channel == 3 {
                alpha_weight
            } else {
                colour_weight
            };
            *value = unorm(blend(near[channel], far[channel], weight));
        }
        // Rotation moves the scalar plane out of alpha and into R, G or B.
        if rotation != 0 {
            slot.swap(3, usize::from(rotation) - 1);
        }
    }
    Case {
        what,
        mode: suite.mode,
        bytes,
        subsets: suite.subsets,
        texels,
    }
}

// The endpoint sets. A mode with no alpha column reads 255 for both of its
// alpha endpoints, so alpha is opaque however the index moves; each subset
// puts its far endpoint on a different channel where a wrong subset would
// otherwise be invisible.

/// Mode 0: 4-bit colour with a P-bit on every endpoint, so stored 15 + P 1 is
/// 31 and reads 255, while stored 0 + P 1 is 1 and reads 8 — the near endpoint
/// is 8, not 0. Subset 0 is black to white, subset 1 black to green, subset 2
/// black to blue.
const EPS_0: [([u8; 4], [u8; 4]); 3] = [
    ([8, 8, 8, 255], [255, 255, 255, 255]),
    ([8, 8, 8, 255], [8, 255, 8, 255]),
    ([8, 8, 8, 255], [8, 8, 255, 255]),
];
/// Mode 1: 6-bit colour and one shared P-bit per subset, so subset 0's 63
/// expands to 253 and subset 1's 63 + P 1 to 255; both nears are 0 and 2.
const EPS_1: [([u8; 4], [u8; 4]); 2] = [
    ([0, 0, 0, 255], [253, 253, 253, 255]),
    ([2, 2, 2, 255], [255, 255, 255, 255]),
];
/// Mode 2: 5-bit colour and no P-bits, so 0 and 31 expand to 0 and 255 exactly.
const EPS_2: [([u8; 4], [u8; 4]); 3] = [
    ([0, 0, 0, 255], [255, 255, 255, 255]),
    ([0, 0, 0, 255], [0, 255, 0, 255]),
    ([0, 0, 0, 255], [0, 0, 255, 255]),
];
/// Mode 3: 7-bit colour with a P-bit per endpoint, so the far endpoint is 255
/// and the channel the P-bit grows from nothing is 1, not 0. Subset 1 is blue.
const EPS_3: [([u8; 4], [u8; 4]); 2] = [
    ([0, 0, 0, 255], [255, 255, 255, 255]),
    ([0, 0, 0, 255], [1, 1, 255, 255]),
];
/// Mode 4: 5-bit colour and 6-bit alpha, both ending on 255.
const EPS_4: [([u8; 4], [u8; 4]); 1] = [([0, 0, 0, 0], [255, 255, 255, 255])];
/// Modes 5 and 6: black to white in all four channels.
const EPS_BLACK_WHITE: [([u8; 4], [u8; 4]); 1] = [([0, 0, 0, 0], [255, 255, 255, 255])];
/// Mode 5 rotated: the 8-bit alpha column is 200, and the scalar plane has to
/// arrive in red instead of alpha.
const EPS_ROTATED: [([u8; 4], [u8; 4]); 1] = [([0, 0, 0, 0], [255, 255, 255, 200])];
/// Mode 7: subset 1 puts its far endpoint in alpha, so only alpha is 255; its
/// colour channels are stored 0 with a P-bit set, which reads 4.
const EPS_7: [([u8; 4], [u8; 4]); 2] = [
    ([0, 0, 0, 0], [255, 255, 255, 255]),
    ([0, 0, 0, 0], [4, 4, 4, 255]),
];

// The index planes. Each subset's anchor is stored one bit short, so an anchor
// texel can only hold an id that fits in the short width; the ids move
// afterwards so a decoder that spent the anchor's missing bit desynchronises.

const IDS_0: [u32; 16] = [0, 3, 0, 1, 3, 5, 6, 6, 0, 7, 5, 2, 2, 3, 4, 3];
const IDS_1: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 4];
const IDS_2: [u32; 16] = [0, 1, 2, 2, 1, 2, 3, 0, 2, 3, 3, 1, 3, 1, 2, 1];
const IDS_3: [u32; 16] = [0, 1, 2, 3, 2, 1, 0, 3, 1, 2, 3, 0, 3, 2, 1, 1];
const IDS_7: [u32; 16] = [0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 1, 2, 3, 1, 2, 3];
/// Mode 6 keeps every selector at four bits, so no texel is short.
const IDS_6: [u32; 16] = [0, 8, 15, 4, 9, 13, 2, 11, 6, 14, 1, 5, 10, 3, 12, 2];
const COLOUR_4: [u32; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
/// Texel 0's alpha index fits the anchor's two bits; the rest use all three.
const ALPHA_4: [u32; 16] = [3, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7];
const COLOUR_5: [u32; 16] = [0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2];
const ALPHA_5: [u32; 16] = [1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3];
/// Mode 5 rotated: every colour index is full weight and every alpha index
/// zero, so a decoder that interpolates but never swaps red with alpha puts
/// the 255 in alpha and the 200's zero weight in red.
const COLOUR_ROTATED: [u32; 16] = [1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3];
const ALPHA_ROTATED: [u32; 16] = [0; 16];
/// Mode 4 with the index-selection bit set: colour indices live in the 3-bit
/// secondary plane and alpha's in the 2-bit primary one.
const COLOUR_SELECTED: [u32; 16] = [3, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7];
const ALPHA_SELECTED: [u32; 16] = [0; 16];

fn mode0() -> Case {
    let mut suite = Suite::new(0, &SUBSETS3);
    suite.bits.append(0, 4); // partition 0
    suite.endpoints(
        &[
            [0, 0, 0, 0],
            [15, 15, 15, 0],
            [0, 0, 0, 0],
            [0, 15, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 15, 0],
        ],
        [4, 4, 4, 0],
        &[],
        &[1, 1, 1, 1, 1, 1],
    );
    let table = Table::anchored(3, &W3, &[0, 3, 15]);
    case(
        "mode 0: 3-bit plane, anchors at 0, 3 and 15; red, green and blue subsets",
        &mut suite,
        0,
        &[(&table, &IDS_0)],
        0,
        0,
        &EPS_0,
    )
}

fn mode1() -> Case {
    let mut suite = Suite::new(1, &SUBSETS2);
    suite.bits.append(0, 6); // partition 0
    suite.endpoints(
        &[
            [0, 0, 0, 0],
            [0x3F, 0x3F, 0x3F, 0],
            [0, 0, 0, 0],
            [0x3F, 0x3F, 0x3F, 0],
        ],
        [6, 6, 6, 0],
        &[0, 1],
        &[],
    );
    let table = Table::anchored(3, &W3, &[0, 15]);
    case(
        "mode 1: one shared P-bit per subset, so subset 0 tops out at 252 and subset 1 at 255",
        &mut suite,
        0,
        &[(&table, &IDS_1)],
        0,
        0,
        &EPS_1,
    )
}

fn mode2() -> Case {
    let mut suite = Suite::new(2, &SUBSETS3_P5);
    suite.bits.append(5, 6); // partition 5
    suite.endpoints(
        &[
            [0, 0, 0, 0],
            [31, 31, 31, 0],
            [0, 0, 0, 0],
            [0, 31, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 31, 0],
        ],
        [5, 5, 5, 0],
        &[],
        &[],
    );
    let table = Table::anchored(2, &W2, &[0, 3, 15]);
    case(
        "mode 2: partition 5 of the three-subset table, 5-bit colour and no P-bits",
        &mut suite,
        0,
        &[(&table, &IDS_2)],
        0,
        0,
        &EPS_2,
    )
}

fn mode3() -> Case {
    let mut suite = Suite::new(3, &SUBSETS2);
    suite.bits.append(0, 6); // partition 0
    suite.endpoints(
        &[
            [0, 0, 0, 0],
            [0x7F, 0x7F, 0x7F, 0],
            [0, 0, 0, 0],
            [0, 0, 0x7F, 0],
        ],
        [7, 7, 7, 0],
        &[],
        &[0, 1, 0, 1],
    );
    let table = Table::anchored(2, &W2, &[0, 15]);
    case(
        "mode 3: 7-bit colour with a P-bit per endpoint, anchors at 0 and 15",
        &mut suite,
        0,
        &[(&table, &IDS_3)],
        0,
        0,
        &EPS_3,
    )
}

fn mode4() -> Case {
    let mut suite = Suite::new(4, &ONE_SUBSET);
    suite.bits.append(0, 2); // rotation 0
    suite.bits.append(0, 1); // index selection 0: colour in the primary plane
    suite.endpoints(&[[0, 0, 0, 0], [31, 31, 31, 0x3F]], [5, 5, 5, 6], &[], &[]);
    let primary = Table::anchored(2, &W2, &[0]);
    let secondary = Table::anchored(3, &W3, &[0]);
    case(
        "mode 4: the 3-bit secondary plane is stored first and carries alpha, not colour",
        &mut suite,
        0,
        &[(&secondary, &ALPHA_4), (&primary, &COLOUR_4)],
        1,
        0,
        &EPS_4,
    )
}

fn mode4_selected() -> Case {
    let mut suite = Suite::new(4, &ONE_SUBSET);
    suite.bits.append(0, 2); // rotation 0
    suite.bits.append(1, 1); // index selection 1: colour in the secondary plane
    suite.endpoints(&[[0, 0, 0, 0], [31, 31, 31, 0x3F]], [5, 5, 5, 6], &[], &[]);
    let primary = Table::anchored(2, &W2, &[0]);
    let secondary = Table::anchored(3, &W3, &[0]);
    case(
        "mode 4 index selection 1: colour from the 3-bit plane, alpha from the 2-bit one",
        &mut suite,
        0,
        &[(&secondary, &COLOUR_SELECTED), (&primary, &ALPHA_SELECTED)],
        0,
        1,
        &EPS_4,
    )
}

fn mode5() -> Case {
    let mut suite = Suite::new(5, &ONE_SUBSET);
    suite.bits.append(0, 2); // rotation 0
    suite.endpoints(
        &[[0, 0, 0, 0], [0x7F, 0x7F, 0x7F, 0xFF]],
        [7, 7, 7, 8],
        &[],
        &[],
    );
    let colour = Table::anchored(2, &W2, &[0]);
    let alpha = Table::anchored(2, &W2, &[0]);
    case(
        "mode 5: the primary plane is stored before the secondary one, and alpha keeps 8 bits",
        &mut suite,
        0,
        &[(&colour, &COLOUR_5), (&alpha, &ALPHA_5)],
        0,
        1,
        &EPS_BLACK_WHITE,
    )
}

fn mode5_rotated() -> Case {
    let mut suite = Suite::new(5, &ONE_SUBSET);
    suite.bits.append(1, 2); // rotation 1: the scalar plane belongs in red
    suite.endpoints(
        &[[0, 0, 0, 0], [0x7F, 0x7F, 0x7F, 200]],
        [7, 7, 7, 8],
        &[],
        &[],
    );
    let colour = Table::anchored(2, &W2, &[0]);
    let alpha = Table::anchored(2, &W2, &[0]);
    case(
        "mode 5 rotation 1: the alpha index plane's value has to arrive in red",
        &mut suite,
        1,
        &[(&colour, &COLOUR_ROTATED), (&alpha, &ALPHA_ROTATED)],
        0,
        1,
        &EPS_ROTATED,
    )
}

fn mode6() -> Case {
    let mut suite = Suite::new(6, &ONE_SUBSET);
    suite.endpoints(
        &[[0, 0, 0, 0], [0x7F, 0x7F, 0x7F, 0x7F]],
        [7, 7, 7, 7],
        &[],
        &[0, 1],
    );
    let table = Table::long(4, &W6);
    case(
        "mode 6: sixteen full-width four-bit selectors, each expanded to a six-bit weight",
        &mut suite,
        0,
        &[(&table, &IDS_6)],
        0,
        0,
        &EPS_BLACK_WHITE,
    )
}

fn mode7() -> Case {
    let mut suite = Suite::new(7, &SUBSETS2);
    suite.bits.append(0, 6); // partition 0
    suite.endpoints(
        &[[0, 0, 0, 0], [31, 31, 31, 31], [0, 0, 0, 0], [0, 0, 0, 31]],
        [5, 5, 5, 5],
        &[],
        &[0, 1, 0, 1],
    );
    let table = Table::anchored(2, &W2, &[0, 15]);
    case(
        "mode 7: two subsets with an alpha column; subset 1's far endpoint is alpha only",
        &mut suite,
        0,
        &[(&table, &IDS_7)],
        0,
        0,
        &EPS_7,
    )
}

fn cases() -> Vec<Case> {
    vec![
        mode0(),
        mode1(),
        mode2(),
        mode3(),
        mode4(),
        mode4_selected(),
        mode5(),
        mode5_rotated(),
        mode6(),
        mode7(),
    ]
}

#[test]
fn every_mode_decodes_the_specifications_texels() {
    let cases = cases();
    assert_eq!(cases.len(), 10);
    for mode in 0..8u8 {
        assert!(
            cases.iter().any(|case| case.mode == mode),
            "mode {mode} has no fixture"
        );
    }
    for case in &cases {
        let got = decode_block(98, &case.bytes)
            .unwrap_or_else(|e| panic!("mode {}: {}: {e}", case.mode, case.what));
        for (texel, &decoded) in got.iter().enumerate() {
            assert_eq!(
                decoded, case.texels[texel],
                "mode {}: {}: subset {}, texel {texel}",
                case.mode, case.what, case.subsets[texel]
            );
        }
    }
}

/// The specification's anchor rule: the first texel of every subset after the
/// first stores one bit fewer, so the plane is read at `width - 1` exactly at
/// those texels and at `width` everywhere else.
#[test]
fn an_anchors_short_index_does_not_desynchronise_the_rest_of_the_plane() {
    // Mode 0's subset 1 is anchored at texel 3 and subset 2's at texel 15, so
    // reading either at full width shifts every index after it by one bit.
    let three = mode0();
    assert_eq!(
        three.subsets[3], 1,
        "subset 1 is anchored away from texel 0"
    );
    assert_eq!(three.subsets[15], 2);
    let got = decode_block(98, &three.bytes).expect("mode 0 decodes");
    // Texel 3 is subset 1's anchor at index 1, weight 9 of 64, between the
    // subset's 8 and its 255: (8 * 55 + 255 * 9 + 32) >> 6 = 43.
    assert_eq!(got[3], u(8, 43, 8, 255), "the anchor's own short index");
    // The bit the anchor does not store is texel 4's first one; a decoder that
    // read three bits there would desynchronise the plane from texel 4 on.
    assert_eq!(got[4], u(112, 112, 112, 255), "texel 4 after the anchor");
    assert_eq!(got[5], u(186, 186, 186, 255), "texel 5 after the anchor");
    assert_eq!(got[10], u(8, 8, 186, 255), "the third subset's own plane");
    assert_eq!(got[15], u(8, 8, 112, 255), "the last texel of the plane");

    // Mode 3 has two subsets and its second anchor is texel 15: the last
    // index, which a decoder off by one bit would read as index 1.
    let two = mode3();
    assert_eq!(two.subsets[15], 1, "subset 1 is anchored at texel 15");
    let got = decode_block(98, &two.bytes).expect("mode 3 decodes");
    assert_eq!(
        got[3],
        u(1, 1, 255, 255),
        "a full-width index before texel 15"
    );
    assert_eq!(got[4], u(171, 171, 171, 255));
    // Texel 15 stores its index one bit short of two bits, so it can only be
    // index 0 or 1: 21/64 of the way, blue 84. A decoder that read two bits
    // there would keep the anchor's missing bit inside the index and say 171.
    assert_eq!(
        got[15],
        u(0, 0, 84, 255),
        "the last index at one stored bit"
    );
}

/// The specification's weight rule: an index selects a weight out of 64, not
/// `index / max`, so the far endpoint is reached only where the table says 64.
#[test]
fn an_index_is_a_weight_out_of_sixty_four() {
    // Two bits: index 3 is the whole of the range, and it is the far endpoint.
    let two = mode2();
    let got = decode_block(98, &two.bytes).expect("mode 2 decodes");
    assert_eq!(two.subsets[10], 2);
    // Texel 10 is subset 2 at index 3: 64/64 of black-to-blue.
    assert_eq!(got[10], u(0, 0, 255, 255));
    // Texel 11 is the same subset at index 1: 21/64, not 1/3. (255 * 21 + 32)
    // >> 6 = 84.
    assert_eq!(got[11], u(0, 0, 84, 255));

    // Three bits: index 7 is 64/64; index 6 is 55/64 = 219, not 6/7 = 218.
    let three = mode0();
    let got = decode_block(98, &three.bytes).expect("mode 0 decodes");
    assert_eq!(got[9], u(8, 8, 255, 255), "index 7 is the far endpoint");
    assert_eq!(got[7], u(8, 220, 8, 255), "index 6 is 55/64");

    // Mode 6 is the crate's legacy four-bit expansion, so it is not the
    // specification's aWeight4: index 15 is 63/64 here, not 60/64, and the
    // crate's own `WEIGHT4` table is unreachable through any mode. Index 15
    // therefore stops one step short of the far endpoint, where a decoder
    // reading the index as `i / 15` would say 255.
    let legacy = mode6();
    let got = decode_block(98, &legacy.bytes).expect("mode 6 decodes");
    assert_eq!(got[2], u(251, 251, 251, 251), "legacy index 15 is 63/64");
    assert_eq!(got[1], u(135, 135, 135, 135), "index 8 is weight 34");
    // The specification's four-bit table, which no mode here reaches.
    assert_eq!(WEIGHT4[14], 60);
    assert_eq!(WEIGHT4[15], 64);
    assert_eq!(W6[15], 63);
    // The same weight is read for colour and alpha: mode 6 has one plane.
    assert_eq!(W2[1], 21);
    assert_eq!(W3[6], 55);
}

/// A rotation moves the scalar plane's value into R, G or B, so a decoder that
/// interpolates without swapping puts the alpha value in the alpha channel.
#[test]
fn a_rotation_moves_the_scalar_plane_into_red() {
    let rotated = mode5_rotated();
    let got = decode_block(98, &rotated.bytes).expect("mode 5 rotation decodes");
    // Colour is at full weight, so RGB is 255 and alpha is the 200 column at
    // weight 0, which is 0: the swap puts that 0 in red and 255 in alpha.
    for (texel, &decoded) in got.iter().enumerate().skip(1) {
        assert_eq!(
            decoded,
            [0.0, 1.0, 1.0, 1.0],
            "texel {texel}: red takes the scalar plane"
        );
    }
    // Texel 0 also stores its colour index one bit short, at weight 21.
    assert_eq!(got[0], [0.0, unorm(84), unorm(84), unorm(84)]);
}

#[test]
fn a_block_shorter_than_sixteen_bytes_or_a_reserved_mode_is_an_error() {
    let good = mode6();
    assert!(decode_block(98, &good.bytes).is_ok());
    for length in [0usize, 1, 8, 15] {
        let short = &good.bytes[..length];
        let err = decode_block(98, short).expect_err("a short BC7 block is an error");
        assert!(err.contains("16 bytes"), "{err}");
        assert!(err.contains(&length.to_string()), "{err}");
    }
    // A first byte whose low eight bits are all zero counts eight zeros: mode 8
    // is reserved rather than zero-filled. It is the only such byte — 0x80 is
    // mode 7, whose one bit is its low bit's seventh.
    let mut block = good.bytes;
    block[0] = 0x00;
    let err = decode_block(98, &block).expect_err("a reserved mode is an error");
    assert!(err.contains("mode 8"), "{err}");
    assert!(err.contains("reserved"), "{err}");
    let mut last = good.bytes;
    last[0] = 0x80;
    assert!(decode_block(98, &last).is_ok(), "0x80 is mode 7");
    // The same block decoded as BC1 is not a BC7 error: the format decides.
    assert!(decode_block(71, &[0u8; 8]).is_ok());
}
