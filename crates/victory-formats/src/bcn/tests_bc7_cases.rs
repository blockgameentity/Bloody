//! BC7's per-mode fixtures: the endpoint sets, the index planes, and the block
//! each mode's layout writes.
//!
//! Every block is assembled in the specification's field order, with the writer
//! in `tests_bc7`: the mode's leading zeros and one bit, the partition, the
//! rotation and index-selection fields, the endpoint columns, the P-bits, then
//! the index planes with each subset's anchor stored one bit short. The
//! expected texels are therefore arithmetic on the layout and the weight
//! tables, never a round trip through the decoder under test.

use super::tests_bc7::{
    Case, ONE_SUBSET, SUBSETS2, SUBSETS3, SUBSETS3_P5, Suite, Table, W2, W3, W6, case,
};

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

pub(super) fn mode0() -> Case {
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

pub(super) fn mode1() -> Case {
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

pub(super) fn mode2() -> Case {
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

pub(super) fn mode3() -> Case {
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

pub(super) fn mode4() -> Case {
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

pub(super) fn mode4_selected() -> Case {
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

pub(super) fn mode5() -> Case {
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

pub(super) fn mode5_rotated() -> Case {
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

pub(super) fn mode6() -> Case {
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

pub(super) fn mode7() -> Case {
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

pub(super) fn cases() -> Vec<Case> {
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

