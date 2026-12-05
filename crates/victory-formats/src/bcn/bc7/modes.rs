//! The per-mode BC7 layouts and the one decoder that walks them.
//!
//! The specification gives each mode its own field order, and every field is
//! consumed in sequence from bit 0 upward, so the decoder is a table plus one
//! pass over the block: the mode's control fields, then the endpoint columns,
//! then the P-bits, then the index planes.
//!
//! # The layout table
//!
//! [`Layout`] is the specification's mode table transcribed. What it does not
//! capture, because it is not per-mode data, is the endpoint sharing: modes 1
//! and 3 give every endpoint one P-bit and add it to all four channels, while
//! the modes with no alpha channel have three columns, so the fourth endpoint
//! value is the alpha nobody stores and reads as opaque.

use super::tables::{subset_of, weights};
use super::{Bits, Texels, expand, lerp};

/// How one mode lays out the same 128 bits.
pub(super) struct Layout {
    /// 1, 2 or 3 groups of two endpoints.
    pub(super) subsets: u8,
    /// The partition field's width: 0, 4 (mode 0) or 6.
    pub(super) partition_bits: u32,
    /// Whether modes 4 and 5's two rotation bits are present.
    pub(super) rotation: bool,
    /// Whether mode 4's index-selection bit is present.
    pub(super) index_selection: bool,
    /// Mode 4 stores its secondary plane before its primary one; mode 5, after.
    pub(super) secondary_first: bool,
    /// The colour index plane's width in bits.
    pub(super) primary_bits: u32,
    /// The alpha index plane's width, or 0 where the mode has one plane only.
    pub(super) secondary_bits: u32,
    /// Stored bits of the R, G, B and A columns; 0 is a column the mode lacks.
    pub(super) channel_bits: [u32; 4],
    /// P-bits shared by an endpoint's channels, then P-bits per endpoint.
    pub(super) pbits: [u8; 3],
    /// Mode 6 keeps this crate's earlier reading of its four-bit plane: sixteen
    /// selectors at full width, each expanded to a six-bit weight. Its fixture
    /// pins both, so only mode 6 sets this; every other mode shortens the anchor
    /// texels' indices by one bit and reads the specification's weight tables.
    pub(super) legacy_six: bool,
}

/// The eight modes, in mode order.
pub(super) const LAYOUT: [Layout; 8] = [
    // 0: three subsets, 4-bit colour plus a P-bit per endpoint, 3-bit indices.
    Layout {
        subsets: 3,
        partition_bits: 4,
        rotation: false,
        index_selection: false,
        secondary_first: false,
        primary_bits: 3,
        secondary_bits: 0,
        channel_bits: [4, 4, 4, 0],
        pbits: [0, 6, 1],
        legacy_six: false,
    },
    // 1: two subsets, 6-bit colour with one shared P-bit per subset pair.
    Layout {
        subsets: 2,
        partition_bits: 6,
        rotation: false,
        index_selection: false,
        secondary_first: false,
        primary_bits: 3,
        secondary_bits: 0,
        channel_bits: [6, 6, 6, 0],
        pbits: [2, 0, 1],
        legacy_six: false,
    },
    // 2: three subsets, 5-bit colour, no P-bits, 2-bit indices.
    Layout {
        subsets: 3,
        partition_bits: 6,
        rotation: false,
        index_selection: false,
        secondary_first: false,
        primary_bits: 2,
        secondary_bits: 0,
        channel_bits: [5, 5, 5, 0],
        pbits: [0, 0, 0],
        legacy_six: false,
    },
    // 3: two subsets, 7-bit colour plus a P-bit per endpoint, 2-bit indices.
    Layout {
        subsets: 2,
        partition_bits: 6,
        rotation: false,
        index_selection: false,
        secondary_first: false,
        primary_bits: 2,
        secondary_bits: 0,
        channel_bits: [7, 7, 7, 0],
        pbits: [0, 4, 1],
        legacy_six: false,
    },
    // 4: one subset, 5-bit colour and 6-bit alpha, dual planes, both controls.
    Layout {
        subsets: 1,
        partition_bits: 0,
        rotation: true,
        index_selection: true,
        secondary_first: true,
        primary_bits: 2,
        secondary_bits: 3,
        channel_bits: [5, 5, 5, 6],
        pbits: [0, 0, 0],
        legacy_six: false,
    },
    // 5: one subset, 7-bit colour and 8-bit alpha, a rotation and dual 2-bit
    // planes, the primary plane first.
    Layout {
        subsets: 1,
        partition_bits: 0,
        rotation: true,
        index_selection: false,
        secondary_first: false,
        primary_bits: 2,
        secondary_bits: 2,
        channel_bits: [7, 7, 7, 8],
        pbits: [0, 0, 0],
        legacy_six: false,
    },
    // 6: one subset, 7-bit channels plus a P-bit per endpoint, 4-bit plane.
    Layout {
        subsets: 1,
        partition_bits: 0,
        rotation: false,
        index_selection: false,
        secondary_first: false,
        primary_bits: 4,
        secondary_bits: 0,
        channel_bits: [7, 7, 7, 7],
        pbits: [0, 2, 1],
        legacy_six: true,
    },
    // 7: two subsets, 5-bit channels plus a P-bit per endpoint, 2-bit indices.
    Layout {
        subsets: 2,
        partition_bits: 6,
        rotation: false,
        index_selection: false,
        secondary_first: false,
        primary_bits: 2,
        secondary_bits: 0,
        channel_bits: [5, 5, 5, 5],
        pbits: [0, 4, 1],
        legacy_six: false,
    },
];

/// Decodes one block whose mode has already been read from `bits`.
pub(super) fn decode(layout: &Layout, bits: &mut Bits, out: &mut Texels) {
    let subsets = usize::from(layout.subsets);
    let partition = bits.get(layout.partition_bits) as usize;
    let rotation = if layout.rotation {
        bits.get(2) as usize
    } else {
        0
    };
    let selection = if layout.index_selection {
        bits.get(1) as usize
    } else {
        0
    };

    // Each channel's column of endpoints, in the specification's order: every
    // endpoint's red, then every endpoint's green, and so on. A mode without an
    // alpha column has three; a rotated block stores its scalar channel last.
    let mut stored = [[0u32; 4]; 6];
    for (ch, &width) in layout.channel_bits.iter().enumerate() {
        if width == 0 {
            continue;
        }
        for endpoint in stored.iter_mut().take(subsets * 2) {
            endpoint[ch] = bits.get(width);
        }
    }

    // The P-bits come after the last endpoint column: a shared pair one endpoint
    // after the other (mode 1), then one per endpoint (modes 0, 3, 6 and 7).
    let mut shared = [0u32; 2];
    for (index, p) in shared.iter_mut().enumerate() {
        if (index as u8) < layout.pbits[0] {
            *p = bits.get(1);
        }
    }
    let mut own = [0u32; 6];
    for (endpoint, p) in own.iter_mut().enumerate().take(subsets * 2) {
        if (endpoint as u8) < layout.pbits[1] {
            *p = bits.get(1);
        }
    }

    // A P-bit is the channel's next-lower bit, so it adds nothing to a column
    // that is already 8 bits: mode 5's alpha keeps its own precision.
    let mut extra = [0u32; 4];
    for (ch, &width) in layout.channel_bits.iter().enumerate() {
        if width > 0 && width < 8 && layout.pbits[2] == 1 {
            extra[ch] = 1;
        }
    }
    let mut endpoints = [[0u8; 4]; 6];
    for (endpoint, channels) in endpoints.iter_mut().enumerate().take(subsets * 2) {
        // A shared P-bit belongs to the subset, so both of its endpoints take
        // the same one; the other P-bit modes give every endpoint its own.
        let p = if layout.pbits[0] > 0 {
            shared[endpoint / 2]
        } else {
            own[endpoint]
        };
        for (ch, value) in channels.iter_mut().enumerate() {
            let width = layout.channel_bits[ch];
            if width == 0 {
                *value = 255;
                continue;
            }
            let grown = width + extra[ch];
            *value = expand(stored[endpoint][ch] << extra[ch] | (p & extra[ch]), grown);
        }
    }

    // The index planes. Mode 4 stores the secondary plane first and mode 5 the
    // primary one; both are read before any texel is interpolated.
    let mut primary = [0u32; 16];
    let mut secondary = [0u32; 16];
    let mut read = |plane: &mut [u32; 16], width: u32| {
        for (texel, index) in plane.iter_mut().enumerate() {
            let anchor = subset_of(partition, subsets, texel).1 && !layout.legacy_six;
            *index = bits.get(width - u32::from(anchor));
        }
    };
    if layout.secondary_bits > 0 && layout.secondary_first {
        read(&mut secondary, layout.secondary_bits);
    }
    read(&mut primary, layout.primary_bits);
    if layout.secondary_bits > 0 && !layout.secondary_first {
        read(&mut secondary, layout.secondary_bits);
    }

    for (texel, slot) in out.iter_mut().enumerate() {
        let (subset, _) = subset_of(partition, subsets, texel);
        let near = endpoints[subset * 2];
        let far = endpoints[subset * 2 + 1];
        // Colour and alpha each come from a plane; the index-selection bit picks
        // which of the two carries colour, and with one plane both share it.
        let colour_secondary = layout.secondary_bits > 0 && selection == 1;
        let colour_index = if colour_secondary {
            secondary[texel]
        } else {
            primary[texel]
        };
        let alpha_index = if layout.secondary_bits == 0 || selection == 1 {
            primary[texel]
        } else {
            secondary[texel]
        };
        let colour_width = if colour_secondary {
            layout.secondary_bits
        } else {
            layout.primary_bits
        };
        let alpha_width = if layout.secondary_bits > 0 && selection == 0 {
            layout.secondary_bits
        } else {
            layout.primary_bits
        };
        let (colour_weight, alpha_weight) = (
            weight(layout, colour_index, colour_width),
            weight(layout, alpha_index, alpha_width),
        );
        for (ch, value) in slot.iter_mut().enumerate() {
            // A mode with no alpha column interpolates 255 with 255 and stays
            // opaque however its indices move.
            let w = if ch == 3 { alpha_weight } else { colour_weight };
            *value = lerp(near[ch], far[ch], w);
        }
        // Rotation 1/2/3 moves the scalar (alpha) plane into R/G/B: the
        // endpoints were stored with that channel in the last column.
        if rotation != 0 {
            slot.swap(3, rotation - 1);
        }
    }
}

/// The weight of `index` in an index plane of `width` bits, out of 64.
///
/// Four bits is mode 6 alone, and the crate's earlier decoder expanded it to a
/// six-bit weight — `(i << 2) | (i >> 2)`, so index 15 is 63/64 of the way to
/// the far endpoint rather than `aWeight4`'s 60/64. Its fixture pins that
/// reading; every other width is the specification's table.
fn weight(layout: &Layout, index: u32, width: u32) -> u32 {
    if layout.legacy_six {
        return (index << 2) | (index >> 2);
    }
    weights(width).get(index as usize).copied().unwrap_or(64)
}
