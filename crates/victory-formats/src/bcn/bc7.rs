//! BC7 blocks: every mode, from the D3D block-compression specification.
//!
//! A BC7 block is not one format with parameters but seven layouts of the same
//! 128 bits. The mode is the number of leading zero bits of the block's first
//! byte (mode 6 is `0x40`, mode 7 `0x80`), and it decides the subset count, the
//! partition field, whether there is a rotation or index-selection field, how
//! many bits each endpoint channel has, where the P-bits sit, and the width of
//! each index plane. [`modes`] holds the per-mode layout table and the decoder;
//! [`tables`] holds the partition and weight tables.
//!
//! Two rules bite hardest, and both are silent when wrong:
//!
//! * **The anchor texels carry one fewer index bit.** Subset 0's anchor is
//!   texel 0 and each later subset's is the texel its partition row marks, so
//!   an index plane read at full width desynchronises at the first anchor and
//!   every index after it is wrong.
//! * **An index is a weight out of 64, not a fraction of the index range.**
//!   `aWeight4[15]` is 60, so a four-bit plane never quite reaches the far
//!   endpoint.
//!
//! Modes 0-5 and 7 apply both; mode 6 keeps the sixteen four-bit selector
//! layout its existing fixture pins, which is why it reads that plane at full
//! width ([`modes::Layout::anchor_bits`]).

mod modes;
mod partitions;
pub(in crate::bcn) mod tables;

#[cfg(test)]
#[path = "tests_bc7.rs"]
mod tests_bc7;

#[cfg(test)]
#[path = "tests_bc7_cases.rs"]
mod tests_bc7_cases;

use super::{Texels, unorm};

/// A cursor over one block's 128 bits, least significant bit first, which is
/// the specification's order: every field follows the one before it.
pub(in crate::bcn) struct Bits {
    low: u64,
    high: u64,
    at: u32,
}

impl Bits {
    pub(in crate::bcn) fn new(block: &[u8; 16]) -> Self {
        let mut low = [0u8; 8];
        low.copy_from_slice(&block[..8]);
        let mut high = [0u8; 8];
        high.copy_from_slice(&block[8..]);
        Self {
            low: u64::from_le_bytes(low),
            high: u64::from_le_bytes(high),
            at: 0,
        }
    }

    /// The next `width` bits, first bit least significant. A field a layout
    /// asks for past bit 127 reads as zero rather than panicking: a malformed
    /// block still has to decode to something.
    pub(in crate::bcn) fn get(&mut self, width: u32) -> u32 {
        let mut value = 0;
        for bit in 0..width {
            value |= u32::from(self.bit(self.at + bit)) << bit;
        }
        self.at += width;
        value
    }

    /// The mode: the number of leading zero bits, consumed as it counts them.
    pub(super) fn cumulative_mode(&mut self) -> u8 {
        let mut mode = 0u8;
        while mode < 8 && self.get(1) == 0 {
            mode += 1;
        }
        mode
    }

    fn bit(&self, at: u32) -> u8 {
        if at < 64 {
            (self.low >> at) as u8 & 1
        } else if at < 128 {
            (self.high >> (at - 64)) as u8 & 1
        } else {
            0
        }
    }
}

/// A stored endpoint channel of `bits` bits grown to 8 by replicating its top
/// bits into the vacated low ones: 5-bit 31 is 255, not 248.
pub(super) fn expand(value: u32, bits: u32) -> u8 {
    if bits == 0 {
        return 255;
    }
    let shifted = value << (8 - bits);
    (shifted | (shifted >> bits)) as u8
}

/// One 16-byte BC7 block. A mode number above 7 is reserved and an error; a
/// reserved mode decodes to a plausible picture otherwise.
pub(super) fn block(block: &[u8; 16], out: &mut Texels) -> Result<(), String> {
    let mut bits = Bits::new(block);
    let mode = bits.cumulative_mode();
    let layout = modes::LAYOUT
        .get(usize::from(mode))
        .ok_or_else(|| format!("BC7 mode {mode} is reserved, not a block layout"))?;
    modes::decode(layout, &mut bits, out);
    Ok(())
}

/// One eight-bit channel of an interpolation between endpoint channels `near`
/// and `far` by `weight` of 64, rounded as the specification does.
pub(super) fn lerp(near: u8, far: u8, weight: u32) -> f32 {
    let value = ((64 - weight) * u32::from(near) + weight * u32::from(far) + 32) >> 6;
    unorm(value as u8)
}
