//! Cross-lane reads of a constant shape as the subgroup operation that names the shape.
//!
//! A DPP16 control, a DPP8 selector and a `ds_swizzle_b32` pattern are all a constant
//! permutation of the lanes of a group of 32 (`dpp.rs`, `lds.rs`), which the generic path
//! emits as `OpGroupNonUniformShuffle` with a lane index computed per lane (5-8 ALU
//! instructions of index arithmetic, then an indexed shuffle). Most of the title's are one
//! of three shapes (archive census, 2026-12-12: 100,373 quad broadcasts as `ds_swizzle`
//! `0x8000/0x8055/0x80aa` and bitmask `0x1c/0x3c/0x5c`; 30,179 quad xors `quad_perm:[1,0,3,2]`,
//! `[2,3,0,1]`, `[3,2,1,0]`; xor swizzles `0x41f`, `0x81f`, `0x201f`, ...):
//!
//! * the identity: the value itself, no operation;
//! * `lane ^ m` for every lane: `OpGroupNonUniformShuffleXor` with a constant mask (NVIDIA:
//!   one `SHFL.BFLY` with an immediate; RADV/ACO lowers a constant xor below 32 to a DPP
//!   or `ds_swizzle`, not a `ds_bpermute`, which matters on the Deck);
//! * lane `k` of the own quad: `OpGroupNonUniformQuadBroadcast` in compute and pixel
//!   programs (the stages Vulkan guarantees quad operations in, given the `QUAD` subgroup
//!   feature every Vulkan 1.1+ desktop driver and RADV report), else `Shuffle` of
//!   `(lane & !3) | k` (two instructions of index instead of six).
//!
//! Every shape stays inside the lane's group of 32, so the operation is the same at host
//! wave 32 and 64 (the Deck) and never crosses the two host subgroups of a split wave64.
//! An inactive source lane is undefined for these operations exactly as for `Shuffle`:
//! nothing changes there. `VICTORY_LANE_NATIVE=0` keeps the generic path (keyed).
//!
//! The idea of reading a quad's neighbours as native `lane ^ 1` / `lane ^ 2` exchanges comes
//! from vodka (skuza-oss/vodka, GPL-3.0, a fork of larp), `shaders/replace/f0c91b4d2578f5bf.compute.hlsl`
//! (`CS_GenerateMaterialMasks`, "quad reduction uses native WaveReadLaneAt(v, lane ^ 1)"); the
//! classification here is ours and general.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::ops::Capability;

use super::{Emitter, Stage};

/// Whether the shapes are emitted natively (`VICTORY_LANE_NATIVE`, default on).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_LANE_NATIVE").is_some_and(|v| v == "0")
}

/// The source lane of each lane of a group of 32; lane `l` of a wider wave reads
/// `(l & !31) | table[l & 31]`.
pub(crate) type Table = [u8; 32];

/// A permutation's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Identity,
    Xor(u32),
    QuadBroadcast(u32),
}

/// The shape of `t`, if it is one of the three.
pub(crate) fn classify(t: &Table) -> Option<Shape> {
    let x = u32::from(t[0]);
    if (0..32u32).all(|l| u32::from(t[l as usize]) == l ^ x) {
        return Some(if x == 0 { Shape::Identity } else { Shape::Xor(x) });
    }
    if x < 4 && (0..32u32).all(|l| u32::from(t[l as usize]) == (l & !3) | x) {
        return Some(Shape::QuadBroadcast(x));
    }
    None
}

fn table(f: impl Fn(u32) -> u32) -> Table {
    let mut t = [0u8; 32];
    for (l, slot) in t.iter_mut().enumerate() {
        *slot = (f(l as u32) & 31) as u8;
    }
    t
}

/// The permutation of a DPP16 control that always writes (no `row_shl`/`row_shr` bound and
/// no `row_bcast31`, whose source leaves the group of 32), as `dpp_index` computes it.
pub(crate) fn dpp16_table(ctrl: u16) -> Option<Table> {
    let c = u32::from(ctrl);
    let row = |l: u32| l & 0x30;
    let within = |l: u32| l & 0xF;
    Some(match ctrl {
        0x000..=0x0FF => table(|l| (l & !3) | (c >> (2 * (l & 3)) & 3)),
        0x121..=0x12F => table(|l| row(l) | (within(l).wrapping_sub(c & 0xF) & 0xF)),
        0x140 => table(|l| row(l) | (15 - within(l))),
        0x141 => table(|l| row(l) | (l & 8) | (7 - (l & 7))),
        0x142 => table(|l| row(l) | 15),
        0x150..=0x15F => table(|l| row(l) | (c & 0xF)),
        0x160..=0x16F => table(|l| row(l) | (within(l) ^ (c & 0xF))),
        _ => return None,
    })
}

/// The permutation of a DPP8 selector (`dpp8_index`).
pub(crate) fn dpp8_table(sel: u32) -> Table {
    table(|l| (l & !7) | (sel >> (3 * (l & 7)) & 7))
}

/// The permutation of a `ds_swizzle_b32` pattern (`lds.rs`): quad mode for `0x8000` set,
/// else bitmask mode `((lane & and) | or) ^ xor` inside the group of 32.
pub(crate) fn swizzle_table(pattern: u16) -> Table {
    let p = u32::from(pattern);
    if p & 0x8000 != 0 {
        table(|l| (l & !3) | (p >> (2 * (l & 3)) & 3))
    } else {
        table(|l| ((l & p & 0x1F) | (p >> 5 & 0x1F)) ^ (p >> 10 & 0x1F))
    }
}

impl Emitter<'_> {
    /// `value` permuted by `t`, as the operation its shape names; `None` for any other shape
    /// (or with the switch off, or no subgroup built-in declared): the caller's generic path.
    pub(crate) fn lane_native(&mut self, b: &mut Builder, value: Id, t: &Table) -> Option<Id> {
        if !self.lane_native_on || self.interface.subgroup_lane().is_none() {
            return None;
        }
        let i32_ = self.types.i32_;
        let group = b.constant_u32(super::dpp::SUBGROUP);
        Some(match classify(t)? {
            Shape::Identity => value,
            Shape::Xor(m) => {
                let mask = b.constant_u32(m);
                b.group_shuffle_xor(i32_, group, value, mask)
            }
            Shape::QuadBroadcast(k) if matches!(self.stage(), Stage::Compute | Stage::Pixel) => {
                if !self.quad_cap {
                    self.quad_cap = true;
                    b.capability(Capability::GroupNonUniformQuad);
                }
                let index = b.constant_u32(k);
                b.group_quad_broadcast(i32_, group, value, index)
            }
            Shape::QuadBroadcast(k) => {
                let u32_ = self.types.u32_;
                let lane = self.lane_index(b).ok()?;
                let lane = b.bitcast(u32_, lane);
                let base = b.constant_u32(!3u32);
                let base = b.bitwise_and(u32_, lane, base);
                let k = b.constant_u32(k);
                let index = b.bitwise_or(u32_, base, k);
                b.group_shuffle(i32_, group, value, index)
            }
        })
    }

    /// Whether a DPP16 with these masks writes every lane it runs in: full row and bank
    /// masks, and no `row_shl`/`row_shr` source bound out of the row with `bound_ctrl`
    /// clear. Then the destination's old word is never kept and no select is needed.
    pub(crate) fn dpp_writes_all(&self, ctrl: u16, row_mask: u8, bank_mask: u8, bound_ctrl: bool) -> bool {
        self.lane_native_on
            && row_mask & 0xF == 0xF
            && bank_mask & 0xF == 0xF
            && (bound_ctrl || !matches!(ctrl, 0x101..=0x10F | 0x111..=0x11F))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_of_the_title_patterns() {
        // quad_perm xors and the identity.
        assert_eq!(dpp16_table(0xB1).and_then(|t| classify(&t)), Some(Shape::Xor(1)));
        assert_eq!(dpp16_table(0x4E).and_then(|t| classify(&t)), Some(Shape::Xor(2)));
        assert_eq!(dpp16_table(0x1B).and_then(|t| classify(&t)), Some(Shape::Xor(3)));
        assert_eq!(dpp16_table(0xE4).and_then(|t| classify(&t)), Some(Shape::Identity));
        // quad_perm broadcasts.
        assert_eq!(dpp16_table(0x00).and_then(|t| classify(&t)), Some(Shape::QuadBroadcast(0)));
        assert_eq!(dpp16_table(0xFF).and_then(|t| classify(&t)), Some(Shape::QuadBroadcast(3)));
        // row_mirror = xor 15, row_half_mirror = xor 7, row_xmask:5 = xor 5.
        assert_eq!(dpp16_table(0x140).and_then(|t| classify(&t)), Some(Shape::Xor(15)));
        assert_eq!(dpp16_table(0x141).and_then(|t| classify(&t)), Some(Shape::Xor(7)));
        assert_eq!(dpp16_table(0x165).and_then(|t| classify(&t)), Some(Shape::Xor(5)));
        // Bounded shifts and bcast31 are not tabled; ror and share are not one of the shapes.
        assert_eq!(dpp16_table(0x111), None);
        assert_eq!(dpp16_table(0x143), None);
        assert_eq!(dpp16_table(0x121).and_then(|t| classify(&t)), None);
        // DPP8: [1,0,3,2,5,4,7,6] = xor 1; [2,2,0,0,6,6,4,4] is not a shape.
        let sel = |s: [u32; 8]| s.iter().enumerate().fold(0, |a, (i, v)| a | v << (3 * i));
        assert_eq!(classify(&dpp8_table(sel([1, 0, 3, 2, 5, 4, 7, 6]))), Some(Shape::Xor(1)));
        assert_eq!(classify(&dpp8_table(sel([2, 2, 0, 0, 6, 6, 4, 4]))), None);
        // ds_swizzle: quad mode broadcasts, bitmask broadcasts and xors.
        for (pattern, shape) in [
            (0x8000, Shape::QuadBroadcast(0)),
            (0x8055, Shape::QuadBroadcast(1)),
            (0x80AA, Shape::QuadBroadcast(2)),
            (0x80B1, Shape::Xor(1)),
            (0x001C, Shape::QuadBroadcast(0)),
            (0x003C, Shape::QuadBroadcast(1)),
            (0x005C, Shape::QuadBroadcast(2)),
            (0x041F, Shape::Xor(1)),
            (0x201F, Shape::Xor(8)),
            (0x481F, Shape::Xor(18)),
            (0x001F, Shape::Identity),
        ] {
            assert_eq!(classify(&swizzle_table(pattern)), Some(shape), "{pattern:#x}");
        }
        assert_eq!(classify(&swizzle_table(0x80F5)), None);
    }
}
