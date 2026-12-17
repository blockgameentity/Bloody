//! Clip and cull distances: what a vertex or mesh program's `exp pos1..` carry.
//!
//! `PA_CL_VS_OUT_CNTL` says which position vectors follow `pos0` (bit 21 the point size/layer/viewport vector,
//! bit 22 distances 0-3, bit 23 distances 4-7; the enabled ones take `pos1`, `pos2`, ... in that order) and
//! which distances clip (bits 0-7) or cull (bits 8-15). The host arrays hold the enabled ones only, packed.

use victory_shader::io::{Io, Target};
use victory_shader::native::StageIo;
use victory_spirv::enums::BuiltIn;

use crate::module::{Module, Variable};

const MISC: u32 = 1 << 21;
const LOW: u32 = 1 << 22;
const HIGH: u32 = 1 << 23;

/// Where one exported channel goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slot {
    pub builtin: BuiltIn,
    pub index: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Distances {
    cntl: u32,
    /// The vertex stage's own arrays; a mesh program's are members of its vertex block.
    pub clip: Option<Variable>,
    pub cull: Option<Variable>,
}

impl Distances {
    pub fn of(stage_io: &StageIo, io: &Io) -> Self {
        let cntl = match stage_io {
            StageIo::Vs { clip_cntl, .. } => *clip_cntl,
            StageIo::Ms(ms) => ms.clip_cntl,
            _ => 0,
        };
        let mut this = Self { cntl, ..Self::default() };
        // Only distances some export writes: an array nobody writes clips on undefined values.
        let mut written = 0;
        for export in &io.exports {
            if let Target::Position(n @ 1..) = export.target
                && let Some(base) = this.base(n)
            {
                written |= 0xf << base;
            }
        }
        this.cntl &= !0xffff | written | written << 8;
        this
    }

    pub fn clip_count(self) -> u32 {
        (self.cntl & 0xff).count_ones()
    }

    pub fn cull_count(self) -> u32 {
        (self.cntl >> 8 & 0xff).count_ones()
    }

    pub fn declare(&mut self, module: &mut Module) {
        if self.clip_count() > 0 {
            self.clip = Some(module.distances(BuiltIn::ClipDistance, self.clip_count()));
        }
        if self.cull_count() > 0 {
            self.cull = Some(module.distances(BuiltIn::CullDistance, self.cull_count()));
        }
    }

    /// The first distance of `exp pos<n>`, or `None` where that vector holds no distances.
    fn base(self, n: u8) -> Option<u32> {
        let mut vectors = [(MISC, None), (LOW, Some(0)), (HIGH, Some(4))]
            .into_iter()
            .filter(|(bit, _)| self.cntl & bit != 0);
        vectors.nth(usize::from(n).checked_sub(1)?)?.1
    }

    /// The host array elements channel `k` of `exp pos<n>` writes: clip, cull, or (not enabled) none.
    pub fn slots(self, n: u8, k: u32) -> impl Iterator<Item = Slot> {
        let bit = self.base(n).map(|base| base + k);
        [(BuiltIn::ClipDistance, self.cntl & 0xff), (BuiltIn::CullDistance, self.cntl >> 8 & 0xff)]
            .into_iter()
            .filter_map(move |(builtin, mask)| {
                let bit = bit?;
                (mask >> bit & 1 != 0).then(|| Slot { builtin, index: (mask & ((1 << bit) - 1)).count_ones() })
            })
    }

    /// The member of a mesh program's vertex block that holds `builtin`.
    pub fn member(self, builtin: BuiltIn) -> u32 {
        1 + u32::from(builtin == BuiltIn::CullDistance && self.clip_count() > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slots(cntl: u32, n: u8, k: u32) -> Vec<(BuiltIn, u32)> {
        let d = Distances { cntl, ..Distances::default() };
        d.slots(n, k).map(|s| (s.builtin, s.index)).collect()
    }

    #[test]
    fn the_title_s_own_control_words() {
        // One clip distance, four, and the heightmap decals' four cull distances.
        assert_eq!(slots(0x40_0001, 1, 0), [(BuiltIn::ClipDistance, 0)]);
        assert_eq!(slots(0x40_0001, 1, 1), []);
        assert_eq!(slots(0x40_000f, 1, 3), [(BuiltIn::ClipDistance, 3)]);
        assert_eq!(slots(0x40_0f00, 1, 2), [(BuiltIn::CullDistance, 2)]);
        assert_eq!(slots(0x40_000f, 2, 0), []);
    }

    #[test]
    fn vectors_take_the_next_position_export_and_gaps_are_packed() {
        // Misc vector first, then distances 0-3, then 4-7.
        let all = MISC | LOW | HIGH | 0b1010_0001 | 0b10 << 8;
        assert_eq!(slots(all, 1, 0), []);
        assert_eq!(slots(all, 2, 0), [(BuiltIn::ClipDistance, 0)]);
        assert_eq!(slots(all, 2, 1), [(BuiltIn::CullDistance, 0)]);
        assert_eq!(slots(all, 3, 1), [(BuiltIn::ClipDistance, 1)]);
        assert_eq!(slots(all, 3, 3), [(BuiltIn::ClipDistance, 2)]);
        // No vector enabled: whatever `pos1` carries is not read.
        assert_eq!(slots(0xf, 1, 0), []);
    }
}
