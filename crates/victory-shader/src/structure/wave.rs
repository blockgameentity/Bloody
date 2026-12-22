//! Lane masks as the whole console wave holds them.
//!
//! [`super::structure`] may take a join of masks for a constant, and simplifies branch
//! conditions, by what every lane that *reaches* a block knows. That holds of the code we
//! emit, where a lane leaves early. The console carries a lane along with its EXEC bit off,
//! so here every join of differing masks stays an atom and nothing is simplified by reach.

use super::*;

pub struct WaveMasks {
    pub bools: Bools,
    /// Each lane's bit of a mask, by the values of its low and high dword (in wave32 both
    /// the one dword's).
    pub masks: HashMap<(Value, Value), Bool>,
    /// Per block ending in a branch: the lane's bit of what the branch tests.
    pub when: Vec<Option<Bool>>,
}

pub fn wave_masks(p: &Program) -> Result<WaveMasks, ShaderError> {
    let mut l = Lanes::new(p)?;
    l.same = same::same_masks(p);
    l.strict = p.wave64;
    l.unresolved.extend(p.blocks.iter().flat_map(|b| b.phis.iter().map(|ph| ph.value)));
    l.masks_in_order();
    if l.b.overflow {
        return Err(TOO_LARGE);
    }
    if l.apart {
        return Err(ShaderError::Isa { offset: 0, reason: "a wave64 mask whose dwords were written apart" });
    }
    Ok(WaveMasks {
        masks: l.other.iter().chain(&l.masks).map(|(&k, &m)| (k, m)).collect(),
        when: l.when,
        bools: l.b,
    })
}
