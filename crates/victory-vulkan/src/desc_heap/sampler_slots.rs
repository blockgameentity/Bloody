//! Sampler heap slots of the S# a heap-form module names (`VICTORY_SAMPLER_STATE=1`).
//!
//! Two ranges of the mirror's sampler heap (G4: 4,080 slots, slot 0 the shared stand-in):
//!
//! - **Literal S#** (`1..SAMPLER_FIRST_HASHED`): a heap-form module holds each literal S#
//!   as a specialization constant (named like the legacy path's,
//!   `victory_shader::sampler_spec`); at module creation [`slot_of`] gives it the slot this
//!   S# was written at. The first choice is a pure function of the canonical words (the
//!   stateless dense index folded into the range) so a warm and a run agree; only a
//!   collision probes on.
//! - **Run-time S#** (`SAMPLER_FIRST_HASHED..`): the shader hashes the four S# words (the
//!   legacy bucket) and takes `SAMPLER_FIRST_HASHED + bucket % SAMPLER_HASHED_SLOTS`;
//!   [`learn_bucket`] writes the sampler there when the host learns the words. Two S# on
//!   one slot keep the first (counted), as the legacy bucket array does.
//!
//! Slot 0 is the answer when no heap is bound or a range is full.

use ash::vk;
use victory_shader::emit::{SAMPLER_FIRST_HASHED, SAMPLER_HASHED_SLOTS};
use victory_shader::sampler_state::{canonical, dense_index, index};

use crate::descriptor::fx::FxHashMap;
use crate::sampler_state::{Caps, create_info, reduction_mode};

static CAPS: std::sync::OnceLock<Caps> = std::sync::OnceLock::new();
static LITERAL: parking_lot::RwLock<Option<FxHashMap<u32, [u32; 4]>>> =
    parking_lot::RwLock::new(None);
static HASHED: parking_lot::RwLock<Option<FxHashMap<u32, [u32; 4]>>> =
    parking_lot::RwLock::new(None);
/// Run-time S# that landed on a slot another S# holds.
pub static COLLISIONS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Remembers the adapter's sampler limits; called once the mirror is open.
pub fn init(device: &crate::device::Device) {
    let _ = CAPS.set(Caps::query(device));
}

/// First-choice literal slot of canonical words `w`: stateless, in `1..SAMPLER_FIRST_HASHED`.
pub fn preferred(w: [u32; 4]) -> u32 {
    1 + dense_index(w, false) % (SAMPLER_FIRST_HASHED - 1)
}

/// The hashed-range slot of a run-time S# bucket (`index(w, false)`), as the shader computes it.
pub fn hashed_slot(bucket: u32) -> u32 {
    SAMPLER_FIRST_HASHED + bucket % SAMPLER_HASHED_SLOTS
}

fn write(slot: u32, w: [u32; 4], caps: Caps) -> bool {
    let mut info: vk::SamplerCreateInfo<'static> = create_info(w, false, caps);
    let mut reduction = vk::SamplerReductionModeCreateInfo::default();
    if let Some(mode) = reduction_mode(w, false, caps) {
        reduction.reduction_mode = mode;
        info.p_next = std::ptr::from_ref(&reduction).cast();
    }
    super::with(|m| match m.write_sampler(slot, &info) {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!("heap sampler slot {slot}: {e}");
            false
        }
    }) == Some(true)
}

/// The slot holding the literal S# `w` (plain sampling): writes the sampler there on
/// first use. `0` (the stand-in) when no mirror is open or no slot is free.
pub fn slot_of(w: [u32; 4]) -> u32 {
    let key = canonical(w, false);
    let Some(&caps) = CAPS.get() else {
        return 0;
    };
    let start = preferred(key);
    {
        let guard = LITERAL.read();
        if let Some(taken) = guard.as_ref() {
            let mut slot = start;
            for _ in 1..SAMPLER_FIRST_HASHED {
                match taken.get(&slot) {
                    Some(have) if *have == key => return slot,
                    Some(_) => slot = 1 + slot % (SAMPLER_FIRST_HASHED - 1),
                    None => break,
                }
            }
        }
    }
    let mut guard = LITERAL.write();
    let taken = guard.get_or_insert_with(FxHashMap::default);
    let mut slot = start;
    for _ in 1..SAMPLER_FIRST_HASHED {
        match taken.get(&slot) {
            Some(have) if *have == key => return slot,
            Some(_) => slot = 1 + slot % (SAMPLER_FIRST_HASHED - 1),
            None => {
                if !write(slot, key, caps) {
                    return 0;
                }
                taken.insert(slot, key);
                return slot;
            }
        }
    }
    tracing::warn!("the literal sampler range of the heap is full: an S# samples as the stand-in");
    0
}

/// The host learned S# `w` (a run-time one, words read from a table): writes its sampler at
/// the hashed slot a shader computing the hash reads.
pub fn learn_bucket(w: [u32; 4]) {
    let Some(&caps) = CAPS.get() else {
        return;
    };
    let key = canonical(w, false);
    let slot = hashed_slot(index(w, false));
    {
        let guard = HASHED.read();
        if guard.as_ref().and_then(|t| t.get(&slot)) == Some(&key) {
            return;
        }
    }
    let mut guard = HASHED.write();
    let taken = guard.get_or_insert_with(FxHashMap::default);
    match taken.get(&slot) {
        Some(have) if *have == key => {}
        Some(_) => {
            COLLISIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        None => {
            if write(slot, key, caps) {
                taken.insert(slot, key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_choice_is_stateless_and_in_the_literal_range() {
        let w = [0x92, 0xc0_0000, 0x1450_0000, 0];
        assert_eq!(preferred(w), preferred(w));
        assert!((1..SAMPLER_FIRST_HASHED).contains(&preferred(w)));
    }

    #[test]
    fn the_hashed_range_never_meets_the_literal_one() {
        for bucket in [0, 1, 4078, 4079, 16383, 12345] {
            let s = hashed_slot(bucket);
            assert!((SAMPLER_FIRST_HASHED..victory_shader::emit::SAMPLER_USER_SLOTS).contains(&s), "{s}");
        }
    }

    #[test]
    fn no_mirror_means_the_stand_in() {
        assert_eq!(slot_of([1, 2, 3, 4]), 0);
        learn_bucket([1, 2, 3, 4]); // nothing to write to: no panic
    }
}
