//! Whether a place being recorded can be a note of other memory, without the notes' lock.
//!
//! Every indirect call, copy and index bind asks that while there are notes (`args::note_all`), and nearly always the answer is no: the place was never
//! noted, or it means what it meant. A read lock for it is one cache line that all recording threads write, and a submission that searches its commands
//! holds the lock meanwhile (`notes_bench.rs` has the prices).
//!
//! A slot is 0 (no note hashes here), the tag of the one note that does, or [`MANY`]. It is written only with the notes' write lock held, so a slot that is
//! 0 or the caller's own tag says what the map would have said at that moment; everything else asks the map.

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};

use super::args::Place;

const BITS: u32 = 15;
/// Several notes share the slot, until [`Slots::clear`].
const MANY: u64 = u64::MAX;

pub(super) struct Slots([AtomicU64; 1 << BITS]);

#[inline]
fn mix(h: u64, v: u64) -> u64 {
    let h = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ (h >> 32)
}

#[inline]
fn hash(place: Place) -> u64 {
    mix(mix(0, place.0), place.1)
}

/// Never 0 or [`MANY`].
#[inline]
fn tag(hash: u64, address: u64) -> u64 {
    mix(hash, address) & !(1 << 63) | 1
}

impl Slots {
    pub(super) const fn new() -> Slots {
        Slots([const { AtomicU64::new(0) }; 1 << BITS])
    }

    #[inline]
    fn at(&self, hash: u64) -> &AtomicU64 {
        &self.0[(hash.wrapping_mul(0xd6e8_feb8_6659_fd93) >> (64 - BITS)) as usize]
    }

    /// `false`: no note says that `place` is anything but `address`.
    #[inline]
    pub(super) fn may_differ(&self, place: Place, address: u64) -> bool {
        let h = hash(place);
        let slot = self.at(h).load(Acquire);
        slot != 0 && slot != tag(h, address)
    }

    /// `place` is noted as `address`; `old`: its note before. The write lock is held.
    pub(super) fn enter(&self, place: Place, old: Option<u64>, address: u64) {
        let h = hash(place);
        let (slot, new) = (self.at(h), tag(h, address));
        let now = slot.load(Acquire);
        let own = now == 0 || now == new || old.is_some_and(|o| now == tag(h, o));
        slot.store(if own { new } else { MANY }, Release);
    }

    /// The note of `place`, `address`, is gone. The write lock is held.
    pub(super) fn left(&self, place: Place, address: u64) {
        let h = hash(place);
        let slot = self.at(h);
        if slot.load(Acquire) == tag(h, address) {
            slot.store(0, Release);
        }
    }

    /// Every note is gone. The write lock is held.
    pub(super) fn clear(&self) {
        self.0.iter().for_each(|s| s.store(0, Release));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustc_hash::FxHashMap;

    /// Against a map, over a random run with far more notes than slots in places: "no" is never wrong, and is the usual answer while there are few.
    #[test]
    fn it_never_denies_a_note_of_other_memory() {
        let (slots, mut notes) = (Box::new(Slots::new()), FxHashMap::<Place, u64>::default());
        let mut x = 1u64;
        let mut next = |n: u64| {
            x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (x >> 33) % n
        };
        for round in 0..400_000 {
            let place = (next(40), next(1_500) * 0x20);
            let address = 0x7000_0000_0000 + next(3) * 0x1_0000;
            match next(8) {
                0..=2 => {
                    let old = notes.insert(place, address);
                    slots.enter(place, old, address);
                }
                3 => {
                    if let Some(old) = notes.remove(&place) {
                        slots.left(place, old);
                    }
                }
                _ => {
                    let differs = notes.get(&place).is_some_and(|a| *a != address);
                    assert!(!differs || slots.may_differ(place, address), "round {round}");
                }
            }
            if round % 150_000 == 149_999 {
                notes.clear();
                slots.clear();
            }
        }
        notes.clear();
        slots.clear();
        for i in 0..2_000u64 {
            slots.enter((7, i * 0x40), None, i);
        }
        let asked = (0..100_000u64).filter(|i| slots.may_differ((8, i * 0x40), 5)).count();
        assert!(asked < 10_000, "{asked} of 100000 other places ask the map");
        let same = (0..2_000u64).filter(|i| slots.may_differ((7, i * 0x40), *i)).count();
        assert!(same < 200, "{same} of 2000 unchanged places ask the map");
    }
}
