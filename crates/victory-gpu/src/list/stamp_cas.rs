//! Compare-and-swap writes of the stamp words, so a title write that lands
//! between our ownership check and our store is never overwritten.
//!
//! `taint1` (`+0x4e9b578`, after the seal of `1ab0d245`) still crashed: the
//! title builds its 24-byte list node at `slot+8` with three stores in a fixed
//! order (`next` = 0 at `+8`, `owner` at `+16`, `count` u32 at `+24`), and a
//! check-then-write of ours that straddled them wrote the device address over
//! `owner`. Every word of ours is now stored with a CAS whose expected value
//! was read under a validated seal (re-read after it), in the node's own order:
//!
//! * a node already complete (or begun) when the seal is read breaks the seal
//!   (`next` rewrote the generation the seal covers);
//! * a node that starts after the seal check changes `+16`/`+24` before or
//!   after our CAS; before, the CAS fails; after, the title overwrites us.
//!
//! Slots are 8-aligned (the heap's are 32-aligned); an unaligned slot gets the
//! plain writes of old (tests only).

use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire}};

use super::stamp::{seal_for, seal_of};

const TRIES: usize = 8;

fn q(slot: u64, off: u64) -> Option<&'static AtomicU64> {
    let at = slot + off;
    // SAFETY: a 32-byte descriptor slot in title memory; `at` is inside it and
    // aligned for a u64 when the check holds.
    at.is_multiple_of(8).then(|| unsafe { AtomicU64::from_ptr(at as *mut u64) })
}

/// Stores size at `+12` and `addr` at `+16`; `false` if the slot is not ours
/// (or became the title's).
pub(super) fn write_size_addr(slot: u64, addr: u64, size: u32) -> bool {
    let (Some(q8), Some(q16), Some(q24)) = (q(slot, 8), q(slot, 16), q(slot, 24)) else {
        return super::stamp::owned(slot) && {
            // SAFETY: as `q`; unaligned slots only exist in tests.
            unsafe {
                ((slot + 12) as *mut u32).write_unaligned(size);
                ((slot + 16) as *mut u64).write_unaligned(addr);
            }
            true
        };
    };
    for _ in 0..TRIES {
        let old24 = q24.load(Acquire);
        let old8 = q8.load(Acquire);
        // SAFETY: as `q`.
        let i = unsafe { ((slot + 4) as *const u32).read_unaligned() };
        if (old24 >> 32) as u32 != seal_of(i, old8 as u32) {
            return false;
        }
        // `+16` is read only now that the record is known good, and the record
        // must be unchanged after it: a node's `owner` seen earlier than its
        // `next` could otherwise be matched by a later node with the same owner.
        let old16 = q16.load(Acquire);
        if q8.load(Acquire) != old8 || q24.load(Acquire) != old24 {
            continue;
        }
        let new8 = (old8 & 0xffff_ffff) | u64::from(size) << 32;
        if q8.compare_exchange(old8, new8, AcqRel, Acquire).is_err()
            || q16.compare_exchange(old16, addr, AcqRel, Acquire).is_err()
        {
            continue;
        }
        crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, slot + 12, 12);
        return true;
    }
    false
}

/// Replaces the low half of the `+24` qword (the texture slot) while `+28`
/// still carries the seal; `false` if the slot is not ours. `expect_owed`
/// additionally requires the low half to be zero (the owed stand-in).
pub(super) fn store_tex(slot: u64, value: u32, only_if_zero: bool) -> bool {
    let Some(q24) = q(slot, 24) else {
        return super::stamp::owned(slot) && {
            // SAFETY: as `q`.
            unsafe { ((slot + 24) as *mut u32).write_unaligned(value) };
            true
        };
    };
    for _ in 0..TRIES {
        let old = q24.load(Acquire);
        if (old >> 32) as u32 != seal_for(slot) || (only_if_zero && old as u32 != 0) {
            return false;
        }
        if q24
            .compare_exchange(old, (old & !0xffff_ffff) | u64::from(value), AcqRel, Acquire)
            .is_ok()
        {
            crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, slot + 24, 4);
            return true;
        }
    }
    false
}

/// Sets `+24..+32` to the owed pair (stand-in `0`, the seal) while the slot is
/// ours, from whatever texture slot it held.
pub(super) fn set_owed(slot: u64) -> bool {
    let Some(q24) = q(slot, 24) else { return false };
    for _ in 0..TRIES {
        let old = q24.load(Acquire);
        if (old >> 32) as u32 != seal_for(slot) {
            return false;
        }
        let owed = u64::from(seal_for(slot)) << 32;
        if q24.compare_exchange(old, owed, AcqRel, Acquire).is_ok() {
            crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, slot + 24, 8);
            return true;
        }
    }
    false
}

