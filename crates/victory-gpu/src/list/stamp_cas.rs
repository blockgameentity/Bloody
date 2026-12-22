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

/// Whether the slot already carries exactly these stamp words under its own
/// seal: size at `+12`, `addr` at `+16` and `word6` at `+24`. A stamp that finds
/// them there has nothing to write (a table the title filled by copying stamped
/// heap records, or one stamped before and bound again).
pub(super) fn holds(slot: u64, addr: u64, size: u32, word6: u32) -> bool {
    let (Some(q8), Some(q16), Some(q24)) = (q(slot, 8), q(slot, 16), q(slot, 24)) else {
        return false;
    };
    let w8 = q8.load(Acquire);
    let w24 = q24.load(Acquire);
    let w16 = q16.load(Acquire);
    if (w8 >> 32) as u32 != size || w24 as u32 != word6 || (w16 != addr && !crate::resource::title_stamp::stands_for(w16, addr)) {
        return false;
    }
    // SAFETY: as `q`.
    let i = unsafe { ((slot + 4) as *const u32).read_unaligned() };
    (w24 >> 32) as u32 == seal_of(i, w8 as u32) && q8.load(Acquire) == w8 && q24.load(Acquire) == w24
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
        // A texture-only change needs no exclusive access to the first two
        // words. Keep both CAS operations if either word actually changes.
        if old8 == new8 && old16 == addr {
            return true;
        }
        if title_pointer(old16) {
            note_odd("size_addr", slot, old8, old16, old24);
            if super::stamp::live_vulkan() {
                return false;
            }
        }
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
        if !only_if_zero && old as u32 == value {
            return true;
        }
        if let (Some(q8), Some(q16)) = (q(slot, 8), q(slot, 16)) {
            let old16 = q16.load(Acquire);
            if title_pointer(old16) {
                note_odd("store_tex", slot, q8.load(Acquire), old16, old);
                if super::stamp::live_vulkan() {
                    return false;
                }
            }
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
        if let (Some(q8), Some(q16)) = (q(slot, 8), q(slot, 16)) {
            let old16 = q16.load(Acquire);
            if title_pointer(old16) {
                note_odd("set_owed", slot, q8.load(Acquire), old16, old);
                if super::stamp::live_vulkan() {
                    return false;
                }
            }
        }
        let owed = old & !0xffff_ffff;
        if q24.compare_exchange(old, owed, AcqRel, Acquire).is_ok() {
            crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, slot + 24, 8);
            return true;
        }
    }
    false
}


/// Whether `v` is shaped like a pointer into the title's own memory (its XMem
/// arenas sit at 0xf0_0000_0000.., its heap at 0x200_0000_0000..) and so cannot be
/// what a stale stamp left at `+16` (a device address).
pub(super) fn title_pointer(v: u64) -> bool {
    matches!(v >> 32, 0xf0..=0xff | 0x200)
}

static ODD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many of our writes found a title pointer where a stale stamp's device
/// address should be (`stamp.odd_old` in the counters).
pub(crate) fn odd_count() -> u64 {
    ODD.load(std::sync::atomic::Ordering::Relaxed)
}

/// Counts and logs (the first 32) a stamp write that found `old16` shaped like
/// a title pointer at `+16`: the slot is probably a list node of the title's
/// page allocator (`+0x4e9b480`), not a descriptor, and our write is the one
/// that leaves `owner` = a device address (`+0x4e9b54a`, `bin0-1`).
fn note_odd(what: &str, slot: u64, old8: u64, old16: u64, old24: u64) {
    if !title_pointer(old16) {
        return;
    }
    let n = ODD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 32 {
        tracing::warn!(
            what,
            slot = format_args!("{slot:#x}"),
            old8 = format_args!("{old8:#x}"),
            old16 = format_args!("{old16:#x}"),
            old24 = format_args!("{old24:#x}"),
            "a stamp write found a title pointer at +16: the slot looks like a list node, not a descriptor"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_pointers_are_told_from_device_addresses() {
        let _serial = crate::test_serial::lock();
        assert!(title_pointer(0xf3_bad8_d518));
        assert!(title_pointer(0x200_4bd2_0ff0));
        assert!(!title_pointer(0x4_fd20_0000));
        assert!(!title_pointer(0));
    }
}
