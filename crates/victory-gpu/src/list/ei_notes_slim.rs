//! Zero-`RefCell`, zero-indirection inline TLS fast path for [`super::ei_notes`] under
//! `VICTORY_HOOKS_SLIM_V2=1`.
//!
//! Stores single-page (`lo == hi`) verified non-tile page indices in a 32-slot direct-mapped
//! `Cell<u64>` array plus split `last_addr`/`last_ctr` slots, all keyed by the thread's last
//! quiescent (even) `owns_generation()`. Total inline TLS size: 280 bytes (vs 3 KiB previously),
//! zero heap allocation on the hit path, zero `RefCell` borrow-flag writes, and zero `Box` chase.
//! Cross-page, byte-exact, odd-generation, and miss paths fall through to the existing
//! `FAST_MISS` / `DONE` / `memoised_gen_key` logic in `ei_notes.rs`.

use std::cell::Cell;

use super::{both, fast_get, fast_slot, memoised_gen_key};
use crate::phys::vram_tiles::written::args;

const _: () = assert!(victory_devmem::GRANULE == (1 << 16));

const SLOTS: usize = 32;
const MASK: usize = SLOTS - 1;
const PAGE_KEY_BIT: u64 = 1u64 << 63;

#[inline]
fn slot(page: u64) -> usize {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as usize & MASK
}

/// Returns the 64 KiB page index when `[start, start + len)` is a valid single-page range
/// eligible for page-keyed memoization.
#[inline]
pub(super) fn single_page(start: u64, len: u64) -> Option<u64> {
    if start < 0x10000 || len == 0 || len > args::RANGE_MOST {
        return None;
    }
    let end = start.checked_add(len - 1)?;
    let lo = start >> 16;
    let hi = end >> 16;
    (lo == hi).then_some(lo)
}

struct SlimCache {
    /// Last quiescent (even) `owns_generation()`, or `u64::MAX` when empty.
    epoch: Cell<u64>,
    last_addr: Cell<u64>,
    last_ctr: Cell<u64>,
    slots: [Cell<u64>; SLOTS],
}

impl SlimCache {
    const fn new() -> Self {
        Self {
            epoch: Cell::new(u64::MAX),
            last_addr: Cell::new(0),
            last_ctr: Cell::new(0),
            slots: [const { Cell::new(0) }; SLOTS],
        }
    }

    #[inline]
    fn clear_for(&self, epoch: u64) {
        self.epoch.set(epoch);
        self.last_addr.set(0);
        self.last_ctr.set(0);
        for s in &self.slots {
            s.set(0);
        }
    }

    #[inline]
    fn hit_one(&self, page: u64, epoch: u64, is_ctr: bool) -> bool {
        if self.epoch.get() != epoch {
            self.clear_for(epoch);
            return false;
        }
        let last = if is_ctr { &self.last_ctr } else { &self.last_addr };
        if last.get() == page {
            return true;
        }
        if self.slots[slot(page)].get() == page {
            last.set(page);
            return true;
        }
        false
    }

    #[inline]
    fn hit_pair(&self, addr_page: u64, ctr_page: u64, epoch: u64) -> (bool, bool) {
        if self.epoch.get() != epoch {
            self.clear_for(epoch);
            return (false, false);
        }
        let ah = if self.last_addr.get() == addr_page {
            true
        } else if self.slots[slot(addr_page)].get() == addr_page {
            self.last_addr.set(addr_page);
            true
        } else {
            false
        };
        if addr_page == ctr_page {
            return (ah, ah);
        }
        let ch = if self.last_ctr.get() == ctr_page {
            true
        } else if self.slots[slot(ctr_page)].get() == ctr_page {
            self.last_ctr.set(ctr_page);
            true
        } else {
            false
        };
        (ah, ch)
    }

    #[inline]
    fn insert(&self, page: u64, epoch: u64, is_ctr: bool) {
        if self.epoch.get() != epoch {
            self.clear_for(epoch);
        }
        self.slots[slot(page)].set(page);
        if is_ctr {
            self.last_ctr.set(page);
        } else {
            self.last_addr.set(page);
        }
    }
}

thread_local! {
    static SLIM_CACHE: SlimCache = const { SlimCache::new() };
}

#[cfg(test)]
pub(super) fn forget_here() {
    SLIM_CACHE.with(|c| c.clear_for(u64::MAX));
}

#[inline]
pub(super) fn page_key(page: u64) -> (u64, u64) {
    (page | PAGE_KEY_BIT, page)
}

#[inline]
fn memo_key_with(start: u64, len: u64, page_keyed: bool) -> (u64, u64) {
    if page_keyed && start >= 0x10000 && len != 0 && len <= args::RANGE_MOST {
        let (lo, hi) = args::pages_of(start, len);
        (lo | PAGE_KEY_BIT, hi)
    } else {
        (start, len)
    }
}

/// Fast path for [`super::note`] when `VICTORY_HOOKS_SLIM_V2=1`.
#[inline]
pub(super) fn note(address: u64, bytes: u64, counter: Option<u64>) {
    let page_keyed = args::page_keyed();
    let gen_before = crate::phys::vram_tiles::owns_generation();
    let even = gen_before & 1 == 0;

    if counter.is_none() {
        if even
            && page_keyed
            && let Some(page) = single_page(address, bytes)
        {
            if SLIM_CACHE.with(|c| c.hit_one(page, gen_before, false)) {
                return;
            }
            let ak = page_key(page);
            if fast_get(fast_slot(ak.0, ak.1)) == (ak.0, ak.1, gen_before) {
                SLIM_CACHE.with(|c| c.insert(page, gen_before, false));
                return;
            }
            memoised_gen_key(
                address,
                bytes,
                ak,
                true,
                gen_before,
                both,
                crate::phys::vram_tiles::owns,
                crate::phys::vram_tiles::owns_generation,
            );
            if fast_get(fast_slot(ak.0, ak.1)) == (ak.0, ak.1, gen_before) {
                SLIM_CACHE.with(|c| c.insert(page, gen_before, false));
            }
            return;
        }
        let ak = if address != 0 {
            memo_key_with(address, bytes, page_keyed)
        } else {
            (0, bytes)
        };
        if even && address != 0 && fast_get(fast_slot(ak.0, ak.1)) == (ak.0, ak.1, gen_before) {
            return;
        }
        memoised_gen_key(
            address,
            bytes,
            ak,
            true,
            gen_before,
            both,
            crate::phys::vram_tiles::owns,
            crate::phys::vram_tiles::owns_generation,
        );
        return;
    }

    let ctr = counter.unwrap();
    if even
        && page_keyed
        && let (Some(ap), Some(cp)) = (single_page(address, bytes), single_page(ctr, 4))
    {
        let (ah, ch) = SLIM_CACHE.with(|c| c.hit_pair(ap, cp, gen_before));
        if ah && ch {
            return;
        }
        if !ah {
            let ak = page_key(ap);
            if fast_get(fast_slot(ak.0, ak.1)) == (ak.0, ak.1, gen_before) {
                SLIM_CACHE.with(|c| c.insert(ap, gen_before, false));
            } else {
                memoised_gen_key(
                    address,
                    bytes,
                    ak,
                    true,
                    gen_before,
                    both,
                    crate::phys::vram_tiles::owns,
                    crate::phys::vram_tiles::owns_generation,
                );
                if fast_get(fast_slot(ak.0, ak.1)) == (ak.0, ak.1, gen_before) {
                    SLIM_CACHE.with(|c| c.insert(ap, gen_before, false));
                }
            }
        }
        if !ch && ap != cp {
            let ck = page_key(cp);
            if fast_get(fast_slot(ck.0, ck.1)) == (ck.0, ck.1, gen_before) {
                SLIM_CACHE.with(|c| c.insert(cp, gen_before, true));
            } else {
                memoised_gen_key(
                    ctr,
                    4,
                    ck,
                    true,
                    gen_before,
                    both,
                    crate::phys::vram_tiles::owns,
                    crate::phys::vram_tiles::owns_generation,
                );
                if fast_get(fast_slot(ck.0, ck.1)) == (ck.0, ck.1, gen_before) {
                    SLIM_CACHE.with(|c| c.insert(cp, gen_before, true));
                }
            }
        }
        return;
    }

    // General path (cross-page, byte-exact, or odd generation) with single `page_keyed()` read
    // and same-key counter deduplication.
    let ak = if address != 0 {
        memo_key_with(address, bytes, page_keyed)
    } else {
        (0, bytes)
    };
    let ck = if ctr != 0 {
        memo_key_with(ctr, 4, page_keyed)
    } else {
        (0, 4)
    };
    let same_page_key = page_keyed && ak.0 & PAGE_KEY_BIT != 0 && ak == ck;
    let same_exact = !page_keyed && address == ctr && bytes == 4;
    let dedup = same_page_key || same_exact;

    if even && address != 0 && fast_get(fast_slot(ak.0, ak.1)) == (ak.0, ak.1, gen_before) {
        if dedup || (ctr != 0 && fast_get(fast_slot(ck.0, ck.1)) == (ck.0, ck.1, gen_before)) {
            return;
        }
    } else {
        memoised_gen_key(
            address,
            bytes,
            ak,
            true,
            gen_before,
            both,
            crate::phys::vram_tiles::owns,
            crate::phys::vram_tiles::owns_generation,
        );
    }
    if !dedup && ctr != 0 {
        if even && fast_get(fast_slot(ck.0, ck.1)) == (ck.0, ck.1, gen_before) {
            return;
        }
        memoised_gen_key(
            ctr,
            4,
            ck,
            true,
            gen_before,
            both,
            crate::phys::vram_tiles::owns,
            crate::phys::vram_tiles::owns_generation,
        );
    }
}

/// Testable helper exercising the slim single-page cache with injected `full`, `owns`, `tiles_gen`.
#[cfg(test)]
pub(super) fn memoised_slim(
    start: u64,
    len: u64,
    active: bool,
    page_keyed: bool,
    full: impl FnOnce(u64, u64),
    owns: impl Fn(u64, u64) -> bool,
    tiles_gen: impl Fn() -> u64,
) {
    if !active || start == 0 {
        full(start, len);
        return;
    }
    let gen_before = tiles_gen();
    let even = gen_before & 1 == 0;
    if page_keyed
        && let Some(page) = single_page(start, len)
    {
        if even && SLIM_CACHE.with(|c| c.hit_one(page, gen_before, false)) {
            return;
        }
        let key = page_key(page);
        memoised_gen_key(start, len, key, true, gen_before, full, owns, tiles_gen);
        if even && fast_get(fast_slot(key.0, key.1)) == (key.0, key.1, gen_before) {
            SLIM_CACHE.with(|c| c.insert(page, gen_before, false));
        }
        return;
    }
    let key = memo_key_with(start, len, page_keyed);
    memoised_gen_key(start, len, key, true, gen_before, full, owns, tiles_gen);
}
