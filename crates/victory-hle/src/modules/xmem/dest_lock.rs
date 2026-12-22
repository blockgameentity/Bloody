//! Writers of the title's page mappings, one at a time per address range.
//!
//! A map is two steps, the `mmap` and the books update, and the books' lock is not held across the
//! first (every reader of the books stood behind it). Two maps of one destination then left the
//! books saying one page and the kernel showing the other, and the GPU side imported the wrong
//! backing pages until the range was mapped again. So every writer (`XMemMapPhysicalPages*`,
//! `CopyPageMappings`, map or unmap, the skip decision included) holds the [`lock`] of the ranges it
//! writes (and `CopyPageMappings` of those it reads) from before it looks until the books are told.
//! Readers of the books do not take it.
//!
//! Striped: a range takes the stripes of its 2 MiB units, always in ascending stripe order, so two
//! writers cannot wait on each other. Take all of a call's ranges in one [`lock`]; the books' lock
//! comes after, never before. Not held: the decommit and free paths, which race a map of the same
//! range only if the title does.

use parking_lot::{Mutex, MutexGuard};

const STRIPES: usize = 64;
const UNIT_BITS: u32 = 21;

#[repr(align(64))]
struct Stripe(Mutex<()>);

static STRIPE: [Stripe; STRIPES] = [const { Stripe(Mutex::new(())) }; STRIPES];

/// The stripes of `[start, start + len)`, one bit each.
pub(super) fn stripes(start: usize, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let first = start >> UNIT_BITS;
    let last = start.saturating_add(len - 1) >> UNIT_BITS;
    if last - first >= STRIPES - 1 {
        return !0;
    }
    (first..=last).fold(0, |set, unit| set | 1 << (unit % STRIPES))
}

/// Holds the stripes of `set` until dropped.
pub(super) struct Guard {
    _held: [Option<MutexGuard<'static, ()>>; STRIPES],
}

pub(super) fn lock(set: u64) -> Guard {
    let mut held = [const { None }; STRIPES];
    let mut left = set;
    while left != 0 {
        let i = left.trailing_zeros() as usize;
        held[i] = Some(STRIPE[i].0.lock());
        left &= left - 1;
    }
    Guard { _held: held }
}

/// [`lock`] of one range.
pub(super) fn range(start: usize, len: usize) -> Guard {
    lock(stripes(start, len))
}
