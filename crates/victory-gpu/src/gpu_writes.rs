//! Title pages a GPU command was ever recorded writing, for the table copies of `VICTORY_TABLE_MIRROR=issue`
//! (`list/table_mirror_issue.rs`): a table or constant buffer on one is not copied, because the copy would miss a write that
//! runs between the submission and the read.
//!
//! One bit a 4 KiB page of the first 2^40 bytes, where all title memory lies (32 MiB of zero pages, of which only the touched
//! ones exist). A bit is never cleared: a view may be used again at any time without a word to us. Told by every recorded
//! write whose range is exact, or capped (a root UAV: to the end of its memory, at most 16 MiB):
//! stamped buffer UAVs, root UAVs, append counters, copy destinations, texture read backs, values written by the queue.
//!
//! `vram_tiles::written` is not asked: it runs only with tiles, marks indirect *arguments* too, and marks whole resources.
//!
//! Not seen: a write through another title address of the same physical page.

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

const PAGE_BITS: u32 = 12;
const WORDS: usize = 1 << (40 - PAGE_BITS - 6);

struct Book<const N: usize>([AtomicU64; N]);

impl<const N: usize> Book<N> {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; N])
    }

    /// The words of `start..start + len` with the bits of its pages; pages past the book are left out.
    fn each(start: u64, len: u64, mut f: impl FnMut(usize, u64) -> bool) -> bool {
        let last = (start.saturating_add(len.max(1) - 1) >> PAGE_BITS).min(N as u64 * 64 - 1);
        let mut page = start >> PAGE_BITS;
        while page <= last {
            let (word, bit) = (page / 64, page % 64);
            let n = (64 - bit).min(last - page + 1);
            if f(word as usize, (u64::MAX >> (64 - n)) << bit) {
                return true;
            }
            page += n;
        }
        false
    }

    /// Marks the range; how many of its pages were new.
    fn mark(&self, start: u64, len: u64) -> u64 {
        let mut new = 0;
        Self::each(start, len, |w, bits| {
            if self.0[w].load(Relaxed) & bits != bits {
                new += u64::from((bits & !self.0[w].fetch_or(bits, Release)).count_ones());
            }
            false
        });
        new
    }

    /// Whether a page of the range is marked, or lies past the book.
    fn hit(&self, start: u64, len: u64) -> bool {
        start.saturating_add(len) > (N as u64 * 64) << PAGE_BITS || Self::each(start, len, |w, bits| self.0[w].load(Acquire) & bits != 0)
    }
}

static BOOK: Book<WORDS> = Book::new();
static PAGES: AtomicU64 = AtomicU64::new(0);

/// Whether anyone asks: the tables are copied at the submission.
#[inline]
pub(crate) fn on() -> bool {
    victory_vulkan::table_mirror::mode().is_some_and(|m| m.at_issue())
}

/// A GPU command that writes `start..start + len` was recorded (or a view that allows it was stamped).
#[inline]
pub(crate) fn note(start: u64, len: u64) {
    if on() && start >= 0x10000 && len != 0 {
        mark(start, len);
    }
}

fn mark(start: u64, len: u64) {
    let new = BOOK.mark(start, len);
    if new != 0 {
        PAGES.fetch_add(new, Relaxed);
        if crate::list::heap_roots::overlaps_heap(start, len) {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 16 {
                tracing::info!(start = format_args!("{start:#x}"), len, new, "a GPU write lands in the descriptor heap: tables there keep their place");
            }
        }
    }
}

/// Whether a GPU command may write a byte of the page(s) of `start..start + len`.
#[inline]
pub(crate) fn may_write(start: u64, len: u64) -> bool {
    BOOK.hit(start, len)
}

/// Pages marked so far.
pub(crate) fn pages() -> u64 {
    PAGES.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_marks_its_pages_and_no_other() {
        let b = Book::<4>::new();
        assert_eq!(b.mark(0x3ffc, 8), 2);
        assert_eq!(b.mark(0x3000, 0x1000), 0, "known pages");
        assert!(b.hit(0x3000, 1) && b.hit(0x4fff, 1) && b.hit(0, 0x3001));
        assert!(!b.hit(0x2000, 0x1000) && !b.hit(0x5000, 0x10_0000 - 0x5000));
        // Over word seams, against the plain rule.
        assert_eq!(b.mark(60 << 12, 70 << 12), 70);
        for p in 0..256u64 {
            assert_eq!(b.hit(p << 12, 0x1000), p == 3 || p == 4 || (60..130).contains(&p), "page {p}");
        }
    }

    #[test]
    fn what_lies_past_the_book_counts_as_written() {
        let b = Book::<1>::new();
        assert_eq!(b.mark(63 << 12, u64::MAX), 1, "marked up to the end");
        assert!(b.hit(64 << 12, 4) && b.hit((64 << 12) - 4, 8) && !b.hit(0, 63 << 12));
        assert!(b.hit(u64::MAX, 4));
    }
}
