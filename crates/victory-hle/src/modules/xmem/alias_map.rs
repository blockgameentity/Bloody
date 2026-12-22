//! `CopyPageMappingsBatchX`: the pages shown at one range, shown at another.
//!
//! In the loaded world this is the largest source of title-thread `mmap`s: w232 made 255,499
//! `map_shared` calls and only 78,134 of them came from `XMemMapPhysicalPages*`. Every `mmap`
//! writes the address-space lock, so (`VICTORY_XMEM_ALIAS_RUNS`, default on; `=0` = the old path):
//!
//! * ranges of one call that continue each other at both ends are one range ([`merged`]);
//! * a run whose destination already shows exactly those pages is not mapped again
//!   (`map_runs::show`, the check the `XMemMapPhysicalPages` path has);
//! * an unmap over memory that is anonymous already is `madvise` (`map_runs::zero`);
//! * the books lock is not held across the `mmap`s (every reader of the books stood behind it);
//!   writers of one range are ordered by `dest_lock` instead, which readers do not take.
//!
//! The GPU side hears [`victory_gpu::remap::memory_remapped`] for the whole range as before, also
//! for a run that was not mapped: the title may have rewritten a pool page and mapped it again to
//! say so.
//!
//! Counters: `xmem.map.alias_listed` (list entries and their pages), `alias_joined`; what the runs
//! did is in `xmem.map.{shared_over_*,noop_*,zero_*}` with the other callers.

use std::sync::OnceLock;

use super::super::dest_lock;
use super::super::map_runs::{self, Applied};
use super::{Books, PAGE, PageSlice, books, books_read};

fn runs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_XMEM_ALIAS_RUNS").is_ok_and(|v| v.trim() == "0"))
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well, in
/// place of what `to` shows; `from` 0 unmaps (zeros, still readable: a
/// reservation here is read-write so the GPU can import it). False when an
/// address is not page-aligned or a source page is not physical memory (the
/// pages that are, are mapped all the same, as on Windows).
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (t, f, l) = (to as usize, from as usize, len as usize);
    let ok = if runs_on() { alias_runs(t, f, l) } else { alias_locked(t, f, l) };
    // Outside the books' lock: the GPU side takes its own.
    victory_gpu::remap::memory_remapped(to, len);
    ok
}

/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    let each = |ranges: &[(u64, u64, u64)]| {
        ranges.iter().fold(true, |ok, &(to, from, len)| map_alias(to, from, len) & ok)
    };
    if !runs_on() {
        return each(ranges);
    }
    let joined = merged(ranges);
    map_runs::note_alias(ranges, joined.len());
    each(&joined)
}

/// Adjacent entries of one list joined where the result is the same: the destinations continue,
/// the sources continue (or both unmap), and the joined source does not reach into the joined
/// destination (done one after the other, the second would read what the first just mapped).
pub(in super::super) fn merged(ranges: &[(u64, u64, u64)]) -> Vec<(u64, u64, u64)> {
    let aligned = |r: &(u64, u64, u64)| (r.0 | r.1 | r.2) % PAGE as u64 == 0;
    let mut out: Vec<(u64, u64, u64)> = Vec::with_capacity(ranges.len());
    for &r in ranges {
        if let Some(last) = out.last_mut()
            && aligned(last)
            && aligned(&r)
            && last.0.checked_add(last.2) == Some(r.0)
            && if last.1 == 0 {
                r.1 == 0
            } else {
                let len = last.2 + r.2;
                r.1 != 0 && last.1 + last.2 == r.1 && (last.1 + len <= last.0 || last.0 + len <= last.1)
            }
        {
            last.2 += r.2;
            continue;
        }
        out.push(r);
    }
    out
}

/// The source pages of `len` bytes from `from`.
fn sources(books: &Books, from: usize, len: usize) -> Vec<Option<PageSlice>> {
    (0..len / PAGE).map(|k| books.slice_at(from + k * PAGE)).collect()
}

/// How many entries from `k` on continue `slices[k]` (pages of one backing), or are all `None`.
fn run_at(slices: &[Option<PageSlice>], k: usize) -> usize {
    let mut run = 1;
    while let Some(next) = slices.get(k + run) {
        let continues = match (&slices[k], next) {
            (Some(first), Some(next)) => std::sync::Arc::ptr_eq(&next.backing, &first.backing) && next.index == first.index + run,
            (None, None) => true,
            _ => false,
        };
        if !continues {
            break;
        }
        run += 1;
    }
    run
}

/// Fresh zero pages at `[at, at + len)`, the books told first.
fn unmap(at: usize, len: usize) -> bool {
    let was_shown = super::shows_any(at, len);
    books().forget(at, len);
    map_runs::zero(at, len, Some(was_shown))
}

fn valid(to: usize, from: usize, len: usize) -> bool {
    to % PAGE == 0 && from % PAGE == 0 && len % PAGE == 0
}

/// The new path: see the module.
pub(in super::super) fn alias_runs(to: usize, from: usize, len: usize) -> bool {
    let _writer = writers(to, from, len);
    alias_runs_unordered(to, from, len)
}

/// The stripes of what `alias` writes and of what it reads, so the pages it copies cannot move
/// between being looked up and being shown.
fn writers(to: usize, from: usize, len: usize) -> dest_lock::Guard {
    let source = if from == 0 { 0 } else { dest_lock::stripes(from, len) };
    dest_lock::lock(dest_lock::stripes(to, len) | source)
}

/// [`alias_runs`] without the writers' lock: for the bench that measures it, nothing else.
pub(in super::super) fn alias_runs_unordered(to: usize, from: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !valid(to, from, len) {
        return false;
    }
    if from == 0 {
        return unmap(to, len);
    }
    // Every source page first: the source may overlap the destination.
    let slices = sources(&books_read(), from, len);
    let mut ok = true;
    let mut k = 0;
    while k < slices.len() {
        let (at, run) = (to + k * PAGE, run_at(&slices, k));
        match &slices[k] {
            None => {
                ok = false;
                unmap(at, run * PAGE);
            }
            Some(first) => match map_runs::show(at, first, run) {
                Applied::Noop => {}
                applied => {
                    let mut books = books();
                    books.forget(at, run * PAGE);
                    if applied == Applied::Mapped {
                        books.insert(at, first, run);
                    } else {
                        ok = false;
                    }
                }
            },
        }
        k += run;
    }
    ok
}

/// The old path (`VICTORY_XMEM_ALIAS_RUNS=0`): the books locked over one `mmap` per run.
pub(in super::super) fn alias_locked(to: usize, from: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !valid(to, from, len) {
        return false;
    }
    let _writer = writers(to, from, len);
    let mut books = books();
    if from == 0 {
        books.forget(to, len);
        return super::super::host::map_zero(to, len);
    }
    let slices = sources(&books, from, len);
    books.forget(to, len);
    let mut ok = true;
    let mut k = 0;
    while k < slices.len() {
        let at = to + k * PAGE;
        let Some(first) = &slices[k] else {
            ok = false;
            super::super::host::map_zero(at, PAGE);
            k += 1;
            continue;
        };
        let run = run_at(&slices, k);
        if !super::super::host::map_shared(at, run * PAGE, &first.backing, first.index * PAGE) {
            ok = false;
        } else {
            books.insert(at, first, run);
        }
        k += run;
    }
    ok
}
