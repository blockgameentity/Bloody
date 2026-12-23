//! Unit tests for coalesced `None` runs in `map_contiguous_runs` and skipping
//! futile `vma_probe` calls in `map_runs::zero` when the books show physical pages.

use super::super::super::host_stats::{self, Kind};
use super::super::super::pages;
use super::super::super::vma_probe::{self, Answer};
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    forget: u64,
    probe: u64,
    map_zero: u64,
    in_place: u64,
}

fn counts() -> Counts {
    Counts {
        forget: alias::thread_forget_calls(),
        probe: host_stats::thread_calls(Kind::Probe),
        map_zero: host_stats::thread_calls(Kind::Zero),
        in_place: host_stats::thread_calls(Kind::ZeroInPlace),
    }
}

fn delta(before: Counts) -> Counts {
    let now = counts();
    Counts {
        forget: now.forget - before.forget,
        probe: now.probe - before.probe,
        map_zero: now.map_zero - before.map_zero,
        in_place: now.in_place - before.in_place,
    }
}

#[test]
fn contiguous_none_run_over_shown_pages_forgets_and_maps_once_without_probe() {
    let w = World::new();
    let run = 4usize;
    new_show(&w, 2, 0, 0, run);
    for k in 0..run {
        w.write(2 + k, 0, 0xCAFE_0000 + k as u64);
    }
    let before = counts();
    let slices = vec![None; run];
    pages::map_contiguous_runs(w.at(2), &slices);
    let d = delta(before);
    assert_eq!(d.forget, 1, "one forget for the whole None run");
    assert_eq!(d.probe, 0, "no vma_probe when books showed physical pages");
    assert_eq!(d.in_place, 0, "no MADV_DONTNEED over shared memfd pages");
    assert_eq!(d.map_zero, 1, "one map_zero mmap for the whole None run");
    for k in 0..run {
        assert_eq!(w.read(2 + k, 0), 0, "page {k} reads zero");
        assert!(alias::slices_for(w.at(2 + k), PAGE).is_none(), "page {k} forgotten");
    }
    // Backing pages must still hold their original data (no hole punch).
    new_show(&w, 10, 0, 0, run);
    for k in 0..run {
        assert_eq!(w.read(10 + k, 0), 0xCAFE_0000 + k as u64, "backing page {k} intact");
    }
}

#[test]
fn contiguous_none_run_mixing_shown_and_unshown_coalesces_once() {
    let w = World::new();
    new_show(&w, 1, 0, 1, 2);
    w.write(0, 0, 0x1111);
    w.write(1, 0, 0x2222);
    w.write(2, 0, 0x3333);
    w.write(3, 0, 0x4444);
    let before = counts();
    pages::map_contiguous_runs(w.at(0), &[None, None, None, None]);
    let d = delta(before);
    assert_eq!(d.forget, 1);
    assert_eq!(d.probe, 0, "partial overlap still skips probe and uses map_zero");
    assert_eq!(d.in_place, 0);
    assert_eq!(d.map_zero, 1);
    for k in 0..4 {
        assert_eq!(w.read(k, 0), 0);
        assert!(alias::slices_for(w.at(k), PAGE).is_none());
    }
    // The backing pages that were shown in the middle keep their bytes.
    new_show(&w, 12, 0, 1, 2);
    assert_eq!(w.read(12, 0), 0x2222);
    assert_eq!(w.read(13, 0), 0x3333);
}

#[test]
fn contiguous_none_run_over_unshown_anon_uses_one_madvise() {
    let w = World::new();
    if vma_probe::vma_at(w.at(0)) == Answer::Unsupported {
        return;
    }
    let run = 4usize;
    for k in 0..run {
        w.write(k, 0, 0xBEEF_0000 + k as u64);
    }
    let before = counts();
    pages::map_contiguous_runs(w.at(0), &vec![None; run]);
    let d = delta(before);
    assert_eq!(d.forget, 1, "one forget for the whole None run");
    assert_eq!(d.probe, 1, "one vma_probe for the whole None run");
    assert_eq!(d.in_place, 1, "one MADV_DONTNEED for the whole None run");
    assert_eq!(d.map_zero, 0);
    for k in 0..run {
        assert_eq!(w.read(k, 0), 0);
    }
}

#[test]
fn zero_with_was_shown_true_skips_probe_and_replaces_with_zeros() {
    let w = World::new();
    new_show(&w, 4, 0, 4, 2);
    w.write(4, 0, 0xDEAD_BEEF);
    w.write(5, 0, 0xFEED_FACE);
    let was = alias::forget(w.at(4), 2 * PAGE);
    assert!(was);
    let before = counts();
    assert!(zero(w.at(4), 2 * PAGE, Some(true)));
    let d = delta(before);
    assert_eq!(d.probe, 0, "was_shown=Some(true) must never call vma_probe");
    assert_eq!(d.in_place, 0);
    assert_eq!(d.map_zero, 1);
    assert_eq!(w.read(4, 0), 0);
    assert_eq!(w.read(5, 0), 0);
    // Backing memfd is untouched.
    new_show(&w, 14, 0, 4, 2);
    assert_eq!(w.read(14, 0), 0xDEAD_BEEF);
    assert_eq!(w.read(15, 0), 0xFEED_FACE);
}

#[test]
fn zero_with_was_shown_false_still_uses_madvise_on_anon_rw() {
    let w = World::new();
    if vma_probe::vma_at(w.at(0)) == Answer::Unsupported {
        return;
    }
    w.write(6, 0, 0xABCD_1234);
    let before = counts();
    assert!(zero(w.at(6), PAGE, Some(false)));
    let d = delta(before);
    assert_eq!(d.probe, 1);
    assert_eq!(d.in_place, 1);
    assert_eq!(d.map_zero, 0);
    assert_eq!(w.read(6, 0), 0);

    // If a page was protected read-only behind the books' back, the kernel probe
    // still catches it and falls back to map_zero.
    w.write(7, 0, 0x9999);
    w.readonly(7);
    let before = counts();
    assert!(zero(w.at(7), PAGE, Some(false)));
    let d = delta(before);
    assert_eq!(d.probe, 1);
    assert_eq!(d.in_place, 0);
    assert_eq!(d.map_zero, 1);
    assert_eq!(w.read(7, 0), 0);
}

#[test]
fn zero_with_unknown_shown_checks_books_first_and_keeps_kernel_fallback() {
    let w = World::new();
    // Case 1: books already show a physical page -> skip probe, map_zero directly.
    new_show(&w, 8, 0, 8, 1);
    w.write(8, 0, 0x5555);
    let before = counts();
    assert!(zero(w.at(8), PAGE, None));
    let d = delta(before);
    assert_eq!(d.probe, 0, "books know it is shown, so probe is skipped");
    assert_eq!(d.in_place, 0);
    assert_eq!(d.map_zero, 1);
    assert_eq!(w.read(8, 0), 0);
    alias::forget(w.at(8), PAGE);

    // Case 2: books say nothing, but kernel actually holds MAP_SHARED (e.g. duplicate
    // scatter addresses before record_scatter runs) -> probe catches it and falls back.
    if vma_probe::vma_at(w.at(9)) == Answer::Unsupported {
        return;
    }
    assert!(host::map_shared(w.at(9), PAGE, &w.backings[0], 9 * PAGE));
    w.write(9, 0, 0x7777);
    let before = counts();
    assert!(zero(w.at(9), PAGE, None));
    let d = delta(before);
    assert_eq!(d.probe, 1);
    assert_eq!(d.in_place, 0);
    assert_eq!(d.map_zero, 1);
    assert_eq!(w.read(9, 0), 0);
    new_show(&w, 16, 0, 9, 1);
    assert_eq!(w.read(16, 0), 0x7777, "backing memfd untouched");
}
