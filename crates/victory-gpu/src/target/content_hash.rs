//! A texture whose memory was written but holds the same bytes is not made again.
//!
//! b15 (2026-12-13): ~100k images in 150 s, 54k of them at an address that already had one
//! (`dirty.made_again`), 59.6k keys retired by `residency::reclaim_dead_targets` as "abandoned
//! dirty" and reopened (`reopen_dead.keys`), against 16.7k marks taken by a bind (`dirty.taken`).
//! A mark only says "a write overlapped the span"; a streaming title zeroes, re-reads or recycles
//! the same asset into the same pages, so the bytes may be what the image was made from.
//! Here each image made from placed or committed memory records an xxh3 of the span it was made
//! from ([`of`], kept in [`super::made`]'s record); a mark about to cost a remake (`made::stale`,
//! the abandoned sweep) first hashes the span again ([`unchanged`]): equal = the mark is dropped and
//! the image stays (`dirty.same_content`, `dirty.abandoned_same`).
//!
//! The hash is taken after the upload, so it has the same window as the mark itself (a write
//! between the upload's read and the record is missed by both). Spans over [`MAX_SPAN`] and
//! memory that is not readable are not hashed (the mark then costs a remake as before).
//! `VICTORY_CONTENT_GATE=0` = old (no hash, no gate).
//!
//! Counters (`counters-*.json`, `dirty.*`): `hashed`/`hash_us`/`hash_bytes` (make side),
//! `same_content`/`diff_content`/`unhashed` (bind side), `abandoned_same`/`abandoned_diff`/
//! `abandoned_retired`/`abandoned_waiting`, and the cause of each mark: `cause.remap` (VA remap,
//! content not written), `cause.write_small` (<= 64 KiB), `cause.write_mid` (<= 2 MiB),
//! `cause.write_big` (> 2 MiB: a pack chunk), `cause.partial` (the write overlaps < 1/4 of a span of
//! >= 1 MiB: a neighbour or one mip of a big texture).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Spans larger than this are not hashed.
const MAX_SPAN: u64 = 32 << 20;
/// What the abandoned sweep may spend hashing per run, microseconds.
pub(super) const SWEEP_BUDGET_US: u64 = 6000;
/// An abandoned mark the sweep could not check in time is retired the old way after this many frames.
pub(super) const FORCE_AGE_FRAMES: u64 = 96;

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_CONTENT_GATE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

macro_rules! counters {
    ($($name:ident => $key:literal),* $(,)?) => {
        $(pub(super) static $name: AtomicU64 = AtomicU64::new(0);)*
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("dirty.", $key).to_owned(), $name.load(Relaxed)));)*
        }
    };
}

counters! {
    HASHED => "hashed", HASH_US => "hash_us", HASH_BYTES => "hash_bytes",
    SAME => "same_content", DIFF => "diff_content", UNHASHED => "unhashed",
    ABANDONED_SAME => "abandoned_same", ABANDONED_DIFF => "abandoned_diff",
    ABANDONED_RETIRED => "abandoned_retired", ABANDONED_WAITING => "abandoned_waiting",
    CAUSE_REMAP => "cause.remap", CAUSE_SMALL => "cause.write_small", CAUSE_MID => "cause.write_mid",
    CAUSE_BIG => "cause.write_big", CAUSE_PARTIAL => "cause.partial",
}

pub(super) fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn hash_bytes(start: u64, end: u64) -> Option<u64> {
    let len = end.checked_sub(start)?;
    if len == 0 || len > MAX_SPAN || start < 0x10000 || crate::resource::readable_end(start)? < end {
        return None;
    }
    // SAFETY: `start..end` lies in one readable mapping (`readable_end`).
    let bytes = unsafe { std::slice::from_raw_parts(start as *const u8, len as usize) };
    Some(xxhash_rust::xxh3::xxh3_64(bytes))
}

/// The hash of the span an image was just made from (`None`: gate off, too big, not readable).
pub(super) fn of(start: u64, end: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    register();
    let t = Instant::now();
    let h = hash_bytes(start, end)?;
    HASHED.fetch_add(1, Relaxed);
    HASH_BYTES.fetch_add(end - start, Relaxed);
    HASH_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    Some(h)
}

/// Whether `start..end` still hashes to `then`. `None`: cannot tell (no hash, unreadable).
pub(super) fn unchanged(start: u64, end: u64, then: Option<u64>) -> Option<bool> {
    let then = then?;
    let now = hash_bytes(start, end)?;
    Some(now == then)
}

/// A mark caused by a write (or remap) of `w0..w1` over a span `s0..s1`.
pub(super) fn cause(content_changed: bool, w0: u64, w1: u64, s0: u64, s1: u64) {
    register();
    if !content_changed {
        CAUSE_REMAP.fetch_add(1, Relaxed);
        return;
    }
    match w1.saturating_sub(w0) {
        0..=0x1_0000 => CAUSE_SMALL.fetch_add(1, Relaxed),
        0x1_0001..=0x20_0000 => CAUSE_MID.fetch_add(1, Relaxed),
        _ => CAUSE_BIG.fetch_add(1, Relaxed),
    };
    let span = s1.saturating_sub(s0);
    let overlap = w1.min(s1).saturating_sub(w0.max(s0));
    if span >= 1 << 20 && overlap < span / 4 {
        CAUSE_PARTIAL.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_bytes_are_unchanged_and_a_flipped_byte_is_not() {
        let mut buf = vec![7u8; 0x20000];
        let start = buf.as_ptr() as u64;
        let end = start + buf.len() as u64;
        // A heap buffer is readable through the maps on Linux; elsewhere the probe may say no.
        let Some(then) = hash_bytes(start, end) else { return };
        assert_eq!(unchanged(start, end, Some(then)), Some(true));
        buf[0x1234] ^= 1;
        assert_eq!(unchanged(start, end, Some(then)), Some(false));
        assert_eq!(unchanged(start, end, None), None);
    }

    #[test]
    fn oversized_and_empty_spans_are_not_hashed() {
        assert_eq!(hash_bytes(0x20000, 0x20000), None);
        assert_eq!(hash_bytes(0x20000, 0x20000 + MAX_SPAN + 1), None);
        assert_eq!(hash_bytes(0x100, 0x2000), None, "low addresses are never title memory");
    }

    #[test]
    fn causes_are_classified_by_write_size_and_overlap() {
        let _serial = crate::test_serial::lock();
        let before = [&CAUSE_REMAP, &CAUSE_SMALL, &CAUSE_MID, &CAUSE_BIG, &CAUSE_PARTIAL].map(|c| c.load(Relaxed));
        cause(false, 0, 1 << 30, 0, 1 << 20);
        cause(true, 0, 0x1000, 0, 0x1000);
        cause(true, 0, 0x10_0000, 0, 0x10_0000);
        cause(true, 0, 8 << 20, 0, 1 << 20);
        cause(true, 0x1000, 0x2000, 0, 4 << 20);
        let d = |i: usize, c: &AtomicU64| c.load(Relaxed) - before[i];
        assert_eq!(d(0, &CAUSE_REMAP), 1);
        assert_eq!(d(1, &CAUSE_SMALL), 2);
        assert_eq!(d(2, &CAUSE_MID), 1);
        assert_eq!(d(3, &CAUSE_BIG), 1);
        assert_eq!(d(4, &CAUSE_PARTIAL), 1, "4 KiB of a 4 MiB span");
    }
}
