//! The stamp memo's counters: batched per thread, added to the shared row every 256.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy)]
pub(super) enum C {
    Hit,
    Unwritten,
    Fill,
    MissAbsent,
    MissFrame,
    MissKey,
    Readdress,
    Kind0,
    MissEntry,
    Refused,
    Kind0Hit,
    Shared,
    Refreshed,
    ReaddressUnfixed,
    HeapHit,
    /// Whole stamps by the kind of record (`words[2] >> 30`): a table entry, a constant view, a placed view, other.
    WholeEntry,
    WholeConstant,
    WholePlaced,
    WholeOther,
    TileReuse,
    TileProved,
    UnfixedTile,
    UnfixedMissing,
    UnfixedOther,
    HostRecovered,
    TileRevalidated,
    /// A fixed address whose generation moved, found unmoved without the resolve (`address::revalidate_host`).
    HostRevalidated,
    /// A texture record's first stamp of a frame on this thread, answered by another thread's of the frame (`frame_share`).
    FrameShared,
    /// Whole stamps of storage textures that were kept (`storage`).
    Storage,
    /// A fixed address whose generation moved with a change elsewhere: no table was asked (`retired`).
    RetireScoped,
}
pub(in crate::list) const N: usize = 30;
const NAMES: [&str; N] = ["hit", "unwritten", "fill", "miss_absent", "miss_frame", "miss_key", "readdress", "kind0", "miss_entry", "refused", "kind0_hit", "shared_hit", "frame_refresh", "readdress_unfixed", "heap_hit", "whole_entry", "whole_constant", "whole_placed", "whole_other", "tile_reuse", "tile_proved", "unfixed_tile", "unfixed_missing", "unfixed_other", "host_recovered", "tile_revalidated", "host_revalidated", "frame_shared", "fill_storage", "retire_scoped"];
static TOTALS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

thread_local! {
    static HERE: [Cell<u32>; N] = const { [const { Cell::new(0) }; N] };
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in NAMES.iter().zip(&TOTALS) {
        out.push((format!("stamp_memo.{name}"), v.load(Relaxed)));
    }
}

/// Counted per thread and added in batches (a shared counter per stamp is a
/// cache line every stamping thread writes).
pub(super) fn count(c: C) {
    count_add(c, 1);
}

pub(super) fn count_add(c: C, delta: u32) {
    if delta == 0 {
        return;
    }
    let i = c as usize;
    HERE.with(|h| {
        let n = h[i].get() + delta;
        if n < 256 {
            h[i].set(n);
        } else {
            h[i].set(0);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::counters::register_provider(fields));
            TOTALS[i].fetch_add(u64::from(n), Relaxed);
        }
    });
}

/// The counters so far, this thread's unflushed counts included (tests, bench).
#[cfg(test)]
pub(in crate::list) fn totals() -> [u64; N] {
    let mut out = [0; N];
    HERE.with(|h| {
        for i in 0..N {
            out[i] = TOTALS[i].load(Relaxed) + u64::from(h[i].get());
        }
    });
    out
}
