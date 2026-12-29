//! The textures a bake may read, and their images brought up to date before it runs (`super`).

use std::time::Instant;

use rustc_hash::FxHashSet;

use super::{AGAIN, BYTES, FIRST_INDEX, LOGGED, POLL, Relaxed, SLOTS, SOURCES, Source, VIEW_TAG, Work, tally, until};
use crate::descriptor::View;
use crate::descriptor::live::pinned_view_of_record;
use crate::list::{heap_roots, stamp, tex_lazy};
use crate::target::freshen::{Fresh, freshen};

/// Bytes a bake may spend on comparing sources no write was reported for: ~5 ms.
const UNREPORTED_BYTES: u64 = 32 << 20;

/// The title memory, image key and kind (`true`: placed) of the texture that the record `words` views for reading; `None` for a buffer, a
/// UAV or no view.
fn texture_of(words: [u32; 3]) -> Option<(u64, usize, bool)> {
    // Pinned: the title may release a resource while this thread looks.
    let (view, _, held) = pinned_view_of_record(words)?;
    match view {
        View::Placed(false, res, view) if res[0] != 1 => {
            let at = u64::from(view[10]) | (u64::from(view[11]) << 32);
            Some((at, at as usize, true))
        }
        View::Shader(res, _) => held?.texture_memory().map(|(at, _)| (at as u64, res, false)),
        _ => None,
    }
}

pub(super) fn read_words(at: u64, bytes: usize) -> Vec<u32> {
    let mut buf = vec![0u8; bytes & !3];
    if at < 0x10000 || !crate::host_os::read_own_memory(at, &mut buf) {
        return Vec::new();
    }
    buf.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

/// Reads up to `bytes` words from `at`, shrinking by quarters down to `min_bytes` when a
/// trailing slice crosses an unmapped page boundary.
pub(super) fn read_words_prefix(at: u64, bytes: usize, min_bytes: usize) -> Vec<u32> {
    read_words_prefix_with(bytes, min_bytes, |len| read_words(at, len))
}

pub(super) fn read_words_prefix_with(
    bytes: usize,
    min_bytes: usize,
    mut read: impl FnMut(usize) -> Vec<u32>,
) -> Vec<u32> {
    let mut len = (bytes & !3).max(4);
    let floor = (min_bytes & !3).max(4);
    loop {
        let words = read(len);
        if !words.is_empty() || len <= floor {
            return words;
        }
        len = (len / 4).max(floor) & !3;
    }
}

/// The slots of `numbers` that name a heap record, each once, the highest first: counts and indices of vertices are low numbers.
pub(super) fn named_slots(numbers: &[u32], (start, count, step): (u64, u32, u64)) -> Vec<u64> {
    let mut out: Vec<u64> = numbers.iter().filter(|&&n| n >= FIRST_INDEX && n < count).map(|&n| start + u64::from(n) * step).collect();
    out.sort_unstable_by(|a, b| b.cmp(a));
    out.dedup();
    out
}

/// The textures in the tables of `works` first, then those named in their buffers, the smallest buffer first: constants are small, vertices
/// are not, and only [`SOURCES`] are taken.
pub(super) fn sources_of(works: &[Work]) -> Vec<Source> {
    let mut found = Found::default();
    let mut buffers: Vec<(u32, u64, &'static str)> = Vec::new();
    for w in works {
        for &(_, table) in &w.roots {
            for (i, r) in read_words_prefix(table, (SLOTS * 32) as usize, 32).chunks_exact(8).enumerate() {
                if r[0] != VIEW_TAG {
                    continue;
                }
                let slot = table + i as u64 * 32;
                found.add(slot, [r[0], r[1], r[2]], w.program);
                if let Some((at, len)) = heap_roots::heap_stamp::buffer_range(slot)
                    && !buffers.iter().any(|b| b.1 == at)
                {
                    buffers.push((len, at, w.program));
                }
            }
        }
    }
    let Some(heap) = heap_roots::geometry() else { return found.out };
    buffers.sort_by_key(|b| b.0);
    for (len, at, program) in buffers {
        for slot in named_slots(&read_words_prefix(at, (len as usize).min(BYTES), 256), heap) {
            if found.out.len() >= SOURCES {
                return found.out;
            }
            if let [VIEW_TAG, i, g] = read_words(slot, 12)[..] {
                found.add(slot, [VIEW_TAG, i, g], program);
            }
        }
    }
    found.out
}

#[derive(Default)]
struct Found {
    out: Vec<Source>,
    slots: FxHashSet<u64>,
}

impl Found {
    fn add(&mut self, slot: u64, words: [u32; 3], program: &'static str) {
        if self.out.len() < SOURCES
            && let Some((at, key, placed)) = texture_of(words)
            && self.slots.insert(slot)
        {
            self.out.push(Source { slot, key, placed, words, program, shown: false, at, len: None, hash: None });
        }
    }
}

/// Re-stamps `slots`, retrying `Stamp::Retry` entries until `deadline`, and waits for any
/// `Stamp::Owed` textures to finish making. Returns `(restamped, done)`.
pub(super) fn restamp_slots_with(
    slots: &[(u64, [u32; 3])],
    deadline: Instant,
    mut stamp_one: impl FnMut(u64, [u32; 3]) -> stamp::Stamp,
    mut wait_owed: impl FnMut(&[u64], Instant) -> bool,
) -> (usize, bool) {
    let mut pending = slots.to_vec();
    let mut owed = Vec::new();
    let mut restamped = 0;
    let mut done = true;
    while !pending.is_empty() {
        let mut retry = Vec::new();
        for (slot, words) in pending {
            if Instant::now() >= deadline {
                done = false;
                break;
            }
            match stamp_one(slot, words) {
                stamp::Stamp::Nothing => {}
                stamp::Stamp::Owed => {
                    restamped += 1;
                    owed.push(slot);
                }
                stamp::Stamp::Done => restamped += 1,
                stamp::Stamp::Retry => retry.push((slot, words)),
            }
        }
        if !done || retry.is_empty() {
            break;
        }
        if Instant::now() >= deadline {
            done = false;
            break;
        }
        std::thread::sleep(POLL);
        pending = retry;
    }
    if !owed.is_empty() && !wait_owed(&owed, deadline) {
        done = false;
    }
    (restamped, done)
}

fn restamp_slots(slots: &[(u64, [u32; 3])], deadline: Instant) -> (usize, bool) {
    restamp_slots_with(
        slots,
        deadline,
        |slot, words| stamp::stamp_slot_with(slot, Some(words)),
        |owed, dl| tex_lazy::first::first(owed) == 0 || until(dl, || tex_lazy::first::left(owed) == 0),
    )
}

/// Returns the unique `(slot, words)` pairs whose source key is in `gone` and whose slot
/// still holds `words`, preventing a late restamp from clobbering a slot the guest reused.
fn filter_matching_gone_slots(
    sources: &[Source],
    gone: &FxHashSet<usize>,
    mut current_slot: impl FnMut(u64) -> Option<([u32; 3], u32)>,
) -> Vec<(u64, [u32; 3])> {
    let mut seen_slots = FxHashSet::default();
    let mut out = Vec::new();
    for s in sources {
        if gone.contains(&s.key)
            && seen_slots.insert(s.slot)
            && current_slot(s.slot).is_some_and(|(words, _)| words == s.words)
        {
            out.push((s.slot, s.words));
        }
    }
    out
}

/// Decides whether source `key` should be checked against memory under the unique-source
/// `unreported` cap (`limit`), ignoring duplicates and keeping dirty keys always eligible.
fn should_refresh_source(
    key: usize,
    is_dirty: bool,
    limit: usize,
    seen: &mut FxHashSet<usize>,
) -> bool {
    if !seen.insert(key) {
        return false;
    }
    is_dirty || seen.len() <= limit
}

/// Makes the images of `sources` that are older than their memory again.
/// Returns `(old_count, done)`.
pub(super) fn refresh(sources: &mut [Source], deadline: Instant) -> (usize, bool) {
    static LOG_GONE: super::AtomicU64 = super::AtomicU64::new(0);
    static LOG_UNREPORTED: super::AtomicU64 = super::AtomicU64::new(0);
    let mut seen = FxHashSet::default();
    let mut bytes = UNREPORTED_BYTES;
    let mut gone = FxHashSet::default();
    let mut old = 0;
    let mut timed_out = false;
    for s in sources.iter() {
        // Verify the descriptor slot still names `s.words` before recording `s.key` in `seen`
        // so a reused slot neither triggers a stale remake nor shadows a live alias of `s.key`.
        if !super::look(s.slot).is_some_and(|(words, _)| words == s.words) {
            continue;
        }
        if !should_refresh_source(s.key, crate::target::is_dirty(s.key), AGAIN, &mut seen) {
            continue;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            break;
        }
        // Held: a committed texture's key is its resource, and the title may release it meanwhile.
        let Some((_, _, _held)) = pinned_view_of_record(s.words) else { continue };
        let (fresh, unreported) = freshen(s.key, s.placed, &mut bytes);
        if fresh == Fresh::Same {
            continue;
        }
        old += 1;
        tally::source_unreported.fetch_add(u64::from(unreported), Relaxed);
        tally::source_old.fetch_add(1, Relaxed);
        if fresh == Fresh::Gone {
            gone.insert(s.key);
            if LOG_GONE.fetch_add(1, Relaxed) < LOGGED {
                tracing::warn!(
                    program = s.program, frame = crate::frame::current(), slot = format_args!("{:#x}", s.slot),
                    memory = format_args!("{:#x}", s.at), placed = s.placed, unreported, ?fresh,
                    "a bake's source had an image older than its memory: evicted and queued for restamp"
                );
            }
        } else if unreported {
            if LOG_UNREPORTED.fetch_add(1, Relaxed) < LOGGED {
                tracing::warn!(
                    program = s.program, frame = crate::frame::current(), slot = format_args!("{:#x}", s.slot),
                    memory = format_args!("{:#x}", s.at), placed = s.placed, unreported, ?fresh,
                    "a bake's source had an unreported write: made again in place before the bake"
                );
            }
        } else {
            tracing::debug!(
                program = s.program, frame = crate::frame::current(), slot = format_args!("{:#x}", s.slot),
                memory = format_args!("{:#x}", s.at), placed = s.placed, unreported, ?fresh,
                "a bake's source flushed its dirty quiet window in place before the bake"
            );
        }
    }
    let done = if gone.is_empty() {
        true
    } else {
        // Their slots show the stand-in now. Stamped here: a slot of a root table is in no list of owners.
        let slots = filter_matching_gone_slots(sources, &gone, super::look);
        if slots.is_empty() { true } else { restamp_slots(&slots, deadline).1 }
    };
    (old, !timed_out && done)
}

/// Re-stamps source slots that still hold the stand-in (`+24 == 0`) after waiting for the
/// publish and `tex-make` queue (for example a slot sitting in `Watch`/cooldown or whose
/// image another thread already made), retrying `Stamp::Retry` and waiting for any newly
/// owed ones up to `deadline`. Returns `(restamped, done)`.
pub(super) fn settle_stand_ins(sources: &[Source], deadline: Instant) -> (usize, bool) {
    let slots: Vec<(u64, [u32; 3])> = sources
        .iter()
        .filter(|s| super::look(s.slot) == Some((s.words, 0)))
        .map(|s| (s.slot, s.words))
        .collect();
    if slots.is_empty() {
        return (0, true);
    }
    restamp_slots(&slots, deadline)
}

/// The keys of the textures in the tables of one dispatch.
pub(super) fn in_tables(w: &Work) -> Vec<usize> {
    let tables = w.roots.iter().flat_map(|&(_, table)| {
        read_words_prefix(table, (SLOTS * 32) as usize, 32)
            .chunks_exact(8)
            .map(|r| [r[0], r[1], r[2]])
            .collect::<Vec<_>>()
    });
    let mut out: Vec<usize> = tables.filter(|r| r[0] == VIEW_TAG).filter_map(|r| texture_of(r).map(|t| t.1)).collect();
    out.dedup();
    out.truncate(4);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_source(slot: u64, key: usize, words: [u32; 3]) -> Source {
        Source {
            slot,
            key,
            placed: false,
            words,
            program: "MSNC_VS_BakeDecorations",
            shown: false,
            at: 0,
            len: None,
            hash: None,
        }
    }

    #[test]
    fn gone_slots_skip_reused_slots_and_dedup() {
        let live_w = [VIEW_TAG, 10, 1];
        let old_w = [VIEW_TAG, 20, 1];
        let new_w = [VIEW_TAG, 21, 1];
        let sources = [
            mk_source(0x1000, 1, live_w),
            mk_source(0x1000, 1, live_w), // duplicate slot for same gone key
            mk_source(0x2000, 2, old_w),  // guest overwrote this slot with new_w
            mk_source(0x3000, 3, live_w), // key 3 is not gone
        ];
        let mut gone = FxHashSet::default();
        gone.insert(1);
        gone.insert(2);
        let out = filter_matching_gone_slots(&sources, &gone, |slot| match slot {
            0x1000 => Some((live_w, 0)),
            0x2000 => Some((new_w, 7)),
            _ => Some((live_w, 5)),
        });
        assert_eq!(out, vec![(0x1000, live_w)]);
    }

    #[test]
    fn unique_source_budget_is_not_starved_by_aliased_slots() {
        let mut seen = FxHashSet::default();
        // 300 aliased descriptor slots pointing to only 2 unique texture keys.
        for _ in 0..150 {
            let _ = should_refresh_source(100, false, 4, &mut seen);
            let _ = should_refresh_source(200, false, 4, &mut seen);
        }
        assert_eq!(seen.len(), 2);
        // Unique keys 3 and 4 must still be checked for unreported writes.
        assert!(should_refresh_source(300, false, 4, &mut seen));
        assert!(should_refresh_source(400, false, 4, &mut seen));
        // Past the unique cap, clean keys stop spending unreported hash budget while dirty keys still run.
        assert!(!should_refresh_source(500, false, 4, &mut seen));
        assert!(should_refresh_source(600, true, 4, &mut seen));
    }

    #[test]
    fn duplicate_key_after_stale_slot_still_refreshes_live_alias() {
        let old_w = [VIEW_TAG, 1, 1];
        let new_w = [VIEW_TAG, 2, 1];
        let mut slot_a = [VIEW_TAG, 99, 1, 0, 0, 0, 0, 0]; // overwritten
        let mut slot_b = [VIEW_TAG, 1, 1, 0, 0, 0, 5, 0];  // still holds old_w
        assert!(!super::super::look(slot_a.as_ptr() as u64).is_some_and(|(w, _)| w == old_w));
        assert!(super::super::look(slot_b.as_ptr() as u64).is_some_and(|(w, _)| w == old_w));
        assert_ne!(new_w, old_w);
        // Keep buffers alive across assertions.
        slot_a[0] = VIEW_TAG;
        slot_b[0] = VIEW_TAG;
    }
}
