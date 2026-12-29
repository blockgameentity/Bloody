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

/// Makes the images of `sources` that are older than their memory again.
/// Returns `(old_count, done)`.
pub(super) fn refresh(sources: &mut [Source], deadline: Instant) -> (usize, bool) {
    let mut seen = FxHashSet::default();
    let mut bytes = UNREPORTED_BYTES;
    let mut gone = Vec::new();
    let mut old = 0;
    let mut timed_out = false;
    for (i, s) in sources.iter().enumerate() {
        if !seen.insert(s.key) || (i >= AGAIN && !crate::target::is_dirty(s.key)) {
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
        if tally::source_old.fetch_add(1, Relaxed) < LOGGED {
            tracing::warn!(
                program = s.program, frame = crate::frame::current(), slot = format_args!("{:#x}", s.slot),
                memory = format_args!("{:#x}", s.at), placed = s.placed, unreported, ?fresh,
                "a bake's source had an image older than its memory: made again before the bake"
            );
        }
        if fresh == Fresh::Gone {
            gone.push(s.key);
        }
    }
    let done = if gone.is_empty() {
        true
    } else {
        // Their slots show the stand-in now. Stamped here: a slot of a root table is in no list of owners.
        let slots: Vec<(u64, [u32; 3])> = sources.iter().filter(|s| gone.contains(&s.key)).map(|s| (s.slot, s.words)).collect();
        restamp_slots(&slots, deadline).1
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
