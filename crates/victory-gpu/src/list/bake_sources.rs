//! The textures a bake may read, and their images brought up to date before it runs (`super`).

use std::time::Instant;

use rustc_hash::FxHashSet;

use super::{AGAIN, BYTES, FIRST_INDEX, LOGGED, LOGGED_PER_KEY, Relaxed, SLOTS, SOURCES, Source, VIEW_TAG, Work, allow_warn, tally, until};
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
        let seen_gen = super::WAKE_GEN.load(std::sync::atomic::Ordering::Acquire);
        super::wait_step(seen_gen, deadline);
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

/// The exact placed sampled view described by `words`, if it is a valid GPU image view.
type PlacedViewKey = (u64, crate::resource::ResourceDesc, u32, crate::target::Plane, u32, victory_vulkan::view_shape::ViewShape);

fn placed_view_of(words: [u32; 3]) -> Option<PlacedViewKey> {
    let (view, _, _held) = pinned_view_of_record(words)?;
    let View::Placed(false, res_words, view_words) = view else { return None };
    if res_words[0] == 1 {
        return None;
    }
    let addr = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
    if addr < 0x10000 {
        return None;
    }
    let desc = crate::resource::ResourceDesc::from_words(res_words);
    if desc.vulkan_image().is_err() {
        return None;
    }
    let view_dxgi = view_words[0];
    let plane = crate::target::Plane::from_dxgi(view_dxgi);
    let first = crate::resource::first_mip(&view_words);
    let shape = stamp::resolved_shape(false, Some(&view_words[..]), Some(&desc));
    Some((addr, desc, first, plane, view_dxgi, shape))
}

/// Synchronously rebuilds the distinct placed views for gone `slots` still holding their
/// original descriptor `words`, deduplicating identical views.
/// Returns `(rebuilt_count, rebuilt_keys, failed_keys, done)`.
pub(super) fn remake_gone_placed_with<K>(
    slots: &[(u64, [u32; 3])],
    deadline: Instant,
    mut current_slot: impl FnMut(u64) -> Option<([u32; 3], u32)>,
    mut decode: impl FnMut([u32; 3]) -> Option<(usize, K)>,
    mut make_view: impl FnMut(&K) -> u32,
) -> (usize, FxHashSet<usize>, FxHashSet<usize>, bool)
where
    K: Eq + std::hash::Hash,
{
    let mut seen_views = FxHashSet::default();
    let mut rebuilt_keys = FxHashSet::default();
    let mut failed = FxHashSet::default();
    let mut rebuilt = 0usize;
    let mut done = true;
    for &(slot, words) in slots {
        if !current_slot(slot).is_some_and(|(cur, _)| cur == words) {
            continue;
        }
        let Some((key, view)) = decode(words) else { continue };
        if seen_views.contains(&view) {
            continue;
        }
        if Instant::now() >= deadline {
            done = false;
            failed.insert(key);
            seen_views.insert(view);
            continue;
        }
        if make_view(&view) != 0 {
            rebuilt += 1;
            rebuilt_keys.insert(key);
        } else {
            failed.insert(key);
        }
        seen_views.insert(view);
    }
    (rebuilt, rebuilt_keys, failed, done)
}

fn remake_gone_placed(
    slots: &[(u64, [u32; 3])],
    deadline: Instant,
) -> (usize, FxHashSet<usize>, FxHashSet<usize>, bool) {
    remake_gone_placed_with(
        slots,
        deadline,
        super::look,
        |words| placed_view_of(words).map(|v| (v.0 as usize, v)),
        |&(addr, ref desc, first, plane, view_dxgi, shape)| {
            let slot = crate::pipeline::vulkan::bind_placed_texture(addr, desc, first, plane, view_dxgi, shape);
            if slot != 0 {
                crate::target::gpu_detile::wait_if_pending_owner(addr as usize);
            }
            slot
        },
    )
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
    static LOG_UNREPORTED_KEY: parking_lot::Mutex<Option<rustc_hash::FxHashMap<(u8, usize), u32>>> = parking_lot::Mutex::new(None);
    let mut seen = FxHashSet::default();
    let mut bytes = UNREPORTED_BYTES;
    let mut gone = FxHashSet::default();
    let mut gone_info: Vec<(usize, &'static str, u64, u64, bool, bool)> = Vec::new();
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
            gone_info.push((s.key, s.program, s.slot, s.at, s.placed, unreported));
        } else if unreported {
            let key_ok = allow_warn(LOG_UNREPORTED_KEY.lock().get_or_insert_default(), 0, s.key, LOGGED_PER_KEY);
            if key_ok && LOG_UNREPORTED.fetch_add(1, Relaxed) < LOGGED {
                tracing::warn!(
                    program = s.program, frame = crate::frame::current(), slot = format_args!("{:#x}", s.slot),
                    memory = format_args!("{:#x}", s.at), placed = s.placed, unreported, ?fresh,
                    "a bake's source had an unreported write: made again in place before the bake"
                );
            } else {
                tracing::debug!(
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
        let (rebuilt, rebuilt_keys, failed, sync_done) = if slots.is_empty() {
            (0, FxHashSet::default(), FxHashSet::default(), true)
        } else {
            remake_gone_placed(&slots, deadline)
        };
        for (key, program, slot, at, placed, unreported) in gone_info {
            if placed && sync_done && rebuilt_keys.contains(&key) && !failed.contains(&key) {
                tracing::info!(
                    program, frame = crate::frame::current(), slot = format_args!("{:#x}", slot),
                    memory = format_args!("{:#x}", at), placed, unreported, rebuilt,
                    "a bake's placed source could not be remade in place: rebuilt synchronously before the bake"
                );
            } else if LOG_GONE.fetch_add(1, Relaxed) < LOGGED {
                tracing::warn!(
                    program, frame = crate::frame::current(), slot = format_args!("{:#x}", slot),
                    memory = format_args!("{:#x}", at), placed, unreported, fresh = ?Fresh::Gone,
                    "a bake's source had an image older than its memory: evicted and queued for restamp"
                );
            }
        }
        let restamp_done = if slots.is_empty() { true } else { restamp_slots(&slots, deadline).1 };
        sync_done && restamp_done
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
#[path = "bake_sources_tests.rs"]
mod tests;
