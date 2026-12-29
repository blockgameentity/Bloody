//! A texture only the resource heap names is made again when its memory changed after its image was made.
//!
//! A write into a texture's memory marks its image ([`super::dirty`]) and the next *bind* makes it again. A texture a shader finds by its heap
//! index has no next bind: the title does not rewrite a descriptor that did not change, and the heap scan passes over slots it has stamped.
//! `residency::reclaim_dead_targets` looked at such marks only while VRAM was short, so a texture streamed in late showed its first bytes
//! until something else stamped its slot.
//!
//! The thread `heap-fresh` looks at the marks ten times a second: those of placed textures with a slot in the heap whose memory was quiet for
//! [`QUIET_MS`] (or written for `MAX_DEFER_MS`) are compared with their memory and, when it differs, made again as before a bake
//! ([`super::freshen`]): in place when that is possible (the slots stand), else as a new image, made before the slots are stamped again. An image the GPU wrote or copied
//! into is left alone, and so is one whose memory is not mapped now. How often one texture
//! is made again and what a pass may cost: [`pace`]. The oldest write goes first, a texture looked at a moment ago behind the others.
//!
//! `VICTORY_HEAP_FRESH=0` = the old behaviour. Counters `heap_fresh.*`: `same`, `remade`, `gone`, `again` (of those two: made again before, a
//! short while ago), `remade_bytes`, `hashed_bytes`, `kept` (GPU contents), `unmapped`, `unnamed` (no descriptor in the heap names it any
//! more: left to the next bind; asked again, and counted, once a second), `arrays` (remade or gone, with layers); as they are now: `waiting` (no room in the last pass), `held`
//! (made again too often). The log names the textures made again most often once a minute.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;

use super::freshen::{Fresh, freshen_with};
use super::{dirty, low_latency_v3, made};

#[path = "heap_fresh_pace.rs"]
mod pace;
use pace::{Budget, Pace};

const EVERY: Duration = Duration::from_millis(100);
/// Longer than the quiet time of a bind (`VICTORY_DIRTY_QUIET_MS`): a stamp after this look takes the mark itself.
pub(super) const QUIET_MS: u64 = 100;
/// Hashing costs about 0.1 ms a MiB of a thread nobody waits for.
const HASH_BYTES: u64 = 64 << 20;
const REMAKE_BYTES: u64 = 16 << 20;
/// A remake costs no less than this many bytes, however small the texture (0.7 ms each in w421, mostly finding its memory).
const REMAKE_LEAST: u64 = 128 << 10;
const SKIP_RECHECK_MS: u64 = 1000;
const HOTTEST_MS: u64 = 60_000;
const LOGGED: u64 = 64;

macro_rules! tallies {
    ($($name:ident),*) => {
        #[allow(non_upper_case_globals)]
        mod tally { $(pub(super) static $name: super::AtomicU64 = super::AtomicU64::new(0);)* }
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("heap_fresh.", stringify!($name)).to_owned(), tally::$name.load(Relaxed)));)*
        }
    };
}
tallies!(same, remade, gone, again, remade_bytes, hashed_bytes, kept, unmapped, unnamed, waiting, held, arrays);

/// Starts the thread, once (`list::heap_roots`, with its own worker).
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("VICTORY_HEAP_FRESH").is_some_and(|v| v == "0") {
            return;
        }
        crate::counters::register_provider(fields);
        let run = || {
            super::content_hash::BESIDE_TITLE.set(true);
            let mut looked = Looked::with_low_latency(low_latency_v3::enabled());
            loop {
                std::thread::sleep(EVERY);
                if crate::record::shared().is_some() {
                    if pass(&mut looked, dirty::now_ms(), |key| crate::list::heap_owners::named(key as u64), again) > 0 {
                        victory_core::arena::trim_thread_v2();
                    }
                }
            }
        };
        if let Err(why) = std::thread::Builder::new().name("heap-fresh".into()).spawn(run) {
            tracing::warn!(%why, "no heap-fresh thread: a heap texture written late keeps its old image");
        }
    });
}

/// Nothing reads these images for the last time, as before a bake, but they may be on screen.
fn again(key: usize) -> Fresh {
    freshen_with(key, &mut 0, crate::pipeline::vulkan::remake_placed_shown).0
}

struct Looked {
    /// The marks that need no second look for now, by the number of the mark: a new write is a new mark.
    skip: FxHashMap<usize, u64>,
    skip_until: u64,
    pace: Pace,
    hash: Budget,
    remake: Budget,
    told: u64,
    v3: bool,
    v3_policy: low_latency_v3::Policy,
}

impl Looked {
    fn with_low_latency(v3: bool) -> Self {
        let pol = low_latency_v3::policy();
        let (hash, remake) = if v3 {
            (
                Budget::new(pol.heap_fresh_hash_bytes_per_pass, pol.heap_fresh_hash_bytes_per_pass),
                Budget::new(pol.heap_fresh_remake_bytes_per_pass, pol.heap_fresh_remake_bytes_max),
            )
        } else {
            (Budget::new(HASH_BYTES, HASH_BYTES), Budget::new(REMAKE_BYTES, 4 * REMAKE_BYTES))
        };
        Self {
            skip: FxHashMap::default(),
            skip_until: 0,
            pace: Pace::default(),
            hash,
            remake,
            told: 0,
            v3,
            v3_policy: pol,
        }
    }
}

impl Default for Looked {
    fn default() -> Self {
        Self::with_low_latency(false)
    }
}

/// One look at the marks; how many images were not those of their memory.
fn pass(looked: &mut Looked, now: u64, named: impl Fn(usize) -> bool, mut fresh: impl FnMut(usize) -> Fresh) -> usize {
    let Looked { skip, skip_until, pace, hash, remake, told, v3, v3_policy } = looked;
    let v3 = *v3;
    let pol = *v3_policy;
    let pass_began = v3.then(Instant::now);
    let mut chunk_began = pass_began;
    let mut chunk_items = 0usize;
    let mut evaluated = 0usize;
    let mut time_stopped = false;
    let mut deferred = 0u64;
    hash.next_pass();
    remake.next_pass();
    if now >= *skip_until {
        // The heap may name one again without a stamp that looks at the mark.
        skip.clear();
        let recheck_ms = if v3 { pol.heap_fresh_unnamed_recheck_ms } else { SKIP_RECHECK_MS };
        *skip_until = now + recheck_ms;
    }
    let mut then = std::mem::take(skip);
    let mut held = 0;
    let mut turns = Vec::new();
    for m in dirty::settled(now, QUIET_MS) {
        let key = m.key;
        if then.remove(&key) == Some(m.seq) {
            skip.insert(key, m.seq);
            if v3 {
                low_latency_v3::record_unnamed_skip();
            }
            continue;
        }
        let desc = super::DESCRIPTIONS.get(key).filter(|d| !d.gpu_writable() && crate::list::heap_owners::has(key as u64));
        let Some(desc) = desc else {
            skip.insert(key, m.seq);
            continue;
        };
        match pace.turn(key, &desc, m.first_ms, now) {
            Some(turn) => turns.push((turn, desc, m)),
            None => held += 1,
        }
    }
    tally::held.store(held, Relaxed);
    turns.sort_unstable_by_key(|(turn, _, m)| (*turn, m.key));
    let (mut old, mut waiting) = (0, 0);
    let mut skipped_probe = 0usize;
    let total_turns = turns.len();
    for (idx, (_, desc, m)) in turns.into_iter().enumerate() {
        let key = m.key;
        let Some((start, end)) = made::span_of_made(key) else { continue };
        let size = end - start;
        let cost = size.max(REMAKE_LEAST);
        // The mark is gone once it is looked at, so there has to be room for the remake too.
        // Nothing goes past one that waits, or small ones would keep a large one waiting for good.
        if waiting != 0 || !hash.has(size) || !remake.has(cost) {
            waiting += 1;
            continue;
        }
        if v3
            && evaluated > 0
            && let Some(began) = pass_began
            && began.elapsed().as_micros() as u64 >= pol.heap_fresh_pass_time_budget_us
        {
            time_stopped = true;
            deferred = (total_turns - idx) as u64;
            waiting += deferred;
            break;
        }
        let kept = made::copied::must_stay(key);
        if kept || !named(key) {
            (if kept { &tally::kept } else { &tally::unnamed }).fetch_add(1, Relaxed);
            skip.insert(key, m.seq);
            if v3 {
                skipped_probe += 1;
                if (skipped_probe & 63) == 0
                    && evaluated > 0
                    && let Some(began) = pass_began
                    && began.elapsed().as_micros() as u64 >= pol.heap_fresh_pass_time_budget_us
                {
                    time_stopped = true;
                    deferred = (total_turns - (idx + 1)) as u64;
                    waiting += deferred;
                    break;
                }
            }
            continue;
        }
        if crate::resource::readable_end(start).is_none_or(|r| r < end) {
            tally::unmapped.fetch_add(1, Relaxed);
            continue;
        }
        let shape = super::TARGETS.with_ref(key, |t| t.image.description());
        let got = fresh(key);
        evaluated += 1;
        chunk_items += 1;
        hash.take(size);
        tally::hashed_bytes.fetch_add(size, Relaxed);
        let again = pace.looked(key, &desc, got != Fresh::Same, now);
        let n = match got {
            Fresh::Same => &tally::same,
            Fresh::Remade => &tally::remade,
            Fresh::Gone => &tally::gone,
        };
        let n = n.fetch_add(1, Relaxed);
        if got != Fresh::Same {
            remake.take(cost);
            tally::remade_bytes.fetch_add(size, Relaxed);
            tally::again.fetch_add(u64::from(again), Relaxed);
            old += 1;
            let layers = shape.map_or(0, |d| d.layers);
            let array = layers > 1 && tally::arrays.fetch_add(1, Relaxed) < LOGGED;
            if n < LOGGED || array {
                tracing::info!(
                    memory = format_args!("{start:#x}..{end:#x}"), format = shape.map_or(0, |d| d.format.as_raw()),
                    size = ?shape.map_or((0, 0), |d| (d.width, d.height)), mips = shape.map_or(0, |d| d.mips), layers, ?got,
                    first_write_ms_ago = now.saturating_sub(m.first_ms), last_write_ms_ago = now.saturating_sub(m.last_ms),
                    frame = crate::frame::current(), "a heap texture was older than its memory"
                );
            }
        }
        if v3 && let Some(cbegan) = chunk_began {
            let chunk_us = cbegan.elapsed().as_micros() as u64;
            let max_items = pol.heap_fresh_max_items_per_chunk.max(1);
            if chunk_items >= max_items || chunk_us >= pol.heap_fresh_chunk_time_budget_us {
                low_latency_v3::record_chunk(chunk_us);
                chunk_items = 0;
                let more = idx + 1 < total_turns;
                if more && let Some(pbegan) = pass_began {
                    if pbegan.elapsed().as_micros() as u64 >= pol.heap_fresh_pass_time_budget_us {
                        time_stopped = true;
                        deferred = (total_turns - (idx + 1)) as u64;
                        waiting += deferred;
                        break;
                    }
                    low_latency_v3::yield_between_chunks(chunk_us, pol.heap_fresh_yield_pause_us);
                    chunk_began = Some(Instant::now());
                }
            }
        }
    }
    if v3 {
        if chunk_items > 0 && let Some(cbegan) = chunk_began {
            low_latency_v3::record_chunk(cbegan.elapsed().as_micros() as u64);
        }
        if let Some(pbegan) = pass_began {
            low_latency_v3::record_pass(pbegan.elapsed().as_micros() as u64, time_stopped, deferred);
        }
    }
    tally::waiting.store(waiting, Relaxed);
    if now.saturating_sub(*told) >= HOTTEST_MS {
        *told = now;
        for (key, desc, remakes) in pace.hottest(8, now) {
            tracing::info!(addr = format_args!("{key:#x}"), ?desc, remakes, "a heap texture is made again often");
        }
    }
    old
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceDesc;

    const LATER: u64 = 1 << 40;

    fn image(key: usize, buf: &[u8], slot: Option<u64>) -> u64 {
        let desc = ResourceDesc::sampled(71, 64, 64);
        made::uploaded(key, buf.as_ptr() as u64, buf.len() as u64, &desc);
        crate::target::DESCRIPTIONS.insert(key, desc);
        if let Some(slot) = slot {
            crate::list::heap_owners::note(slot, key as u64);
        }
        buf.as_ptr() as u64
    }

    fn asked(looked: &mut Looked, now: u64, ours: &[usize]) -> Vec<usize> {
        let mut keys = Vec::new();
        pass(looked, now, |_| true, |key| {
            if ours.contains(&key) {
                keys.push(key);
            }
            freshen_as(key)
        });
        keys
    }

    fn freshen_as(key: usize) -> Fresh {
        crate::target::freshen::freshen_with(key, &mut 0, |_, _| true).0
    }

    #[test]
    fn a_heap_texture_written_after_its_image_was_made_is_made_again_without_a_bind() {
        let _serial = crate::test_serial::lock();
        let (heap, table) = (0xF4E6_1000usize, 0xF4E6_2000usize);
        let (mut a, mut b) = (vec![0u8; 0x2000], vec![0u8; 0x2000]);
        let at = [image(heap, &a, Some(0x7100)), image(table, &b, None)];
        a.fill(9);
        b.fill(9);
        for start in at {
            assert_eq!(made::memory_changed(start, start + 0x2000), 1);
        }
        let mut looked = Looked::default();
        assert!(asked(&mut looked, dirty::now_ms(), &[heap, table]).is_empty(), "still being written");
        assert_eq!(asked(&mut looked, LATER, &[heap, table]), [heap], "a texture of a root table has its next bind");
        assert!(!dirty::is_dirty(heap) && dirty::is_dirty(table));
        assert!(asked(&mut looked, LATER, &[heap, table]).is_empty(), "once");
        crate::list::heap_owners::take(heap as u64);
        crate::target::retire(heap);
        crate::target::retire(table);
    }

    #[test]
    fn what_the_gpu_copied_stays_and_the_bytes_of_a_pass_are_bounded() {
        let _serial = crate::test_serial::lock();
        let keys = [0xF4E6_3000usize, 0xF4E6_4000, 0xF4E6_5000];
        let mut bufs = [vec![0u8; 0x2000], vec![0u8; 0x2000], vec![0u8; 0x2000]];
        for (i, (&key, buf)) in keys.iter().zip(&mut bufs).enumerate() {
            let start = image(key, buf, Some(0x7200 + i as u64 * 32));
            if i == 0 {
                made::copied::note_only(key);
            }
            buf.fill(9);
            made::memory_changed(start, start + 0x2000);
        }
        let mut looked = Looked { hash: Budget::new(0x2000, 0x2000), ..Default::default() };
        let first = asked(&mut looked, LATER, &keys);
        assert_eq!(first.len(), 1, "room for one");
        let second = asked(&mut looked, LATER, &keys);
        assert_eq!(second.len(), 1);
        assert!(first[0] != second[0] && !first.contains(&keys[0]) && !second.contains(&keys[0]), "the copy would be lost");
        for key in keys {
            crate::list::heap_owners::take(key as u64);
            crate::target::retire(key);
        }
    }

    /// Eight hot textures use up every pass; a face streamed in once more is not behind them.
    #[test]
    fn a_texture_written_once_late_is_made_again_beside_ones_rewritten_for_ever() {
        let _serial = crate::test_serial::lock();
        let hot: Vec<usize> = (0..8).map(|i| 0xF4E7_0000 + i * 0x100).collect();
        let face = 0xF4E7_8000usize;
        let mut bufs = vec![vec![0u8; 0x2000]; 9];
        let starts: Vec<u64> = hot.iter().chain([&face]).zip(&bufs).enumerate().map(|(i, (&key, buf))| image(key, buf, Some(0x7300 + i as u64 * 32))).collect();
        // Room for four remakes a pass.
        let mut looked = Looked { remake: Budget::new(4 * REMAKE_LEAST, 4 * REMAKE_LEAST), ..Default::default() };
        let begun = dirty::now_ms() + 1_000_000;
        let (mut shown, mut remakes) = (None, 0);
        for i in 0..100u64 {
            let now = begun + i * 100;
            for k in (0..8).chain((i == 50).then_some(8)) {
                bufs[k].fill(i as u8 + 1);
                std::hint::black_box(&bufs[k]);
                // Written long enough ago for this pass.
                dirty::mark_at([if k == 8 { face } else { hot[k] }], 0, now - QUIET_MS);
            }
            assert_eq!(starts.len(), 9);
            for key in asked(&mut looked, now, &[&hot[..], &[face]].concat()) {
                if key == face {
                    shown.get_or_insert(i);
                } else {
                    remakes += 1;
                }
                let k = hot.iter().position(|&h| h == key).unwrap_or(8);
                made::uploaded(key, starts[k], 0x2000, &ResourceDesc::sampled(71, 64, 64));
            }
        }
        assert!(shown.is_some_and(|i| (50..=51).contains(&i)), "{shown:?}");
        assert!((40..=88).contains(&remakes), "{remakes} remakes of eight textures in 10 s, 100 writes each");
        for key in hot.into_iter().chain([face]) {
            crate::list::heap_owners::take(key as u64);
            crate::target::retire(key);
        }
    }

    #[test]
    fn a_texture_no_descriptor_names_is_left_to_its_next_bind() {
        let _serial = crate::test_serial::lock();
        let key = 0xF4E7_9000usize;
        let mut buf = vec![0u8; 0x2000];
        let start = image(key, &buf, Some(0x7500));
        buf.fill(9);
        std::hint::black_box(&buf);
        made::memory_changed(start, start + 0x2000);
        let mut looked = Looked::default();
        pass(&mut looked, LATER, |k| k != key, |k| if k == key { panic!("looked at") } else { freshen_as(k) });
        assert!(dirty::is_dirty(key), "the bind still sees the mark");
        assert_eq!(asked(&mut looked, LATER + 1000, &[key]), [key], "named again");
        crate::list::heap_owners::take(key as u64);
        crate::target::retire(key);
    }

    #[test]
    fn low_latency_v3_micro_chunks_and_defers_without_losing_marks() {
        let _serial = crate::test_serial::lock();
        let keys: Vec<usize> = (0..6).map(|i| 0xF4E8_0000 + i * 0x100).collect();
        let mut bufs = vec![vec![0u8; 0x2000]; keys.len()];
        for (i, (&key, buf)) in keys.iter().zip(&mut bufs).enumerate() {
            let start = image(key, buf, Some(0x7600 + i as u64 * 32));
            buf.fill(i as u8 + 1);
            std::hint::black_box(buf.as_slice());
            made::memory_changed(start, start + 0x2000);
        }
        let mut looked = Looked::with_low_latency(true);
        looked.v3_policy.heap_fresh_max_items_per_chunk = 1;
        looked.v3_policy.heap_fresh_chunk_time_budget_us = 1;
        looked.v3_policy.heap_fresh_pass_time_budget_us = 2_000;
        looked.v3_policy.heap_fresh_yield_pause_us = 0;
        let before = low_latency_v3::snapshot();

        let mut seen = Vec::new();
        let mut passes = 0usize;
        while seen.len() < keys.len() {
            passes += 1;
            pass(&mut looked, LATER, |_| true, |key| {
                if keys.contains(&key) {
                    std::thread::sleep(Duration::from_millis(2));
                    seen.push(key);
                }
                freshen_as(key)
            });
            if seen.len() < keys.len() {
                assert!(tally::waiting.load(Relaxed) > 0, "deferred items must be counted");
            }
            assert!(passes <= keys.len() + 1);
        }
        let after = low_latency_v3::snapshot();
        seen.sort_unstable();
        assert_eq!(seen, keys, "100% of dirty textures refreshed across bounded passes");
        assert!(passes >= 3, "expected bounded multi-pass execution, got {passes}");
        assert!(after.heap_fresh_time_stops > before.heap_fresh_time_stops);
        assert!(after.heap_fresh_chunks > before.heap_fresh_chunks);
        for key in keys {
            assert!(!dirty::is_dirty(key));
            crate::list::heap_owners::take(key as u64);
            crate::target::retire(key);
        }
    }

    #[test]
    fn low_latency_v3_extends_unnamed_recheck_interval_to_four_seconds() {
        let _serial = crate::test_serial::lock();
        let key = 0xF4E8_1000usize;
        let mut buf = vec![0u8; 0x2000];
        let start = image(key, &buf, Some(0x7700));
        buf.fill(5);
        std::hint::black_box(&buf);
        made::memory_changed(start, start + 0x2000);
        let mut looked = Looked::with_low_latency(true);
        let calls = std::cell::Cell::new(0usize);
        pass(&mut looked, LATER, |k| {
            if k == key { calls.set(calls.get() + 1); }
            k != key
        }, freshen_as);
        assert_eq!(calls.get(), 1);
        // At +1s (baseline would re-check), V3 keeps skipping unnamed marks.
        pass(&mut looked, LATER + 1000, |k| {
            if k == key { calls.set(calls.get() + 1); }
            true
        }, freshen_as);
        assert_eq!(calls.get(), 1, "V3 must not re-check unnamed texture at +1s");
        assert!(dirty::is_dirty(key));
        // At +4s, V3 re-checks and refreshes it cleanly.
        assert_eq!(asked(&mut looked, LATER + 4000, &[key]), [key]);
        crate::list::heap_owners::take(key as u64);
        crate::target::retire(key);
    }
}
