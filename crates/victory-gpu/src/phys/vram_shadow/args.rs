//! `VICTORY_SHADOW_ARGS_REPAIR` (default on, `=0` = old; runtime, no warm): the indirect arguments of a list recorded before their range
//! moved into VRAM are read from VRAM.
//!
//! **The loss (w355, and w320..w352).** `ExecuteIndirect` turns the title address of its arguments into a buffer and an offset when it is
//! *recorded*. `0x732d501c20+32768`, the list the meshlet culling programs fill (`05a5cd9c`, `7b819595`, `4641096a`), became a shadow at
//! 24.054 s, in the middle of the recording of frame 15985, which was issued at 25.86 s. `stamp_trace` turned the culling programs' table slots
//! to the shadow at issue; the draws still named the host copy, whose edge holds the poison of `coherence::poison_bytes` by then. The clamp zeroed
//! 350 records `[0xf2ede8e3, 0xe6e1fcf7, 0xfaf5f0eb]`. (Records behind the edge were read from the stale pages, and nobody saw it.)
//!
//! **The repair.** While a range may move (`counters::armed`) every argument record and count word in a watched range is noted by the
//! `(buffer, offset)` its command got. At issue, beside the table repair and against the same live shadows, a command with a noted place gets the
//! shadow's. A range known to hold arguments is also moved under the seal (`seal.rs`): a list issued between the copy and the publish would find no
//! live shadow and read the poison. A range that broke the seal twice moves without it, as before.
//!
//! For the large ranges (`large_move.rs`) buffer copies and index buffers are noted too ([`note_place`]).
//!
//! **Not covered:** a move home, a window a host import
//! displaced, and the compute fallback of mesh draws.
//!
//! Counters `vram_shadow.args.{noted,named,repaired,full}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use victory_vulkan::stream::{Command, Stream};

use super::noted_slots::Slots;
use super::places::{place, set_place, size};
use super::plan::Cover;
use super::{PUBLISHED, bans, counters, shadow};

#[path = "args_split.rs"]
pub(crate) mod split;

/// Places kept. A frame has a few thousand argument records, few of them in a watched range.
const MOST: usize = 1 << 14;
/// The notes go this long after the last one: longer than a list waits for its issue.
const KEEP_MS: u64 = 10_000;

/// `(buffer, offset)` as a command names it.
pub(super) type Place = (u64, u64);
/// `(title address, bytes)`.
type Range = (u64, u64);

/// What a place meant when it was named last.
#[derive(Clone, Copy, Debug)]
struct Noted {
    /// The title address.
    address: u64,
    /// The longest argument record read there; 0 = only copies and index buffers named it, which know their own size.
    args: u64,
}

static NOTES: RwLock<Option<FxHashMap<Place, Noted>>> = RwLock::new(None);
/// Answers for `NOTES` without its lock.
static SLOTS: Slots = Slots::new();
static ANY: AtomicBool = AtomicBool::new(false);
/// Places of other commands than indirect ones are noted: every command is looked at.
static WIDE: AtomicBool = AtomicBool::new(false);
static LAST_MS: AtomicU64 = AtomicU64::new(0);
static NOTED: AtomicU64 = AtomicU64::new(0);
static NAMED: AtomicU64 = AtomicU64::new(0);
static REPAIRED: AtomicU64 = AtomicU64::new(0);
static FULL: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADOW_ARGS_REPAIR").map_or(true, |v| v.trim() != "0"))
}

/// A command being recorded reads `count` records of `len` bytes, `stride` apart, as arguments (or a count) from `address`, which is `place`.
#[inline]
pub(crate) fn note(place: Place, address: u64, len: u64, stride: u64, count: u32) {
    if (ANY.load(Relaxed) || counters::armed()) && enabled() {
        note_all(place, address, len, stride, count, true);
    }
}

/// A command being recorded names `[address, address + len)` as `place`: a side of a copy or an index buffer. Only large ranges are noted.
#[inline]
pub(crate) fn note_place(place: Place, address: u64, len: u64) {
    if (ANY.load(Relaxed) || counters::armed()) && enabled() {
        note_all(place, address, len, 0, 1, false);
    }
}

/// Notes what lies in a watched range. A note of a place that means other memory now goes, watched or not: buffer handles come back 512 submissions
/// after an import was retired, and a page of a physical chunk moves to another title address.
#[cold]
fn note_all(place: Place, address: u64, len: u64, stride: u64, count: u32, args: bool) {
    let watch = counters::armed().then(counters::watching);
    let (mut held, mut noted) = (None, 0);
    for i in 0..u64::from(count) {
        let at = address + i * stride;
        let key = (place.0, place.1 + i * stride);
        if !watch.as_ref().is_some_and(|w| if args { w.holds(at, len) } else { w.holds_large(at, len) }) {
            let other = |n: &Option<FxHashMap<Place, Noted>>| n.as_ref().and_then(|n| n.get(&key)).is_some_and(|n| n.address != at);
            // Nearly every place is answered without the lock (`noted_slots.rs`).
            if SLOTS.may_differ(key, at) && held.as_deref().map_or_else(|| other(&NOTES.read()), other) {
                let notes = held.get_or_insert_with(|| NOTES.write()).get_or_insert_default();
                // Another thread may have noted it anew while the lock was waited for.
                if let Some(old) = notes.get(&key).map(|n| n.address).filter(|a| *a != at) {
                    notes.remove(&key);
                    SLOTS.left(key, old);
                }
            }
            continue;
        }
        let notes = held.get_or_insert_with(|| NOTES.write()).get_or_insert_default();
        let old = notes.get(&key).copied();
        if notes.len() >= MOST && old.is_none() {
            FULL.fetch_add(1, Relaxed);
            continue;
        }
        SLOTS.enter(key, old.map(|n| n.address), at);
        let before = old.filter(|n| n.address == at).map_or(0, |n| n.args);
        let note_len = before.max(if args { len } else { 0 });
        notes.insert(key, Noted { address: at, args: note_len });
        if args && split::enabled() {
            split::note_args_range(at, len, bans::now_ms());
        }
        noted += 1;
    }
    if noted != 0 {
        NOTED.fetch_add(noted, Relaxed);
        LAST_MS.store(bans::now_ms(), Relaxed);
        WIDE.fetch_or(!args, Relaxed);
        ANY.store(true, Relaxed);
    }
}

/// Whether a recorded command reads arguments in `[start, start + len)`: its move is sealed.
pub(super) fn inside(start: u64, len: u64) -> bool {
    if !ANY.load(Relaxed) {
        return false;
    }
    let use_split = split::enabled();
    if use_split && let Some(sealed) = split::seal_via_tracker(start, len, bans::now_ms()) {
        return sealed;
    }
    let end = start.saturating_add(len);
    NOTES.read().as_ref().is_some_and(|n| {
        n.values().any(|n| {
            if use_split {
                split::seal_needed(start, end, n.address, n.args)
            } else {
                n.address >= start && n.address < end
            }
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Use {
    stream: usize,
    command: usize,
    /// Which of the command's places (`places.rs`).
    which: u8,
    range: Range,
}

/// The noted places the commands of a submission name.
#[derive(Default)]
pub(crate) struct Named(Vec<Use>);

/// Asked before the submission passes the seal.
pub(crate) fn named(streams: &[Stream]) -> Named {
    if !ANY.load(Relaxed) {
        return Named::default();
    }
    let old = || bans::now_ms().saturating_sub(LAST_MS.load(Relaxed)) > KEEP_MS;
    if old() {
        let mut held = NOTES.write();
        // A thread may have noted one while the lock was waited for.
        if old() {
            *held = None;
            SLOTS.clear();
            ANY.store(false, Relaxed);
            WIDE.store(false, Relaxed);
        }
    }
    let named = NOTES.read().as_ref().map(|n| find(streams, n, WIDE.load(Relaxed))).unwrap_or_default();
    NAMED.fetch_add(named.0.len() as u64, Relaxed);
    named
}

fn find(streams: &[Stream], notes: &FxHashMap<Place, Noted>, wide: bool) -> Named {
    let mut out = Vec::new();
    for (stream, s) in streams.iter().enumerate() {
        let mut look = |command: usize, c: &Command| {
            for which in 0..2 {
                let Some(note) = place(c, which).and_then(|p| notes.get(&p)) else { continue };
                // Several commands may name one place, each for a length of its own.
                let len = size(c).unwrap_or(note.args);
                if len != 0 {
                    if split::enabled() {
                        split::note_named_kind(note.args != 0);
                    }
                    out.push(Use { stream, command, which, range: (note.address, len) });
                }
            }
        };
        match s.index() {
            Some(index) if !wide => index.indirect().iter().for_each(|&i| look(i as usize, &s.commands()[i as usize])),
            _ => s.commands().iter().enumerate().for_each(|(i, c)| look(i, c)),
        }
    }
    Named(out)
}

impl Named {
    /// Whether one of them lies in `[start, end)`.
    pub(crate) fn touches(&self, start: u64, end: u64) -> bool {
        self.0.iter().any(|u| start < u.range.0 + u.range.1 && u.range.0 < end)
    }

    /// Turns every one whose range a live shadow serves to the shadow. Whether a stream changed (what was recorded of it ahead is void).
    pub(crate) fn repair(&self, streams: &mut [Stream]) -> bool {
        let n = self.repair_with(streams, live);
        if n != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(super::register_counters);
            let before = REPAIRED.fetch_add(n, Relaxed);
            if before < 2_048 {
                let first = self.0.iter().map(|u| u.range.0).min().unwrap_or(0);
                tracing::info!(repaired = n, named = self.0.len(), lowest = format_args!("{first:#x}"), "indirect arguments recorded before their range moved into VRAM are read from there");
            }
        }
        n != 0
    }

    fn repair_with(&self, streams: &mut [Stream], live: impl Fn(Range) -> Option<Place>) -> u64 {
        let mut n = 0;
        for uses in self.0.chunk_by(|a, b| a.stream == b.stream) {
            let stream = &mut streams[uses[0].stream];
            let due: Vec<(&Use, Place)> = uses
                .iter()
                .filter_map(|u| Some((u, live(u.range)?)))
                .filter(|(u, to)| place(&stream.commands()[u.command], u.which) != Some(*to))
                .collect();
            if due.is_empty() {
                continue;
            }
            // Rebuilt, not changed in place: what was planned of the stream (`Stream::entry`, the clamp's copies) names the old buffer.
            let mut old = std::mem::take(stream);
            let widened = old.take_widened_indirect_ordinals();
            let enhanced_ranges = old.take_enhanced_ranges();
            let mut commands = old.into_commands();
            for (u, to) in &due {
                n += u64::from(set_place(&mut commands[u.command], u.which, *to));
            }
            *stream = Stream::from_commands(commands);
            stream.set_widened_indirect_ordinals(widened);
            stream.set_enhanced_ranges(enhanced_ranges);
        }
        n
    }
}

/// Where a live shadow whose move was watched holds the whole range (the rule of `moved_device`: tables and arguments go together).
fn live((address, len): Range) -> Option<Place> {
    #[cfg(test)]
    if let Some((place, _)) = super::large_move::stand_in::serves(address, len, true) {
        return Some(place);
    }
    let (plan, id) = PUBLISHED.load().at(address)?;
    if !super::moves_watched(&plan) || plan.cover(address, len) != Cover::Inside {
        return None;
    }
    let sh = shadow(id)?;
    sh.life.is_live().then(|| (sh.buf.buffer, sh.buf.lead + (address - plan.start)))
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("noted", &NOTED), ("named", &NAMED), ("repaired", &REPAIRED), ("full", &FULL)] {
        out.push((format!("vram_shadow.args.{n}"), v.load(Relaxed)));
    }
    split::counts(out);
}

#[cfg(test)]
#[path = "tests_args.rs"]
mod tests;

#[cfg(test)]
#[path = "notes_bench.rs"]
mod notes_bench;
