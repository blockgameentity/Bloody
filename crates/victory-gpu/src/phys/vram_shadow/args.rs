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
//! **Not covered:** shadows of 256 KiB and more (not watched, their tables are not repaired either), a move home, a window a host import
//! displaced, and the compute fallback of mesh draws.
//!
//! Counters `vram_shadow.args.{noted,named,repaired,full}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_vulkan::stream::{Command, Stream, handles};

use super::plan::Cover;
use super::{PUBLISHED, bans, counters, shadow};

/// Places kept. A frame has a few thousand argument records, few of them in a watched range.
const MOST: usize = 1 << 14;
/// The notes go this long after the last one: longer than a list waits for its issue.
const KEEP_MS: u64 = 10_000;

/// `(buffer, offset)` as a command names it.
type Place = (u64, u64);
/// `(title address, bytes)`.
type Range = (u64, u64);

static NOTES: Mutex<Option<FxHashMap<Place, Range>>> = Mutex::new(None);
static ANY: AtomicBool = AtomicBool::new(false);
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
    if counters::armed() && enabled() {
        note_armed(place, address, len, stride, count);
    }
}

#[cold]
fn note_armed(place: Place, address: u64, len: u64, stride: u64, count: u32) {
    let watch = counters::watching();
    let mut held = None;
    for i in 0..u64::from(count) {
        let at = address + i * stride;
        if !watch.holds(at, len) {
            continue;
        }
        let notes = held.get_or_insert_with(|| NOTES.lock()).get_or_insert_default();
        let key = (place.0, place.1 + i * stride);
        if notes.len() >= MOST && !notes.contains_key(&key) {
            FULL.fetch_add(1, Relaxed);
            continue;
        }
        notes.insert(key, (at, len));
        NOTED.fetch_add(1, Relaxed);
    }
    if held.is_some() {
        LAST_MS.store(bans::now_ms(), Relaxed);
        ANY.store(true, Relaxed);
    }
}

/// Whether a recorded command reads arguments in `[start, start + len)`: its move is sealed.
pub(super) fn inside(start: u64, len: u64) -> bool {
    ANY.load(Relaxed) && NOTES.lock().as_ref().is_some_and(|n| n.values().any(|&(a, _)| a >= start && a < start + len))
}

/// The buffer and offset `command` reads its arguments from (`count`: its count word).
fn place_mut(command: &mut Command, count: bool) -> Option<(&mut handles::Buffer, &mut u64)> {
    match command {
        Command::DrawIndirect { buffer, offset, .. }
        | Command::DrawIndexedIndirect { buffer, offset, .. }
        | Command::DrawMeshTasksIndirect { buffer, offset, .. }
        | Command::DispatchIndirect { buffer, offset } => (!count).then_some((buffer, offset)),
        Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, .. }
        | Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, .. }
        | Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, .. } => {
            Some(if count { (count_buffer, count_offset) } else { (buffer, offset) })
        }
        _ => None,
    }
}

fn place(command: &Command, count: bool) -> Option<Place> {
    let (buffer, offset) = match command {
        Command::DrawIndirect { buffer, offset, .. }
        | Command::DrawIndexedIndirect { buffer, offset, .. }
        | Command::DrawMeshTasksIndirect { buffer, offset, .. }
        | Command::DispatchIndirect { buffer, offset }
            if !count =>
        {
            (buffer, offset)
        }
        Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, .. }
        | Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, .. }
        | Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, .. } => {
            if count { (count_buffer, count_offset) } else { (buffer, offset) }
        }
        _ => return None,
    };
    Some((handles::buffer_raw(*buffer), *offset))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Use {
    stream: usize,
    command: usize,
    count: bool,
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
    let mut held = NOTES.lock();
    if bans::now_ms().saturating_sub(LAST_MS.load(Relaxed)) > KEEP_MS {
        *held = None;
        ANY.store(false, Relaxed);
    }
    let named = held.as_ref().map(|n| find(streams, n)).unwrap_or_default();
    NAMED.fetch_add(named.0.len() as u64, Relaxed);
    named
}

fn find(streams: &[Stream], notes: &FxHashMap<Place, Range>) -> Named {
    let mut out = Vec::new();
    for (stream, s) in streams.iter().enumerate() {
        let mut look = |command: usize, c: &Command| {
            for count in [false, true] {
                if let Some(&range) = place(c, count).and_then(|p| notes.get(&p)) {
                    out.push(Use { stream, command, count, range });
                }
            }
        };
        match s.index() {
            Some(index) => index.indirect().iter().for_each(|&i| look(i as usize, &s.commands()[i as usize])),
            None => s.commands().iter().enumerate().for_each(|(i, c)| look(i, c)),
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
                .filter(|(u, to)| place(&stream.commands()[u.command], u.count) != Some(*to))
                .collect();
            if due.is_empty() {
                continue;
            }
            // Rebuilt, not changed in place: what was planned of the stream (`Stream::entry`, the clamp's copies) names the old buffer.
            let mut old = std::mem::take(stream);
            let widened = old.take_widened_indirect_ordinals();
            let mut commands = old.into_commands();
            for (u, to) in &due {
                if let Some((buffer, offset)) = place_mut(&mut commands[u.command], u.count) {
                    (*buffer, *offset) = (handles::buffer(to.0), to.1);
                    n += 1;
                }
            }
            *stream = Stream::from_commands(commands);
            stream.set_widened_indirect_ordinals(widened);
        }
        n
    }
}

/// Where a live shadow whose move was watched holds the whole range (the rule of `small_device`: tables and arguments go together).
fn live((address, len): Range) -> Option<Place> {
    let (plan, id) = PUBLISHED.load().at(address)?;
    if !(plan.is_small() || counters::watches_medium(plan.len())) || plan.cover(address, len) != Cover::Inside {
        return None;
    }
    let sh = shadow(id)?;
    sh.life.is_live().then(|| (sh.buf.buffer, sh.buf.lead + (address - plan.start)))
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("noted", &NOTED), ("named", &NAMED), ("repaired", &REPAIRED), ("full", &FULL)] {
        out.push((format!("vram_shadow.args.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "tests_args.rs"]
mod tests;
