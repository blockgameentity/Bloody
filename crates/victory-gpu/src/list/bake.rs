//! `VICTORY_BAKE_WAIT_MS=<ms>` (default 500, `0` = old, at most 2000; runtime, no warm): a submission with a bake waits until what the bake
//! reads is there.
//!
//! **The defect (read from the code; that it is the brown face of w400 is not proved).** The title bakes a ped's skin, decorations and tattoos once (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`, then
//! `CS_Compress*`). Those programs take their sources from the resource heap by an index in a constant buffer. The heap is stamped by the
//! `heap-publish` worker and images of placed textures are made by `tex-make`, both behind the title, and a slot not done yet shows a stand-in.
//! The scene draws again a frame later and is right; a bake keeps the stand-in for good. Beside the bakes of w400 one publish took 93 ms and
//! left 24 textures owed, the next took 127 ms.
//!
//! **The rule.** Only submissions that bind a bake wait, all stages together up to the limit: for the publish that takes the writes made so
//! far, then for the images of the bake's sources (they go to the front of `tex-make`; every owed image if no source was found), then for
//! images another thread is making. Waits that brought nothing end the waiting after [`BUDGET`].
//!
//! **What tells.** Each source is looked at again [`LATER`] after the submission. `bake.source_late`: it was a stand-in at the bake and is an
//! image now, so the bake was wrong. `bake.source_rewritten`: its memory changed after the bake. Both are logged with program and slot, both
//! must be 0. Sources are found by reading the views and constant buffers of the bake's root tables: an unrelated number there may name an
//! unrelated texture, so `rewritten` is a lead, not a proof. Counters `bake.*`.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::This;
use crate::descriptor::View;

const DEFAULT_MS: u64 = 500;
const MOST_MS: u64 = 2_000;
/// Time all waits of a run may lose to sources that did not come.
const BUDGET: Duration = Duration::from_secs(8);
const POLL: Duration = Duration::from_micros(200);
const LATER: Duration = Duration::from_secs(2);
/// Draws kept a list, sources a submission, submissions waiting for their second look.
const DRAWS: usize = 64;
const SOURCES: usize = 256;
const CHECKS: usize = 256;
/// Slots of a root table and bytes of a buffer looked at.
const SLOTS: u64 = 16;
const BYTES: usize = 16 << 10;
/// Heap indices under this are taken for plain numbers.
const FIRST_INDEX: u32 = 64;
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
const LOGGED: u64 = 64;

/// Whether a program is part of a bake the title makes once.
pub(crate) fn named(name: &str) -> bool {
    ["BakeDecorations", "DecorationBlend", "CS_Compress"].iter().any(|n| name.contains(n))
}

/// The bake among `hashes`; `None` while the name table has not loaded.
pub(crate) fn among<'a>(mut hashes: impl Iterator<Item = &'a str>) -> Option<&'static str> {
    hashes.find_map(|h| victory_shaders::names::short_ref(h).filter(|n| named(n)))
}

fn parse(v: Option<&str>) -> Duration {
    Duration::from_millis(v.and_then(|s| s.trim().parse().ok()).unwrap_or(DEFAULT_MS).min(MOST_MS))
}

fn limit() -> Duration {
    static LIMIT: OnceLock<Duration> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        crate::counters::register_provider(fields);
        parse(std::env::var("VICTORY_BAKE_WAIT_MS").ok().as_deref())
    })
}

macro_rules! tallies {
    ($($name:ident),*) => {
        #[allow(non_upper_case_globals)]
        mod tally { $(pub(super) static $name: super::AtomicU64 = super::AtomicU64::new(0);)* }
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("bake.", stringify!($name)).to_owned(), tally::$name.load(Relaxed)));)*
        }
    };
}
// submissions: with a bake. waited, wait_us, longest_us: those that waited. expired: ended by the limit. sources: found. stand_in: still
// without an image after the wait.
tallies!(submissions, waited, wait_us, longest_us, expired, expired_us, sources, stand_in, source_late, source_rewritten, checked);

/// One draw of a bake: its program and root tables.
#[derive(Clone)]
struct Work {
    program: &'static str,
    roots: SmallVec<[(u32, u64); 16]>,
}

/// Lists that bind a bake, until their reset.
static LISTS: Mutex<Option<FxHashMap<usize, Vec<Work>>>> = Mutex::new(None);
static LIVE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The list this thread bound a bake on last, with the bake in force there: graphics, compute.
    static BOUND: Cell<(usize, [Option<&'static str>; 2])> = const { Cell::new((0, [None; 2])) };
}

/// `list` binds a pipeline; `bake` names it if it is one.
#[inline]
pub(super) fn bound(list: This, compute: bool, bake: Option<&'static str>) {
    let list = list as usize;
    let (of, mut now) = BOUND.get();
    if bake.is_none() && of != list {
        return;
    }
    if of != list {
        now = [None; 2];
    }
    now[usize::from(compute)] = bake;
    BOUND.set((list, now));
    if bake.is_some() && !limit().is_zero() {
        let mut lists = LISTS.lock();
        let lists = lists.get_or_insert_default();
        lists.entry(list).or_default();
        LIVE.store(lists.len(), Release);
    }
}

/// `list` records a draw or dispatch.
#[inline]
pub(super) fn work(list: This, compute: bool) {
    let (of, now) = BOUND.get();
    if of != list as usize {
        return;
    }
    let Some(program) = now[usize::from(compute)] else { return };
    let mut roots = SmallVec::new();
    super::roots::parameters_into(list, compute, &mut roots);
    if let Some(work) = LISTS.lock().as_mut().and_then(|l| l.get_mut(&of))
        && work.len() < DRAWS
    {
        work.push(Work { program, roots });
    }
}

/// The list was reset.
#[inline]
pub(super) fn forget(list: This) {
    if BOUND.get().0 == list as usize {
        BOUND.set((0, [None; 2]));
    }
    if LIVE.load(Acquire) != 0
        && let Some(lists) = LISTS.lock().as_mut()
    {
        lists.remove(&(list as usize));
        LIVE.store(lists.len(), Release);
    }
}

/// A texture a bake may read.
struct Source {
    slot: u64,
    words: [u32; 3],
    program: &'static str,
    /// It had an image when the submission went on.
    shown: bool,
    at: u64,
    hash: Option<u64>,
}

/// The title memory of the texture that the record `words` views for reading; `None` for a buffer, a UAV or no view.
fn texture_of(words: [u32; 3]) -> Option<u64> {
    // Pinned: the title may release a resource while this thread looks.
    let (view, _, held) = crate::descriptor::live::pinned_view_of_record(words)?;
    match view {
        View::Placed(false, res, view) if res[0] != 1 => Some(u64::from(view[10]) | (u64::from(view[11]) << 32)),
        View::Shader(..) => held?.texture_memory().map(|(at, _)| at as u64),
        _ => None,
    }
}

fn read_words(at: u64, bytes: usize) -> Vec<u32> {
    let mut buf = vec![0u8; bytes & !3];
    if at < 0x10000 || !crate::host_os::read_own_memory(at, &mut buf) {
        return Vec::new();
    }
    buf.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

/// The slots of `numbers` that name a heap record, each once.
fn named_slots(numbers: &[u32], (start, count, step): (u64, u32, u64)) -> Vec<u64> {
    let mut out: Vec<u64> = numbers.iter().filter(|&&n| n >= FIRST_INDEX && n < count).map(|&n| start + u64::from(n) * step).collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn sources_of(works: &[Work]) -> Vec<Source> {
    let heap = super::heap_roots::geometry();
    let mut out: Vec<Source> = Vec::new();
    let mut read: Vec<u64> = Vec::new();
    for w in works {
        for &(_, table) in &w.roots {
            for (i, r) in read_words(table, (SLOTS * 32) as usize).chunks_exact(8).enumerate() {
                if r[0] != VIEW_TAG {
                    continue;
                }
                let slot = table + i as u64 * 32;
                add(&mut out, slot, [r[0], r[1], r[2]], w.program);
                let (Some(heap), Some((at, len))) = (heap, super::heap_roots::heap_stamp::buffer_range(slot)) else { continue };
                if read.contains(&at) {
                    continue;
                }
                read.push(at);
                for slot in named_slots(&read_words(at, (len as usize).min(BYTES)), heap) {
                    let r = read_words(slot, 12);
                    if let [VIEW_TAG, i, g] = r[..] {
                        add(&mut out, slot, [VIEW_TAG, i, g], w.program);
                    }
                }
            }
        }
    }
    out
}

fn add(out: &mut Vec<Source>, slot: u64, words: [u32; 3], program: &'static str) {
    if out.len() < SOURCES
        && !out.iter().any(|s| s.slot == slot)
        && let Some(at) = texture_of(words)
    {
        out.push(Source { slot, words, program, shown: false, at, hash: None });
    }
}

/// The record at `slot` and the texture word its stamp left.
fn look(slot: u64) -> Option<([u32; 3], u32)> {
    let r = read_words(slot, 32);
    (r.len() == 8).then(|| ([r[0], r[1], r[2]], r[6]))
}

/// A hash of four pieces of 4 KiB from the first 64 KiB: enough to see a texture that arrives late.
fn memory_hash(at: u64) -> Option<u64> {
    let mut buf = [0u8; 16 << 10];
    for (i, piece) in buf.chunks_exact_mut(4 << 10).enumerate() {
        // A small texture may end before the later pieces.
        if at < 0x10000 || (!crate::host_os::read_own_memory(at + (i as u64) * (16 << 10), piece) && i == 0) {
            return None;
        }
    }
    Some(xxhash_rust::xxh3::xxh3_64(&buf))
}

/// Waits until `ready` or `deadline`.
fn until(deadline: Instant, mut ready: impl FnMut() -> bool) -> bool {
    loop {
        if ready() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(POLL);
    }
}

/// Before the streams of `lists` are made ready for their submission, on the title's submitting thread.
pub(crate) fn before_submit(lists: &[This]) {
    if LIVE.load(Acquire) == 0 {
        return;
    }
    let works: Vec<Work> = {
        let held = LISTS.lock();
        let Some(held) = held.as_ref() else { return };
        let mine: Vec<&Vec<Work>> = lists.iter().filter_map(|l| held.get(&(*l as usize))).collect();
        if mine.is_empty() {
            return;
        }
        mine.into_iter().flatten().cloned().collect()
    };
    tally::submissions.fetch_add(1, Relaxed);
    let _span = crate::critspan::WAIT_BAKE.span();
    let began = Instant::now();
    let spent = Duration::from_micros(tally::expired_us.load(Relaxed)) >= BUDGET;
    let deadline = if spent { began } else { began + limit() };
    let mark = super::heap_roots::settle::mark();
    let stamped = until(deadline, || mark.settled());
    let mut sources = sources_of(&works);
    let slots: Vec<u64> = if sources.is_empty() { super::tex_lazy::first::all() } else { sources.iter().map(|s| s.slot).collect() };
    let owed = super::tex_lazy::first::first(&slots);
    let made = owed == 0 || until(deadline, || super::tex_lazy::first::left(&slots) == 0);
    let makers = crate::target::prep::makers();
    let uploaded = makers.is_empty() || until(deadline, || !crate::target::prep::still_making(&makers));
    let us = began.elapsed().as_micros() as u64;
    let ok = stamped && made && uploaded;
    if us >= 100 {
        tally::waited.fetch_add(1, Relaxed);
        tally::wait_us.fetch_add(us, Relaxed);
        tally::longest_us.fetch_max(us, Relaxed);
    }
    if !ok {
        tally::expired.fetch_add(1, Relaxed);
        tally::expired_us.fetch_add(us, Relaxed);
    }
    for s in &mut sources {
        s.shown = look(s.slot).is_some_and(|(words, tex)| words == s.words && tex != 0);
        s.hash = memory_hash(s.at);
    }
    let stand_ins = sources.iter().filter(|s| !s.shown).count();
    tally::sources.fetch_add(sources.len() as u64, Relaxed);
    tally::stand_in.fetch_add(stand_ins as u64, Relaxed);
    let n = tally::submissions.load(Relaxed);
    if n <= LOGGED || !ok || n.is_power_of_two() {
        let mut programs: Vec<&str> = works.iter().map(|w| w.program).collect();
        programs.dedup();
        tracing::info!(
            n, frame = crate::frame::current(), ?programs, sources = sources.len(), stand_ins, owed, makers = makers.len(), us, stamped, made,
            uploaded, "a bake is submitted"
        );
    }
    check_later(sources);
}

type Check = (Instant, u64, Vec<Source>);
static LATE: Mutex<Vec<Check>> = Mutex::new(Vec::new());

fn check_later(sources: Vec<Source>) {
    if sources.is_empty() {
        return;
    }
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("bake-check".into()).spawn(|| {
            crate::host_os::lowest_priority();
            loop {
                std::thread::sleep(Duration::from_millis(250));
                let due: Vec<Check> = {
                    let mut late = LATE.lock();
                    let (due, rest) = std::mem::take(&mut *late).into_iter().partition(|c| c.0.elapsed() >= LATER);
                    *late = rest;
                    due
                };
                due.iter().for_each(|(_, frame, sources)| sources.iter().for_each(|s| check(s, *frame)));
            }
        });
    });
    let mut late = LATE.lock();
    if late.len() < CHECKS {
        late.push((Instant::now(), crate::frame::current(), sources));
    }
}

/// What became of a source: `(late, rewritten)`. Nothing if the slot names another view by now.
fn verdict(s: &Source, now: Option<([u32; 3], u32)>, hash: Option<u64>) -> (bool, bool) {
    let Some((_, tex)) = now.filter(|n| n.0 == s.words) else { return (false, false) };
    (!s.shown && tex != 0, matches!((s.hash, hash), (Some(a), Some(b)) if a != b))
}

fn check(s: &Source, frame: u64) {
    tally::checked.fetch_add(1, Relaxed);
    let (late, rewritten) = verdict(s, look(s.slot), memory_hash(s.at));
    for (is, count, what) in [
        (late, &tally::source_late, "a bake read a stand-in: its source had no image yet"),
        (rewritten, &tally::source_rewritten, "the memory of a bake's source changed after the bake"),
    ] {
        if is && count.fetch_add(1, Relaxed) < LOGGED {
            let (slot, at) = (s.slot, s.at);
            tracing::warn!(program = s.program, frame, slot = format_args!("{slot:#x}"), memory = format_args!("{at:#x}"), "{what}");
        }
    }
}

#[cfg(test)]
#[path = "bake_tests.rs"]
mod tests;
