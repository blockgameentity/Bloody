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
//! Then a source whose image is older than its memory is made again at once (`bake_sources::refresh`): a marked image waits for its next bind,
//! and one read by heap index has none.
//!
//! **What tells.** `bake.source_old`: such sources; `bake.source_unreported`: those of them no write was reported for; `bake.capped`: bakes with
//! more candidates than are looked at. The first [`AGAIN`] sources are looked at again [`LATER`] after the submission. `bake.source_late`: it was a stand-in at the bake and is an
//! image now, so the bake was wrong. `bake.source_rewritten`: its memory changed after the bake. Both are logged with program and slot, both
//! must be 0. Sources are found by reading the views and constant buffers of the bake's root tables: an unrelated number there may name an
//! unrelated texture, so `rewritten` is a lead, not a proof. Counters `bake.*`.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::This;

#[path = "bake_late.rs"]
mod late;
#[path = "bake_sources.rs"]
mod sources;
use sources::read_words;

const DEFAULT_MS: u64 = 500;
const MOST_MS: u64 = 2_000;
/// Time all waits of a run may lose to sources that did not come.
const BUDGET: Duration = Duration::from_secs(8);
const SPIN: Duration = Duration::from_micros(32);
const POLL: Duration = Duration::from_micros(200);
const LATER: Duration = Duration::from_secs(2);
/// Draws kept a list, sources a submission (and those of them looked at again later), submissions waiting for their second look.
const DRAWS: usize = 64;
const SOURCES: usize = 2048;
const AGAIN: usize = 256;
const WITNESSED: usize = 24;
const CHECKS: usize = 256;
/// Slots of a root table and bytes of a buffer looked at. Matches `bake_late::TABLE`.
const SLOTS: u64 = 64;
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
tallies!(submissions, waited, wait_us, longest_us, expired, expired_us, sources, stand_in, source_late, source_rewritten, checked, source_old, source_unreported, capped);

/// One draw of a bake: its program and root tables.
#[derive(Clone)]
struct Work {
    program: &'static str,
    roots: SmallVec<[(u32, u64); 16]>,
    /// Its root constants.
    constants: Vec<u32>,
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
        work.push(Work { program, roots, constants: super::roots::constants_of(list, compute) });
    }
}

/// Whether `list` bound a bake since its reset.
pub(super) fn is_one(list: This) -> bool {
    LIVE.load(Acquire) != 0 && LISTS.lock().as_ref().is_some_and(|l| l.contains_key(&(list as usize)))
}

/// The last draw or dispatch of a bake in `list`, and how many there were.
pub(super) fn last(list: This) -> Option<(&'static str, usize)> {
    LISTS.lock().as_ref()?.get(&(list as usize)).and_then(|w| Some((w.last()?.program, w.len())))
}

/// The BC family name substring (`"BC1"`..=`"BC7"`) used by `CS_CompressBC*` shader names.
fn bc_family(format: i32) -> Option<&'static str> {
    use ash::vk::Format as F;
    match F::from_raw(format) {
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK => Some("BC1"),
        F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK => Some("BC2"),
        F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK => Some("BC3"),
        F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => Some("BC4"),
        F::BC5_UNORM_BLOCK | F::BC5_SNORM_BLOCK => Some("BC5"),
        F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK => Some("BC6"),
        F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => Some("BC7"),
        _ => None,
    }
}

fn pick_compress(works: &[Work], dst_format: i32) -> Option<&Work> {
    if let Some(tag) = bc_family(dst_format)
        && let Some(w) = works.iter().rfind(|w| w.program.contains("CS_Compress") && w.program.contains(tag))
    {
        return Some(w);
    }
    works.iter().rfind(|w| w.program.contains("CS_Compress"))
}

/// The `CS_Compress*` program matching `dst_format` (falling back to the latest `CS_Compress*`)
/// and, when `with_tables` is true, the texture keys from its root tables.
pub(super) fn compressed_for(list: This, dst_format: i32, with_tables: bool) -> (Option<&'static str>, Vec<usize>) {
    let work = LISTS.lock().as_ref().and_then(|l| pick_compress(l.get(&(list as usize))?, dst_format).cloned());
    match work {
        Some(w) => (Some(w.program), if with_tables { sources::in_tables(&w) } else { Vec::new() }),
        None => (None, Vec::new()),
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
    /// Its image's key, and whether that is its address.
    key: usize,
    placed: bool,
    words: [u32; 3],
    program: &'static str,
    /// It had an image when the submission went on.
    shown: bool,
    at: u64,
    /// Known byte span of the texture's memory (`target::copied::memory_span`), if any.
    len: Option<u64>,
    hash: Option<u64>,
}

/// The record at `slot` and the texture word its stamp left.
fn look(slot: u64) -> Option<([u32; 3], u32)> {
    let r = read_words(slot, 32);
    (r.len() == 8).then(|| ([r[0], r[1], r[2]], r[6]))
}

/// A hash of up to four pieces of 4 KiB from the first 64 KiB (bounded by `len` when known):
/// enough to see a texture that arrives late without reading into adjacent allocations.
fn memory_hash(at: u64, len: Option<u64>) -> Option<u64> {
    if at < 0x10000 {
        return None;
    }
    const PIECE: u64 = 4 << 10;
    const STRIDE: u64 = 16 << 10;
    let limit = len.map_or(STRIDE * 4, |n| n.min(STRIDE * 4));
    if limit == 0 {
        return None;
    }
    let mut buf = [0u8; 16 << 10];
    let mut any = false;
    for (i, piece) in buf.chunks_exact_mut(PIECE as usize).enumerate() {
        let off = (i as u64) * STRIDE;
        if off >= limit {
            break;
        }
        let take = (limit - off).min(PIECE) as usize;
        // A small texture may end before the later pieces.
        if !crate::host_os::read_own_memory(at + off, &mut piece[..take]) {
            if i == 0 {
                return None;
            }
            break;
        }
        any = true;
    }
    any.then(|| xxhash_rust::xxh3::xxh3_64(&buf))
}

static WAKE_GEN: AtomicU64 = AtomicU64::new(0);
static WAKE_LOCK: Mutex<()> = Mutex::new(());
static WAKE_CV: Condvar = Condvar::new();

/// Wakes any thread currently waiting inside [`until`] or [`wait_step`].
/// Leaf lock only: safe to call from any worker thread without lock-order risk.
pub(crate) fn wake() {
    WAKE_GEN.fetch_add(1, Release);
    let _guard = WAKE_LOCK.lock();
    WAKE_CV.notify_all();
}

/// Parks on `WAKE_CV` (`futex_wait` on Linux, never `hrtimer_nanosleep`) until [`wake`]
/// advances `WAKE_GEN`, `POLL` elapses, or `deadline` passes.
pub(super) fn wait_step(seen_gen: u64, deadline: Instant) {
    let now = Instant::now();
    if now >= deadline {
        return;
    }
    let step_end = (now + POLL).min(deadline);
    let mut guard = WAKE_LOCK.lock();
    if WAKE_GEN.load(Acquire) == seen_gen {
        WAKE_CV.wait_until(&mut guard, step_end);
    }
}

/// Waits until `ready` or `deadline`, spinning briefly before parking on `WAKE_CV`.
fn until(deadline: Instant, mut ready: impl FnMut() -> bool) -> bool {
    let mut seen_gen = WAKE_GEN.load(Acquire);
    if ready() {
        return true;
    }
    if Instant::now() >= deadline {
        return false;
    }
    let spin_until = (Instant::now() + SPIN).min(deadline);
    while Instant::now() < spin_until {
        std::hint::spin_loop();
        seen_gen = WAKE_GEN.load(Acquire);
        if ready() {
            return true;
        }
        std::thread::yield_now();
        seen_gen = WAKE_GEN.load(Acquire);
        if ready() {
            return true;
        }
    }
    loop {
        wait_step(seen_gen, deadline);
        seen_gen = WAKE_GEN.load(Acquire);
        if ready() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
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
    let t0 = Instant::now();
    let settled = until(deadline, || mark.settled());
    let settle_us = t0.elapsed().as_micros() as u64;
    let mut sources = sources::sources_of(&works);
    let t1 = Instant::now();
    let (late_stamped, late_waited) = late::wait(&works, sources.is_empty(), deadline);
    let late_us = t1.elapsed().as_micros() as u64;
    // Re-collect after waiting on late heap slots so newly stamped descriptors are included
    // in tex-make prioritization, refresh, stand-in settling, and witnessing.
    if late_waited {
        sources = sources::sources_of(&works);
    }
    let stamped = late_stamped && settled;
    let slots: Vec<u64> = if sources.is_empty() { super::tex_lazy::first::all() } else { sources.iter().map(|s| s.slot).collect() };
    let owed = super::tex_lazy::first::first(&slots);
    let t2 = Instant::now();
    let made = owed == 0 || until(deadline, || super::tex_lazy::first::left(&slots) == 0);
    let owed_us = t2.elapsed().as_micros() as u64;
    let makers = crate::target::prep::makers();
    let t3 = Instant::now();
    let uploaded = makers.is_empty() || until(deadline, || !crate::target::prep::still_making(&makers));
    let makers_us = t3.elapsed().as_micros() as u64;
    let t4 = Instant::now();
    let (old, refreshed_done) = sources::refresh(&mut sources, deadline);
    let refresh_us = t4.elapsed().as_micros() as u64;
    let t5 = Instant::now();
    let (restamped, settled_done) = sources::settle_stand_ins(&sources, deadline);
    let restamp_us = t5.elapsed().as_micros() as u64;
    let post_uploaded = if old != 0 || restamped != 0 {
        let post_makers = crate::target::prep::makers();
        post_makers.is_empty() || until(deadline, || !crate::target::prep::still_making(&post_makers))
    } else {
        true
    };
    let us = began.elapsed().as_micros() as u64;
    let made = made && refreshed_done && settled_done;
    let uploaded = uploaded && post_uploaded;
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
    if sources.len() >= SOURCES {
        tally::capped.fetch_add(1, Relaxed);
    }
    // Deduplicate memory hashing per (key, at) within a submission: multiple descriptor slots
    // frequently alias the same texture memory.
    let mut hashed: FxHashMap<(usize, u64), (Option<u64>, Option<u64>)> = FxHashMap::default();
    for (i, s) in sources.iter_mut().enumerate() {
        s.shown = look(s.slot).is_some_and(|(words, tex)| words == s.words && tex != 0);
        if i < AGAIN {
            let (len, hash) = *hashed.entry((s.key, s.at)).or_insert_with(|| {
                let len = crate::target::copied::memory_span(s.key)
                    .and_then(|(start, end)| (start == s.at).then(|| end.saturating_sub(start)));
                (len, memory_hash(s.at, len))
            });
            s.len = len;
            s.hash = hash;
        } else {
            s.len = None;
            s.hash = None;
        }
    }
    let stand_ins = sources.iter().filter(|s| !s.shown).count();
    tally::sources.fetch_add(sources.len() as u64, Relaxed);
    tally::stand_in.fetch_add(stand_ins as u64, Relaxed);
    let n = tally::submissions.load(Relaxed);
    if n <= LOGGED || !ok || old != 0 || restamped != 0 || n.is_power_of_two() {
        let mut programs: Vec<&str> = works.iter().map(|w| w.program).collect();
        programs.dedup();
        tracing::info!(
            n, frame = crate::frame::current(), ?programs, sources = sources.len(), stand_ins, old, restamped, owed, makers = makers.len(),
            us, settle_us, late_us, owed_us, makers_us, refresh_us, restamp_us, stamped, made,
            uploaded, "a bake is submitted"
        );
    }
    super::bake_witness::sources(sources.iter().take(WITNESSED).map(|s| (s.key, s.program)));
    sources.truncate(AGAIN);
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
                due.iter().for_each(|(_, frame, sources)| {
                    let mut seen_rewritten = rustc_hash::FxHashSet::default();
                    sources.iter().for_each(|s| check(s, *frame, &mut seen_rewritten));
                });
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

/// Per-`(kind, key)` warning cap so repeating dynamic pool textures cannot starve other leads
/// inside the global [`LOGGED`] budget.
pub(super) const LOGGED_PER_KEY: u32 = 4;

pub(super) fn allow_warn(counts: &mut FxHashMap<(u8, usize), u32>, kind: u8, key: usize, cap: u32) -> bool {
    let n = counts.entry((kind, key)).or_insert(0);
    if *n >= cap {
        return false;
    }
    *n += 1;
    true
}

fn check(s: &Source, frame: u64, seen_rewritten: &mut rustc_hash::FxHashSet<usize>) {
    tally::checked.fetch_add(1, Relaxed);
    let (late, rewritten) = verdict(s, look(s.slot), memory_hash(s.at, s.len));
    let rewritten = rewritten && seen_rewritten.insert(s.key);
    static PER_KEY: Mutex<Option<FxHashMap<(u8, usize), u32>>> = Mutex::new(None);
    for (kind, is, count, what) in [
        (0u8, late, &tally::source_late, "a bake read a stand-in: its source had no image yet"),
        (1u8, rewritten, &tally::source_rewritten, "the memory of a bake's source changed after the bake"),
    ] {
        if !is {
            continue;
        }
        let key_ok = allow_warn(PER_KEY.lock().get_or_insert_default(), kind, s.key, LOGGED_PER_KEY);
        if count.fetch_add(1, Relaxed) < LOGGED && key_ok {
            let (slot, at) = (s.slot, s.at);
            tracing::warn!(program = s.program, frame, slot = format_args!("{slot:#x}"), memory = format_args!("{at:#x}"), "{what}");
        }
    }
}

#[cfg(test)]
#[path = "bake_tests.rs"]
mod tests;
