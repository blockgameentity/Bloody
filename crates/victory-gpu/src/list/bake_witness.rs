//! What the textures a bake made hold, read back from the card: always on, `VICTORY_BAKE_WITNESS=0` = off (runtime, no warm).
//!
//! w405: a ped's face is black for seconds, twice, and right in between; no draw was lost. The bake drew nothing, the copy went elsewhere, or
//! something else is shown. The log tells which:
//!
//! - `what="target"`: the level of the render target a `CS_Compress*` read. Zero or flat = the bake itself; look at the `source` lines and `bake.source_old`;
//! - `what="source"`: a texture the bake may have read is zero on the card;
//! - `what="copy"`: a level of the compressed texture right behind the copy. Zero with a good target = the compressor or the copy;
//! - `what="later"`: every level again 1, 5 and 20 s later. Zero with a good copy = overwritten; a level never copied is zero here only;
//! - `holds a picture`, `hash=`: the content of the middle of level 0, the same in two runs if they baked the same map;
//! - `a copy holds none of its target's picture`: with `VICTORY_TEX_PREP_SMOOTH=1`, see `pair`;
//! - `another image shows it`, `its image is retired`, `filled from memory that a baked texture covers`: replaced, by whom, when.
//!
//! A read is a few KiB at most (the middle 64x64 texels of a level, or 16x16 texels spread over a target) into a ring made once, looked at
//! [`AFTER`] later by a thread of its own; nothing waits for the card. Only submissions with a bake, and one look at a clock for the others.
//! Counters `bake_witness.*`; `zero`, `replaced` and `covered` must be 0.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use victory_vulkan::copy_memory::{ImageToBuffer, Staging, grid_stride};
use victory_vulkan::stream::{Command, Stream, handles};

use super::This;
use crate::target::freshen::{Shown, shown};

const AFTER: Duration = Duration::from_secs(3);
/// When a baked texture is read again.
const LOOKS: [Duration; 3] = [Duration::from_secs(1), Duration::from_secs(5), Duration::from_secs(20)];
const PIECE: usize = 4096;
const PIECES: usize = 1024;
/// Textures read again in one submission, textures watched, lines a kind, lines per `(what, key)`.
const AT_ONCE: usize = 4;
const WATCHED: usize = 512;
const LINES: u64 = 300;
const LINES_PER_KEY: u32 = 12;
const UNREAD: u8 = 0xA5;

macro_rules! tallies {
    ($($name:ident),*) => {
        #[allow(non_upper_case_globals)]
        pub(super) mod tally { $(pub(super) static $name: super::AtomicU64 = super::AtomicU64::new(0);)* }
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("bake_witness.", stringify!($name)).to_owned(), tally::$name.load(Relaxed)));)*
        }
    };
}
// textures: watched. reads: looked at. zero, flat: of an unexpected copy or later look (not flat-source pairs or 1-block tails).
// source_zero: of a source. unread: the copy never ran. full: no room for a read.
// first_empty, lower_empty: non-flat-source copies of level 0 / lower level >= 16 blocks holding nothing.
// replaced: the baked resource's own image changed or vanished. mem_other: a different placed image sits at its memory address.
tallies!(textures, reads, zero, flat, source_zero, unread, full, replaced, mem_other, retired, covered, first_empty, lower_empty);

mod pair;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BAKE_WITNESS").is_none_or(|v| v != "0");
        if on {
            crate::counters::register_provider(fields);
            crate::counters::register_provider(pair::fields);
        }
        on
    })
}

/// A compressed texture a bake was copied into.
struct Baked {
    key: usize,
    memory: (u64, u64),
    image: u64,
    program: &'static str,
    frame: u64,
    copied: Instant,
    looks: usize,
    /// Levels copied into.
    levels: u32,
}

static BAKED: Mutex<Vec<Baked>> = Mutex::new(Vec::new());
static COUNT: AtomicUsize = AtomicUsize::new(0);
/// When [`later`] has something to do, ms of [`clock`].
static NEXT: AtomicU64 = AtomicU64::new(u64::MAX);
/// Sources to read behind the submission being made.
static SOURCES: Mutex<(Vec<(usize, &'static str)>, Option<FxHashSet<(usize, u64)>>)> = Mutex::new((Vec::new(), None));

fn clock() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

struct Read {
    piece: usize,
    len: usize,
    block: usize,
    what: &'static str,
    program: &'static str,
    key: usize,
    level: u32,
    shown: Shown,
    frame: u64,
    at: Instant,
    /// The read group it is compared with ([`pair`]), 0 = none, and how many `BESIDE` targets share it.
    pair: u64,
    pair_total: u8,
}

struct Ring {
    staging: Staging,
    base: usize,
    free: Vec<usize>,
    reads: Vec<Read>,
}

static RING: Mutex<Option<Option<Ring>>> = Mutex::new(None);

impl Ring {
    fn new() -> Option<Ring> {
        let staging = Staging::new(crate::record::shared()?.device(), (PIECE * PIECES) as u64).ok()?;
        let base = staging.zeroed()?.as_ptr() as usize;
        std::thread::Builder::new().name("bake-witness".into()).spawn(|| {
            crate::host_os::lowest_priority();
            loop {
                std::thread::sleep(Duration::from_millis(500));
                look();
            }
        }).ok()?;
        Some(Ring { staging, base, free: (0..PIECES).collect(), reads: Vec::new() })
    }

    fn piece(&mut self, i: usize) -> &mut [u8] {
        // SAFETY: the mapping lives as long as `staging` and holds `PIECES` pieces. A piece is touched before its copy is recorded and
        // `AFTER` later; a copy still running then would spoil a line of the log, no memory of anyone.
        unsafe { std::slice::from_raw_parts_mut((self.base + i * PIECE) as *mut u8, PIECE) }
    }
}

/// The part of level `level` of `s` that is read (inside `rect = (x, y, w, h)` when given): the command's rectangle `(offset, extent, grid)`,
/// its bytes and those of a block.
#[cfg(test)]
fn part(s: &Shown, level: u32) -> Option<((u32, u32), (u32, u32), (u32, u32), usize, usize)> {
    part_in(s, level, None)
}

fn part_in(s: &Shown, level: u32, rect: Option<(u32, u32, u32, u32)>) -> Option<((u32, u32), (u32, u32), (u32, u32), usize, usize)> {
    let format = handles::format(s.format);
    if victory_vulkan::format::aspect(format) != ash::vk::ImageAspectFlags::COLOR || level >= s.mips {
        return None;
    }
    let (bx, by, bytes) = victory_vulkan::footprint::block_size(format)?;
    let (bx, by) = (bx as u32, by as u32);
    let (w, h) = ((s.size.0 >> level).max(1), (s.size.1 >> level).max(1));
    if rect.is_none() && (bx, by) == (1, 1) && w >= 16 && h >= 16 {
        let stride = grid_stride(format) as usize;
        return Some(((0, 0), (w, h), (16, 16), 256 * stride, stride)).filter(|p| p.3 <= PIECE);
    }
    let (rx, ry, rw, rh) = rect.map_or((0, 0, w, h), |(x, y, rw, rh)| {
        let x = x.min(w.saturating_sub(1));
        let y = y.min(h.saturating_sub(1));
        (x, y, rw.max(1).min(w - x), rh.max(1).min(h - y))
    });
    let most = if (bx, by) == (1, 1) { 16 } else { 64 };
    let (ew, eh) = (rw.min(most), rh.min(most));
    let at = |origin: u32, span: u32, part: u32, block: u32| (origin + (span - part) / 2) / block * block;
    let len = ew.div_ceil(bx) as usize * eh.div_ceil(by) as usize * bytes as usize;
    Some(((at(rx, rw, ew, bx), at(ry, rh, eh, by)), (ew, eh), (0, 0), len, bytes as usize)).filter(|p| p.3 <= PIECE)
}

/// Reads level `level` of the image `s` of `key` (inside `rect` when given) at the end of `stream` as it is now.
fn read(stream: &mut Stream, key: usize, s: Shown, level: u32, rect: Option<(u32, u32, u32, u32)>, what: &'static str, program: &'static str) {
    let mut ring = RING.lock();
    let Some(ring) = ring.get_or_insert_with(Ring::new).as_mut() else { return };
    push_read(ring, stream, key, s, level, rect, what, program, (0, 0));
}

#[allow(clippy::too_many_arguments)]
fn push_read(
    ring: &mut Ring,
    stream: &mut Stream,
    key: usize,
    s: Shown,
    level: u32,
    rect: Option<(u32, u32, u32, u32)>,
    what: &'static str,
    program: &'static str,
    (pair, pair_total): (u64, u8),
) -> bool {
    let Some((offset, extent, grid, len, block)) = part_in(&s, level, rect) else { return false };
    let Some(piece) = ring.free.pop() else {
        tally::full.fetch_add(1, Relaxed);
        return false;
    };
    ring.piece(piece).fill(UNREAD);
    let copy = ImageToBuffer::rect(handles::image(s.image), handles::format(s.format), extent, ring.staging.buffer(), (piece * PIECE) as u64)
        .sub(level, 0)
        .at(offset.0, offset.1)
        .grid(grid.0, grid.1);
    stream.push(Command::CopyImageToBuffer(copy));
    ring.reads.push(Read { piece, len, block, what, program, key, level, shown: s, frame: crate::frame::current(), at: Instant::now(), pair, pair_total });
    true
}

/// Decides whether the ring has enough free slots to allocate a copy + `target_count` reads atomically.
fn can_pair_group(free_len: usize, target_count: usize) -> bool {
    target_count > 0 && free_len >= 1 + target_count
}

#[cfg(test)]
fn can_pair_slots(free_len: usize, has_source: bool) -> bool {
    can_pair_group(free_len, usize::from(has_source))
}

/// Queues the `copy` read and, when `sources` is non-empty and enough ring pieces are free,
/// its paired `BESIDE` target reads under one ring lock so a group is never orphaned.
#[allow(clippy::too_many_arguments)]
fn read_copy_and_beside(
    stream: &mut Stream,
    key: usize,
    s: Shown,
    level: u32,
    rect: (u32, u32, u32, u32),
    program: &'static str,
    sources: &[(usize, Shown, u32)],
) -> bool {
    let mut ring = RING.lock();
    let Some(ring) = ring.get_or_insert_with(Ring::new).as_mut() else { return false };
    let pairing = can_pair_group(ring.free.len(), sources.len());
    let group = if pairing { (pair::next(), sources.len() as u8) } else { (0, 0) };
    let copy_queued = push_read(ring, stream, key, s, level, Some(rect), "copy", program, group);
    if copy_queued && pairing {
        for &(target, t, at) in sources {
            push_read(ring, stream, target, t, at, Some(rect), pair::BESIDE, program, group);
        }
    }
    copy_queued
}

/// The mip level of `t` whose dimensions match the copied rectangle (or `size` when empty).
/// Returns `None` for unrelated textures (such as a 2x2 helper UAV in the same root table).
fn target_level(t: &Shown, size: (u32, u32), rect: (u32, u32, u32, u32)) -> Option<u32> {
    let want = if rect.2 > 0 && rect.3 > 0 { (rect.2, rect.3) } else { size };
    (0..t.mips).find(|&l| ((t.size.0 >> l).max(1), (t.size.1 >> l).max(1)) == want)
}

/// Whether a `later` read repeats the same non-picture verdict already recorded for that exact
/// `(key, image, level)` at `copy` time (as opposed to regressing from `Picture` or degrading
/// from `Flat` to `Zero`).
fn later_is_repeat(prior_copy: Option<Held>, now: Held) -> bool {
    matches!((prior_copy, now), (Some(Held::Zero), Held::Zero) | (Some(Held::Flat), Held::Flat))
}

/// The mip levels of a texture with `mips` total that were actually copied according to `mask`.
fn copied_levels(mips: u32, mask: u32) -> impl Iterator<Item = u32> {
    (0..mips.min(32)).filter(move |&l| (mask & (1 << l)) != 0)
}

static SEEN_COPY: Mutex<Option<FxHashMap<(usize, u64, u32), Held>>> = Mutex::new(None);

/// A copy into rectangle `rect = (x, y, w, h)` of level `level` of texture `to` (memory `memory`) was just recorded into `list`.
pub(super) fn copied(list: This, to: This, memory: (u64, u64), from: This, level: u32, rect: (u32, u32, u32, u32)) {
    if !on() || (COUNT.load(Relaxed) == 0 && !super::bake::is_one(list)) {
        return;
    }
    let (key, from) = (to as usize, from as usize);
    let Some(s) = shown(key) else { return };
    let block = victory_vulkan::footprint::block_size(handles::format(s.format));
    if block.is_none_or(|b| (b.0, b.1) == (1, 1)) {
        return;
    }
    let with_tables = level == 0 || (level == 1 && (rect.0, rect.1) == (0, 0));
    let (matched_program, mut targets) = super::bake::compressed_for(list, s.format, with_tables);
    let mut seen_targets = FxHashSet::default();
    targets.retain(|&t| seen_targets.insert(t));
    let last_program = matched_program.is_none().then(|| super::bake::last(list).map(|(p, _)| p)).flatten();
    let is_tracked = matched_program.is_none() && last_program.is_none() && BAKED.lock().iter().any(|b| b.key == from || b.key == key);
    let Some((program, targets)) = pair::resolve_attribution(s.format, matched_program, last_program, is_tracked, targets, shown) else {
        return;
    };
    let Some(mut recorded) = super::vulkan(list) else { return };
    let stream = recorded.stream_mut();
    let sources = pair::sources(level, rect, s.size, targets.iter().copied());
    let copy_queued = read_copy_and_beside(stream, key, s, level, rect, program, &sources);
    if level == 0 {
        for (target, t) in targets {
            if let Some(at) = target_level(&t, s.size, rect) {
                read(stream, target, t, at, None, "target", program);
            }
        }
    }
    drop(recorded);
    let now = Instant::now();
    let mut baked = BAKED.lock();
    // Only monitor levels in `later` that actually got a `copy` baseline queued;
    // otherwise ring-full drops produce un-deduplicated false `later` warnings.
    let bit = if copy_queued && level < 32 { 1u32 << level } else { 0 };
    if let Some(b) = baked.iter_mut().find(|b| b.key == key) {
        let again = b.looks != 0 || b.image != s.image;
        (b.image, b.memory, b.program, b.copied, b.looks) = (s.image, memory, program, now, 0);
        b.levels = if again { bit } else { b.levels | bit };
        if again {
            b.frame = crate::frame::current();
        }
    } else if baked.len() < WATCHED {
        let frame = crate::frame::current();
        baked.push(Baked { key, memory, image: s.image, program, frame, copied: now, looks: 0, levels: bit });
        COUNT.store(baked.len(), Release);
        if tally::textures.fetch_add(1, Relaxed) < LINES {
            tracing::info!(
                key = format_args!("{key:#x}"), memory = format_args!("{:#x}..{:#x}", memory.0, memory.1), frame, program, image = ?s,
                from = format_args!("{from:#x}"), "a baked texture"
            );
        }
    }
    NEXT.fetch_min(clock() + LOOKS[0].as_millis() as u64, Relaxed);
}

/// The textures the bake about to be submitted may read.
pub(super) fn sources(keys: impl Iterator<Item = (usize, &'static str)>) {
    if on() {
        SOURCES.lock().0.extend(keys);
    }
}

/// On every submission's streams, after their passes are recorded: the sources of its bake, and the baked textures that are due.
pub(crate) fn later(streams: &mut [Stream]) {
    if !on() {
        return;
    }
    let due = NEXT.load(Relaxed) <= clock();
    let Some(stream) = streams.last_mut() else { return };
    if let Some(mut held) = SOURCES.try_lock()
        && !held.0.is_empty()
    {
        let keys = std::mem::take(&mut held.0);
        let seen = held.1.get_or_insert_default();
        let new: Vec<_> = keys.into_iter().filter_map(|(k, p)| shown(k).map(|s| (k, p, s))).filter(|(k, _, s)| seen.insert((*k, s.image))).collect();
        drop(held);
        new.into_iter().for_each(|(k, p, s)| read(stream, k, s, 0, None, "source", p));
    }
    if !due {
        return;
    }
    let mut ready = Vec::new();
    let mut next = u64::MAX;
    for b in BAKED.lock().iter_mut() {
        let Some(at) = LOOKS.get(b.looks) else { continue };
        let left = at.saturating_sub(b.copied.elapsed());
        if left.is_zero() && ready.len() < AT_ONCE {
            b.looks += 1;
            ready.push((b.key, b.memory.0 as usize, b.image, b.program, b.frame, b.levels));
        }
        if let Some(at) = LOOKS.get(b.looks) {
            next = next.min(clock() + at.saturating_sub(b.copied.elapsed()).as_millis() as u64);
        }
    }
    NEXT.store(next, Relaxed);
    for (key, at, image, program, baked, levels) in ready {
        let now = shown(key);
        let of_memory = (at != key).then(|| shown(at)).flatten();
        match classify_later(image, now, of_memory) {
            LaterState::Same => {}
            LaterState::Replaced => {
                if tally::replaced.fetch_add(1, Relaxed) < LINES {
                    tracing::warn!(
                        key = format_args!("{key:#x}"), memory = format_args!("{at:#x}"), baked, frame = crate::frame::current(), program,
                        was = format_args!("{image:#x}"), ?now, ?of_memory, "a baked texture: another image shows it"
                    );
                }
            }
            LaterState::MemOther { same_shape } => {
                if tally::mem_other.fetch_add(1, Relaxed) < LINES {
                    tracing::warn!(
                        key = format_args!("{key:#x}"), memory = format_args!("{at:#x}"), baked, frame = crate::frame::current(), program,
                        was = format_args!("{image:#x}"), same_shape, ?now, ?of_memory, "a baked texture: another image sits at its memory"
                    );
                }
            }
        }
        let Some(s) = now else { continue };
        tracing::debug!(key = format_args!("{key:#x}"), levels = format_args!("{levels:#b}"), ?s, "a baked texture is read again");
        copied_levels(s.mips, levels).for_each(|level| read(stream, key, s, level, None, "later", program));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaterState {
    Same,
    Replaced,
    MemOther { same_shape: bool },
}

fn classify_later(image: u64, now: Option<Shown>, of_memory: Option<Shown>) -> LaterState {
    let Some(now) = now.filter(|s| s.image == image) else {
        return LaterState::Replaced;
    };
    match of_memory.filter(|s| s.image != image) {
        Some(other) => LaterState::MemOther { same_shape: other.format == now.format && other.size == now.size },
        None => LaterState::Same,
    }
}

/// The image of `key` is being retired.
#[inline]
pub(crate) fn retiring(key: usize) {
    if COUNT.load(Acquire) == 0 {
        return;
    }
    let Some((image, baked)) = BAKED.lock().iter().find(|b| b.key == key).map(|b| (b.image, b.frame)) else { return };
    if tally::retired.fetch_add(1, Relaxed) < 32 {
        tracing::warn!(
            key = format_args!("{key:#x}"), image = format_args!("{image:#x}"), baked, frame = crate::frame::current(),
            by = %std::backtrace::Backtrace::force_capture(), "a baked texture: its image is retired"
        );
    }
}

fn retain_seen_copy(seen: &mut FxHashMap<(usize, u64, u32), Held>, key: usize, in_flight: &FxHashSet<u64>) {
    seen.retain(|&(k, img, _), _| k != key || in_flight.contains(&img));
}

/// The title released resource `key`.
pub(crate) fn released(key: usize) {
    if COUNT.load(Acquire) != 0 {
        let mut baked = BAKED.lock();
        baked.retain(|b| b.key != key);
        COUNT.store(baked.len(), Release);
    }
    // Keep copy baselines while `later` reads for that `(key, image)` are still in flight
    // so pooled resource reuse cannot trigger false-positive `later` Zero/Flat warnings.
    let has_seen = SEEN_COPY.lock().as_ref().is_some_and(|m| !m.is_empty());
    if !has_seen {
        return;
    }
    let in_flight: FxHashSet<u64> = RING
        .lock()
        .as_ref()
        .and_then(|o| o.as_ref())
        .map(|ring| ring.reads.iter().filter(|r| r.key == key).map(|r| r.shown.image).collect())
        .unwrap_or_default();
    if let Some(seen) = SEEN_COPY.lock().as_mut() {
        retain_seen_copy(seen, key, &in_flight);
    }
    pair::retain_flat_level0(key, &in_flight);
}

/// The image of `key` is about to be filled from title memory `start..end`.
#[inline]
pub(crate) fn filling(key: usize, start: u64, end: u64, desc: &crate::resource::ResourceDesc) {
    if COUNT.load(Acquire) == 0 {
        return;
    }
    let over = covered(&BAKED.lock(), start, end);
    let Some((baked, memory, frame)) = over else { return };
    if tally::covered.fetch_add(1, Relaxed) < LINES {
        tracing::warn!(
            key = format_args!("{key:#x}"), memory = format_args!("{start:#x}..{end:#x}"), frame = crate::frame::current(), desc = ?desc,
            baked = format_args!("{baked:#x}"), its_memory = format_args!("{:#x}..{:#x}", memory.0, memory.1), its_frame = frame,
            "an image is filled from memory that a baked texture covers: the bake is not there"
        );
    }
}

fn covered(baked: &[Baked], start: u64, end: u64) -> Option<(usize, (u64, u64), u64)> {
    baked.iter().find(|b| b.memory.0 < end && start < b.memory.1).map(|b| (b.key, b.memory, b.frame))
}

/// What a read brought.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Unread,
    Zero,
    /// Sixteen blocks and more, 99 of 100 the same.
    Flat,
    Picture,
}

fn judge(bytes: &[u8], block: usize) -> (Held, Vec<u8>) {
    let mut blocks: Vec<&[u8]> = bytes.chunks_exact(block).collect();
    let n = blocks.len();
    blocks.sort_unstable();
    let common = blocks.chunk_by(|a, b| a == b).max_by_key(|c| c.len()).map_or((0, &[][..]), |c| (c.len(), c[0]));
    let held = if bytes.iter().all(|&b| b == UNREAD) {
        Held::Unread
    } else if bytes.iter().all(|&b| b == 0) {
        Held::Zero
    } else if n >= 16 && common.0 * 100 >= n * 99 {
        Held::Flat
    } else {
        Held::Picture
    };
    (held, common.1.to_vec())
}

/// Judges the reads whose copy is over.
fn look() {
    let mut out = Vec::new();
    {
        let mut ring = RING.lock();
        let Some(Some(ring)) = ring.as_mut() else { return };
        let (due, rest) = std::mem::take(&mut ring.reads).into_iter().partition::<Vec<_>, _>(|r| r.at.elapsed() >= AFTER);
        ring.reads = rest;
        for r in due {
            let bytes = &ring.piece(r.piece)[..r.len];
            let verdict = (judge(bytes, r.block), xxhash_rust::xxh3::xxh3_64(bytes));
            ring.free.push(r.piece);
            out.push((r, verdict));
        }
    }
    // Only wait for a `copy` read until all of its `BESIDE` targets finish so flat-source pairs
    // never emit false warnings before their matching target verdict arrives.
    for (r, ((held, common), hash)) in out {
        tally::reads.fetch_add(1, Relaxed);
        let (r, held, common, hash, verdict) = if r.pair != 0 {
            let Some(res) = pair::submit(r, held, common, hash) else { continue };
            (res.read, res.held, res.common, res.hash, Some(res.verdict))
        } else if r.what == pair::BESIDE {
            continue;
        } else {
            (r, held, common, hash, None)
        };
        let source = r.what == "source";
        if r.what == "copy" {
            let mut seen = SEEN_COPY.lock();
            let map = seen.get_or_insert_default();
            if map.len() >= 8192 { map.clear(); }
            map.insert((r.key, r.shown.image, r.level), held);
        }
        if pair::suppress_non_picture(&r, held, &common, verdict) {
            continue;
        }
        if r.what == "later" && matches!(held, Held::Zero | Held::Flat) {
            let prior = SEEN_COPY.lock().as_ref().and_then(|m| m.get(&(r.key, r.shown.image, r.level)).copied());
            if later_is_repeat(prior, held) {
                tracing::debug!(
                    what = r.what, ?held, key = format_args!("{:#x}", r.key), level = r.level, frame = r.frame, program = r.program,
                    "a baked texture stays as it was at copy time"
                );
                continue;
            }
        }
        if r.what == "copy" && (held == Held::Flat || held == Held::Zero && r.len >= 16 * r.block) {
            if r.level == 0 { &tally::first_empty } else { &tally::lower_empty }.fetch_add(1, Relaxed);
        }
        let (n, logged) = match held {
            Held::Unread => (&tally::unread, 0u8),
            Held::Zero if source => (&tally::source_zero, 1),
            Held::Zero => (&tally::zero, 2),
            Held::Flat if !source => (&tally::flat, 3),
            _ => {
                // One good line a texture and look (and target at any level, e.g. level 3 for 256 maps), to set the bad ones against.
                static GOOD: AtomicU64 = AtomicU64::new(0);
                if (r.level == 0 || r.what == "target") && !source && GOOD.fetch_add(1, Relaxed) < 2 * LINES {
                    let (format, size) = (r.shown.format, r.shown.size);
                    tracing::info!(
                        what = r.what, key = format_args!("{:#x}", r.key), level = r.level, frame = r.frame, program = r.program, format, ?size,
                        hash = format_args!("{hash:016x}"), "a baked texture holds a picture"
                    );
                }
                continue;
            }
        };
        n.fetch_add(1, Relaxed);
        static PER_KEY: Mutex<Option<FxHashMap<(&'static str, usize, u8), u32>>> = Mutex::new(None);
        static SHOWN: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
        let key_ok = {
            let mut map = PER_KEY.lock();
            allow_log(map.get_or_insert_default(), (r.what, r.key, held as u8), LINES_PER_KEY)
        };
        if key_ok && SHOWN[logged as usize].fetch_add(1, Relaxed) < LINES {
            tracing::warn!(
                what = r.what, ?held, key = format_args!("{:#x}", r.key), level = r.level, blocks = r.len / r.block.max(1), frame = r.frame, program = r.program, image = ?r.shown,
                common = format_args!("{common:02x?}"), "a baked texture holds no picture"
            );
        }
    }
}

fn allow_log(counts: &mut FxHashMap<(&'static str, usize, u8), u32>, entry: (&'static str, usize, u8), cap: u32) -> bool {
    let n = counts.entry(entry).or_insert(0);
    if *n >= cap {
        return false;
    }
    *n += 1;
    true
}

#[cfg(test)]
#[path = "bake_witness_tests.rs"]
mod tests;
