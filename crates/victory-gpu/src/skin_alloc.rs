//! `VICTORY_SKIN_ALLOC=1` (off): where each ped skinning dispatch writes, read live at record time,
//! and every pair of output ranges that overlap.
//!
//! `ped_skinning_cs:CS_PedStandardSkinning_*` (and its siblings) take a job word from CBV `b7`
//! (root table 1 `+0x100`, position-only programs `+0x40`; record `+0x34`): bits 0-23 the output offset in 16-byte units,
//! bits 24-25 the output view (0: root table 0 `+0x300`, else `+0x320`), bits 28-30 the position
//! format; `+0x38` the vertex count. The output is a 32-byte header `{count, 0xdeadbeef, 0, 0}`,
//! then the positions (taken here at the lower bound `count * stride`, stride 12, 4 or 8 by the
//! format bits). The ped mesh programs read those ranges in the G-buffer pass.
//!
//! A frame capture can only show this after the fact (its memory is read at the present), so this
//! reads the title's own descriptors and constants when the dispatch is recorded. Log lines:
//! `skin alloc` (first 24); counters `skin_alloc.{dispatches,unread,unread_draws}`. The yes/no
//! answer is `crate::skin_order`'s `skin verdict` line.
//!
//! `VICTORY_SKIN_ALLOC=overlap` also searches the last 4096 ranges for one each new range meets
//! (`skin alloc overlap`, counters `skin_alloc.overlaps*`). It is off with `=1`: the search is the
//! one costly part, and an overlap is not evidence of a clobber (the title records the next frame's
//! skinning before this one's present).
//!
//! `VICTORY_SKIN_ALLOC_HASHES=<hash,...>` replaces the default program list.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashSet;

const DEFAULT_HASHES: &str = "043bea6cf0fba4c9,120d128596b86238,1d0180fc0ce5d640,26ca23b3f1490d6b,296a6bf9814a8d98,\
32763db3bd41f5f8,5fa5215d921cf7a9,8df13f178f238e11,a5dbc51c92c38f03,a6e9e407473e7d9f,\
a9cbd4978131938c,bd164a8e17a12647,d296ec86f929151f,d7641fedf77f4150,f4dabcf4e3d04083";

/// Ranges kept for the overlap test.
const KEEP: usize = 4096;

fn hashes() -> Option<&'static HashSet<String>> {
    static SET: OnceLock<Option<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| {
        if !std::env::var("VICTORY_SKIN_ALLOC").is_ok_and(|v| matches!(v.trim(), "1" | "overlap")) {
            return None;
        }
        crate::counters::register_provider(fields);
        crate::counters::register_provider(crate::skin_order::fields);
        let list = std::env::var("VICTORY_SKIN_ALLOC_HASHES").unwrap_or_else(|_| DEFAULT_HASHES.into());
        tracing::warn!("VICTORY_SKIN_ALLOC=1: ped skinning output ranges are read at every dispatch (diagnostics)");
        Some(parse_hashes(&list))
    })
    .as_ref()
}

static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static UNREAD: AtomicU64 = AtomicU64::new(0);
static UNREAD_DRAWS: AtomicU64 = AtomicU64::new(0);
static OVERLAPS: AtomicU64 = AtomicU64::new(0);
static SAME_FRAME: AtomicU64 = AtomicU64::new(0);
/// Same-frame overlaps of two different ranges (not the same job recorded twice).
static SAME_FRAME_OTHER: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, n) in [("dispatches", &DISPATCHES), ("unread", &UNREAD), ("unread_draws", &UNREAD_DRAWS), ("overlaps", &OVERLAPS), ("overlaps_same_frame", &SAME_FRAME), ("overlaps_same_frame_other", &SAME_FRAME_OTHER)] {
        out.push((format!("skin_alloc.{name}"), n.load(Relaxed)));
    }
}

/// The skinning program bound on each list (others are not kept).
static BOUND: Mutex<Option<HashMap<usize, (String, bool)>>> = Mutex::new(None);

struct Range {
    /// Title address of the allocation, 0 when the view names none.
    host: u64,
    /// Root tables 0 and 1 and the job record's address, for a reader who wants the inputs.
    inputs: [u64; 3],
    stride: u64,
    buffer: String,
    start: u64,
    end: u64,
    seq: u64,
    present: u64,
    list: usize,
    hash: [u8; 8],
    job: u32,
    count: u32,
}

static RANGES: Mutex<VecDeque<Range>> = Mutex::new(VecDeque::new());

fn overlaps_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SKIN_ALLOC").is_ok_and(|v| v.trim() == "overlap"))
}

/// A title present.
pub(crate) fn on_present() {
    if hashes().is_some() {
        PRESENTS.fetch_add(1, Relaxed);
        crate::skin_order::tick(UNREAD.load(Relaxed) + UNREAD_DRAWS.load(Relaxed));
    }
}

/// Lists whose bound compute program is a skinning kernel, for [`keep_ring_host`] (kept with every diagnostic off).
static RING_LISTS: RwLock<Option<FxHashSet<usize>>> = RwLock::new(None);
static RING_ANY: AtomicBool = AtomicBool::new(false);

fn ring_hashes() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| parse_hashes(&std::env::var("VICTORY_SKIN_ALLOC_HASHES").unwrap_or_else(|_| DEFAULT_HASHES.into())))
}

fn parse_hashes(list: &str) -> HashSet<String> {
    list.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect()
}

/// Moves with every change of [`RING_LISTS`].
static RING_EPOCH: AtomicU64 = AtomicU64::new(0);

fn note_ring_list(list: usize, skinning: bool) {
    if ring_bound(list) == skinning {
        return;
    }
    let mut lists = RING_LISTS.write();
    let lists = lists.get_or_insert_default();
    if skinning {
        lists.insert(list);
        RING_ANY.store(true, Release);
    } else {
        lists.remove(&list);
    }
    RING_EPOCH.fetch_add(1, Release);
}

/// Whether `list` has a skinning kernel bound. Asked on every bind and dispatch: a thread remembers its last answer.
fn ring_bound(list: usize) -> bool {
    thread_local!(static LAST: std::cell::Cell<(u64, usize, bool)> = const { std::cell::Cell::new((u64::MAX, 0, false)) });
    if !RING_ANY.load(Acquire) {
        return false;
    }
    let epoch = RING_EPOCH.load(Acquire);
    let (e, l, bound) = LAST.get();
    if e == epoch && l == list {
        return bound;
    }
    let bound = RING_LISTS.read().as_ref().is_some_and(|s| s.contains(&list));
    LAST.set((epoch, list, bound));
    bound
}

/// The two output views of a skinning dispatch, as the descriptor records name them, under one tile map generation.
type RingSeen = ([Option<[u32; 3]>; 2], u64);

/// The last few [`RingSeen`] of this thread that needed nothing done (the title alternates between a few rings).
#[derive(Clone, Copy)]
struct RingMemo {
    seen: [Option<RingSeen>; 4],
    next: usize,
    hits: u64,
}

/// Memo hits a thread collects before it adds them to the shared counter.
const HITS_BATCH: u64 = 256;

impl RingMemo {
    const fn new() -> Self {
        Self { seen: [None; 4], next: 0, hits: 0 }
    }

    fn hit(&mut self, key: RingSeen) -> bool {
        let hit = self.seen.contains(&Some(key));
        self.hits += u64::from(hit);
        hit
    }

    fn remember(&mut self, key: RingSeen) {
        self.seen[self.next % self.seen.len()] = Some(key);
        self.next = self.next.wrapping_add(1);
    }
}

/// A dispatch of `list` is being recorded: the buffers a skinning kernel writes take no tiles (`phys/vram_tiles_ring.rs`,
/// `VICTORY_SKIN_RING_HOST`). Called for each of the dispatch's write lists; a repeat costs the list's roots and two record reads.
pub(crate) fn keep_ring_host(list: usize) {
    use crate::phys::vram_tiles::written::ring;
    if !ring_bound(list) || !ring::active() {
        return;
    }
    let mut params = smallvec::SmallVec::new();
    crate::list::roots::parameters_into(list as crate::object::This, true, &mut params);
    let Some(table) = params.iter().find(|p| p.0 == 0).map(|p| p.1) else { return };
    // Both output views: the job word picks one per job.
    let records = [0x300, 0x320].map(|at| crate::descriptor::record_at(table + at));
    let generation = ring::generation();
    thread_local!(static MEMO: RefCell<RingMemo> = const { RefCell::new(RingMemo::new()) });
    let key = (records, generation);
    let hit = MEMO.with_borrow_mut(|m| {
        let hit = m.hit(key);
        if hit && m.hits >= HITS_BATCH {
            ring::memo_hits(std::mem::take(&mut m.hits));
        }
        hit
    });
    if hit {
        return;
    }
    let (mut demoted, mut noted) = (0, 0);
    for record in records.into_iter().flatten() {
        if let (Some(host), Some(len)) = crate::frame_dump::host_and_full(crate::descriptor::view_of_record(record)) {
            demoted += ring::note(host, len);
            noted += 1;
        }
    }
    if demoted != 0 {
        crate::list::roots::refresh_compute_roots(list as crate::object::This);
    } else if noted != 0 && generation & 1 == 0 && ring::generation() == generation {
        // Every view it names is kept and shows no tile: nothing to redo until the tile map moves.
        MEMO.with_borrow_mut(|m| m.remember(key));
    }
}

/// Whether `hash` is in the immutable skinning-ring hash set.
#[inline]
pub(crate) fn is_ring_hash(hash: &str) -> bool {
    ring_hashes().contains(hash)
}

/// A compute program was bound on `list` (`ready`: with a pipeline).
pub(crate) fn set_pipeline(list: usize, hash: &str, ready: bool) {
    if crate::phys::vram_tiles::written::ring::switch() {
        note_ring_list(list, ring_hashes().contains(hash));
    }
    let Some(set) = hashes() else { return };
    let mut bound = BOUND.lock();
    let map = bound.get_or_insert_with(HashMap::new);
    if set.contains(hash) {
        map.insert(list, (hash.to_owned(), ready));
    } else {
        map.remove(&list);
    }
}

/// [`set_pipeline`] with `is_ring` precomputed once in `bind_facts::Compute`.
pub(crate) fn set_pipeline_fast(list: usize, hash: &str, ready: bool, is_ring: bool) {
    if crate::phys::vram_tiles::written::ring::switch() {
        note_ring_list(list, is_ring);
    }
    let Some(set) = hashes() else { return };
    let mut bound = BOUND.lock();
    let map = bound.get_or_insert_with(HashMap::new);
    if set.contains(hash) {
        map.insert(list, (hash.to_owned(), ready));
    } else {
        map.remove(&list);
    }
}

fn words<const N: usize>(at: u64) -> Option<[u32; N]> {
    if at < 0x1_0000 || at >> 47 != 0 {
        return None;
    }
    let mut raw = vec![0u8; N * 4];
    if !crate::host_os::read_own_memory(at, &mut raw) {
        return None;
    }
    let mut out = [0u32; N];
    for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
        *o = u32::from_le_bytes(c.try_into().unwrap());
    }
    Some(out)
}

/// The buffer a UAV descriptor at `handle` names, as a key (ranges are compared within one), and
/// its byte offset into that buffer's resource.
fn output(handle: u64) -> Option<(String, u64)> {
    use crate::descriptor::View;
    match crate::descriptor::view(handle)? {
        View::Unordered(resource, _, desc) => {
            // D3D12_UNORDERED_ACCESS_VIEW_DESC: format, dimension, then the buffer's first element
            // (64 bits) and its structure stride; a raw view counts 4-byte elements.
            let d = desc.unwrap_or_default();
            let first = u64::from(d[2]) | u64::from(d[3]) << 32;
            let stride = if d[5] == 0 { 4 } else { u64::from(d[5]) };
            Some((format!("res{resource:#x}"), first * stride))
        }
        View::Placed(_, _, v) => Some((format!("placed{:x?}", &v[..]), 0)),
        _ => None,
    }
}

/// Where a program keeps `b7` in root table 1 (its container's root parameters): the two
/// position-only LOD programs at `+0x40`, every `CS_PedStandardSkinning_*` at `+0x100`.
fn job_cbv(hash: &str) -> u64 {
    if matches!(hash, "1d0180fc0ce5d640" | "bd164a8e17a12647") { 0x40 } else { 0x100 }
}

/// Bytes per vertex of a job's two streams, as `CS_PedStandardSkinning_*` computes them (`043bea6c`,
/// `+0x100..0x138`): positions (12 with bit 29, 4 with bit 28, else 8), then with bit 30 a packed normal
/// and the previous position.
fn strides(job: u32) -> (u64, u64) {
    let position = if job & 0x2000_0000 != 0 {
        12
    } else if job & 0x1000_0000 != 0 {
        4
    } else {
        8
    };
    (position, if job & 0x4000_0000 != 0 { position + 4 } else { 0 })
}

/// First 8 ASCII bytes of a shader hash, zero-padded if shorter.
fn tag_of_hash(hash: &str) -> [u8; 8] {
    let mut tag = [0u8; 8];
    let bytes = hash.as_bytes();
    let n = bytes.len().min(tag.len());
    tag[..n].copy_from_slice(&bytes[..n]);
    tag
}

/// A dispatch is being recorded on `list`.
pub(crate) fn on_dispatch(list: usize) {
    if hashes().is_none() {
        return;
    }
    let Some((hash, ran)) = BOUND.lock().as_ref().and_then(|m| m.get(&list).cloned()) else { return };
    let seq = DISPATCHES.fetch_add(1, Relaxed) + 1;
    let params = crate::list::roots::parameters_of(list as crate::object::This, true);
    let param = |slot: u32| params.iter().find(|p| p.0 == slot).map(|p| p.1);
    let read = (|| {
        let (t0, t1) = (param(0)?, param(1)?);
        let crate::descriptor::View::Constant(cbv, _) = crate::descriptor::view(t1 + job_cbv(&hash))? else { return None };
        let rec = words::<4>(cbv + 0x30)?;
        let (job, count) = (rec[1], rec[2]);
        let at = t0 + if job >> 24 & 3 == 0 { 0x300 } else { 0x320 };
        Some((job, count, output(at)?, crate::frame_dump::host_and_full(crate::descriptor::view(at)).0, [t0, t1, cbv]))
    })();
    let Some((job, count, (buffer, base), host, inputs)) = read else {
        let n = UNREAD.fetch_add(1, Relaxed) + 1;
        if n <= 8 {
            let at = |slot: u32, off: u64| param(slot).map(|t| (crate::descriptor::view(t + off), crate::descriptor::record_at(t + off)));
            tracing::info!(
                n,
                hash,
                params = format_args!("{params:x?}"),
                cbv = format_args!("{:x?}", at(1, job_cbv(&hash))),
                out0 = format_args!("{:x?}", at(0, 0x300)),
                out1 = format_args!("{:x?}", at(0, 0x320)),
                "skin alloc: the job word could not be read"
            );
        }
        return;
    };
    let (stride, attributes) = strides(job);
    let start = base.saturating_add(u64::from(job << 4 & 0x0fff_fff0));
    let end = start.saturating_add(32).saturating_add(u64::from(count).saturating_mul(stride + attributes));
    let present = PRESENTS.load(Relaxed);
    let tag = tag_of_hash(&hash);
    if let Some(host) = host {
        let at = host.saturating_add(start - base);
        crate::skin_order::record(
            list,
            crate::skin_order::Event::Write {
                start: at,
                end: at.saturating_add(end - start),
                count,
                hash: tag,
                present,
                ran,
            },
        );
    }
    let me = Range { host: host.map_or(0, |h| h.saturating_add(start - base)), inputs, stride, buffer: buffer.clone(), start, end, seq, present, list, hash: tag, job, count };
    if seq <= 24 {
        tracing::info!(seq, hash, buffer, job = format_args!("{job:#010x}"), count, start = format_args!("{start:#x}"), end = format_args!("{end:#x}"), "skin alloc");
    }
    let mut ranges = RANGES.lock();
    let searched = if overlaps_wanted() { ranges.len() } else { 0 };
    for r in ranges.iter().rev().take(searched) {
        if r.buffer == buffer && r.start < end && start < r.end {
            let n = OVERLAPS.fetch_add(1, Relaxed) + 1;
            let same = r.present == present;
            let other = r.start != start || r.end != end;
            let m = if same {
                SAME_FRAME.fetch_add(1, Relaxed);
                if other { SAME_FRAME_OTHER.fetch_add(1, Relaxed) + 1 } else { 0 }
            } else {
                0
            };
            if n <= 20 || (1..=60).contains(&m) || n % 1024 == 0 {
                tracing::info!(
                    n,
                    same_frame = same,
                    presents_between = present - r.present,
                    dispatches_between = seq - r.seq,
                    same_list = r.list == list,
                    new = format_args!("{} job {:#010x} n={} [{:#x},{:#x})", hash, job, count, start, end),
                    old = format_args!("{} job {:#010x} n={} [{:#x},{:#x})", String::from_utf8_lossy(&r.hash), r.job, r.count, r.start, r.end),
                    "skin alloc overlap"
                );
            }
            // Only the newest earlier range it meets: older ones met that one first.
            break;
        }
    }
    if ranges.len() >= KEEP {
        ranges.pop_front();
    }
    ranges.push_back(me);
}

/// The newest skinning dispatch recorded for an allocation.
#[derive(Clone)]
pub(crate) struct Writer {
    pub hash: String,
    pub job: u32,
    pub count: u32,
    /// Bytes a position takes: 12 (three floats), 8 or 4 (packed).
    pub stride: u64,
    pub inputs: [u64; 3],
    pub seq: u64,
}

/// Who writes the allocation that starts at title address `start`.
pub(crate) fn writer_of(start: u64) -> Option<Writer> {
    let ranges = RANGES.lock();
    let r = ranges.iter().rev().find(|r| r.host == start)?;
    let hash = String::from_utf8_lossy(&r.hash).into_owned();
    Some(Writer { hash, job: r.job, count: r.count, stride: r.stride, inputs: r.inputs, seq: r.seq })
}

/// The skinning dispatch just recorded on `list`, and the title address it writes.
pub(crate) fn dispatched(list: usize) -> Option<(Writer, u64)> {
    if !BOUND.lock().as_ref()?.contains_key(&list) {
        return None;
    }
    let start = RANGES.lock().iter().rev().find(|r| r.list == list)?.host;
    Some((writer_of(start)?, start))
}

/// Whether the title named `hash` a `*PreSkin*` program. Kept per thread: this runs on every draw.
fn is_preskin(hash: &str) -> bool {
    thread_local!(static SEEN: RefCell<HashMap<String, bool>> = RefCell::default());
    if let Some(known) = SEEN.with_borrow(|m| m.get(hash).copied()) {
        return known;
    }
    let label = victory_shaders::names::label(hash);
    let yes = label.contains("PreSkin");
    // A bare hash may be the name table not loaded yet: ask again.
    if label.len() > hash.len() {
        SEEN.with_borrow_mut(|m| m.insert(hash.to_owned(), yes));
    }
    yes
}

/// The allocation (title address) a pre-skinned ped draw reads; `None` for another draw,
/// `Some(None)` when its record could not be read.
pub(crate) fn allocation_of(this: crate::object::This) -> Option<Option<u64>> {
    let state = crate::pipeline::draw_state::snapshot(this);
    let (_, shaders) = state.bind.as_ref()?;
    if !shaders.iter().any(|s| is_preskin(s.hash())) {
        return None;
    }
    let params = crate::list::roots::parameters_in(this, false);
    let param = |slot: u32| params.iter().find(|p| p.0 == slot).map(|p| p.1);
    let host = |at: u64| crate::frame_dump::host_and_full(crate::descriptor::view(at)).0;
    Some((|| {
        let word = words::<1>(host(param(1)?)? + 84)?[0];
        let slot = if word & 0x0300_0000 == 0 { 33 } else { 84 };
        Some(host(param(0)? + slot * 32)? + (u64::from(word & 0x00ff_ffff) << 4))
    })())
}

/// A draw was recorded on `list`: a pre-skinned ped draw notes the allocation it reads
/// (`crate::skin_order`). The draw record is root table 1, descriptor 0; word +84 selects.
pub(crate) fn on_draw(this: crate::object::This) {
    if hashes().is_none() {
        return;
    }
    let Some(start) = allocation_of(this) else { return };
    match start {
        Some(start) => crate::skin_order::record(this as usize, crate::skin_order::Event::Read { start, present: PRESENTS.load(Relaxed) }),
        None => {
            UNREAD_DRAWS.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_job_word_states_both_streams() {
        assert_eq!(super::strides(0x6100_96cc), (12, 16));
        assert_eq!(super::strides(0x4001_b0c1), (8, 12));
        assert_eq!(super::strides(0x5000_0000), (4, 8));
        assert_eq!(super::strides(0x0101_b904), (8, 0));
    }

    #[test]
    fn a_list_is_a_skinning_list_until_another_program_is_bound() {
        assert!(super::ring_hashes().contains("d296ec86f929151f"));
        super::note_ring_list(0x51, true);
        assert!(super::ring_bound(0x51) && !super::ring_bound(0x52));
        super::note_ring_list(0x52, false);
        assert!(super::ring_bound(0x51));
        super::note_ring_list(0x51, false);
        assert!(!super::ring_bound(0x51));
    }

    #[test]
    fn a_memo_answers_only_the_same_views_under_the_same_tile_map() {
        let views = |i| [Some([1, i, 1]), None];
        let mut m = super::RingMemo::new();
        assert!(!m.hit((views(7), 2)));
        m.remember((views(7), 2));
        assert!(m.hit((views(7), 2)));
        assert!(!m.hit((views(7), 4)), "a new tile map: the demotion check runs again");
        assert!(!m.hit((views(8), 2)), "another view: it may be a new ring");
        for i in 0..4 {
            m.remember((views(10 + i), 2));
        }
        assert!(!m.hit((views(7), 2)), "bounded");
        assert_eq!(m.hits, 1);
    }

    #[test]
    fn short_and_long_hashes_are_tagged_without_panicking() {
        assert_eq!(&super::tag_of_hash(""), b"\0\0\0\0\0\0\0\0");
        assert_eq!(&super::tag_of_hash("abc"), b"abc\0\0\0\0\0");
        assert_eq!(&super::tag_of_hash("01234567"), b"01234567");
        assert_eq!(&super::tag_of_hash("043bea6cf0fba4c9"), b"043bea6c");
    }
}
