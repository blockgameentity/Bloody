//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};


thread_local! {
    /// Set while this thread runs the pass over textures picked by index
    /// (`crate::draw::State::heap_textures`): its waits for the locks below
    /// are counted apart from other threads' ([`LOCK_WAITS`]).
    pub(crate) static IN_TEXTURE_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Nanoseconds threads waited for a lock another thread held, since the
/// last 5-second line: the queue of textures picked by index's
/// (`host::TextureQueue`) by the texture pass's thread and by the others
/// (the threads that note slot writes in it), then the table of views'
/// ([`VIEWS`]) likewise. Only waits are counted: a lock taken at once costs
/// nothing here (`try_lock` first).
pub(crate) static LOCK_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A wait for lock `which` (0: the texture queue's, 1: the views table's)
/// that began at `started` is over: counted in [`LOCK_WAITS`].
pub(crate) fn waited(which: usize, started: std::time::Instant) -> u64 {
    let other = usize::from(!IN_TEXTURE_PASS.get());
    let ns = started.elapsed().as_nanos() as u64;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(|out| {
            for (i, v) in LOCK_WAITS.iter().enumerate() {
                let (what, who) = (["queue", "views"][i / 2], ["texture_pass", "other"][i % 2]);
                out.push((format!("lock.{what}.{who}.wait_us"), v.load(std::sync::atomic::Ordering::Relaxed) / 1000));
            }
        });
    });
    LOCK_WAITS[2 * which + other].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);    ns
}

pub(crate) mod batch;
pub(crate) mod batch_memo;
pub(crate) mod batch_memo_blood;
pub(crate) mod live;
mod shape_cache;
mod entry_cache;
#[cfg(test)]
mod hooks_bench;
#[cfg(test)]
mod hook_cut_tests;

/// The places that take the lock of the queue of textures picked by index
/// (`host::TextureQueue`), counted apart in [`QUEUE_LOCK`].
pub(crate) mod queue_site {
    /// The pass asks what is known of a slot, or tells what came of it.
    pub(crate) const TELL: usize = 0;
    /// The pass takes the slots due and the queue's counts.
    pub(crate) const DUE: usize = 1;
    /// Slots made due by memory mapped, unmapped or written, by room on
    /// the card again, by levels waiting for it.
    pub(crate) const MADE_DUE: usize = 2;
    /// A slot's record made, copied in or made by a draw or the pass: the
    /// slot queued, kept, or taken out.
    pub(crate) const WRITE: usize = 3;
    /// A draw read the slot through a table: taken out.
    pub(crate) const TABLE: usize = 4;
    /// Slots made stale by a newer view of other memory: taken out.
    pub(crate) const STALE: usize = 5;
    /// Anything else (counts for the lines, the bakes' news).
    pub(crate) const OTHER: usize = 6;
    pub(crate) const COUNT: usize = 7;
}

/// Since the last 5-second line, by [`queue_site`]: the times the texture
/// queue's lock was taken; the nanoseconds threads waited for it; the
/// nanoseconds it was held by the places that hold it for many slots at a
/// time (the slots due, slots made due, stale views); and the times it was
/// not taken because what was asked would have changed nothing
/// (`host::QueueMarks`).
pub(crate) static QUEUE_LOCK: [[std::sync::atomic::AtomicU64; queue_site::COUNT]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; queue_site::COUNT] }; 4];

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }



    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
/// Render-target and depth heaps: only our `vRTV`/`vDSV` records live there (`rtv_ranges`).
const RTV_KIND: u32 = 2;
const DSV_KIND: u32 = 3;
const SHADER_VISIBLE: u32 = 1;




/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
// Not gated: one environment variable. The heap sync itself is a host-D3D12
// concern, but the *switch* is read from code that is portable.
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
// Not gated: this reads two environment variables. It was gated with the rest
// of the heap-sync machinery, and the switch it reads is meaningful on any
// backend (a backend without host descriptor heaps simply never asks).
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}


/// The thread's work: rounds asked for, rounds done.
// Not gated: a counter pair and a condvar. It is what `heap_marks` reads to
// decide which round a submission needs, and that bookkeeping is portable even
// where the round itself does no work.
// `std::sync::Mutex` by name: its partner is a `std::sync::Condvar`, whose
// `wait` hands the guard back and whose `wait_timeout` returns whether it
// timed out -- the API this wait is written against, and the pairing
// `parking_lot` does not have. (AGENTS.md's exception for a condition
// variable.)
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`SYNC_ROUNDS`] held; a poisoned lock is still the counter, so the value
/// is taken rather than the guard refused.
fn synced_rounds() -> std::sync::MutexGuard<'static, (u64, u64)> {
    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner())
}





/// The number of the first round that begins after this call, not asked for
/// ([`begin_sync_heaps_after`] asks for it if nobody did).
// Not gated: a lock, two counters and an increment. Which round of the heap
// sync a submission needs is bookkeeping about the title's own records.
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = synced_rounds();
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}





















impl Drop for Heap {
    fn drop(&mut self) {
        if matches!(self.desc.kind, RTV_KIND | DSV_KIND) {
            let bytes = increment(self.desc.kind).map_or(0, |i| u64::from(i) * u64::from(self.desc.count.max(1)));
            crate::rtv_ranges::remove_heap(self.start, bytes);
        }
        if self.desc.flags & SHADER_VISIBLE != 0 && self.desc.kind == VIEWS_KIND {
            let bytes = u64::from(self.desc.count).saturating_mul(32);
            crate::list::heap_roots::retire(self.start, self.desc.count);
            crate::list::tex_lazy::retire_range(self.start, self.start.saturating_add(bytes));
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "win64" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description's words as the title wrote them (`D3D12_*_VIEW_DESC`: format,
    /// view dimension, then the dimension's fields; a depth view has a flags word before them).
    pub(crate) fn desc_words(&self) -> Option<[u32; 6]> {
        (self.described != 0).then_some(self.desc)
    }


}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "win64" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
    crate::rtv_ranges::note_record(handle);
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "win64" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: rustc_hash::FxHashMap<View, u32>,
    /// Entries naming each resource.
    by_resource: rustc_hash::FxHashMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: rustc_hash::FxHashMap<Shape, u32>,
    /// Entries of views that no resource releases (constant buffer views
    /// and views of placed memory that did not fit a record), oldest first,
    /// with the generation each was made at: past [`ownerless_cap`] the
    /// oldest is freed, so they cannot grow for the whole run.
    ownerless: std::collections::VecDeque<(u32, u32)>,
}

impl Views {
    fn new() -> Self {
        Self {
            list: Vec::new(),
            index: rustc_hash::FxHashMap::default(),
            by_resource: rustc_hash::FxHashMap::default(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: rustc_hash::FxHashMap::default(),
            ownerless: std::collections::VecDeque::new(),
        }
    }
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::OnceLock<parking_lot::RwLock<Views>> = std::sync::OnceLock::new();

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are full (the
/// title makes far more of them than it has kinds of textures: 4,194,304
/// after half an hour of play), every placed view it writes becomes such an
/// entry, some 15,000 a second: kept for the run they took 16.7 GB after 70
/// minutes and the frame rate fell by half. A descriptor names the view it
/// was written with for a frame or a few, so the oldest of a million are
/// long out of use; one naming a freed entry reads as stale (no view).
/// `VICTORY_OWNERLESS_VIEWS=<n>` keeps `n` (0: all, as before).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_OWNERLESS_VIEWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1 << 20)
    })
}
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
#[inline]
fn inline() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [crate::sharded::Sharded; 2] = [const { crate::sharded::Sharded::new() }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// What a record names: its bytes whole, a shape at an address, or an entry of the table of views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordKind {
    Entry,
    Constant,
    Placed,
}

/// The kind of the record `words` (`None`: no record of ours, or of no view). No table, no lock.
#[inline]
pub(crate) fn record_kind(words: [u32; 3]) -> Option<RecordKind> {
    match (words[0] == VIEW_TAG, words[2] >> KIND_SHIFT) {
        (true, 0) => Some(RecordKind::Entry),
        (true, CONSTANT) => Some(RecordKind::Constant),
        (true, PLACED) => Some(RecordKind::Placed),
        _ => None,
    }
}

/// The address and size of the constant buffer view record `words` names whole (`None`: another kind of
/// record). Pure arithmetic on the words: no table, no lock (`list::stamp_cbv`).
pub(crate) fn constant_view(words: [u32; 3]) -> Option<(u64, u32)> {
    if words[0] != VIEW_TAG || words[2] >> KIND_SHIFT != CONSTANT {
        return None;
    }
    match constant_of(words[1], words[2]) {
        View::Constant(address, size) => Some((address, size)),
        _ => None,
    }
}

/// The shape number and the address of the placed view record `words` names whole (`None`: another kind of
/// record). Pure arithmetic on the words: no table, no lock (`list::stamp_cbv_placed`).
pub(crate) fn placed_record(words: [u32; 3]) -> Option<(u32, u64)> {
    if words[0] != VIEW_TAG || words[2] >> KIND_SHIFT != PLACED {
        return None;
    }
    let payload = payload(words[1], words[2]);
    Some(((payload >> PLACED_ADDRESS_BITS) as u32, payload & ((1 << PLACED_ADDRESS_BITS) - 1)))
}

/// A placed view shape as [`placed_of`](Views::placed_of) builds its view with address 0: whether it is
/// unordered access, the resource description words and the view words. Shapes are only ever appended and
/// never change, so a caller may keep the answer for good (one read lock of the table, on a first sight).
pub(crate) fn placed_shape(shape: u32) -> Option<(bool, [u32; 14], [u32; 16])> {
    match views_read().placed_of_shape(shape, 0)? {
        View::Placed(unordered, res, desc) => Some((unordered, res, desc)),
        _ => None,
    }
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}


/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        self.placed_of_shape((payload >> PLACED_ADDRESS_BITS) as u32, payload & ((1 << PLACED_ADDRESS_BITS) - 1))
    }

    /// The view of shape number `shape` at `address`.
    fn placed_of_shape(&self, shape: u32, address: u64) -> Option<View> {
        let &(unordered, resource, rest) = self.shapes.get(shape as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all).
    fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let (words, fresh) = self.entry_made(view);
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                let (i, generation) = self.ownerless.pop_front().expect("longer than cap");
                self.free_ownerless(i, generation);
            }
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Views { list, index, free, .. } = self;
        let Some((view, current)) = list.get_mut(i as usize) else {
            return;
        };
        if *current != generation || index.get(view) != Some(&i) {
            return;
        }
        index.remove(view);
        *current = ((generation + 1) & GENERATIONS).max(1);
        note_freed(i);
        free.push(i);
    }

    fn entry_made(&mut self, view: View) -> ([u32; 2], bool) {
        if let Some(&i) = self.index.get(&view) {
            return ([i, self.list[i as usize].1], false);
        }
        let i = match self.free.pop() {
            Some(i) => {
                self.list[i as usize].0 = view.clone();
                i
            }
            None => {
                self.list.push((view.clone(), 1));
                self.list.len() as u32 - 1
            }
        };
        for r in view.resources().into_iter().filter(|&r| r != 0) {
            self.by_resource.entry(r).or_default().push(i);
        }
        self.index.insert(view, i);
        ([i, self.list[i as usize].1], true)
    }
}

/// Returns the shape number for `shape`, consulting the thread-local cache
/// before taking `VIEWS`.
#[inline]
fn shape_id(shape: Shape) -> Option<u32> {
    if shape_cache::enabled() {
        if let Some(n) = shape_cache::get(&shape) {
            return Some(n);
        }
        let known = views_read().shape_index.get(&shape).copied();
        let n = known.or_else(|| views_write().shape(shape))?;
        shape_cache::put(&shape, n);
        Some(n)
    } else {
        let known = views_read().shape_index.get(&shape).copied();
        known.or_else(|| views_write().shape(shape))
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].add(1);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0
                    && let Some(shape) = shape_id(shape)
                {
                    NAMED_WHOLE[1].add(1);
                    return placed_words(shape, address);
                }
            }
            _ => {}
        }
    }
    if entry_cache::enabled() && entry_cache::eligible(&view) {
        if let Some(words) = entry_cache::get(&view) {
            return words;
        }
        // The count of frees is read under the lock that frees take alone, so it matches the words.
        let (words, frees) = {
            let views = views_read();
            match views.entry_of(&view) {
                Some(words) => (words, entry_frees(words[0])),
                None => {
                    drop(views);
                    let mut views = views_write();
                    let words = views.entry(view.clone());
                    (words, entry_frees(words[0]))
                }
            }
        };
        entry_cache::put(view, words, frees);
        return words;
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

#[inline]
fn views_lock() -> &'static parking_lot::RwLock<Views> {
    VIEWS.get_or_init(|| parking_lot::RwLock::new(Views::new()))
}

#[inline]
fn views_read() -> parking_lot::MappedRwLockReadGuard<'static, Views> {
    let lock = views_lock();
    let guard = match lock.try_read() {
        Some(views) => views,
        None => {
            let started = std::time::Instant::now();
            let views = lock.read();
            waited(1, started);
            views
        }
    };
    parking_lot::RwLockReadGuard::map(guard, |v| v)
}

#[inline]
fn views_write() -> parking_lot::RwLockWriteGuard<'static, Views> {
    let lock = views_lock();
    match lock.try_write() {
        Some(views) => views,
        None => {
            let started = std::time::Instant::now();
            let views = lock.write();
            waited(1, started);
            views
        }
    }
}


impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

}






// Slot eviction (`VICTORY_SLOT_EVICT=1`, `crate::resource::slot_evict`): memory stack by
// skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0), patch 06 and its base.

#[inline]
fn placed_words_for(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> Option<[u32; 2]> {
    let (shape, address) = shape_of(unordered, resource, desc);
    if address >> PLACED_ADDRESS_BITS != 0 {
        return None;
    }
    shape_id(shape).map(|id| {
        NAMED_WHOLE[1].add(1);
        placed_words(id, address)
    })
}

#[inline]
fn write_record_slot(handle: u64, name: &'static str, words: [u32; 2], resource_slot: bool) {
    let [i, generation] = words;
    if crate::desc_trace::enabled() {
        crate::desc_trace::note_create(handle, name, [i, generation]);
    }
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    if resource_slot {
        // SAFETY: a CBV/SRV/UAV slot is 32 bytes; the title just handed all of
        // it to this view, so the stamp words past `+12` are ours to claim.
        unsafe {
            if crate::resource::title_stamp::fast_enabled() {
                // Clear `+16..+24` before sealing so a reused slot never keeps a stale `TITLE_ADDR_TAG`.
                ((handle + 16) as *mut u64).write_unaligned(0);
            }
            ((handle + 28) as *mut u32).write_unaligned(crate::list::seal_of(i, generation));
        }
    }
    crate::list::heap_roots::wrote(handle, 1);
}

#[inline]
fn record_non_uav(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let resource_slot = !matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    let name = match &view {
        View::Shader(..) => "srv",
        View::Placed(false, ..) => "placed_srv",
        View::Constant(..) => "cbv",
        _ => "other",
    };
    let words = words_for(view);
    write_record_slot(handle, name, words, resource_slot);
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    crate::uav_memory::note(&view);
    // A sampler slot is 16 bytes (`increment`): `+28` is the next sampler's.
    let resource_slot = !matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    let name = match &view {
        View::Shader(..) => "srv",
        View::Unordered(..) => "uav",
        View::Placed(false, ..) => "placed_srv",
        View::Placed(true, ..) => "placed_uav",
        View::Constant(..) => "cbv",
        _ => "other",
    };
    let words = words_for(view);
    write_record_slot(handle, name, words, resource_slot);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    let entries = {
        let mut views = views_write();
        let Some(entries) = views.by_resource.remove(&resource) else {
            return;
        };
        let Views { list, index, free, .. } = &mut *views;
        for &i in &entries {
            let (view, generation) = &mut list[i as usize];
            // Entries freed through a view's other resource may hold another
            // view by now.
            if index.get(view) != Some(&i) || !view.resources().contains(&resource) {
                continue;
            }
            index.remove(view);
            // (Below the bits that say a record is no table entry.)
            *generation = ((*generation + 1) & GENERATIONS).max(1);
            note_freed(i);
            // The view's other resource (a counter) keeps a stale entry, which
            // `forget` of that resource skips.
            free.push(i);
        }
        entries
    };
    drop(entries);
}

/// Times each table entry (folded by `i`) was freed: a stamp remembered for a
/// record of entry `i` (`list::stamp_memo`) holds while this is unchanged, so
/// the memo needs no lock of [`VIEWS`] to know the entry still names the view
/// (a fold only makes it look again).
static FREES: [std::sync::atomic::AtomicU32; 1 << 18] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 18];

pub(crate) fn note_freed(i: u32) {
    FREES[i as usize & ((1 << 18) - 1)].fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// How often table entry `i` (or one folded onto it) was freed; read before
/// the view of a record of kind 0 is looked up.
pub(crate) fn entry_frees(i: u32) -> u32 {
    FREES[i as usize & ((1 << 18) - 1)].load(std::sync::atomic::Ordering::Acquire)
}

/// Raw pointer to the `FREES` table (`1 << 18` `u32`s) for read-only Blood SIMD checks.
#[inline]
pub(crate) fn frees_ptr() -> *const u32 {
    FREES.as_ptr().cast::<u32>()
}

/// Pulls in the free count of table entry `i` (a table scan's prefetch of what a kind-0 hit reads).
#[inline]
pub(crate) fn prefetch_frees(i: u32) {
    crate::list::prefetch_line(&FREES[i as usize & ((1 << 18) - 1)]);
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    crate::counters::memory::read_sampled(crate::counters::memory::Reader::Descriptor, handle, 12);
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded by `words` (`[tag, i, generation]`), if valid and alive.
pub(crate) fn view_of_record(words: [u32; 3]) -> Option<View> {
    if words[0] != VIEW_TAG {
        return None;
    }
    view_at(words[1], words[2])
}

/// Records `view` at `handle` for unit tests in sibling modules.
#[cfg(test)]
pub(crate) fn test_record(handle: u64, view: View) {
    record(handle, view);
}

/// Whether `handle` holds a record of a live view, without taking the table of views for the kinds
/// that name their view whole (constant, placed): the table scan asks up to four slots per table, on
/// every recording thread (`VICTORY_RECORD_PROBE=view` = look the view up as before).
#[inline]
pub(crate) fn is_view(handle: u64) -> bool {
    static LOOKUP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let Some(words) = record_at(handle) else { return false };
    let lookup = match LOOKUP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = std::env::var("VICTORY_RECORD_PROBE").is_ok_and(|v| v == "view");
            LOOKUP.store(if v { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            v
        }
    };
    if !lookup && inline() {
        let kind = words[2] >> KIND_SHIFT;
        if kind == CONSTANT || kind == PLACED {
            return true;
        }
    }
    view_of_record(words).is_some()
}

/// Whether the slot at `handle` holds the record of a table entry (kind 0): the only records that can name
/// a resource's texture (`view` gives `View::Shader` for nothing else). Plain reads of 12 bytes, no sampling.
pub(crate) fn names_table_entry(handle: u64) -> bool {
    // SAFETY: the handle is a descriptor slot of the shader-visible heap, at least 16 bytes.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    words[0] == VIEW_TAG && words[2] >> KIND_SHIFT == 0
}

/// The view recorded at `handle`, if one is (and its resource is alive). The resource may be freed as soon as
/// this returns: to read its buffer ask [`live::view_and_buffers`].
pub(crate) fn view(handle: u64) -> Option<View> {
    record_at(handle).and_then(view_of_record)
}

/// A description of `N` words, if the title passes one.
#[inline]
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Says once that a constant buffer does not start on a 16-byte row, which the translator relies on.
#[cold]
fn cbv_off_row(address: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(address = format_args!("{address:#x}"), "a constant buffer view off a 16-byte row reads the wrong words: VICTORY_WIDE_LOADS=0");
    });
}

/// Device method.
pub(crate) extern "win64" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if handle == 0 {
        return;
    }
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        if address % 16 != 0 {
            cbv_off_row(address);
        }
        if inline()
            && let Some(w) = constant_words(address, size)
        {
            NAMED_WHOLE[0].add(1);
            write_record_slot(handle, "cbv", w, true);
            return;
        }
        record_non_uav(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "win64" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    let desc = words(desc);
    if let Some(d) = &desc {
        victory_vulkan::component_mapping::note_srv(d[0], d[1], d[2]);
    }
    record_non_uav(handle, View::Shader(resource as usize, desc));
}

/// Device method.
pub(crate) extern "win64" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    if crate::phys::vram_tiles::written::tracking() || crate::phys::vram_tiles_wait::ledger_on() {
        for r in [resource, counter] {
            if !r.is_null()
                && let Some((at, len)) = crate::resource::buffer_bytes(r)
            {
                crate::phys::vram_tiles_wait::note_view(at as u64, len);
                crate::phys::vram_tiles::written::note_range(at as u64, len);
            }
        }
    }
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "win64" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        victory_vulkan::component_mapping::note_srv(desc[0], desc[1], desc[2]);
        let (resource, desc) = normal_placed(false, resource, desc);
        if inline()
            && let Some(w) = placed_words_for(false, &resource, &desc)
        {
            write_record_slot(handle, "placed_srv", w, true);
            return;
        }
        record_non_uav(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "win64" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(true, resource, desc);
        if crate::phys::vram_tiles::written::tracking() || crate::phys::vram_tiles_wait::ledger_on() {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if base >= 0x10000 {
                let len = if resource[0] == 1 {
                    u64::from(resource[4]) | (u64::from(resource[5]) << 32)
                } else {
                    let rdesc = crate::resource::ResourceDesc::from_words(resource);
                    crate::resource::texture_layout(&rdesc)
                        .map_or_else(|| u64::from(rdesc.buffer_byte_size()), |t| t.size)
                };
                crate::phys::vram_tiles_wait::note_view(base, len.max(1));
                crate::phys::vram_tiles::written::note_range(base, len.max(1));
            }
        }
        record(handle, View::Placed(true, resource, desc));
    }
}

/// A placed view as the title gives it carries bytes no view reads: the
/// padding of the resource description (words 1 and 13), of a shader
/// resource view's description (word 3), and the union's words past the
/// member of the view's dimension. The title leaves them as its stack held
/// them, so nearly every view of placed memory was a shape of its own: run
/// leak1 filled the 4,194,304 shapes the records can name in 20 minutes on
/// the water, then made 5.6 million table entries that nothing lets go
/// (3.3 GB), and the frame time doubled; the reported slow-down, white
/// picture and stuttering sound after long play. Those bytes are cleared.
/// With `VICTORY_PLACED_FOLD=1`, a buffer view's first element is folded
/// into its address and its buffer's width made the view's own length, so
/// views of one ring of buffers at many offsets are one shape (off: it
/// swapped clothing for single frames).
/// `VICTORY_PLACED_NORMAL=0`: kept as the title gave them, as before.
/// `VICTORY_PLACED_FOLD=1`: [`normal_placed`] also folds a buffer view's
/// first element into its address.
#[inline]
fn placed_fold() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_PLACED_FOLD").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

#[inline]
fn normal_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let enabled = match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_PLACED_NORMAL").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    };
    if !enabled {
        return (resource, desc);
    }
    resource[1] = 0;
    resource[13] = 0;
    // The union's first word, and the words of the dimension's member
    // (unknown dimensions keep all of them).
    let (start, used) = if unordered {
        (2, match desc[1] {
            1 => 7,
            2 => 1,
            3 => 3,
            4 => 2,
            5 => 4,
            6 => 1,
            7 => 2,
            8 => 3,
            _ => 8,
        })
    } else {
        desc[3] = 0;
        (4, match desc[1] {
            1 => 5,
            2 => 3,
            3 => 5,
            4 => 4,
            5 => 6,
            6 => 1,
            7 => 2,
            8 => 3,
            9 => 3,
            10 => 5,
            11 => 2,
            _ => 6,
        })
    };
    for w in &mut desc[(start + used).min(10)..10] {
        *w = 0;
    }
    // A buffer view of a buffer: its first element into its address
    // (`VICTORY_PLACED_FOLD=1`; off by default). With it on, characters'
    // clothing and caps changed to other variants of theirs for single frames
    // in cutscenes (the boat ride, RTX 5070, 2026-11-27): views the title
    // keeps apart were taken for one. `VICTORY_PLACED_NORMAL=0` (no
    // clearing either) had it gone too; the clearing above alone was our
    // own before this merge, and keeps the shapes from leaking.
    if resource[0] == 1 && desc[1] == 1 && placed_fold() {
        let (count, stride, flags) = if unordered { (desc[4], desc[5], desc[8]) } else { (desc[6], desc[7], desc[8]) };
        // (Raw: a flag of 1 in both kinds of view.)
        let element = if stride > 0 {
            u64::from(stride)
        } else if flags & 1 != 0 {
            4
        } else {
            crate::resource::element(desc[0]).map_or(0, |(bytes, _)| bytes)
        };
        if element > 0 {
            let first = u64::from(desc[start]) | u64::from(desc[start + 1]) << 32;
            let address = (u64::from(desc[10]) | u64::from(desc[11]) << 32).wrapping_add(first.wrapping_mul(element));
            let len = u64::from(count) * element;
            (desc[start], desc[start + 1]) = (0, 0);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            (resource[4], resource[5]) = (len as u32, (len >> 32) as u32);
        }
    }
    (resource, desc)
}

/// `VICTORY_SAMPLER_STATE=1` (Linux): the slot holds the console's own four sampler
/// words (S#), which a translated `image_sample*` hashes to pick its Vulkan
/// sampler, instead of a view record (nothing reads a sampler record here).
fn sharp_slot(handle: u64, desc: victory_shader::sampler_state::Desc) -> bool {
    if handle == 0 || !crate::pipeline::sampler_state::enabled() {
        return false;
    }
    let words = desc.to_sharp();
    // SAFETY: the handle is a sampler descriptor slot, 16 bytes.
    unsafe { (handle as *mut [u32; 4]).write_unaligned(words) };
    crate::pipeline::sampler_state::learn(words);
    crate::pipeline::sampler_state::log_made(handle, words, &desc);
    true
}

/// Device method.
pub(crate) extern "win64" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        if sharp_slot(handle, victory_shader::sampler_state::Desc::from_d3d12(&desc)) {
            return;
        }
        record_non_uav(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "win64" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        if sharp_slot(handle, victory_shader::sampler_state::Desc::from_console(&desc)) {
            return;
        }
        record_non_uav(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "win64" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if src != 0 && crate::desc_trace::enabled() {
        crate::desc_trace::note_copy(dst, src, count, step);
    }
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        // SAFETY: as above.
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
    }
    // After the bytes are in: the heap's dirty note, the table generations and the tex-prep filter read the
    // slots the copy just wrote (`wrote` came first before, so a scan could take the range and read the old words).
    crate::list::heap_roots::wrote(dst, count);
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "win64" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    if dst_starts.is_null() || src_starts.is_null() || dst_ranges == 0 || src_ranges == 0 {
        return;
    }
    let step64 = u64::from(step);
    let mut di = 0usize;
    let d_len = dst_ranges as usize;
    // SAFETY: checked non-null and d_len > 0; title passes `dst_ranges` entries.
    let (mut to, mut room) = unsafe {
        (*dst_starts.add(0), if dst_sizes.is_null() { 1 } else { *dst_sizes.add(0) })
    };
    di += 1;
    let s_len = src_ranges as usize;
    for si in 0..s_len {
        // SAFETY: title passes `src_ranges` starts and sizes (or null sizes).
        let (mut from, mut left) = unsafe {
            (*src_starts.add(si), if src_sizes.is_null() { 1 } else { *src_sizes.add(si) })
        };
        while left > 0 {
            while room == 0 {
                if di >= d_len {
                    return;
                }
                // SAFETY: title passes `dst_ranges` starts and sizes (or null sizes).
                unsafe {
                    to = *dst_starts.add(di);
                    room = if dst_sizes.is_null() { 1 } else { *dst_sizes.add(di) };
                }
                di += 1;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * step64;
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "win64" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::for_descriptors(size) {
            Ok(memory) => {
                let at = memory.address();
                tracing::info!(kind = desc.kind, count = desc.count, flags = desc.flags, at = format_args!("{at:#x}"), "a descriptor heap of ours");
                (at, Some(memory))
            }
            Err(hr) => return hr,
        }
    };
    if matches!(desc.kind, RTV_KIND | DSV_KIND) {
        crate::rtv_ranges::add_heap(start, size);
    }
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
    });
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "win64" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "win64" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }


    #[test]
    fn a_placed_sampler_heap_names_the_titles_memory() {
        let _serial = crate::test_serial::lock();
        let mut mem = vec![0u64; 2 * 100];
        let at = mem.as_mut_ptr() as u64;
        let desc = HeapDesc { kind: SAMPLERS, count: 100, flags: SHADER_VISIBLE, nodes: 0 };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, Placement { address: at, size: 1600 }, &mut h), S_OK);
        assert_eq!(sampler_heap_of(h), Some(SamplerHeap::Placed { start: at, bytes: 1600 }));
        release(h);
        assert_eq!(create(HeapDesc { flags: 0, ..desc }, Placement { address: at, size: 1600 }, &mut h), S_OK);
        assert_eq!(sampler_heap_of(h), None, "not shader visible");
        release(h);
        assert_eq!(sampler_heap_of(std::ptr::null()), None);
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }


    /// Two placed views alike but for the words their kind does not use
    /// (the padding after the component mapping, the union's unused tail)
    /// are one record; a used word still tells them apart.
    #[test]
    fn placed_views_ignore_unused_view_words() {
        let _serial = crate::test_serial::lock();
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();
        let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        // A structured buffer view: words 4-5 first element, 6 count, 7
        // stride, 8 flags; 3 and 9 are not used.
        let srv = [0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        // An unordered buffer view: words 2-3 first element, 4 count, 5
        // stride, 6-7 counter offset, 8 flags; 9 is not used.
        let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        for (unordered, create, desc, unused, used) in [
            (false, create_placed_srv as extern "win64" fn(_, _, _, _), srv, [3usize, 9], 6usize),
            (true, create_placed_uav, uav, [9, 9], 4),
        ] {
            create(null, &resource, &desc, handle);
            let first = slot;
            // Kept as `normal_placed` makes it (a buffer view's first element folded into its address).
            let (r, d) = normal_placed(unordered, resource, desc);
            assert_eq!(view(handle), Some(View::Placed(unordered, r, d)));
            let mut noisy = desc;
            for w in unused {
                noisy[w] = 0xdead_beef;
            }
            create(null, &resource, &noisy, handle);
            assert_eq!(slot, first, "unused words left out");
            let mut other = desc;
            other[used] += 1;
            create(null, &resource, &other, handle);
            assert_ne!(slot, first, "a used word counts");
        }
        // A 2D texture view uses four words of the union (4-7): 8 and 9 go.
        let mut tex = [28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0];
        create_placed_srv(null, &resource, &tex, handle);
        tex[3] = 0;
        (tex[8], tex[9]) = (0, 0);
        assert_eq!(view(handle), Some(View::Placed(false, resource, tex)));
    }

    #[test]
    fn placed_views_share_resources_across_description_padding() {
        let _serial = crate::test_serial::lock();
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let view_desc = [0u32; 16];
        let null = std::ptr::null();
        let mut resource = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
        let expected = resource;
        for (unordered, create) in [
            (false, create_placed_srv as extern "win64" fn(_, _, _, _)),
            (true, create_placed_uav),
        ] {
            create(null, &expected, &view_desc, handle);
            let first = slot;
            resource[1] = 0xaaaa_aaaa;
            resource[13] = 0xbbbb_bbbb;
            create(null, &resource, &view_desc, handle);
            assert_eq!(slot, first);
            assert_eq!(
                view(handle),
                Some(View::Placed(unordered, expected, view_desc))
            );
            let mut other = resource;
            other[12] = 4;
            create(null, &other, &view_desc, handle);
            assert_ne!(slot, first);
        }
    }

    #[test]
    fn views_survive_copies() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let _serial = crate::test_serial::lock();
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// Entries of views no resource releases stay under their cap: the
    /// oldest go stale, the newest still name their views, entries are
    /// reused rather than added, and views of resources are never dropped.
    #[test]
    fn ownerless_entries_are_capped() {
        let _serial = crate::test_serial::lock();
        let mut views = Views {
            list: Vec::new(),
            index: rustc_hash::FxHashMap::default(),
            by_resource: rustc_hash::FxHashMap::default(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: rustc_hash::FxHashMap::default(),
            ownerless: std::collections::VecDeque::new(),
        };
        let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        let named = |views: &Views, words: [u32; 2], view: &View| {
            views.list.get(words[0] as usize).is_some_and(|(v, g)| *g == words[1] && v == view)
        };
        let words: Vec<[u32; 2]> = (0..10).map(|n| views.entry_kept(placed(n), 4)).collect();
        assert_eq!(views.index.len(), 4, "four kept");
        assert!(views.list.len() <= 5, "entries reused, not added: {}", views.list.len());
        for n in 0..6 {
            assert!(!named(&views, words[n], &placed(n as u32)), "entry {n} stale");
        }
        for n in 6..10 {
            assert!(named(&views, words[n], &placed(n as u32)), "entry {n} kept");
        }
        // The same view written again keeps its words.
        assert_eq!(views.entry_kept(placed(9), 4), words[9]);
        // A view of a resource is freed with the resource only.
        let shader = View::Shader(0x1234, None);
        let kept = views.entry_kept(shader.clone(), 4);
        for n in 10..40 {
            views.entry_kept(placed(n), 4);
        }
        assert!(named(&views, kept, &shader));
        assert!(views.list.len() <= 6);
        // 0 keeps them all.
        for n in 40..60 {
            views.entry_kept(placed(n), 0);
        }
        assert_eq!(views.index.len(), 1 + 4 + 20);
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn buffer_views_differing_in_padding_are_one_shape_and_offsets_stay_apart() {
        let _serial = crate::test_serial::lock();
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A raw buffer view of 17 dwords (format 0x27, raw flag), its
        // resource 0x1_0000 bytes wide; padding as a stack might leave it.
        let resource = |junk: u32, width: u32| -> [u32; 14] {
            [1, junk, 0, 0, width, 0, 1, 0x10001, 0, 1, 0, 1, 0, junk ^ 0x5a5a]
        };
        let view_desc = |junk: u32, first: u32, address: u64| -> [u32; 16] {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[0x27, 1, 0x1688, junk, first, 0, 17, 0, 1, junk.rotate_left(7)]);
            (d[10], d[11]) = (address as u32, (address >> 32) as u32);
            d[12] = 0x16;
            d
        };
        let base = 0xd_7771_0000u64;
        let kept: [u32; 14] = [1, 0, 0, 0, 0x1_0000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let mut seen = Vec::new();
        for n in 0..500u32 {
            // Other padding every time, seven offsets into one ring.
            create_placed_srv(null, &resource(n.wrapping_mul(0x9e37_79b9), 0x1_0000), &view_desc(n.wrapping_mul(0x85eb_ca6b), n % 7, base), at);
            let Some(View::Placed(false, r, d)) = view(at) else { panic!("a placed view") };
            // Padding cleared; the first element and the address kept as given
            // (folding them is VICTORY_PLACED_FOLD=1, off: it swapped clothing).
            assert_eq!(u64::from(d[10]) | u64::from(d[11]) << 32, base);
            assert_eq!((d[4], d[5], d[6], r), (n % 7, 0, 17, kept));
            assert_eq!((r[1], r[13], d[3], d[9]), (0, 0, 0, 0));
            seen.push((r, d[..10].to_vec()));
        }
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 7, "one shape for each offset, whatever the padding");
    }

    #[test]
    fn views_at_new_addresses_add_no_entries() {
        let _serial = crate::test_serial::lock();
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses; words 1 and
        // 13 are the description's padding, which placed views keep as zero.
        let resource: [u32; 14] = std::array::from_fn(|k| if k == 1 || k == 13 { 0 } else { 0x5ee0_0000 + k as u32 });
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        // (As views are kept: their padding cleared, `normal_placed`.)
        let kept = normal_placed(false, resource, desc).0;
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == kept,
            _ => false,
        };
        let entries = || views_read().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || views_read().shapes.iter().filter(|s| s.1 == kept).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            let (r, d) = normal_placed(false, resource, desc);
            assert_eq!(view(at), Some(View::Placed(false, r, d)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        let (r, d) = normal_placed(true, resource, desc);
        assert_eq!(view(at), Some(View::Placed(true, r, d)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        let (r, d) = normal_placed(false, resource, desc);
        assert_eq!(view(at), Some(View::Placed(false, r, d)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let _serial = crate::test_serial::lock();
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "win64" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "win64" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[test]
    fn copy_gather_scatter_edge_cases() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let mut src = vec![0u64; 4 * 5];
        let mut dst = vec![0u64; 4 * 5];
        let base_s = src.as_mut_ptr() as u64;
        let base_d = dst.as_mut_ptr() as u64;
        // Write 5 distinct CBVs into src slots 0..5.
        for i in 0..5u64 {
            let addr = 0x7000_0000 + i * 0x100;
            create_cbv(null, &[addr as u32, (addr >> 32) as u32, 256, 0], base_s + i * 32);
        }
        // Multi-range gather/scatter with zero-sized ranges and dst shorter than src.
        let src_starts = [base_s, base_s + 32, base_s + 2 * 32];
        let src_sizes = [1u32, 0, 3];
        let dst_starts = [base_d, base_d + 32, base_d + 3 * 32];
        let dst_sizes = [0u32, 2, 1];
        copy(
            null,
            dst_starts.len() as u32,
            dst_starts.as_ptr(),
            dst_sizes.as_ptr(),
            src_starts.len() as u32,
            src_starts.as_ptr(),
            src_sizes.as_ptr(),
            VIEWS_KIND,
        );
        // dst[0] skipped (size 0), dst[1] <= src[0], dst[2] <= src[2], dst[3] <= src[3], dst[4] untouched.
        assert_eq!(view(base_d), None);
        assert_eq!(view(base_d + 32), Some(View::Constant(0x7000_0000, 256)));
        assert_eq!(view(base_d + 2 * 32), Some(View::Constant(0x7000_0200, 256)));
        assert_eq!(view(base_d + 3 * 32), Some(View::Constant(0x7000_0300, 256)));
        assert_eq!(view(base_d + 4 * 32), None);

        // Null sizes copy exactly 1 descriptor per range.
        let mut dst2 = vec![0u64; 4 * 2];
        let base_d2 = dst2.as_mut_ptr() as u64;
        let s2 = [base_s + 32, base_s + 4 * 32];
        let d2 = [base_d2, base_d2 + 32];
        copy(null, 2, d2.as_ptr(), std::ptr::null(), 2, s2.as_ptr(), std::ptr::null(), VIEWS_KIND);
        assert_eq!(view(base_d2), Some(View::Constant(0x7000_0100, 256)));
        assert_eq!(view(base_d2 + 32), Some(View::Constant(0x7000_0400, 256)));
    }

    #[test]
    fn views_shape_and_forget_reuse_entries() {
        let mut views = Views::new();
        let s: Shape = (false, [3; 14], [4; 14]);
        let id = views.shape(s).expect("shape id");
        assert_eq!(views.shape(s), Some(id));
        match views.placed_of_shape(id, 0x1000) {
            Some(View::Placed(false, res, _)) => assert_eq!(res, [3; 14]),
            other => panic!("unexpected view: {other:?}"),
        }

        let res = 0xfeed_0001usize;
        let words = views_write().entry(View::Shader(res, None));
        assert_eq!(views_read().entry_of(&View::Shader(res, None)), Some(words));
        forget(res);
        assert_eq!(views_read().entry_of(&View::Shader(res, None)), None);
    }

    #[test]
    fn entry_kept_and_free_ownerless_reuse_slots() {
        let mut views = Views::new();
        let v0 = View::Constant(0x1000, 64);
        let v1 = View::Constant(0x2000, 64);
        let v2 = View::Constant(0x3000, 64);

        let w0 = views.entry_kept(v0.clone(), 2);
        assert_eq!(views.entry_kept(v0.clone(), 2), w0);
        let w1 = views.entry_kept(v1.clone(), 2);
        assert_ne!(w0[0], w1[0]);
        let w2 = views.entry_kept(v2.clone(), 2);
        // Cap of 2 evicted v0.
        assert_eq!(views.entry_of(&v0), None);
        assert_eq!(views.entry_of(&v1), Some(w1));
        assert_eq!(views.entry_of(&v2), Some(w2));
        // Re-inserting v0 reuses the freed slot with a bumped generation.
        let w0_new = views.entry_kept(v0, 2);
        assert_eq!(w0_new[0], w0[0]);
        assert!(w0_new[1] > w0[1]);
    }
}


/// The shader-visible view heap `this` is, as `(first descriptor, count,
/// bytes per descriptor)`; `None` for a sampler heap or one shaders cannot see.
pub(crate) fn view_heap_of(this: This) -> Option<(u64, u32, u64)> {
    if this.is_null() {
        return None;
    }
    let heap = heap(this);
    let visible = heap.desc.flags & SHADER_VISIBLE != 0 && heap.desc.kind == VIEWS_KIND;
    let step = increment(heap.desc.kind)?;
    visible.then_some((heap.start, heap.desc.count, u64::from(step)))
}

/// Where a shader-visible sampler heap's descriptors are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SamplerHeap {
    /// In a mirror of ours: the device address of the first one, fixed for the heap's life.
    Ours(u64),
    /// In memory of ours the device cannot address (no mirror could be made).
    Unmirrored,
    /// In the title's own memory: its address and size in bytes, to be imported like any other.
    Placed { start: u64, bytes: u64 },
}

/// The shader-visible sampler heap `this` is; `None` for any other heap.
pub(crate) fn sampler_heap_of(this: This) -> Option<SamplerHeap> {
    if this.is_null() {
        return None;
    }
    let heap = heap(this);
    if !heap.samplers() || heap.desc.flags & SHADER_VISIBLE == 0 {
        return None;
    }
    let Some(memory) = heap.memory.as_ref() else {
        let bytes = u64::from(increment(SAMPLERS)?) * u64::from(heap.desc.count.max(1));
        return Some(SamplerHeap::Placed { start: heap.start, bytes });
    };
    Some(memory.device().map_or(SamplerHeap::Unmirrored, |p| SamplerHeap::Ours(p.device_address)))
}

/// Tests elsewhere: `f` with a shader-visible sampler heap of `count` over the memory at `address`, released after it.
#[cfg(test)]
pub(crate) fn with_placed_sampler_heap(address: u64, count: u32, f: impl FnOnce(This)) {
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let desc = HeapDesc { kind: SAMPLERS, count, flags: SHADER_VISIBLE, nodes: 0 };
    let extended = Extended(desc, Placement { address, size: u64::from(count) * 16 });
    let mut heap = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut heap), object::S_OK);
    f(heap);
    release(heap);
}
