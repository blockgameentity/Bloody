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

mod create;
pub(crate) use create::{copy_simple, create_cbv, create_placed_srv, create_placed_uav, create_sampler, create_sampler_x, create_srv, create_uav};
#[cfg(test)]
use create::normal_placed;
mod table;
pub(crate) use table::{RecordKind, constant_view, placed_record, placed_shape, record_kind};
use table::{CONSTANT, GENERATIONS, KIND_SHIFT, NAMED_WHOLE, PLACED, PLACED_ADDRESS_BITS, Shape, VIEW_TAG, Views, constant_of, constant_words, inline, payload, placed_words, shape_id, shape_of, views_read, views_write, words_for};
#[cfg(test)]
use table::CONSTANT_ADDRESS_BITS;
mod record;
pub(crate) use record::{entry_frees, forget, frees_ptr, names_table_entry, note_freed, prefetch_frees, record_at, view, view_of_record};
use record::{FREES, placed_words_for, record, record_non_uav, view_at, words, write_record_slot};
#[cfg(test)]
pub(crate) use record::test_record;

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
mod numbers;
pub(crate) use table::fields as view_fields;
mod entry_cache;
#[cfg(test)]
mod hooks_bench;
#[cfg(test)]
mod live_bench;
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
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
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
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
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
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_COPY);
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
            create::copy_run(n, to, from, kind);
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
    crate::list::stamp_late::before_release(this);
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
mod tests;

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
