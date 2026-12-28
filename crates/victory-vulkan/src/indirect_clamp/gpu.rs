//! The clamp's device side: the compute pipelines, the scratch ring, the
//! statistics slots, and the dispatches of one [`Batch`].

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;
use smallvec::SmallVec;

use super::big_table::{self, ENTRY_BYTES, ENTRY_WORDS, EntrySpec};
use super::dedup::RingCursor;
use super::log::{
    Args, BATCHES, BIG_TABLE_DISPATCHES, DISPATCHES, DRAW_BATCHES, GROUPS, Note, RECORDS, SAMPLES, TABLE_DISPATCHES,
    account,
};
pub use super::log::{Namer, set_namer};
pub use super::replay::Replay;
use super::shader::{PUSH_BYTES, SPIRV};
use super::pipelines::{big_table_pipeline, pipeline, push_layout, table_pipeline};
use super::table::{self, Addresses, Rule, Targets};
use super::{Batch, Group, Kind, Limits, Map};
use crate::command::{Barrier, CommandBuffer};
use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;
use crate::stream_opt::WorkStages;

/// Scratch ring bytes: a batch is 12 bytes a record, so even a 479-draw run
/// is a few KiB; the ring is only a landing area that is reused at once.
pub(crate) const RING_BYTES: u64 = 8 << 20;
/// Headroom kept before a wrapped cursor may overwrite a dedup-reused ring copy.
pub(crate) const RING_MARGIN: u64 = RING_BYTES / 4;
/// Upload ring bytes for `big_table` entry tables (48 bytes/entry, ~174k entries).
const TABLE_RING_BYTES: u64 = 8 << 20;
/// Statistics slots; a batch takes the next one, modulo.
const SLOTS: usize = 1024;
/// Bytes of one slot: four counter words (`clamped`/absurd, zeroed, count
/// clamped, samples taken), then four sample records of `x, y, z, index`.
pub(crate) const SLOT_BYTES: u64 = 80;
/// Default `VICTORY_INDIRECT_MESH_MAX`: most mesh groups one record may name.
/// The largest legitimate record measured in the title is 37x1x1.
pub const DEFAULT_MESH_MAX: u64 = 65_536;
/// The statistics are read from the host at most this often.
const SCAN_EVERY: Duration = Duration::from_secs(2);

/// The mesh sanity cap (`VICTORY_INDIRECT_MESH_MAX`, 0 = none).
fn mesh_max() -> u64 {
    std::env::var("VICTORY_INDIRECT_MESH_MAX")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_MESH_MAX)
}

/// Default `VICTORY_INDIRECT_DISPATCH_MAX`: most workgroups one indirect dispatch record may
/// name. The largest measured in the title is 115,200 (`CS_FinalGather_*`; a 4K screen in 8x8
/// tiles is 129,600): 4M is 32x that, and a few hundred ms of the costliest kernel, where a
/// garbage count under the axis limit (2^31-1) is billions of groups and an Xid 109.
pub const DEFAULT_DISPATCH_MAX: u64 = 1 << 22;

/// The dispatch sanity cap (`VICTORY_INDIRECT_DISPATCH_MAX`, 0 = none).
fn dispatch_max() -> u64 {
    std::env::var("VICTORY_INDIRECT_DISPATCH_MAX")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_DISPATCH_MAX)
}

/// The dispatch limits: the device's axes, and the sanity cap `cap` as the total (0 = none).
pub(crate) fn dispatch_limits(axis: [u32; 3], cap: u64) -> Limits {
    Limits { axis, total: if cap == 0 { u64::MAX } else { cap } }
}

pub(super) struct Resources {
    device_raw: u64,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// The vertex-draw shader (`draw::SPIRV`); `None` leaves vertex draws unclamped.
    draw_pipeline: Option<vk::Pipeline>,
    /// The range-table shader and its wider layout (`VICTORY_CLAMP_TABLE`, [`table`]); `None`
    /// records one push and dispatch a range.
    table: Option<(vk::PipelineLayout, vk::Pipeline)>,
    /// Extended upload-ring range-table shader (`VICTORY_CLAMP_BIG_TABLE`, [`big_table`]).
    big_table: Option<(vk::PipelineLayout, vk::Pipeline)>,
    table_ring: Option<Heap>,
    table_cursor: Mutex<u64>,
    /// `VICTORY_INDIRECT_DRAW_MAX` as the shader's total.
    draw_total: u64,
    ring: Heap,
    stats: Heap,
    cursor: Mutex<RingCursor>,
    slot: AtomicU64,
    mesh: Limits,
    dispatch: Limits,
    notes: Mutex<Vec<Option<Note>>>,
    last_scan: Mutex<Instant>,
}

// SAFETY: the heaps' mappings are plain host pointers the owner reads with
// volatile loads; the Vulkan handles are numbers; nothing here is freed
// while the process lives.
unsafe impl Send for Resources {}
// SAFETY: as above.
unsafe impl Sync for Resources {}

static RES: Mutex<Option<Option<Arc<Resources>>>> = Mutex::new(None);

fn limits(device: &Device) -> (Limits, Limits) {
    let inst = device.instance();
    let phys = device.physical();
    // SAFETY: plain property queries on the device's own adapter.
    let core = unsafe { inst.get_physical_device_properties(phys) }.limits;
    let dispatch = dispatch_limits(core.max_compute_work_group_count, dispatch_max());
    let mut mesh = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
    let mesh_limits = if device.extensions.mesh_shader {
        let mut p2 = vk::PhysicalDeviceProperties2 { p_next: std::ptr::from_mut(&mut mesh).cast(), ..Default::default() };
        // SAFETY: the extension is enabled, so the struct is chainable.
        unsafe { inst.get_physical_device_properties2(phys, &mut p2) };
        let m = mesh;
        // A mesh draw is held to the tighter of the task and mesh limits:
        // which stage the bound pipeline has is not known here.
        let min3 = |a: [u32; 3], b: [u32; 3]| [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
        let hw = u64::from(
            m.max_mesh_work_group_total_count
                .min(m.max_task_work_group_total_count),
        );
        let cap = mesh_max();
        let limits = Limits {
            axis: min3(m.max_mesh_work_group_count, m.max_task_work_group_count),
            total: if cap == 0 { hw } else { hw.min(cap) },
        };
        if super::one_dim::enabled() { limits.one_dimension() } else { limits }
    } else {
        dispatch
    };
    (mesh_limits, dispatch)
}

fn build(device: &Device) -> Result<Resources, String> {
    if !device.extensions.buffer_device_address {
        return Err("no buffer device address".to_owned());
    }
    let raw = device.device();
    let layout = push_layout(device, PUSH_BYTES)?;
    let main = pipeline(device, SPIRV, layout)?;
    let draw_pipeline = if super::draws_enabled() {
        pipeline(device, super::draw::SPIRV, layout)
            .inspect_err(|why| tracing::warn!(%why, "indirect clamp: no draw shader, indirect vertex draws are not checked"))
            .ok()
    } else {
        None
    };
    // SAFETY: the heaps live in `Resources`, which is never dropped.
    let ring = unsafe { device.heap(Class::Device, RING_BYTES)? };
    // The recorder reads a slot's counters back once a batch: in cached memory with the table form
    // on (the shader adds to them only when it zeroes or cuts something).
    let cached = table::enabled()
        .then(|| unsafe { device.heap_cached_addressed(SLOTS as u64 * SLOT_BYTES) }.ok())
        .flatten();
    let stats = match cached {
        Some(heap) => heap,
        None => unsafe { device.heap(Class::Upload, SLOTS as u64 * SLOT_BYTES)? },
    };
    let (Some(_), Some(_), Some(p)) = (ring.address(), stats.address(), stats.pointer()) else {
        return Err("the ring or the statistics have no address".to_owned());
    };
    // SAFETY: the statistics heap is mapped and at least `SLOTS * SLOT_BYTES` bytes.
    unsafe { std::ptr::write_bytes(p.as_ptr(), 0, SLOTS * SLOT_BYTES as usize) };
    let (mesh, dispatch) = limits(device);
    let draw_total = super::draw::total(super::draw::draw_max());
    let table = table_pipeline(device);
    let (big_table, table_ring) = match big_table_pipeline(device) {
        Some(pipe) => match unsafe { device.heap(Class::Upload, TABLE_RING_BYTES) } {
            Ok(heap) if heap.address().is_some() && heap.pointer().is_some() => (Some(pipe), Some(heap)),
            Ok(_) => {
                tracing::warn!("indirect clamp: big range-table upload ring has no address or mapping");
                (None, None)
            }
            Err(why) => {
                tracing::warn!(%why, "indirect clamp: no big range-table upload ring");
                (None, None)
            }
        },
        None => (None, None),
    };
    tracing::info!(
        ?mesh,
        ?dispatch,
        draw_total,
        draws = draw_pipeline.is_some(),
        table = table.is_some(),
        big_table = big_table.is_some(),
        "indirect clamp ready"
    );
    Ok(Resources {
        device_raw: raw.handle().as_raw(),
        layout,
        pipeline: main,
        draw_pipeline,
        table,
        big_table,
        table_ring,
        table_cursor: Mutex::new(0),
        draw_total,
        ring,
        stats,
        cursor: Mutex::new(RingCursor::default()),
        slot: AtomicU64::new(0),
        mesh,
        dispatch,
        notes: Mutex::new((0..SLOTS).map(|_| None).collect()),
        last_scan: Mutex::new(Instant::now()),
    })
}

pub(super) fn resources(device: &Device) -> Option<Arc<Resources>> {
    let mut guard = RES.lock();
    let raw = device.device().handle().as_raw();
    if let Some(Some(r)) = guard.as_ref()
        && r.device_raw != raw
    {
        *guard = None;
    }
    if guard.is_none() {
        *guard = Some(match build(device) {
            Ok(r) => Some(Arc::new(r)),
            Err(why) => {
                tracing::warn!(%why, "indirect clamp unavailable: indirect counts are not checked");
                None
            }
        });
    }
    guard.as_ref().and_then(|r| r.clone())
}

impl Resources {
    /// Whether there is a shader for vertex-draw records.
    pub(super) fn clamps_draws(&self) -> bool {
        self.draw_pipeline.is_some()
    }

    pub(super) fn ring_buffer(&self) -> Option<vk::Buffer> {
        self.ring.buffer()
    }

    pub(super) fn has_big_table(&self) -> bool {
        self.big_table.is_some() && self.table_ring.is_some()
    }

    pub(super) fn ring_cursor(&self) -> RingCursor {
        *self.cursor.lock()
    }

    /// `(offset, wrapped, epoch)`: if `wrapped`, the ring restarted at 0, so older contents may still be read.
    pub(super) fn alloc_epoch(&self, bytes: u64) -> Option<(u64, bool, u64)> {
        if bytes > RING_BYTES / 2 {
            return None;
        }
        let mut cur = self.cursor.lock();
        let (at, wrapped) = if cur.offset + bytes > RING_BYTES {
            cur.epoch = cur.epoch.wrapping_add(1);
            cur.offset = bytes;
            (0, true)
        } else {
            let at = cur.offset;
            cur.offset += bytes;
            (at, false)
        };
        Some((at, wrapped, cur.epoch))
    }

    fn alloc_table(&self, entries: usize) -> Option<(u64, *mut u32)> {
        let bytes = entries as u64 * ENTRY_BYTES;
        if bytes == 0 || bytes > TABLE_RING_BYTES / 2 {
            return None;
        }
        let heap = self.table_ring.as_ref()?;
        let base_addr = heap.address()?;
        let base_ptr = heap.pointer()?.as_ptr();
        let mut cur = self.table_cursor.lock();
        let off = if *cur + bytes > TABLE_RING_BYTES {
            *cur = bytes;
            0
        } else {
            let off = *cur;
            *cur += bytes;
            off
        };
        // SAFETY: `off + bytes <= TABLE_RING_BYTES`, and `ENTRY_BYTES` (48) is a multiple of 4.
        Some((base_addr + off, unsafe { base_ptr.add(off as usize).cast::<u32>() }))
    }
}

/// Reads the statistics slots and turns growth into counters and log lines
/// (`log::account`), at most every [`SCAN_EVERY`].
pub(super) fn scan() {
    let Some(r) = RES.try_lock().and_then(|g| g.as_ref().and_then(|r| r.clone())) else {
        return;
    };
    {
        let mut last = r.last_scan.lock();
        if last.elapsed() < SCAN_EVERY {
            return;
        }
        *last = Instant::now();
    }
    let Some(base) = r.stats.pointer() else { return };
    let used = (r.slot.load(Relaxed) as usize).min(SLOTS);
    let mut notes = r.notes.lock();
    let words = SLOT_BYTES as usize / 4;
    for (slot, note) in notes.iter_mut().enumerate().take(used) {
        let Some(note) = note else { continue };
        let mut now = [0u32; 4 + 4 * SAMPLES as usize];
        for (k, w) in now.iter_mut().enumerate() {
            // SAFETY: inside the mapped statistics heap; the GPU may be
            // adding to it, which a volatile word read tolerates.
            *w = unsafe { base.as_ptr().cast::<u32>().add(slot * words + k).read_volatile() };
        }
        account(note, &now);
    }
}

pub(crate) fn push_bytes(
    src: u64,
    dst: u64,
    count_src: u64,
    count_dst: u64,
    stats: u64,
    records: u32,
    limits: &Limits,
) -> [u8; PUSH_BYTES as usize] {
    let mut b = [0u8; PUSH_BYTES as usize];
    for (i, v) in [src, dst, count_src, count_dst, stats].into_iter().enumerate() {
        b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
    }
    let words = [
        records,
        limits.axis[0],
        limits.axis[1],
        limits.axis[2],
        limits.total as u32,
        (limits.total >> 32) as u32,
    ];
    for (i, w) in words.into_iter().enumerate() {
        b[40 + i * 4..44 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    b
}

/// Clamp batches recorded with no barrier in front (`VICTORY_DISPATCH_BARRIERS=title`).
pub static ELIDED_PRE: AtomicU64 = AtomicU64::new(0);

/// The barrier in front of a batch: before it, the culling kernels that wrote the records (and
/// the draws that read the ring's last contents) are ordered before the clamp.
///
/// `All` (default): everything, `ALL_COMMANDS`. `Title`: the title's own barrier already ordered
/// the writers of the records before the command the batch stands in front of (the batch is
/// recorded after it), so only work recorded since that barrier (`dirty`) is waited for, and
/// everything when the ring wrapped (a draw or dispatch of the previous lap may still read it).
pub(crate) fn pre_barrier(mode: super::Barriers, wrapped: bool, dirty: WorkStages, covered: bool) -> Option<Barrier> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let dst = (S::COMPUTE_SHADER, A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE);
    let (src_stage, src_access) = if mode == super::Barriers::All || wrapped || !covered {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else if dirty.is_empty() {
        return None;
    } else {
        dirty.src_scope()
    };
    Some(Barrier::MemoryScoped { src_stage, dst_stage: dst.0, src_access, dst_access: dst.1 })
}

pub(crate) fn address(device: &Device, buffer: vk::Buffer) -> u64 {
    let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: every title buffer is made with `SHADER_DEVICE_ADDRESS` (heap
    // and import buffers alike) on a device that enabled the feature.
    unsafe { device.device().get_buffer_device_address(&info) }
}

/// One group scheduled to run in a clamp pass with its final ring offsets.
#[derive(Clone, Copy)]
pub(super) struct ActiveGroup<'a> {
    pub(super) group: &'a Group,
    /// Absolute offset inside the scratch ring.
    pub(super) dst: u64,
    /// Absolute offset of the clamped count word inside the scratch ring (0 when uncounted).
    pub(super) count_dst: u64,
}

/// One batch's active (non-deduped) groups inside a clamp pass.
pub(super) struct ActiveBatch<'a, 'g> {
    pub(super) batch: &'a Batch,
    pub(super) groups: &'g [ActiveGroup<'a>],
    /// Original batch base offset when all groups are present at their relative offsets.
    pub(super) batch_base: Option<u64>,
}

fn alloc_stats<F: FnMut(vk::Buffer) -> u64>(
    res: &Resources,
    batch: &Batch,
    groups: &[ActiveGroup<'_>],
    writers: &[u64],
    addr: &mut Addresses<F>,
) -> u64 {
    let slot = res.slot.fetch_add(1, Relaxed) as usize % SLOTS;
    let mut seen = [0u32; 4];
    if let Some(p) = res.stats.pointer() {
        for (k, s) in seen.iter_mut().enumerate() {
            // SAFETY: inside the mapped statistics heap.
            *s = unsafe {
                p.as_ptr().cast::<u32>().add(slot * (SLOT_BYTES as usize / 4) + k).read_volatile()
            };
        }
    }
    res.notes.lock()[slot] = Some(Note {
        kind: batch.kind,
        writers: SmallVec::from_slice(writers),
        consumers: SmallVec::from_slice(&batch.consumers),
        seen,
        args: Args::new(groups.iter().map(|ag| (addr.of(ag.group.src) + ag.group.src_offset, ag.group.records))),
    });
    res.stats.address().unwrap_or(0) + slot as u64 * SLOT_BYTES
}

fn account_batch(kind: Kind, groups: &[ActiveGroup<'_>]) {
    BATCHES.fetch_add(1, Relaxed);
    if kind == Kind::Draw {
        DRAW_BATCHES.fetch_add(1, Relaxed);
    }
    GROUPS.fetch_add(groups.len() as u64, Relaxed);
    RECORDS.fetch_add(groups.iter().map(|ag| u64::from(ag.group.records)).sum::<u64>(), Relaxed);
}

/// Records all batches of one clamp pass (between its shared pre and post barriers).
/// Uses `big_table` when `batches.len() > 1` or total table slots exceed `table::SLOTS`.
pub(super) fn record_pass(
    commands: &CommandBuffer<'_>,
    res: &Resources,
    batches: &[ActiveBatch<'_, '_>],
    writers: &[u64],
    addr_cache: &mut Map<vk::Buffer, u64>,
    bound: &mut vk::Pipeline,
) {
    if batches.is_empty() {
        return;
    }
    let total_slots: usize = batches
        .iter()
        .map(|b| b.groups.iter().map(|ag| 1 + usize::from(ag.group.count.is_some())).sum::<usize>())
        .sum();
    let total_entries: usize = batches.iter().map(|b| b.groups.len()).sum();
    if res.has_big_table()
        && (batches.len() > 1 || total_slots > table::SLOTS)
        && record_big_table(commands, res, batches, total_entries, writers, addr_cache, bound)
    {
        return;
    }
    for ab in batches {
        if let Some(base) = ab.batch_base {
            record(commands, res, ab.batch, base, writers, addr_cache, bound);
        } else {
            let mini = Batch {
                start: ab.batch.start,
                kind: ab.batch.kind,
                groups: ab
                    .groups
                    .iter()
                    .map(|ag| Group { dst: ag.dst, count_dst: ag.count_dst, ..*ag.group })
                    .collect(),
                bytes: 0,
                consumers: ab.batch.consumers.clone(),
                records: None,
            };
            record(commands, res, &mini, 0, writers, addr_cache, bound);
        }
    }
}

fn record_big_table(
    commands: &CommandBuffer<'_>,
    res: &Resources,
    batches: &[ActiveBatch<'_, '_>],
    total_entries: usize,
    writers: &[u64],
    addr_cache: &mut Map<vk::Buffer, u64>,
    bound: &mut vk::Pipeline,
) -> bool {
    let Some((layout, pipeline)) = res.big_table else { return false };
    let ring_base = res.ring.address().unwrap_or(0);
    let mut specs = SmallVec::<[EntrySpec; 32]>::with_capacity(total_entries);
    for ab in batches {
        for ag in ab.groups {
            let spec = EntrySpec {
                kind: ab.batch.kind,
                src: ag.group.src,
                src_offset: ag.group.src_offset,
                dst: ring_base + ag.dst,
                stats: 0,
                count: ag.group.count,
                count_dst: if ag.group.count.is_some() { ring_base + ag.count_dst } else { 0 },
                records: ag.group.records,
                words: ag.group.words,
            };
            if !big_table::can_encode(&spec) {
                return false;
            }
            specs.push(spec);
        }
    }
    let Some((table_addr, table_ptr)) = res.alloc_table(specs.len()) else { return false };
    let device = commands.backend_device();
    let mut addr = Addresses::new(|buffer| {
        if buffer == vk::Buffer::null() {
            return 0;
        }
        *addr_cache.entry(buffer).or_insert_with(|| address(device, buffer))
    });
    let mut cursor = 0usize;
    for ab in batches {
        let stats_addr = alloc_stats(res, ab.batch, ab.groups, writers, &mut addr);
        for spec in &mut specs[cursor..cursor + ab.groups.len()] {
            spec.stats = stats_addr;
        }
        cursor += ab.groups.len();
        account_batch(ab.batch.kind, ab.groups);
    }
    let raw = device.device();
    let cb = commands.raw();
    // Unconditionally invalidate: raw bind/push bypass `CommandBuffer::state`
    // and fold tracking, and an incompatible layout push disturbs all push words.
    commands.invalidate_compute_raw();
    if *bound != pipeline {
        *bound = pipeline;
        // SAFETY: recording is open outside a pass; pipeline and layout match.
        unsafe { raw.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline) };
    }
    let rules = big_table::Rules { mesh: res.mesh, dispatch: res.dispatch, draw_total: res.draw_total };
    // SAFETY: `alloc_table` reserved `specs.len() * ENTRY_BYTES` in the mapped upload ring.
    let table_out = unsafe { std::slice::from_raw_parts_mut(table_ptr, specs.len() * ENTRY_WORDS) };
    let made = big_table::dispatches(&specs, table_addr, table_out, &rules, &mut addr, |push, groups| {
        // SAFETY: push block matches `big_table::PUSH_BYTES`; upload writes precede submit.
        unsafe {
            raw.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            raw.cmd_dispatch(cb, groups, 1, 1);
        }
    });
    DISPATCHES.fetch_add(u64::from(made), Relaxed);
    BIG_TABLE_DISPATCHES.fetch_add(u64::from(made), Relaxed);
    true
}

/// Records `batch`'s dispatches, its copies landing at `base` of the ring. The barriers around them
/// are the caller's ([`super::replay`]).
pub(super) fn record(
    commands: &CommandBuffer<'_>,
    res: &Resources,
    batch: &Batch,
    base: u64,
    writers: &[u64],
    addr_cache: &mut Map<vk::Buffer, u64>,
    bound: &mut vk::Pipeline,
) {
    let device = commands.backend_device();
    let (limits, plain) = match batch.kind {
        Kind::Mesh => (res.mesh, res.pipeline),
        Kind::Dispatch => (res.dispatch, res.pipeline),
        // `run` refused a draw batch without the draw shader.
        Kind::Draw => (res.dispatch, res.draw_pipeline.unwrap_or(res.pipeline)),
    };
    let (layout, pipeline) = res.table.unwrap_or((res.layout, plain));
    let mut addr = Addresses::new(|buffer| {
        if buffer == vk::Buffer::null() {
            return 0;
        }
        *addr_cache.entry(buffer).or_insert_with(|| address(device, buffer))
    });
    let active: SmallVec<[ActiveGroup<'_>; 16]> = batch
        .groups
        .iter()
        .map(|g| ActiveGroup { group: g, dst: base + g.dst, count_dst: base + g.count_dst })
        .collect();
    let stats_addr = alloc_stats(res, batch, &active, writers, &mut addr);
    let ring_addr = res.ring.address().unwrap_or(0) + base;
    let raw = device.device();
    let cb = commands.raw();
    // Unconditionally invalidate: raw bind/push bypass `CommandBuffer::state`
    // and fold tracking, and an incompatible layout push disturbs all push words.
    commands.invalidate_compute_raw();
    if *bound != pipeline {
        *bound = pipeline;
        // SAFETY: recording is open outside a pass; the pipeline and layout match.
        unsafe { raw.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline) };
    }
    let targets = Targets { ring: ring_addr, stats: stats_addr };
    let rule = Rule { limits: &limits, draw_total: res.draw_total };
    let made = table::dispatches(batch, targets, rule, res.table.is_some(), &mut addr, |push, groups| {
        // SAFETY: as above; the push block is exactly the layout's range.
        unsafe {
            raw.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            raw.cmd_dispatch(cb, groups, 1, 1);
        }
    });
    DISPATCHES.fetch_add(u64::from(made), Relaxed);
    if res.table.is_some() {
        TABLE_DISPATCHES.fetch_add(u64::from(made), Relaxed);
    }
    account_batch(batch.kind, &active);
}
