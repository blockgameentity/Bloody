//! The clamp's device side: the compute pipelines, the scratch ring, the
//! statistics slots, and the replay that records a [`Batch`] and redirects
//! the commands it covers.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;

use super::log::{Args, BATCHES, DISPATCHES, DRAW_BATCHES, GROUPS, Note, RECORDS, SAMPLES, SKIPPED, TABLE_DISPATCHES, account};
pub use super::log::{Namer, set_namer};
use super::shader::{PUSH_BYTES, SPIRV};
use super::pipelines::{pipeline, push_layout, table_pipeline};
use super::table::{self, Addresses, Rule, Targets};
use super::{Batch, Kind, Limits, Plan};
use crate::command::{Barrier, CommandBuffer};
use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;
use crate::stream::Command;
use crate::stream_opt::WorkStages;

/// Scratch ring bytes: a batch is 12 bytes a record, so even a 479-draw run
/// is a few KiB; the ring is only a landing area that is reused at once.
const RING_BYTES: u64 = 8 << 20;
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

struct Resources {
    device_raw: u64,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// The vertex-draw shader (`draw::SPIRV`); `None` leaves vertex draws unclamped.
    draw_pipeline: Option<vk::Pipeline>,
    /// The range-table shader and its wider layout (`VICTORY_CLAMP_TABLE`, [`table`]); `None`
    /// records one push and dispatch a range.
    table: Option<(vk::PipelineLayout, vk::Pipeline)>,
    /// `VICTORY_INDIRECT_DRAW_MAX` as the shader's total.
    draw_total: u64,
    ring: Heap,
    stats: Heap,
    cursor: AtomicU64,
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
        let mut p2 = vk::PhysicalDeviceProperties2::default();
        p2.p_next = std::ptr::from_mut(&mut mesh).cast();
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
    tracing::info!(?mesh, ?dispatch, draw_total, draws = draw_pipeline.is_some(), table = table.is_some(), "indirect clamp ready");
    Ok(Resources {
        device_raw: raw.handle().as_raw(),
        layout,
        pipeline: main,
        draw_pipeline,
        table,
        draw_total,
        ring,
        stats,
        cursor: AtomicU64::new(0),
        slot: AtomicU64::new(0),
        mesh,
        dispatch,
        notes: Mutex::new((0..SLOTS).map(|_| None).collect()),
        last_scan: Mutex::new(Instant::now()),
    })
}

fn resources(device: &Device) -> Option<Arc<Resources>> {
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
    /// `(offset, wrapped)`: the ring restarted at 0, so its old contents may still be read.
    fn alloc(&self, bytes: u64) -> Option<(u64, bool)> {
        if bytes > RING_BYTES / 2 {
            return None;
        }
        let mut cur = self.cursor.load(Relaxed);
        loop {
            let (at, next, wrapped) = if cur + bytes > RING_BYTES {
                (0, bytes, true)
            } else {
                (cur, cur + bytes, false)
            };
            match self.cursor.compare_exchange_weak(
                cur,
                next,
                std::sync::atomic::Ordering::AcqRel,
                Relaxed,
            ) {
                Ok(_) => return Some((at, wrapped)),
                Err(actual) => cur = actual,
            }
        }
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

/// One stream's replay of a [`Plan`].
pub struct Replay<'p> {
    plan: &'p Plan,
    bases: Vec<Option<u64>>,
    ring: vk::Buffer,
    writers: Vec<u64>,
    /// Whether the last title memory barrier made writes visible to a compute storage read.
    covered: bool,
    /// Cached `VICTORY_CLAMP_PRE` scoped toggle for this stream recording.
    scope_enabled: bool,
    /// Cached device clamp resources for this stream recording (avoids locking `RES` per batch).
    cached_res: Option<(u64, Option<Arc<Resources>>)>,
    /// Per-stream buffer device address cache (buffers stay live for the recording).
    addr_cache: std::collections::HashMap<vk::Buffer, u64>,
    /// The stages with work no recorded title barrier ordered before a compute read yet
    /// (`VICTORY_CLAMP_PRE=scoped`, [`super::scope`]) and the commands already noted into it.
    since: super::scope::Since,
    noted: usize,
}

impl<'p> Replay<'p> {
    /// A replay with nothing recorded yet.
    pub fn new(plan: &'p Plan) -> Self {
        super::log::SKIPPED_NULL.fetch_add(u64::from(plan.skipped_null), Relaxed);
        Replay {
            plan,
            bases: if plan.batches.is_empty() { Vec::new() } else { vec![None; plan.batches.len()] },
            ring: vk::Buffer::null(),
            writers: Vec::new(),
            covered: false,
            scope_enabled: super::scope::enabled(),
            cached_res: None,
            addr_cache: std::collections::HashMap::new(),
            since: super::scope::Since::new(),
            noted: 0,
        }
    }

    /// Notes the commands before `upto` as work (once each), for the scoped drain.
    #[inline]
    pub fn note_work_upto(&mut self, commands: &[Command], upto: usize) {
        if !self.scope_enabled || self.plan.batches.is_empty() {
            return;
        }
        let end = upto.min(commands.len());
        while self.noted < end {
            let cmd = &commands[self.noted];
            if crate::bisect::enabled(cmd, self.noted) {
                self.since.work(cmd);
            }
            self.noted += 1;
        }
    }

    /// Notes barriers as recorded (after elision and narrowing), for the scoped drain.
    #[inline]
    pub fn note_recorded(&mut self, barriers: &[Barrier]) {
        if self.scope_enabled && !self.plan.batches.is_empty() && crate::bisect::barriers_enabled() {
            barriers.iter().for_each(|b| self.since.barrier(b));
        }
    }

    /// Remembers a compute pipeline bind, to name the likely writer of args.
    pub fn note_compute_bind(&mut self, pipeline: vk::Pipeline) {
        let raw = pipeline.as_raw();
        self.writers.retain(|w| *w != raw);
        self.writers.push(raw);
        if self.writers.len() > 3 {
            self.writers.remove(0);
        }
    }

    /// Notes a title barrier command (as recorded, after any elision): [`super::Barriers::Title`]
    /// leans on it for the clamp's own read of the records, which only a barrier whose consumer
    /// side includes a compute shader storage read provides ([`super::covers_clamp_read`]).
    pub fn note_barriers(&mut self, barriers: &[Barrier]) {
        if barriers.iter().any(super::covers_clamp_read) {
            self.covered = true;
        } else if barriers.iter().any(|b| !matches!(b, Barrier::Image { .. })) {
            self.covered = false;
        }
    }

    /// Whether the plan has a batch in front of command `index`.
    #[inline]
    pub fn starts_batch(&self, index: usize) -> bool {
        self.plan.batch_at(index).is_some()
    }

    /// Records the batches in front of `index`, if the plan has any and the
    /// device can run them (the pass must be closed). Returns whether it recorded one,
    /// which is when the caller must put back its own compute state.
    ///
    /// `dirty` is the work recorded since the stream's last barrier: in
    /// [`super::Barriers::Title`] mode the batch waits for that and nothing else.
    pub fn run(&mut self, commands: &CommandBuffer<'_>, index: usize, dirty: WorkStages) -> bool {
        let plan = self.plan;
        let mut ran = false;
        for (b, batch) in plan.batches_at(index) {
            ran |= self.run_one(commands, b, batch, dirty);
        }
        ran
    }

    fn run_one(&mut self, commands: &CommandBuffer<'_>, b: usize, batch: &Batch, dirty: WorkStages) -> bool {
        if commands.pass_is_open() {
            return false;
        }
        let device = commands.backend_device();
        let dev_raw = device.device().handle().as_raw();
        let res = match &self.cached_res {
            Some((cached_dev, res)) if *cached_dev == dev_raw => res.as_ref(),
            _ => {
                let loaded = resources(device);
                self.cached_res = Some((dev_raw, loaded));
                self.cached_res.as_ref().and_then(|(_, r)| r.as_ref())
            }
        };
        let Some(res) = res else {
            SKIPPED.fetch_add(1, Relaxed);
            return false;
        };
        if batch.kind == Kind::Draw && res.draw_pipeline.is_none() {
            SKIPPED.fetch_add(1, Relaxed);
            return false;
        }
        let Some((base, wrapped)) = res.alloc(batch.bytes) else {
            SKIPPED.fetch_add(1, Relaxed);
            return false;
        };
        let Some(ring_buffer) = res.ring.buffer() else {
            return false;
        };
        self.ring = ring_buffer;
        record(
            commands,
            device,
            res,
            batch,
            (base, wrapped),
            &self.writers,
            (dirty, self.covered),
            self.scope_enabled,
            &self.since,
            &mut self.addr_cache,
        );
        self.bases[b] = Some(base);
        true
    }

    /// The command to record in place of `command` once its batch ran.
    pub fn rewrite(&self, index: usize, command: &Command) -> Option<Command> {
        let r = self.plan.redirect(index)?;
        let base = self.bases[r.batch]?;
        let ring = self.ring;
        let at = base + r.dst;
        let count_at = r.count_dst.map(|c| base + c);
        Some(match command {
            Command::DrawMeshTasksIndirect { count, .. } => Command::DrawMeshTasksIndirect {
                buffer: ring,
                offset: at,
                count: *count,
            },
            Command::DrawMeshTasksIndirectCount { max_count, .. } => {
                Command::DrawMeshTasksIndirectCount {
                    buffer: ring,
                    offset: at,
                    count_buffer: ring,
                    count_offset: count_at?,
                    max_count: *max_count,
                }
            }
            Command::DispatchIndirect { .. } => Command::DispatchIndirect {
                buffer: ring,
                offset: at,
            },
            Command::DrawIndirect { count, .. } => Command::DrawIndirect { buffer: ring, offset: at, count: *count },
            Command::DrawIndexedIndirect { count, .. } => {
                Command::DrawIndexedIndirect { buffer: ring, offset: at, count: *count }
            }
            Command::DrawIndirectCount { max_count, .. } => Command::DrawIndirectCount {
                buffer: ring,
                offset: at,
                count_buffer: ring,
                count_offset: count_at?,
                max_count: *max_count,
            },
            Command::DrawIndexedIndirectCount { max_count, .. } => Command::DrawIndexedIndirectCount {
                buffer: ring,
                offset: at,
                count_buffer: ring,
                count_offset: count_at?,
                max_count: *max_count,
            },
            _ => return None,
        })
    }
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

#[allow(clippy::too_many_arguments)]
fn record(
    commands: &CommandBuffer<'_>,
    device: &Device,
    res: &Resources,
    batch: &Batch,
    (base, wrapped): (u64, bool),
    writers: &[u64],
    (dirty, covered): (WorkStages, bool),
    scope_enabled: bool,
    since: &super::scope::Since,
    addr_cache: &mut std::collections::HashMap<vk::Buffer, u64>,
) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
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
    let slot = res.slot.fetch_add(1, Relaxed) as usize % SLOTS;
    // The slot may be reused: remember what it already holds.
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
        writers: writers.to_vec(),
        consumers: batch.consumers.clone(),
        seen,
        args: Args::new(batch.groups.iter().map(|g| (addr.of(g.src) + g.src_offset, g.records))),
    });
    let ring_addr = res.ring.address().unwrap_or(0) + base;
    let stats_addr = res.stats.address().unwrap_or(0) + slot as u64 * SLOT_BYTES;
    // Everything before (the culling kernels that wrote the records, the
    // draws that read the ring's last contents) is ordered before the clamp.
    let pre = if scope_enabled {
        since.barrier_for_batch(wrapped)
    } else {
        pre_barrier(super::barriers(), wrapped, dirty, covered)
    };
    crate::barrier_census::clamp_pre(pre.as_ref());
    if let Some(pre) = pre {
        commands.barrier(&[pre]);
    } else {
        ELIDED_PRE.fetch_add(1, Relaxed);
    }
    let raw = device.device();
    let cb = commands.raw();
    // SAFETY: recording is open outside a pass; the pipeline and layout match.
    unsafe { raw.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline) };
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
    commands.barrier(&[Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::DRAW_INDIRECT,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ,
    }]);
    crate::barrier_census::clamp_post();
    BATCHES.fetch_add(1, Relaxed);
    if batch.kind == Kind::Draw {
        DRAW_BATCHES.fetch_add(1, Relaxed);
    }
    GROUPS.fetch_add(batch.groups.len() as u64, Relaxed);
    RECORDS.fetch_add(
        batch.groups.iter().map(|g| u64::from(g.records)).sum::<u64>(),
        Relaxed,
    );
}

#[cfg(test)]
impl Replay<'_> {
    /// Whether the last title memory barrier covers the clamp's read.
    pub(super) fn covered(&self) -> bool {
        self.covered
    }

    /// Pretends batch `b` was recorded at ring offset `base` of `ring`.
    pub(super) fn assume(&mut self, b: usize, base: u64, ring: vk::Buffer) {
        self.bases[b] = Some(base);
        self.ring = ring;
    }
}
