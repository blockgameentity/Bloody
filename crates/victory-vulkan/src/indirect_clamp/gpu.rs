//! The clamp's device side: the compute pipeline, the scratch ring, the
//! statistics slots, and the replay that records a [`Batch`] and redirects
//! the commands it covers.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::Mutex;

use super::shader::{PUSH_BYTES, SPIRV};
use super::{Batch, Kind, Limits, Plan};
use crate::command::{Barrier, CommandBuffer};
use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;
use crate::stream::Command;

/// Scratch ring bytes: a batch is 12 bytes a record, so even a 479-draw run
/// is a few KiB; the ring is only a landing area that is reused at once.
const RING_BYTES: u64 = 8 << 20;
/// Statistics slots; a batch takes the next one, modulo.
const SLOTS: usize = 1024;
/// Bytes of one slot: four counter words (`clamped`/absurd, zeroed, count
/// clamped, samples taken), then four sample records of `x, y, z, index`.
pub(crate) const SLOT_BYTES: u64 = 80;
/// Samples kept per slot.
const SAMPLES: u32 = 4;
/// Default `VICTORY_INDIRECT_MESH_MAX`: most mesh groups one record may name.
/// The largest legitimate record measured in the title is 37x1x1.
pub const DEFAULT_MESH_MAX: u64 = 65_536;
/// The statistics are read from the host at most this often.
const SCAN_EVERY: Duration = Duration::from_secs(2);
/// Batches whose findings are logged in full.
const LOG_FIRST: u64 = 24;

static ZEROED_MESH: AtomicU64 = AtomicU64::new(0);
static ZEROED_DISPATCH: AtomicU64 = AtomicU64::new(0);
static ABSURD: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);
static COUNT_CLAMPED: AtomicU64 = AtomicU64::new(0);
static BATCHES: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static RECORDS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);

/// The counters, as `(name, value)` for the stats file.
pub fn fields() -> Vec<(&'static str, u64)> {
    scan();
    vec![
        ("indirect.zeroed_mesh", ZEROED_MESH.load(Relaxed)),
        ("indirect.zeroed_dispatch", ZEROED_DISPATCH.load(Relaxed)),
        ("indirect.absurd", ABSURD.load(Relaxed)),
        ("indirect.zeroed", ZEROED.load(Relaxed)),
        ("indirect.count_clamped", COUNT_CLAMPED.load(Relaxed)),
        ("indirect.clamp_batches", BATCHES.load(Relaxed)),
        ("indirect.clamp_groups", GROUPS.load(Relaxed)),
        ("indirect.clamp_records", RECORDS.load(Relaxed)),
        ("indirect.clamp_skipped", SKIPPED.load(Relaxed)),
    ]
}

/// Maps a Vulkan pipeline handle to its shader names (`stage:name+...`).
pub type Namer = fn(u64) -> Option<String>;

static NAMER: Mutex<Option<Namer>> = Mutex::new(None);

/// Registers the name lookup used in the log (victory-gpu owns the labels).
pub fn set_namer(namer: Namer) {
    *NAMER.lock() = Some(namer);
}

fn name_of(raw: u64) -> String {
    let namer = *NAMER.lock();
    match namer.and_then(|n| n(raw)) {
        Some(label) => format!("{label} ({raw:#x})"),
        None => format!("{raw:#x}"),
    }
}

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

struct Note {
    kind: Kind,
    writers: Vec<u64>,
    seen: [u32; 4],
    /// `device address + records` of the first copies' sources: the args
    /// buffers the batch read, to match against the title's own buffers.
    args: String,
}

struct Resources {
    device_raw: u64,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    ring: Heap,
    stats: Heap,
    cursor: Mutex<u64>,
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
        Limits {
            axis: min3(m.max_mesh_work_group_count, m.max_task_work_group_count),
            total: if cap == 0 { hw } else { hw.min(cap) },
        }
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
    let info = vk::ShaderModuleCreateInfo::default().code(SPIRV);
    // SAFETY: `SPIRV` is a spirv-val checked module.
    let module = unsafe { raw.create_shader_module(&info, None) }
        .map_err(|e| format!("vkCreateShaderModule: {e}"))?;
    let range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(PUSH_BYTES)];
    let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
    // SAFETY: `range` outlives the call.
    let layout = unsafe { raw.create_pipeline_layout(&layout_info, None) }
        .map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: the module and layout were made above on this device.
    let pipeline = unsafe {
        raw.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
    }
    .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))?[0];
    // SAFETY: the heaps live in `Resources`, which is never dropped.
    let ring = unsafe { device.heap(Class::Device, RING_BYTES)? };
    let stats = unsafe { device.heap(Class::Upload, SLOTS as u64 * SLOT_BYTES)? };
    let (Some(_), Some(_), Some(p)) = (ring.address(), stats.address(), stats.pointer()) else {
        return Err("the ring or the statistics have no address".to_owned());
    };
    // SAFETY: the statistics heap is mapped and at least `SLOTS * SLOT_BYTES` bytes.
    unsafe { std::ptr::write_bytes(p.as_ptr(), 0, SLOTS * SLOT_BYTES as usize) };
    let (mesh, dispatch) = limits(device);
    tracing::info!(?mesh, ?dispatch, "indirect clamp ready");
    Ok(Resources {
        device_raw: raw.handle().as_raw(),
        layout,
        pipeline,
        ring,
        stats,
        cursor: Mutex::new(0),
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
    fn alloc(&self, bytes: u64) -> Option<u64> {
        if bytes > RING_BYTES / 2 {
            return None;
        }
        let mut cur = self.cursor.lock();
        if *cur + bytes > RING_BYTES {
            *cur = 0;
        }
        let at = *cur;
        *cur += bytes;
        Some(at)
    }
}

/// Reads the statistics slots and turns growth into counters and a log line
/// naming the compute pipelines that ran before the batch.
fn scan() {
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
        let d = [
            now[0].wrapping_sub(note.seen[0]),
            now[1].wrapping_sub(note.seen[1]),
            now[2].wrapping_sub(note.seen[2]),
        ];
        if d == [0; 3] {
            continue;
        }
        let first_sample = note.seen[3].min(SAMPLES) as usize;
        let last_sample = now[3].min(SAMPLES) as usize;
        note.seen = [now[0], now[1], now[2], now[3]];
        match note.kind {
            Kind::Mesh => ZEROED_MESH.fetch_add(u64::from(d[1]), Relaxed),
            Kind::Dispatch => ZEROED_DISPATCH.fetch_add(u64::from(d[1]), Relaxed),
        };
        ABSURD.fetch_add(u64::from(d[0]), Relaxed);
        ZEROED.fetch_add(u64::from(d[1]), Relaxed);
        COUNT_CLAMPED.fetch_add(u64::from(d[2]), Relaxed);
        if LOGGED.fetch_add(1, Relaxed) < LOG_FIRST {
            let writers: Vec<String> = note.writers.iter().map(|w| name_of(*w)).collect();
            // Raw words of the first records zeroed in this slot: all-ones
            // or a small negative is an underflow, a high-bit pattern with
            // no structure is uninitialised memory, a plausible big number
            // is a stale buffer.
            let samples: Vec<String> = (first_sample..last_sample)
                .map(|k| {
                    let r = &now[4 + 4 * k..8 + 4 * k];
                    format!("[{:#x}, {:#x}, {:#x}]@{}", r[0], r[1], r[2], r[3])
                })
                .collect();
            tracing::warn!(
                kind = ?note.kind,
                zeroed = d[1],
                absurd_high_bit = d[0],
                count_clamped = d[2],
                zeroed_records = %samples.join(" "),
                args_read = %note.args,
                compute_pipelines_before = %writers.join(", "),
                "indirect clamp zeroed invalid GPU-written group counts"
            );
        }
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
}

impl<'p> Replay<'p> {
    /// A replay with nothing recorded yet.
    pub fn new(plan: &'p Plan) -> Self {
        Replay {
            plan,
            bases: vec![None; plan.batches.len()],
            ring: vk::Buffer::null(),
            writers: Vec::new(),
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

    /// Whether the plan has a batch in front of command `index`.
    pub fn starts_batch(&self, index: usize) -> bool {
        self.plan.batch_at(index).is_some()
    }

    /// Records the batch in front of `index`, if the plan has one and the
    /// device can run it (the pass must be closed). Returns whether it did,
    /// which is when the caller must put back its own compute state.
    pub fn run(&mut self, commands: &CommandBuffer<'_>, index: usize) -> bool {
        let Some((b, batch)) = self.plan.batch_at(index) else {
            return false;
        };
        if commands.pass_is_open() {
            return false;
        }
        let device = commands.backend_device();
        let Some(res) = resources(device) else {
            SKIPPED.fetch_add(1, Relaxed);
            return false;
        };
        let Some(base) = res.alloc(batch.bytes) else {
            SKIPPED.fetch_add(1, Relaxed);
            return false;
        };
        let Some(ring_buffer) = res.ring.buffer() else {
            return false;
        };
        self.ring = ring_buffer;
        record(commands, device, &res, batch, base, &self.writers);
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
            _ => return None,
        })
    }
}

fn address(device: &Device, buffer: vk::Buffer) -> u64 {
    let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: every title buffer is made with `SHADER_DEVICE_ADDRESS` (heap
    // and import buffers alike) on a device that enabled the feature.
    unsafe { device.device().get_buffer_device_address(&info) }
}

fn record(
    commands: &CommandBuffer<'_>,
    device: &Device,
    res: &Resources,
    batch: &Batch,
    base: u64,
    writers: &[u64],
) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let limits = match batch.kind {
        Kind::Mesh => res.mesh,
        Kind::Dispatch => res.dispatch,
    };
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
        seen,
        args: batch
            .groups
            .iter()
            .take(6)
            .map(|g| format!("{:#x}x{}", address(device, g.src) + g.src_offset, g.records))
            .collect::<Vec<_>>()
            .join(","),
    });
    let ring_addr = res.ring.address().unwrap_or(0) + base;
    let stats_addr = res.stats.address().unwrap_or(0) + slot as u64 * SLOT_BYTES;
    // Everything before (the culling kernels that wrote the records, the
    // draws that read the ring's last contents) is ordered before the clamp.
    commands.barrier(&[Barrier::MemoryScoped {
        src_stage: S::ALL_COMMANDS,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
    }]);
    let raw = device.device();
    let cb = commands.raw();
    // SAFETY: recording is open outside a pass; the pipeline and layout match.
    unsafe { raw.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, res.pipeline) };
    for g in &batch.groups {
        let (count_src, count_dst) = match g.count {
            Some((buf, off)) => (address(device, buf) + off, ring_addr + g.count_dst),
            None => (0, 0),
        };
        let bytes = push_bytes(
            address(device, g.src) + g.src_offset,
            ring_addr + g.dst,
            count_src,
            count_dst,
            stats_addr,
            g.records,
            &limits,
        );
        // SAFETY: as above; the push block is exactly the layout's range.
        unsafe {
            raw.cmd_push_constants(cb, res.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            raw.cmd_dispatch(cb, g.records.div_ceil(64), 1, 1);
        }
    }
    commands.barrier(&[Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::DRAW_INDIRECT,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ,
    }]);
    BATCHES.fetch_add(1, Relaxed);
    GROUPS.fetch_add(batch.groups.len() as u64, Relaxed);
    RECORDS.fetch_add(
        batch.groups.iter().map(|g| u64::from(g.records)).sum::<u64>(),
        Relaxed,
    );
}

#[cfg(test)]
impl Replay<'_> {
    /// Pretends batch `b` was recorded at ring offset `base` of `ring`.
    pub(super) fn assume(&mut self, b: usize, base: u64, ring: vk::Buffer) {
        self.bases[b] = Some(base);
        self.ring = ring;
    }
}
