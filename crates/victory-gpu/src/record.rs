//! The console's command stream, recorded onto Vulkan.
//!
//! This is where the two halves of the port meet. A console title calls
//! `ID3D12GraphicsCommandList` methods on its recording threads; each of them
//! appends one [`Command`] to a [`List`], and at submission the recorded
//! commands are replayed into a `victory_vulkan` command buffer and handed to
//! the queue with a timeline value. Nothing here touches host D3D12: the
//! whole module compiles on every target, and a machine with no driver gets
//! `Ok(None)` from [`Recorder::open`] rather than a failure.
//!
//! The shape is the console's, not Vulkan's:
//!
//! - A **list** is a recording target, not a pipeline of its own. Recording
//!   is immediate — the title's calls arrive as calls — and a list is
//!   submitted by name, in order, possibly several at once.
//! - A **queue** executes lists and moves a fence value forward. The value is
//!   a timeline semaphore's counter, so `GetCompletedValue` is a read and
//!   `SetEventOnCompletion` is a wait on that counter.
//! - A **fence** is the counter's value, not a separate object.
//!
//! Recording is separate from executing on purpose: a list can be recorded,
//! inspected ([`List::counts`]), and only then submitted — which is what
//! makes a title's frame checkable with no GPU, and what lets a queue replay
//! a list after a wait without the title recording it again.

use std::ffi::CStr;

use crossbeam_channel::{Receiver, Sender, TrySendError};

use victory_vulkan::command::{Ring, RingQueue, Sem, sanitize_stream_for_compute};
use victory_vulkan::device::{self, Device};
use victory_vulkan::stream::{Command, Stream};
use victory_vulkan::sync::Timeline;

mod adapt;
mod banks;
mod crumbs;
mod crumbs_peek;
mod exec_phase;
mod hang;
mod hang_list;
pub mod inflight;
mod shared;
use hang_list::{Stuck, awaiting, snapshot};
pub(crate) use hang_list::later as stuck_later;
pub mod submit2;
pub mod xqueue;
pub use shared::{
    COMPUTE_SUBMITTING, SUBMITTING, Shared, SlotWait, contention, contention_line, lock_compute_submitting, lock_submitting,
};
pub use submit2::{QueueLane, async_compute_enabled};

mod execute;

/// One command list: what a console title records into.
///
/// The commands are held as a [`Stream`], so a list is a value that can be
/// recorded, inspected and replayed; the borrow of a live `VkCommandBuffer`
/// exists only inside [`Recorder::execute`].
#[derive(Default)]
pub struct List {
    stream: Stream,
    /// How many times this list has been submitted, for a run's log: a list
    /// reset and recorded again counts again, which is what a console
    /// allocator's reuse looks like from the outside.
    submitted: u64,
    /// Retract epoch registration (`VICTORY_DEVMEM_EXEC`).
    recording: crate::devmem::Recording,
}

impl List {
    /// An empty list.
    pub fn new() -> List {
        List::default()
    }

    /// The recorded commands.
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// The recorded commands, for a layer that appends while recording.
    pub fn stream_mut(&mut self) -> &mut Stream {
        self.recording.touch();
        &mut self.stream
    }

    /// How many commands the list holds.
    pub fn len(&self) -> usize {
        self.stream.len()
    }

    /// Whether the list has recorded nothing.
    pub fn is_empty(&self) -> bool {
        self.stream.is_empty()
    }

    /// How many commands of each kind the list holds: what a run reports.
    pub fn counts(&self) -> std::collections::BTreeMap<&'static str, usize> {
        self.stream.counts()
    }

    /// How many times this list has been executed.
    pub fn submitted(&self) -> u64 {
        self.submitted
    }

    /// Forgets every command, which is what `Reset` does to a console list.
    ///
    /// The list stays the same object — a title resets a list and records
    /// into it again — so this clears the stream rather than replacing it.
    pub fn reset(&mut self) {
        self.stream.clear();
        self.recording.release();
    }

    /// Appends one command.
    pub fn push(&mut self, command: Command) {
        self.recording.touch();
        self.stream.push(command);
    }

    /// Records a barrier set, dropping an empty one.
    pub fn barrier(&mut self, barriers: Vec<victory_vulkan::command::Barrier>) {
        self.recording.touch();
        self.stream.barrier(barriers);
    }
}

/// A queue: the device, the buffers it records into, and the fence value it
/// moves.
///
/// One of these is a console queue. It owns the device because the device is
/// created at boot and lives as long as the queue does; the ring inside it
/// holds the command buffers a frame's lists record into, and the timeline is
/// the fence value.
pub struct Recorder {
    /// Declared before `ring` on purpose: fields drop in declaration order,
    /// and the ring owns the `Device`. A timeline dropped after it would
    /// destroy its semaphore on a dead device.
    timeline: std::sync::Arc<Timeline>,
    /// GPU time marks per ring slot (`VICTORY_GPU_TIMESTAMPS=1`, [`crate::gpu_time`]):
    /// before `ring` too, its query pools are destroyed on the live device.
    timing: crate::gpu_time::Slots,
    ring: Ring,
    /// The value the queue will signal next, so a caller does not track it.
    next: u64,
    /// The most lists one submission may hold, which is the ring's size.
    slots: usize,
    /// The timeline value each ring slot was last submitted with, 0 for a slot
    /// that has never been submitted.
    ///
    /// A slot is recorded into again only after the submission that used it
    /// has been reached, which is what `VUID-vkResetCommandBuffer-
    /// commandBuffer-00045` ("must not be in the pending state") is about: the
    /// ring hands buffers out round-robin, and a frame that reuses the slot
    /// three frames ago without waiting for it resets a buffer the GPU still
    /// owns. Waiting on the value is the whole answer.
    slot_values: Vec<u64>,
    /// Pre-populated `0..slots` index slice reused by `execute` and
    /// `execute_streams` to avoid a per-submission `Vec<usize>` allocation.
    slots_scratch: Vec<usize>,
    /// Banks of `slots` slots each (`VICTORY_RING_DEPTH`, [`banks`]); the ring
    /// and `slot_values` hold `depth * slots`.
    depth: usize,
    /// The bank the next submission records into.
    bank: usize,
    /// Banks in rotation (`depth` unless `VICTORY_QUEUE_OVERLAP=auto` is still growing them), its state, and whether the
    /// submission about to record waited for its slot (`banks`).
    eff: usize,
    adapt: Option<adapt::Adapt>,
    blocked: bool,
    /// The last submission this queue handed to the GPU: its timeline value
    /// and what it was made of.
    ///
    /// A wait that runs past `SAMPLE` is a wait on *this* submission (a value
    /// is reached in order), and "what is in it" is the difference between a
    /// GPU that is slow and a GPU that will never finish the command it is in.
    /// Each submission keeps its counts only; the names and the text are made
    /// on the warning path, once (`hang_list`).
    last_submit: Option<(u64, std::sync::Arc<Stuck>)>,
    /// The next submission's streams come once it is issued ([`Recorder::issued`]).
    streams_later: bool,
    /// What `last_submit` was before that submission, to be freed with the locks let go.
    past_submit: Option<std::sync::Arc<Stuck>>,
    /// `VICTORY_BREADCRUMBS`: this queue's marker buffer, one slot per ring slot (`crumbs`).
    crumbs: Option<std::sync::Arc<victory_vulkan::breadcrumbs::Crumbs>>,
    /// Whether the device was lost: set by the first submission that answers
    /// `ERROR_DEVICE_LOST`, after which nothing is sent and the fence values
    /// advance in the harness instead (see [`Recorder::execute_streams`]).
    lost: bool,
    /// The next submission's lists, already recorded (`crate::ahead`).
    ahead: Option<victory_vulkan::command::ahead::Ready>,
}

impl Recorder {
    /// Opens a Vulkan device and a queue on it, or `Ok(None)` when this
    /// machine has no Vulkan.
    ///
    /// `request` names the application in the instance; `required` lists the
    /// instance extensions the window layer needs. `slots` is how many lists
    /// may be in flight at once — a frame's worth is the useful number, and
    /// zero is refused because a queue with nowhere to record is not a queue.
    pub fn open(request: &CStr, required: &[&CStr], slots: u32) -> Result<Option<Recorder>, String> {
        let created = match device::create(request, required) {
            Ok(created) => created,
            // Windows' loader fails the *instance* where Linux's finds zero adapters:
            // no installable driver is "no Vulkan here", the same answer.
            Err(e) if e.contains("vkCreateInstance failed") && e.to_lowercase().contains("unable to find a vulkan driver") => None,
            Err(e) => return Err(e),
        };
        let Some(device) = created else {
            return Ok(None);
        };
        Ok(Some(Recorder::new(device, slots)?))
    }

    /// A queue over an existing device.
    ///
    /// Opening the queue is also where the *shader* path learns what the
    /// device carries: [`victory_vulkan::robust::Clamps::of`] is the answer,
    /// and telling the translator is what stops it emitting a clamp the
    /// driver already does (or, the other way round, assuming a rule the
    /// driver does not have). It is done here rather than at every
    /// translation because a device is created once.
    pub fn new(device: Device, slots: u32) -> Result<Recorder, String> {
        // The indirect clamp names the compute pipelines that wrote garbage counts.
        victory_vulkan::indirect_clamp::gpu::set_namer(crate::frame_dump::pipeline_label);
        crate::framecap::init();
        crate::pipeline::vk_cache::prefetch();
        let clamps = victory_vulkan::robust::Clamps::of(&device);
        // A device without mesh shaders or half-rate-or-better f16 gets the compute mesh form and the
        // f32 lowering (VICTORY_MESH_FALLBACK=compute / VICTORY_F16=f32 force them on any device).
        if !device.extensions.mesh_shader {
            crate::mesh_fallback::force();
        }
        if !device.extensions.shader_float16 {
            victory_shader::emit::set_f16_f32_forced(true);
        }
        victory_shader::emit::set_robustness(clamps.null_descriptor, clamps.buffer_access);
        // POPS programs are made with the fragment shader interlock where the device has it (`interlock.unsupported` otherwise).
        crate::work_books::register();
        crate::interlock_counters::init(device.extensions.fragment_shader_interlock);
        crate::pipeline::quad_mask::init(device.extensions.demote_to_helper);
        // The denormal execution modes this device takes (`VK_KHR_shader_float_controls`): stated
        // before the host wave, which background translation waits for.
        let float_controls = victory_vulkan::device::float_controls::query(device.instance(), device.physical());
        victory_shader::float_mode::set_float_controls(float_controls);
        tracing::info!(
            bits = format_args!("{float_controls:#x}"),
            key = %victory_shader::float_mode::key_suffix(),
            "float controls reported to shader translator"
        );
        // The reconvergence / quad-control / compute-derivative SPIR-V features the device enabled
        // (`victory_shader::spv_features`), stated before translation like the float controls.
        victory_shader::spv_features::set_device(device.extensions.extras.spv_feature_bits());
        tracing::info!(
            bits = format_args!("{:#x}", victory_shader::spv_features::features()),
            key = %victory_shader::spv_features::key_suffix(),
            "SPIR-V features reported to shader translator"
        );
        // The pointer guard's form for this device's addresses, too.
        victory_vulkan::guard_form::settle(&device);
        let subgroup_size = device.subgroup_size();
        if subgroup_size != 0 && victory_shader::emit::host_max_wave() == 0 {
            let override_wave = std::env::var("VICTORY_HOST_MAX_WAVE")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|&n| n > 0);
            let lanes = override_wave.unwrap_or(subgroup_size);
            victory_shader::emit::set_host_max_wave(lanes);
            tracing::info!(
                subgroup_size,
                host_max_wave = lanes,
                "host subgroup size reported to shader translator"
            );
        }
        if !clamps.complete() {
            tracing::warn!(
                kept = ?clamps.kept(),
                "the device does not carry both console memory rules; the \
                 translated shaders keep the clamps"
            );
        }
        let ring = Ring::new(device, slots)?;
        let timeline = std::sync::Arc::new(Timeline::new(ring.device())?);
        victory_vulkan::stats::watch(std::sync::Arc::clone(&timeline));
        victory_vulkan::budget::init(ring.device());
        // P1: the mirror descriptor heap, when `VICTORY_DESC_HEAP` asks for
        // one and the device has the extension. `false` (the default, or a
        // device without it) leaves today's descriptor-buffer path alone, and
        // `bind_command` then answers `None` at every pass open.
        // `VICTORY_PTR_CHECK`: the imported-range table the guard scans. `open`
        // allocates and fills it; `uploaded` then keeps it current as imports
        // come and go, so an access into a range that was retired is refused
        // rather than admitted against a stale base.
        match victory_vulkan::sanitize::open(ring.device()) {
            Ok(()) => {}
            // Without the table a module's first refused access would fault the card: it reads the zeros beside the
            // header (`VICTORY_ZERO_REDIRECT`), and a direct-mode module folds addresses into the window.
            Err(e) => return Err(e),
        }
        if let Err(e) = victory_vulkan::table_mirror::open(ring.device()) {
            tracing::warn!(why = %e, "VICTORY_TABLE_MIRROR: no mirror, root tables stay in host memory");
        }
        if let Err(e) = victory_vulkan::mesh_probe::open(ring.device()) {
            tracing::warn!(why = %e, "VICTORY_MESH_PROBE: no counter buffer");
        }
        match victory_vulkan::desc_heap::open(ring.device()) {
            Ok(true) => tracing::info!("VICTORY_DESC_HEAP: the mirror heap is bound"),
            Ok(false) => {}
            Err(e) => tracing::warn!(why = %e, "VICTORY_DESC_HEAP: no mirror heap"),
        }
        Recorder::assemble(ring, timeline, slots as usize, banks::depth_from_env(), false)
    }

    /// The recorder over a made ring: `depth` banks of `slots` slots.
    fn assemble(mut ring: Ring, timeline: std::sync::Arc<Timeline>, slots: usize, depth: usize, compute: bool) -> Result<Recorder, String> {
        ring.ensure(slots * depth)?;
        if depth > 1 {
            tracing::info!(depth, slots, compute, "VICTORY_RING_DEPTH: ring slots in banks, one submission records while the previous runs");
        }
        let mut timing = crate::gpu_time::Slots::default();
        timing.compute = compute;
        let crumbs = victory_vulkan::breadcrumbs::Crumbs::open(ring.shared_device(), if compute { "compute" } else { "graphics" });
        let adapt = (!compute && depth > 1 && crate::overlap::policy().auto).then(|| adapt::Adapt::new(adapt::START, depth));
        let eff = adapt.as_ref().map_or(depth, adapt::Adapt::eff);
        if !compute {
            inflight::set_eff(eff, false);
        }
        Ok(Recorder {
            timeline,
            ring,
            next: 0,
            slots,
            slot_values: vec![0; slots * depth],
            slots_scratch: (0..slots * depth).collect(),
            eff,
            adapt,
            blocked: false,
            depth,
            bank: 0,
            timing,
            last_submit: None,
            streams_later: false,
            past_submit: None,
            crumbs,
            lost: false,
            ahead: None,
        })
    }

    /// A secondary async-compute queue sharing `device` (command pools on
    /// `Device::compute_family()`, submissions on `Device::compute_queue()`).
    pub fn new_compute(device: std::sync::Arc<Device>, slots: u32) -> Result<Recorder, String> {
        let ring = Ring::new_compute(device, slots)?;
        let timeline = std::sync::Arc::new(Timeline::new(ring.device())?);
        Recorder::assemble(ring, timeline, slots as usize, banks::compute_depth(), true)
    }

    /// Shared handle to this recorder's timeline semaphore for lock-free
    /// cross-queue waits and completion queries.
    pub(crate) fn timeline_arc(&self) -> std::sync::Arc<Timeline> {
        std::sync::Arc::clone(&self.timeline)
    }

    /// The device the queue records on.
    pub fn device(&self) -> &Device {
        self.ring.device()
    }

    /// How many lists one submission may hold.
    /// The last timeline value this queue issued: what a capture waits for.
    pub fn last_issued(&self) -> u64 {
        self.next
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The fence value the GPU has reached: `GetCompletedValue`.
    ///
    /// A lost device has no counter to read -- the query itself answers
    /// `ERROR_DEVICE_LOST` -- and a title polling this is asking "may I reuse
    /// that buffer yet", not "is the card alive". Everything it submitted is
    /// recorded and never runs, so the honest answer is the last value this
    /// queue issued: the work is done as far as anything can observe it.
    pub fn completed(&self) -> Result<u64, String> {
        if self.lost {
            return Ok(self.next);
        }
        self.timeline.value()
    }
    /// Blocks until the GPU reaches `value`: `SetEventOnCompletion`'s wait.
    ///
    /// Sampled ([`shared::wait_on`]) so a value never reached says where the
    /// counter is. A submission takes its slot wait *before* the queue lock
    /// ([`Recorder::slot_wait`]); under it this finds the value reached.
    pub fn wait(&self, value: u64) -> Result<(), String> {
        // `next` is the last value *issued*, not the last one reached: it is
        // not evidence that the work has run, and answering from it would make
        // every wait a no-op (which is what reset a command buffer still in
        // the pending state).
        if self.lost {
            return Ok(());
        }
        shared::wait_on(&self.timeline, value, self.last_submit.as_ref())
    }
}

pub(crate) mod parallel;

fn should_parallel_record_refs(streams: &[&victory_vulkan::stream::Stream]) -> bool {
    parallel::worthwhile(streams.iter().map(|stream| stream.len()))
}

/// Whether the lists of a submission are recorded in parallel, each from a plan.
pub(crate) fn records_in_parallel(streams: &[Stream]) -> bool {
    parallel::worthwhile(streams.iter().map(Stream::len))
}

#[cfg(test)]
fn should_parallel_record(streams: &[victory_vulkan::stream::Stream]) -> bool {
    parallel::reaches(streams.iter().map(Stream::len), 64)
}

/// A queue handed a recorded stream by another thread.
///
/// A title records lists on its own threads and submits from one; the
/// recording side hands the finished stream over here rather than reaching
/// into the queue, which is what keeps the submission's lock off the
/// recording threads. `warm`-style reporting is the caller's: this only says
/// whether the stream was queued.
pub struct Handoff {
    sender: Sender<(u64, victory_vulkan::stream::Stream)>,
    receiver: Receiver<(u64, victory_vulkan::stream::Stream)>,
    next: u64,
}

impl Handoff {
    /// A handoff with room for `queued` streams: a frame or two, so a
    /// recording thread never blocks on a full queue.
    pub fn new(queued: usize) -> Handoff {
        let (sender, receiver) = crossbeam_channel::bounded(queued.max(1));
        Handoff {
            sender,
            receiver,
            next: 0,
        }
    }

    /// The number the next queued stream gets, which is what a caller waits
    /// on: a fence value names the frame the stream belongs to.
    pub fn number(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// Queues `stream` as number `number`.
    ///
    /// `Err` when the queue is full, which is a recording thread that has run
    /// ahead of the submission: the caller retries rather than growing the
    /// queue without bound, because a title's threads are its own and a
    /// dropped frame's stream cannot be recorded again.
    pub fn offer(
        &self,
        number: u64,
        stream: victory_vulkan::stream::Stream,
    ) -> Result<(), victory_vulkan::stream::Stream> {
        match self.sender.try_send((number, stream)) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full((_, stream))) | Err(TrySendError::Disconnected((_, stream))) => {
                Err(stream)
            }
        }
    }

    /// Blocks for the next stream, or answers `None` once every sender is
    /// gone.
    pub fn next_stream(&self) -> Option<(u64, victory_vulkan::stream::Stream)> {
        self.receiver.recv().ok()
    }

    /// Takes a stream without waiting, for a submission that is polling.
    pub fn poll(&self) -> Option<(u64, victory_vulkan::stream::Stream)> {
        self.receiver.try_recv().ok()
    }

    /// How many streams are waiting.
    pub fn queued(&self) -> usize {
        self.receiver.len()
    }
}

/// The process's queue, opened on first submission.
///
/// One device, one queue, one recording of every frame: a process has one
/// Vulkan device, so one `Recorder` is the honest amount of state. `None` is
/// a machine with no Vulkan at all — a clean skip, logged once, which is
/// what a title on such a machine gets instead of a queue.
///
/// The `Mutex` guards the recorder (ring, slot values, timeline) and is
/// taken by submissions only; [`Shared::device`] reaches the device without
/// it, and the queue itself is locked by the device (`Device::queue_access`).
static SHARED_QUEUE: std::sync::OnceLock<Option<Shared>> = std::sync::OnceLock::new();

pub(crate) fn init_driver_name_enabled(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1" | "on" | "true"))
}

pub fn shared() -> Option<&'static Shared> {
    SHARED_QUEUE
        .get_or_init(|| {
            let opened = {
                let _drv_name = init_driver_name_enabled(
                    std::env::var("VICTORY_VULKAN_INIT_DRIVER_NAME").ok().as_deref(),
                )
                .then(|| crate::pipeline::thread_name::ScopedThreadName::enter(c"vk-drv-init"));
                Recorder::open(c"victory", &[], 64)
            };
            match opened {
                Ok(Some(recorder)) => Some(Shared::new(recorder)),
                Ok(None) => {
                    tracing::warn!(
                        "no Vulkan device on this machine: the console's command \
                         stream is recorded and not submitted"
                    );
                    None
                }
                Err(e) => {
                    tracing::warn!(%e, "the Vulkan queue could not be opened");
                    None
                }
            }
        })
        .as_ref()
}

/// Returns the shared queue only if it has already been opened, without
/// initializing Vulkan (safe to call from `Drop` hooks and unit tests).
pub fn shared_if_open() -> Option<&'static Shared> {
    SHARED_QUEUE.get().and_then(|opt| opt.as_ref())
}

#[cfg(test)]
mod tests;
