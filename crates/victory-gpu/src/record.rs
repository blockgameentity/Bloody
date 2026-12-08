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

mod shared;
pub mod submit2;
pub use shared::{
    COMPUTE_SUBMITTING, SUBMITTING, Shared, SlotWait, contention, contention_line,
};
pub use submit2::{CrossQueueSync, QueueLane, async_compute_enabled};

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
    }

    /// Appends one command.
    pub fn push(&mut self, command: Command) {
        self.stream.push(command);
    }

    /// Records a barrier set, dropping an empty one.
    pub fn barrier(&mut self, barriers: Vec<victory_vulkan::command::Barrier>) {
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
    /// The last submission this queue handed to the GPU: its timeline value
    /// and what it was made of.
    ///
    /// A wait that runs past `SAMPLE` is a wait on *this* submission (a value
    /// is reached in order), and "what is in it" is the difference between a
    /// GPU that is slow and a GPU that will never finish the command it is in.
    /// The composition is built once per submission, off the same streams the
    /// submission already walks.
    last_submit: Option<(u64, String)>,
    /// Whether the device was lost: set by the first submission that answers
    /// `ERROR_DEVICE_LOST`, after which nothing is sent and the fence values
    /// advance in the harness instead (see [`Recorder::execute_streams`]).
    lost: bool,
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
        let Some(device) = device::create(request, required)? else {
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
        crate::pipeline::vk_cache::prefetch();
        let clamps = victory_vulkan::robust::Clamps::of(&device);
        victory_shader::emit::set_robustness(clamps.null_descriptor, clamps.buffer_access);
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
            Err(e) => tracing::warn!(why = %e, "VICTORY_PTR_CHECK: no range table"),
        }
        match victory_vulkan::desc_heap::open(ring.device()) {
            Ok(true) => tracing::info!("VICTORY_DESC_HEAP: the mirror heap is bound"),
            Ok(false) => {}
            Err(e) => tracing::warn!(why = %e, "VICTORY_DESC_HEAP: no mirror heap"),
        }
        Ok(Recorder {
            timeline,
            ring,
            next: 0,
            slots: slots as usize,
            slot_values: vec![0; slots as usize],
            slots_scratch: (0..slots as usize).collect(),
            timing: crate::gpu_time::Slots::default(),
            last_submit: None,
            lost: false,
        })
    }

    /// A secondary async-compute queue sharing `device` (command pools on
    /// `Device::compute_family()`, submissions on `Device::compute_queue()`).
    pub fn new_compute(device: std::sync::Arc<Device>, slots: u32) -> Result<Recorder, String> {
        let ring = Ring::new_compute(device, slots)?;
        let timeline = std::sync::Arc::new(Timeline::new(ring.device())?);
        Ok(Recorder {
            timeline,
            ring,
            next: 0,
            slots: slots as usize,
            slot_values: vec![0; slots as usize],
            slots_scratch: (0..slots as usize).collect(),
            timing: crate::gpu_time::Slots::default(),
            last_submit: None,
            lost: false,
        })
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
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Grows the ring and slot-tracking vector so at least `needed` lists can
    /// be recorded in one submission without dropping frames.
    fn ensure_slots(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.slots {
            return Ok(());
        }
        self.ring.ensure(needed)?;
        self.slot_values.resize(needed, 0);
        self.slots_scratch.extend(self.slots..needed);
        self.slots = needed;
        Ok(())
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


    /// Executes `lists` in the order given and answers the fence value the
    /// submission signals.
    ///
    /// This is `ExecuteCommandLists` followed by `Signal` in one call, because
    /// the value has to name the work: a value signalled before the lists run
    /// would let a title overwrite what they read. An empty submission
    /// answers the last value without touching the GPU, which is what a title
    /// that signals with nothing to run expects.
    pub fn execute(&mut self, lists: &mut [List]) -> Result<u64, String> {
        // A submission the title made with no lists is a signal, not a
        // failure: signal the next value on the queue and be done.
        if lists.is_empty() {
            let value = self.next + 1;
            self.timeline.signal(self.ring.device(), value)?;
            self.next = value;
            return Ok(value);
        }
        self.ensure_slots(lists.len())?;
        let value = self.next + 1;
        // Record each list into its own slot first, so a recording error (an
        // extension the device lacks) leaves the fence untouched rather than
        // submitting half a frame.
        for (slot, list) in lists.iter_mut().enumerate() {
            let stream = std::mem::take(&mut list.stream);
            let recorded = self
                .ring
                .record(slot, |commands| stream.record(commands));
            // Put the commands back whether recording succeeded or not: a
            // list that was submitted is reset by the title, and one that
            // failed is a list whose contents a diagnostics run wants to see.
            list.stream = stream;
            recorded?;
            list.submitted += 1;
        }
        self.ring
            .submit(&self.slots_scratch[..lists.len()], &self.timeline, None, value)?;
        self.next = value;
        victory_vulkan::stats::issued(value);
        Ok(value)
    }

    /// Executes already-recorded streams: the same submission as
    /// [`execute`](Self::execute), for a caller that keeps its recording
    /// inside its own objects and can only lend it.
    ///
    /// This is the shape the console's queue needs. A title's list holds its
    /// recording for as long as the title keeps it — `ExecuteCommandLists`
    /// does not consume it — so the queue is handed a *copy* of each stream
    /// and the ring records that. An empty slice is a signal with nothing to
    /// run, exactly as in `execute`.
    pub fn execute_streams(
        &mut self,
        streams: &[victory_vulkan::stream::Stream],
    ) -> Result<u64, String> {
        self.execute_streams_with_waits(streams, &[])
    }

    /// Like [`execute_streams`](Self::execute_streams), waiting on `waits`
    /// (such as cross-queue timeline semaphores) before the GPU starts executing
    /// this submission.
    pub fn execute_streams_with_waits(
        &mut self,
        streams: &[victory_vulkan::stream::Stream],
        waits: &[Sem],
    ) -> Result<u64, String> {
        let is_compute = self.ring.queue() == RingQueue::Compute;
        // A lost device takes no more work: every later submission is
        // `ERROR_DEVICE_LOST` at best and a crash inside the driver at worst
        // (the loader's own bookkeeping is torn down while the title still
        // submits). The fence still has to move -- a title waiting for it is
        // not waiting for the card, it is waiting for this call to say the
        // work is done -- so the values advance here and nothing is sent.
        if self.lost {
            let value = self.next + 1;
            self.next = value;
            return Ok(value);
        }
        if streams.is_empty() {
            let value = self.next + 1;
            if is_compute {
                self.timeline
                    .signal_compute_with_waits(self.ring.device(), waits, value)?;
            } else {
                self.timeline
                    .signal_with_waits(self.ring.device(), waits, value)?;
            }
            self.next = value;
            return Ok(value);
        }
        self.ensure_slots(streams.len())?;
        // `VICTORY_FAULT_TEST=1`: loses the device on the first submission by a
        // store through `0xdead0000`, to see what `VK_EXT_device_fault` reports.
        if !is_compute {
            static FAULT_TEST_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static FAULT_TEST: std::sync::Once = std::sync::Once::new();
            if *FAULT_TEST_ENABLED
                .get_or_init(|| std::env::var_os("VICTORY_FAULT_TEST").is_some_and(|v| v == "1"))
            {
                FAULT_TEST.call_once(|| {
                    let waited = self.ring.device().provoke_fault();
                    tracing::warn!(?waited, "VICTORY_FAULT_TEST: the device was lost on purpose");
                    self.lost = true;
                    self.ring.device().log_fault();
                });
                if self.lost {
                    let value = self.next + 1;
                    self.next = value;
                    return Ok(value);
                }
            }
        }
        let filtered;
        let base_streams: &[victory_vulkan::stream::Stream] = if crate::isolator::active() {
            filtered = crate::isolator::filter_streams(streams);
            &filtered
        } else {
            streams
        };
        let sanitized: Vec<std::borrow::Cow<'_, Stream>>;
        let active_streams: Vec<&Stream> = if is_compute {
            sanitized = base_streams
                .iter()
                .map(sanitize_stream_for_compute)
                .collect();
            sanitized.iter().map(std::borrow::Cow::as_ref).collect()
        } else {
            base_streams.iter().collect()
        };
        let allow_timestamps = !is_compute || self.ring.device().compute_timestamps_supported();
        let value = self.next + 1;
        let max_used = self
            .slot_values
            .iter()
            .take(active_streams.len())
            .copied()
            .max()
            .unwrap_or(0);
        // A buffer is not recorded into again until the submission that last
        // used it has finished: waiting on the max timeline value once frees all
        // slots in `0..active_streams.len()` together for parallel recording.
        if max_used != 0 {
            self.wait(max_used)?;
        }
        if should_parallel_record_refs(&active_streams) {
            struct RecordTask<'a> {
                stream: &'a victory_vulkan::stream::Stream,
                timing: Option<&'a mut victory_vulkan::timestamps::TimestampPool>,
                seed: victory_vulkan::target_layout::LayoutMap,
                final_layouts: victory_vulkan::target_layout::LayoutMap,
            }
            let seeds = if is_compute {
                // Compute streams never open render passes (`BeginTarget`), so
                // their layout pre-pass touches only rare image copies; plan
                // against the sanitized/base slice safely.
                victory_vulkan::stream::Stream::plan_layouts(base_streams)
            } else {
                victory_vulkan::stream::Stream::plan_layouts(base_streams)
            };
            let mut timing_slots = if allow_timestamps {
                self.timing
                    .prepare_many(self.ring.device(), active_streams.len())
            } else {
                None
            };
            let mut tasks: Vec<RecordTask<'_>> = match timing_slots.as_deref_mut() {
                Some(slice) => active_streams
                    .iter()
                    .copied()
                    .zip(slice.iter_mut())
                    .zip(seeds)
                    .map(|((stream, timing), seed)| RecordTask {
                        stream,
                        timing: timing.as_mut(),
                        seed,
                        final_layouts: Default::default(),
                    })
                    .collect(),
                None => active_streams
                    .iter()
                    .copied()
                    .zip(seeds)
                    .map(|(stream, seed)| RecordTask {
                        stream,
                        timing: None,
                        seed,
                        final_layouts: Default::default(),
                    })
                    .collect(),
            };
            self.ring.record_zipped(&mut tasks, |_slot, task, commands| {
                let (res, final_layouts) = victory_vulkan::target_layout::with_local_layouts(
                    std::mem::take(&mut task.seed),
                    || task.stream.record_with(commands, task.timing.take()),
                );
                task.final_layouts = final_layouts;
                res
            })?;
            let finals: Vec<_> = tasks.into_iter().map(|t| t.final_layouts).collect();
            victory_vulkan::target_layout::commit_layouts(&finals);
        } else {
            for (slot, stream) in active_streams.iter().copied().enumerate() {
                let timing = if allow_timestamps {
                    self.timing.take(self.ring.device(), slot)
                } else {
                    None
                };
                self.ring
                    .record(slot, |commands| stream.record_with(commands, timing))?;
            }
        }
        if let Err(e) = self.ring.submit_with_waits(
            &self.slots_scratch[..active_streams.len()],
            &self.timeline,
            waits,
            value,
        ) {
            // The message spellings differ (`ERROR_DEVICE_LOST`,
            // "The logical device has been lost"), so the test is the word.
            if e.to_lowercase().contains("lost") {
                self.lost = true;
                self.ring.device().log_fault();
                tracing::warn!(%e, "the device was lost: later submissions advance the fence and send nothing");
            }
            return Err(e);
        }
        // Only a submitted value names a slot: marked before the submit, a
        // failed record or submit left a value nothing will signal, and the
        // next submission waited on it forever, holding the queue.
        for slot in 0..active_streams.len() {
            if let Some(entry) = self.slot_values.get_mut(slot) {
                *entry = value;
            }
        }
        self.last_submit = Some((value, describe(base_streams)));
        self.next = value;
        if !is_compute {
            victory_vulkan::stats::issued(value);
        }
        Ok(value)
    }

    /// Waits for `value` and then resets `lists`, which is what a title does
    /// when a frame has finished with its allocator.
    ///
    /// Both halves are here because doing them apart is the classic console
    /// bug: reset a list the GPU is still reading and the frame silently
    /// records over work that had not run.
    pub fn finish(&mut self, value: u64, lists: &mut [List]) -> Result<(), String> {
        self.wait(value)?;
        for list in lists {
            list.reset();
        }
        Ok(())
    }
}

/// Minimum total commands across 2+ non-empty streams to justify worker wakeups.
const PARALLEL_RECORD_MIN_CMDS: usize = 64;

fn should_parallel_record_refs(streams: &[&victory_vulkan::stream::Stream]) -> bool {
    let mut non_empty = 0usize;
    let mut total_cmds = 0usize;
    for stream in streams {
        if !stream.is_empty() {
            non_empty += 1;
            total_cmds += stream.len();
        }
    }
    non_empty >= 2 && total_cmds >= PARALLEL_RECORD_MIN_CMDS
}

#[cfg(test)]
fn should_parallel_record(streams: &[victory_vulkan::stream::Stream]) -> bool {
    let refs: Vec<&victory_vulkan::stream::Stream> = streams.iter().collect();
    should_parallel_record_refs(&refs)
}

/// The words for the last commands of a list, a draw's size and a dispatch's
/// group counts included, written onto `out`: a hung GPU is inside one
/// command, and "draw" alone does not say whether that is three vertices or
/// three million.
fn write_word(out: &mut String, command: &victory_vulkan::stream::Command) {
    use std::fmt::Write;
    use victory_vulkan::stream::Command;
    let _ = match command {
        Command::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            ..
        } => write!(out, "draw({vertex_count}x{instance_count}@{first_vertex})"),
        Command::DrawIndexed {
            index_count,
            instance_count,
            ..
        } => write!(out, "draw_indexed({index_count}x{instance_count})"),
        Command::Dispatch { x, y, z } => write!(out, "dispatch({x}x{y}x{z})"),
        other => {
            out.push_str(other.name());
            Ok(())
        }
    };
}

/// What one submission was made of, in the words the stream dump uses: the
/// commands by kind, then the last few of each list in order.
///
/// The tail is the part that names a hung command: the GPU stops inside one
/// of them, and every command before it already finished.
///
/// Built on every submission (a hang is only ever explained from the last
/// one), so it is written into one string and looks only at what it prints:
/// the counts by kind, the last four commands, the distinct pipelines bound.
fn describe(streams: &[victory_vulkan::stream::Stream]) -> String {
    use std::fmt::Write;
    use victory_vulkan::stream::Command;
    let mut kinds: smallvec::SmallVec<[(&'static str, usize); 32]> = smallvec::SmallVec::new();
    let mut lists = String::with_capacity(256 * streams.len());
    let mut bound: smallvec::SmallVec<[u64; 16]> = smallvec::SmallVec::new();
    for (at, stream) in streams.iter().enumerate() {
        let commands = stream.commands();
        bound.clear();
        // Single pass over `commands`: count kinds and collect distinct
        // pipelines in order (avoids walking 8k+ commands twice per submit).
        for command in commands {
            let kind = command.name();
            match kinds.iter_mut().find(|(k, _)| std::ptr::eq(*k, kind) || *k == kind) {
                Some((_, n)) => *n += 1,
                None => kinds.push((kind, 1)),
            }
            if let Command::BindPipeline { pipeline, .. } = command {
                let raw = victory_vulkan::stream::handles::pipeline_raw(*pipeline);
                if !bound.contains(&raw) {
                    bound.push(raw);
                }
            }
        }
        // A submission's lists run one after another, and the GPU is inside
        // exactly one of them: a single tail over all of them names the end of
        // the last list, which is the wrong list whenever the hung draw is in
        // the first.
        if at > 0 {
            lists.push(' ');
        }
        let _ = write!(lists, "list{at}=[");
        for (i, command) in commands[commands.len().saturating_sub(4)..].iter().enumerate() {
            if i > 0 {
                lists.push(' ');
            }
            write_word(&mut lists, command);
        }
        // The pipelines the list binds, in order: the hung draw's shaders are
        // among them, and the last four commands rarely include its bind.
        let _ = write!(lists, "] pipelines{at}=[");
        for (i, &raw) in bound.iter().enumerate() {
            if i > 0 {
                lists.push(' ');
            }
            crate::frame_dump::write_label(&mut lists, raw);
        }
        lists.push(']');
    }
    kinds.sort_unstable_by_key(|(kind, _)| *kind);
    let mut out = String::with_capacity(lists.len() + 16 * kinds.len() + 1);
    for (i, (kind, n)) in kinds.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{kind}={n}");
    }
    out.push(' ');
    out.push_str(&lists);
    out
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

pub fn shared() -> Option<&'static Shared> {
    SHARED_QUEUE
        .get_or_init(|| match Recorder::open(c"victory", &[], 64) {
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
        })
        .as_ref()
}

/// Returns the shared queue only if it has already been opened, without
/// initializing Vulkan (safe to call from `Drop` hooks and unit tests).
pub fn shared_if_open() -> Option<&'static Shared> {
    SHARED_QUEUE.get().and_then(|opt| opt.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_vulkan::command::MultiDraw;

    /// A list records what the title recorded, in order, with no device.
    #[test]
    fn a_list_holds_its_commands_in_order() {
        let mut list = List::new();
        assert!(list.is_empty());
        list.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        list.push(Command::Dispatch {
            x: 8,
            y: 1,
            z: 1,
        });
        assert_eq!(list.len(), 2);
        assert_eq!(list.counts().get("draw"), Some(&1));
        assert_eq!(list.counts().get("dispatch"), Some(&1));
        assert_eq!(list.submitted(), 0);
    }

    /// A reset list is the same list with nothing in it.
    #[test]
    fn reset_forgets_the_commands_and_keeps_the_list() {
        let mut list = List::new();
        list.push(Command::EndRendering);
        list.reset();
        assert!(list.is_empty());
        assert!(list.counts().is_empty());
        list.push(Command::EndRendering);
        assert_eq!(list.len(), 1);
    }

    /// An empty barrier list is not a command, so a list that records none
    /// stays empty. (What a *non*-empty barrier set encodes is tested where
    /// the barrier is, in `victory-vulkan`; this crate has no `ash`.)
    #[test]
    fn an_empty_barrier_set_records_nothing() {
        let mut list = List::new();
        list.barrier(Vec::new());
        assert!(list.is_empty());
    }

    /// A multi draw is one command holding every draw it was given, which is
    /// what a console command signature's concatenated arguments become.
    #[test]
    fn a_multi_draw_keeps_every_draw() {
        let mut list = List::new();
        list.push(Command::MultiDraw {
            draws: vec![
                MultiDraw {
                    first_vertex: 0,
                    vertex_count: 3,
                },
                MultiDraw {
                    first_vertex: 3,
                    vertex_count: 6,
                },
            ],
            instance_count: 1,
            first_instance: 0,
        });
        assert_eq!(list.counts().get("multi_draw"), Some(&1));
        assert_eq!(list.len(), 1);
    }

    /// A stream goes through the channel between the recording thread and
    /// the submission, with its number, and comes out in order.
    #[test]
    fn a_handoff_queues_streams_in_order() {
        let mut handoff = Handoff::new(2);
        let first = handoff.number();
        let second = handoff.number();
        assert_eq!((first, second), (1, 2));
        assert_eq!(handoff.queued(), 0);
        assert!(handoff
            .offer(first, victory_vulkan::stream::Stream::new())
            .is_ok());
        assert!(handoff
            .offer(second, victory_vulkan::stream::Stream::new())
            .is_ok());
        assert_eq!(handoff.queued(), 2);
        // Full: the third is refused *with* the stream, so a caller can retry
        // rather than losing a frame. (A stream is not `Debug`, so this is a
        // match rather than an `expect_err`.)
        match handoff.offer(3, victory_vulkan::stream::Stream::new()) {
            Ok(()) => panic!("a full queue accepted a third stream"),
            Err(refused) => assert!(refused.commands().is_empty()),
        }
        assert_eq!(handoff.poll().map(|(n, _)| n), Some(first));
        assert_eq!(handoff.next_stream().map(|(n, _)| n), Some(second));
        assert!(handoff.poll().is_none());
    }

    /// Opening a queue on a machine with no Vulkan is an answer, not a
    /// failure, and a machine with one gets a queue whose fence starts at 0.
    #[test]
    fn a_queue_opens_or_skips_cleanly() {
        static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        let _serial = LOCK.lock();
        let recorder = match Recorder::open(c"victory record test", &[], 2) {
            Ok(Some(recorder)) => recorder,
            Ok(None) => return, // no loader or no adapter here
            Err(e) => panic!("a machine that has Vulkan must give a queue: {e}"),
        };
        assert_eq!(recorder.slots(), 2);
        assert_eq!(recorder.completed().unwrap(), 0, "a fresh fence is at 0");
    }

    #[test]
    fn a_recorder_grows_its_slots_past_its_initial_ring() {
        static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        let _serial = LOCK.lock();
        let mut recorder = match Recorder::open(c"victory grow test", &[], 2) {
            Ok(Some(recorder)) => recorder,
            Ok(None) => return, // no loader or no adapter here
            Err(e) => panic!("a machine that has Vulkan must give a queue: {e}"),
        };
        let streams = vec![
            victory_vulkan::stream::Stream::new(),
            victory_vulkan::stream::Stream::new(),
            victory_vulkan::stream::Stream::new(),
            victory_vulkan::stream::Stream::new(),
        ];
        assert_eq!(recorder.execute_streams(&streams).unwrap(), 1);
        assert_eq!(recorder.slots(), 4);
        assert_eq!(recorder.slot_values.len(), 4);
        let mut lists = vec![List::new(), List::new(), List::new(), List::new(), List::new()];
        assert_eq!(recorder.execute(&mut lists).unwrap(), 2);
        assert_eq!(recorder.slots(), 5);
        recorder.finish(2, &mut lists).unwrap();
    }

    #[test]
    fn parallel_record_gate_checks_non_empty_streams_and_command_threshold() {
        use victory_vulkan::stream::{Command, Stream};
        let mut big = Stream::new();
        for _ in 0..40 {
            big.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        }
        assert!(!should_parallel_record(&[]));
        assert!(!should_parallel_record(std::slice::from_ref(&big)));
        assert!(!should_parallel_record(&[big.clone(), Stream::new()]));

        let mut small = Stream::new();
        for _ in 0..10 {
            small.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        }
        assert!(!should_parallel_record(&[small.clone(), small.clone()]));
        assert!(should_parallel_record(&[big.clone(), big]));
    }

    #[test]
    fn describe_single_pass_counts_tail_and_dedups_pipelines() {
        use victory_vulkan::stream::{Command, Stream, handles};
        let mut s = Stream::new();
        s.push(Command::unbind(handles::graphics()));
        s.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        s.push(Command::unbind(handles::graphics()));
        s.push(Command::Dispatch { x: 2, y: 1, z: 1 });
        let out = describe(&[s]);
        assert!(out.starts_with("bind_pipeline=2,dispatch=1,draw=1 "), "got: {out}");
        assert!(out.contains("list0=[bind_pipeline draw(3x1@0) bind_pipeline dispatch(2x1x1)]"), "got: {out}");
        assert!(out.ends_with("pipelines0=[0x0]"), "got: {out}");
    }
}
