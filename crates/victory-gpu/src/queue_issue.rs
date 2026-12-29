//! The second half of `ExecuteCommandLists`: a submission the cross-queue
//! model (`crate::record::xqueue`) let go, recorded and handed to its lane.
//!
//! The first half (`crate::queue::submit_to_vulkan`) runs at the title's call:
//! its lists' streams, the root arguments, the lane. This half runs then too,
//! unless the title queue is held behind a `Wait` whose `Signal` has not come:
//! then it runs later, on the `xqueue-release` thread, in the queue's order.
//! Everything that reads title memory for the GPU's sake at submission
//! (indirect arguments, the capture, the frame dump) is done here, so a held
//! submission sees what the title wrote before releasing it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::stream::Stream;

use crate::record::QueueLane;
use crate::record::xqueue::model::{Point, Ticket};

mod failed;
pub(crate) mod fast_v2;
mod lane_order;
mod unlocked;

use lane_order::LaneOrder;

/// A title submission between its call and its issue.
pub(crate) struct Pending {
    pub streams: Vec<Stream>,
    pub queue_kind: u32,
    pub lists: usize,
    /// Root-parameter slices its lists wrote: stamped with the carrier at issue.
    pub slices: Vec<(u32, u64)>,
    /// Slices its own lists read, for `VICTORY_TABLE_MIRROR=issue` (`None`: `slices`). They differ in a cut submission,
    /// where the last segment carries the slices of all (`crate::value_hold`).
    pub tables: Option<Vec<(u32, u64)>>,
    /// What its lists may write into the title's descriptor heap (`crate::gpu_writes`); of a cut submission, all its lists.
    pub heap_writes: crate::gpu_writes::uses::Set,
    /// `ExecuteCommandLists` time (Unix us) when the queue timeline is kept.
    pub enter_us: Option<u64>,
    /// Title time since the previous `ExecuteCommandLists` returned (us), same condition.
    pub between_us: u64,
    /// Unix us when this submission was planned (its lists cut into segments, the ticket made), 0
    /// when the timeline is off: `S` line `plan_us` = this less `enter_us`.
    pub planned_us: u64,
    /// Bottom-of-pipe writes of its lists, done once it is issued (`VICTORY_VALUE_WAIT_HOLD`).
    pub writes: Vec<(u64, crate::queue::Written, usize)>,
    /// What its lists do with the ped skinning output (`crate::skin_order`, diagnostics).
    pub skin: Vec<crate::skin_order::Event>,
    /// Title ranges its lists declared writing, for the tile waits (`None`: unknown, `vram_tiles_wait`).
    pub tile_writes: Option<crate::phys::vram_tiles_wait::Writes>,
    /// Newest deferred root-table stamp (`stamp_defer`) its lists need done before it is issued (`0`: none).
    pub stamp_ticket: u64,
    /// Its lists are recorded ahead, and with that (`VICTORY_ISSUE_AHEAD`); `streams` is empty then.
    pub ahead: Option<crate::ahead::Marked>,
    /// Between which presents the title made the call (of a merged submission, the first).
    pub called: crate::ab::frames::Called,
}

impl Pending {
    /// Takes over the slices of `next`, whose lists run after this one's in the same submission.
    pub(crate) fn join_slices(&mut self, next: &mut Pending) {
        if self.tables.is_some() || next.tables.is_some() {
            let mut all = self.tables.take().unwrap_or_else(|| self.slices.clone());
            all.append(next.tables.as_mut().unwrap_or(&mut next.slices.clone()));
            self.tables = Some(all);
        }
        self.slices.append(&mut next.slices);
        self.heap_writes.join(&next.heap_writes);
    }
}

/// `VICTORY_ISSUE_UNLOCKED` (see `unlocked`).
pub(crate) fn unlocked_on() -> bool {
    unlocked::on()
}

/// The lane of index `l` (0 graphics, 1 compute).
fn lane_of(l: usize) -> QueueLane {
    if l == 0 { QueueLane::Graphics } else { QueueLane::Compute }
}

/// The release worker's entry: issues a ticket on the process's queue.
pub(crate) fn issue_released(t: Ticket<Pending>) {
    // As the title's own thread does at its call (`crate::queue::submit_to_vulkan`).
    victory_core::ab::live::latch();
    match crate::record::shared() {
        Some(shared) => issue(shared, t),
        None => tracing::warn!("xqueue: a released submission found no queue"),
    }
}

static GRAPHICS_ORDER: LaneOrder = LaneOrder::new("graphics");
static COMPUTE_ORDER: LaneOrder = LaneOrder::new("compute");

/// Records and submits `t` on its lane, after its cross-lane waits.
pub(crate) fn issue(shared: &'static crate::record::Shared, t: Ticket<Pending>) {
    let Ticket { queue, lane, waits, payload, epoch } = t;
    let Pending { streams, queue_kind, lists, slices, tables, heap_writes, enter_us, between_us, planned_us, writes, skin, tile_writes, stamp_ticket, ahead, called } = payload;
    let _issue = crate::critspan::ISSUE.span();
    let (streams, mut recorded) = match ahead {
        Some(ahead) => ahead.take(),
        None => (streams, None),
    };
    // Root tables the lists noted for the stamp pool (`VICTORY_STAMP_DEFER`): stamped before the GPU can read them.
    if stamp_ticket != 0 {
        let _join = crate::critspan::ISSUE_STAMP_JOIN.span();
        crate::list::stamp_defer::note_join_at_issue();
        crate::list::stamp_defer::join_upto(stamp_ticket);
    }
    // Call to here: the call's own work, then any time queued behind a hold or the release worker.
    let entry_us = enter_us.map_or(0, |e| crate::queue_timeline::unix_us().saturating_sub(e));
    let plan_us = enter_us.map_or(0, |e| planned_us.saturating_sub(e));
    let xq = shared.xq();
    // One frame label for the whole submission, even when a slot wait crosses present.
    let submit_frame = crate::frame::current();
    let mut streams = {
        let _span = crate::critspan::ISSUE_ARGS_SNAP.span();
        crate::args_snap::inject(shared.device(), streams, submit_frame)
    };
    let is_compute = lane == QueueLane::Compute;
    let fast_v2 = fast_v2::on();
    let skip_compute_empty = is_compute && crate::record::submit2::async_compute_fast_enabled();
    let skip_fuse_empty = !skip_compute_empty && crate::record::xqueue::fuse_enabled() && waits == [0, 0];
    let skip_fast_v2_empty = !skip_compute_empty && !skip_fuse_empty && fast_v2 && waits == [0, 0];
    if fast_v2::can_skip_empty(
        &streams,
        fast_v2,
        skip_compute_empty,
        skip_fuse_empty,
        skip_fast_v2_empty,
        recorded.is_none(),
        skin.is_empty(),
        tile_writes.is_none(),
        stamp_ticket,
    ) && !crate::framecap::armed()
        && !crate::frame_dump::enabled()
        && !crate::isolator::active()
        && !crate::fence_serial::on()
    {
        let q_pos = xq.queue_pos(queue);
        let point = [q_pos[0].max(waits[0]), q_pos[1].max(waits[1])];
        if slices.is_empty() || point != [0, 0] {
            if !slices.is_empty() {
                victory_vulkan::slice_carry::carried_point(&slices, point);
            }
            crate::gpu_writes::uses::issued(lane, None, heap_writes);
            xq.issued(queue, lane, epoch, waits, None);
            let _writes = crate::critspan::ISSUE_WRITES.span();
            let defer = !writes.is_empty() && crate::fence_async::wanted();
            publish_writes(xq, Some(point), writes, defer);
            if skip_compute_empty {
                crate::record::xqueue::note_async_fast_empty();
            } else if skip_fuse_empty {
                crate::record::xqueue::note_fuse_empty_skipped();
            } else {
                fast_v2::note_empty_skipped();
            }
            return;
        }
    }
    let dump_seq = {
        let _span = crate::critspan::ISSUE_FRAME_DUMP.span();
        crate::frame_dump::record_submission(&streams, if is_compute { "compute" } else { "direct" })
    };
    {
        let _span = crate::critspan::ISSUE_FRAMECAP.span();
        crate::framecap::on_submission(queue_kind, is_compute, &streams);
    }
    let table_watch = if is_compute { None } else { crate::table_watch::gather(&streams) };
    // Stamp what retired imports left owed in the heap before the wait for a ring slot and before the submit and recorder
    // locks: it overlaps the GPU's work there, and the flush the recorder runs before the submit finds it done.
    fast_v2::prepare_pre_urgent(fast_v2);
    crate::pipeline::placed_volatile::submit::before_submit(shared.device());
    let defer_post = smooth_pacing_v2_on() || fast_v2;
    // Hold per-lane turn across slot_wait + submit so k+1 never overtakes k or
    // reads stale bank state, while keeping SUBMITTING free during slot_wait.
    let issue_start_us = enter_us.map(|_| crate::queue_timeline::unix_us());
    let slot_wait = crate::counters::time(crate::counters::Stage::SlotWait);
    let mut _turn = Some(if is_compute { COMPUTE_ORDER.acquire() } else { GRAPHICS_ORDER.acquire() });
    let turn_us = issue_start_us.map_or(0, |s| crate::queue_timeline::unix_us().saturating_sub(s));
    #[cfg(target_arch = "x86_64")]
    let dxr_needed = !is_compute && crate::dxr_host::enabled() && !crate::isolator::active();
    #[cfg(not(target_arch = "x86_64"))]
    let dxr_needed = false;
    let single_lock = defer_post && !dxr_needed;
    let (issuing, mut _submitting, mut recorder, blocked, prep_us, wait_us, verified_slot) = if single_lock {
        // V2 fast path (no DXR): run seal/repair outside both locks, then check `slot_wait`
        // under the single `_submitting` + `recorder` acquisition. Only on the rare wait path
        // (~2-5%) do we drop both locks while waiting on the GPU, avoiding the second lock
        // round-trip on the 95-98% no-wait fast path.
        let args = crate::phys::vram_shadow::args::named(&streams);
        let issuing = crate::list::roots::stamp_trace::before_submit(tables.as_deref().unwrap_or(&slices), |start, end| args.touches(start, end));
        if args.repair(&mut streams) {
            recorded = None;
        }
        let mut submitting = lock_lane_submitting(is_compute);
        let mut recorder = lock_lane_recorder(shared, is_compute);
        let check = recorder.slot_wait_verified(streams.len());
        let prep_us = enter_us.map_or(0, |e| crate::queue_timeline::unix_us().saturating_sub(e));
        let (blocked, wait_us, verified_slot) = match check {
            Err(p) => {
                let waited_val = p.value();
                drop(recorder);
                drop(submitting);
                let waited_at = enter_us.map(|_| std::time::Instant::now());
                let slot_result = p.wait_direct(shared.device());
                slot_wait.done();
                let wait_us = waited_at.map_or(0, |t| t.elapsed().as_micros() as u64);
                let ok = slot_result.is_ok();
                if let Err(e) = slot_result {
                    tracing::warn!(%e, ?lane, "a slot wait outside the queue lock failed; the submission waits under it");
                }
                submitting = lock_lane_submitting(is_compute);
                recorder = lock_lane_recorder(shared, is_compute);
                (true, wait_us, ok.then_some(waited_val))
            }
            Ok(val) => {
                slot_wait.done();
                (false, 0, Some(val))
            }
        };
        (issuing, submitting, recorder, blocked, prep_us, wait_us, verified_slot)
    } else {
        let pending = if is_compute {
            shared.lock_compute().and_then(|comp| comp.slot_wait(streams.len()))
        } else {
            shared.lock().slot_wait(streams.len())
        };
        // Our own work between the call and the wait for a ring slot (publish, streams, injection).
        let prep_us = enter_us.map_or(0, |e| crate::queue_timeline::unix_us().saturating_sub(e));
        let waited_at = enter_us.map(|_| std::time::Instant::now());
        let slot_result = pending.map(|p| p.wait_direct(shared.device()));
        let blocked = slot_result.is_some();
        slot_wait.done();
        let wait_us = waited_at.map_or(0, |t| t.elapsed().as_micros() as u64);
        if let Some(Err(e)) = slot_result {
            tracing::warn!(%e, ?lane, "a slot wait outside the queue lock failed; the submission waits under it");
        }
        // Per-lane submit lock acquired AFTER slot_wait so GPU waits never stall
        // shown_async / dump_async / framecap or other SUBMITTING waiters.
        let args = crate::phys::vram_shadow::args::named(&streams);
        let issuing = crate::list::roots::stamp_trace::before_submit(tables.as_deref().unwrap_or(&slices), |start, end| args.touches(start, end));
        if args.repair(&mut streams) {
            recorded = None;
        }
        let submitting = lock_lane_submitting(is_compute);
        let recorder = lock_lane_recorder(shared, is_compute);
        (issuing, submitting, recorder, blocked, prep_us, wait_us, None)
    };
    // Note: DXR scene preparation must run before holding `recorder` (imports may lock it).
    // On the `single_lock` path `dxr_needed` is guaranteed false.
    #[cfg(target_arch = "x86_64")]
    let scene = if dxr_needed {
        drop(recorder);
        let prepared = crate::dxr_record::submit::prepare(shared.device(), &mut streams);
        recorder = lock_lane_recorder(shared, is_compute);
        prepared
    } else { None };
    // The order of the submissions is final here (`VICTORY_TWIN_WINDOW`).
    crate::target::twin_window::apply(&mut streams);
    if crate::target::twin_stencil::apply(&mut streams) {
        recorded = None;
    }
    let mut sems = smallvec::SmallVec::<[victory_vulkan::command::Sem; 1]>::new();
    for (l, &v) in waits.iter().enumerate() {
        if let Some(sem) = shared.wait_sem(lane_of(l), v) {
            sems.push(sem);
        }
    }
    let guard_submit = {
        let _span = crate::critspan::ISSUE_REVALIDATE.span();
        let guard = crate::remap::begin_guard_submit(is_compute);
        // `VICTORY_TABLE_MIRROR`: a copy whose source moved since the publish is made again now (`=issue`, `=issue-all`: made now).
        crate::list::table_mirror::revalidate(tables.as_deref().unwrap_or(&slices), &heap_writes);
        guard
    };
    recorder.note_blocked(blocked);
    // The queue value the card has completed, for what waits on it after the
    // locks are let go (`crate::texcopy`).
    let mut completed = None;
    let mut issued_at = None;
    // Retired imports and buffers the GPU is past: decided under `_submitting`, dropped after it.
    let mut retired_gone = None;
    let exec_at = enter_us.map(|_| std::time::Instant::now());
    let executing = crate::counters::time(crate::counters::Stage::Execute);
    crate::phys::vram_tiles_wait::carry(tile_writes);
    recorder.recorded_ahead(recorded);
    recorder.called(Some(called));
    let hand_over = crate::record::stuck_later();
    recorder.streams_later(hand_over);
    let _verified = verified_slot.filter(|_| fast_v2).map(|v| recorder.guard_verified_slot(streams.len(), v));
    let executed = recorder.execute_streams_with_waits(&streams, &sems);
    drop(_verified);
    recorder.streams_later(false);
    recorder.called(None);
    // Freed at the end of this call, as the streams of this submission were.
    let (stuck, _past) = executed.as_ref().map_or((None, None), |&value| recorder.issued(value));
    crate::phys::vram_tiles_wait::carry(None);
    executing.done();
    let exec_us = exec_at.map_or(0, |t| t.elapsed().as_micros() as u64);
    // Release the recorder lock before taking `xqueue`'s state lock or querying the
    // lock-free timeline counter; `_submitting` still orders this submission's
    // bookkeeping against the next submission on this lane.
    drop(recorder);
    let after = crate::critspan::ISSUE_AFTER_EXECUTE.span();
    crate::gpu_writes::uses::issued(lane, executed.as_ref().ok().copied(), heap_writes);
    crate::list::table_mirror::issued(lane, executed.as_ref().ok().copied());
    let ok_value = match executed {
        Ok(value) => {
            // What a remap retired is freed once both queues are past it
            // (`crate::remap`); noted before the model lets a remap gate pass.
            guard_submit.finish_issued(value);
            victory_vulkan::slice_carry::carried(&slices, lane.index(), value);
            xq.issued(queue, lane, epoch, waits, Some(value));
            issued_at = Some(value);
            completed = shared.completed_for(lane);
            Some(value)
        }
        Err(e) => {
            xq.issued(queue, lane, epoch, waits, None);
            crate::target::twin_window::failed();
            crate::target::twin_stencil::failed();
            failed::log_failure(&streams, lists, &e);
            None
        }
    };
    drop(issuing);
    drop(after);
    // Levels the card finished writing are read into their images with the
    // queue and the submission lock let go: a walk of a texture's memory.
    let release = crate::critspan::ISSUE_RELEASE.span();
    let mut timeline_emit = None;
    if let Some(value) = ok_value {
        crate::skin_order::issued(skin, value);
        if let Some(w) = table_watch {
            crate::table_watch::issued(w, value);
        }
        crate::texcopy::issued_on(is_compute, value, &streams);
        crate::frame_dump::dispatches::note_value(dump_seq, value);
        crate::args_snap::issued_on(is_compute, value, &streams);
        crate::img_dump::issued_on(is_compute, value, &streams, submit_frame);
        if let Some(done) = completed {
            let other = if is_compute { QueueLane::Graphics } else { QueueLane::Compute };
            let other_done = shared.completed_for(other).unwrap_or(if is_compute { 0 } else { u64::MAX });
            let (gfx_done, comp_done) = if is_compute { (other_done, done) } else { (done, other_done) };
            if unlocked::on() {
                retired_gone = Some(crate::remap::take_due_with_compute(gfx_done, comp_done));
            } else {
                crate::remap::release_with_compute(gfx_done, comp_done);
            }
            crate::pipeline::placed_slot_pool::drain(gfx_done, comp_done);
            if let Some(enter_us) = enter_us {
                let behind = value.saturating_sub(1).saturating_sub(done);
                if defer_post {
                    timeline_emit = Some((value, enter_us, behind));
                } else {
                    crate::queue_timeline::submitted(is_compute, value, enter_us, wait_us, exec_us, streams.len(), behind, prep_us, between_us, issue_start_us.map_or(0, |s| s.saturating_sub(enter_us)), turn_us, plan_us, entry_us);
                    crate::queue_timeline::waited(is_compute, value, waits);
                }
            }
        }
        if !defer_post {
            say_submitted(&streams, lists, value, lane);
        }
    }
    #[cfg(target_arch = "x86_64")]
    match (scene, issued_at) {
        (Some(batch), Some(value)) => batch.finish(value),
        (Some(batch), None) => batch.abandon(),
        (None, _) => {}
    }
    #[cfg(target_arch = "x86_64")]
    if !is_compute && crate::dxr_host::enabled() && let Some(done) = completed {
        crate::dxr_record::submit::retire(done);
    }
    drop(_submitting);
    let _writes = crate::critspan::ISSUE_WRITES.span();
    let later = issued_at.is_some() && !writes.is_empty() && crate::fence_async::wanted();
    let point = issued_at.map(|value| if is_compute { [0, value] } else { [value, 0] });
    publish_writes(xq, point, writes, later);
    drop(_writes);
    // Let the next submission on this lane enter `slot_wait` while post-submit
    // telemetry, retirement freeing, and `completed_on` hooks finish.
    if early_turn_on() || defer_post {
        drop(_turn.take());
    }
    if defer_post {
        if let Some((value, enter_us, behind)) = timeline_emit {
            crate::queue_timeline::submitted(is_compute, value, enter_us, wait_us, exec_us, streams.len(), behind, prep_us, between_us, issue_start_us.map_or(0, |s| s.saturating_sub(enter_us)), turn_us, plan_us, entry_us);
            crate::queue_timeline::waited(is_compute, value, waits);
        }
        if let Some(value) = ok_value {
            say_submitted(&streams, lists, value, lane);
        }
    }
    if hand_over && let Some(stuck) = stuck {
        stuck.attach(streams);
    }
    drop(release);
    if let Some(gone) = retired_gone {
        let _span = crate::critspan::ISSUE_FREE_RETIRED.span();
        gone.free_later();
    }
    if let Some(done) = completed {
        crate::texcopy::completed_on(is_compute, done);
        crate::args_snap::completed_on(is_compute, done);
        crate::img_dump::completed_on(is_compute, done);
    }
}

/// Publishes a submission's bottom-of-pipe writes ordered after `point`
/// (either deferred via `fence_async::write_after` or written directly),
/// keeping `Publishing` held until every label point is recorded in `xq`.
fn publish_writes(
    xq: &'static crate::record::xqueue::Live<Pending>,
    point: Option<Point>,
    writes: Vec<(u64, crate::queue::Written, usize)>,
    defer: bool,
) {
    if writes.is_empty() {
        return;
    }
    let _publishing = crate::record::xqueue::Publishing::begin();
    let batch_labels = crate::record::xqueue::batch_labels_on();
    if let Some(p) = point.filter(|_| defer) {
        let mut labels = smallvec::SmallVec::<[(u64, usize, u64); 4]>::new();
        for &(at, what, bytes) in &writes {
            if let crate::queue::Written::Value(v) = what {
                labels.push((at, bytes, v));
            }
        }
        if !labels.is_empty() {
            crate::fence_async::note_in_flight(&writes);
        }
        crate::fence_async::write_after(p, writes);
        if batch_labels {
            for &(at, _, v) in &labels {
                crate::list::value_wait_diag::wrote(at, v);
            }
            xq.labels_written(&labels, Some(p));
        } else {
            for (at, bytes, v) in labels {
                crate::list::value_wait_diag::wrote(at, v);
                xq.label_written(at, bytes, v, Some(p));
            }
        }
    } else if batch_labels {
        let mut labels = smallvec::SmallVec::<[(u64, usize, u64); 4]>::new();
        for (at, what, bytes) in writes {
            what.write(at as *mut u8, bytes);
            if let crate::queue::Written::Value(v) = what {
                crate::list::value_wait_diag::wrote(at, v);
                labels.push((at, bytes, v));
            }
        }
        xq.labels_written(&labels, point);
    } else {
        for (at, what, bytes) in writes {
            what.write(at as *mut u8, bytes);
            if let crate::queue::Written::Value(v) = what {
                crate::list::value_wait_diag::wrote(at, v);
                xq.label_written(at, bytes, v, point);
            }
        }
    }
}

/// The first few submissions and every 4096th, with what they are made of.
fn say_submitted(streams: &[Stream], lists: usize, value: u64, lane: QueueLane) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 4 && !n.is_multiple_of(4096) {
        return;
    }
    let commands: usize = streams.iter().map(|s| s.len()).sum();
    // What the frame is *made of*, not only how long it is: a submission of
    // 630 draws with no pipeline bound and no render pass open records 630
    // draws and shows nothing, and the count alone cannot tell that apart from
    // a frame that works.
    let mut kinds: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
    for stream in streams {
        for (kind, n) in stream.counts() {
            *kinds.entry(kind).or_insert(0) += n;
        }
    }
    let kinds: Vec<String> = kinds.into_iter().map(|(kind, n)| format!("{kind}={n}")).collect();
    tracing::info!(lists, commands, value, ?lane, composition = %kinds.join(","), "frame submitted on Vulkan");
}

/// Tells `fence := value` for a queue `Signal` whose work is `point`: at once,
/// or once the GPU has passed `point` (`crate::fence_async`), or after a drain
/// (`VICTORY_FENCE_SERIALIZE`).
pub(crate) fn tell_fence(fence: usize, value: u64, point: Point) {
    if crate::fence_serial::on() {
        crate::fence_serial::drain();
    } else if crate::fence_async::wanted() && crate::fence_async::defer_point(fence, value, point) {
        return;
    }
    crate::fence::set_if_live(fence, value);
}

fn lock_lane_submitting(is_compute: bool) -> parking_lot::MutexGuard<'static, ()> {
    let locking = crate::counters::time(crate::counters::Stage::SubmitLock);
    let g = if is_compute { crate::record::lock_compute_submitting() } else { crate::record::lock_submitting() };
    locking.done();
    g
}

fn lock_lane_recorder(shared: &'static crate::record::Shared, is_compute: bool) -> parking_lot::MutexGuard<'static, crate::record::Recorder> {
    let locking = crate::counters::time(crate::counters::Stage::SubmitLock);
    let g = if is_compute {
        match shared.lock_compute() {
            Some(g) => g,
            None => shared.lock(),
        }
    } else {
        shared.lock()
    };
    locking.done();
    g
}

/// `VICTORY_SMOOTH_PACING_V2` (default OFF; `1|on|true` enables): single-pass `slot_wait`
/// lock acquisition, post-turn telemetry/log release, and deferred present coalescing.
#[inline]
pub(crate) fn smooth_pacing_v2_on() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_smooth_pacing_v2(&ON),
    }
}

#[cold]
fn init_smooth_pacing_v2(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = smooth_pacing_v2_setting(std::env::var("VICTORY_SMOOTH_PACING_V2").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

fn smooth_pacing_v2_setting(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// `VICTORY_ISSUE_EARLY_TURN` (default ON, `=0` reverts): release the per-lane turn guard after
/// writes, `Publishing`, and label notification finish so the next submission can enter
/// `slot_wait` while `retired_gone.free_later()` and `completed_on` hooks run.
#[inline]
fn early_turn_on() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_early_turn(&ON),
    }
}

#[cold]
fn init_early_turn(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = early_turn_setting(std::env::var("VICTORY_ISSUE_EARLY_TURN").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

fn early_turn_setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false"))
}

#[cfg(test)]
mod early_turn_tests {
    use super::early_turn_setting;

    #[test]
    fn early_turn_defaults_on_and_zero_reverts() {
        assert!(early_turn_setting(None));
        assert!(early_turn_setting(Some("1")));
        assert!(!early_turn_setting(Some("0")));
        assert!(!early_turn_setting(Some(" off ")));
        assert!(!early_turn_setting(Some("false")));
    }

    #[test]
    fn smooth_pacing_v2_defaults_off_and_accepts_truthy_values() {
        assert!(!super::smooth_pacing_v2_setting(None));
        assert!(!super::smooth_pacing_v2_setting(Some("0")));
        assert!(!super::smooth_pacing_v2_setting(Some("off")));
        assert!(!super::smooth_pacing_v2_setting(Some("false")));
        assert!(super::smooth_pacing_v2_setting(Some("1")));
        assert!(super::smooth_pacing_v2_setting(Some(" on ")));
        assert!(super::smooth_pacing_v2_setting(Some("TRUE")));
    }
}
