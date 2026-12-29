//! Recording and submitting lists.

use super::*;

impl Recorder {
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
        crate::phys::vram_tiles::seam_flush_before_submit();
        if let Some((sem, s_val)) = victory_vulkan::sparse_window::flush_for_submit(self.ring.device()) {
            self.ring.submit_with_waits(
                &self.slots_scratch[..lists.len()],
                &self.timeline,
                &[Sem::timeline(sem, s_val)],
                value,
            )?;
        } else {
            self.ring
                .submit(&self.slots_scratch[..lists.len()], &self.timeline, None, value)?;
        }
        self.next = value;
        victory_vulkan::stats::issued(value);
        Ok(value)
    }

    /// The next submission's lists as `crate::ahead` recorded them.
    pub(crate) fn recorded_ahead(&mut self, ready: Option<victory_vulkan::command::ahead::Ready>) {
        self.ahead = ready;
    }

    /// When the title called for the next submission (`None`: it did not).
    pub(crate) fn called(&mut self, at: Option<crate::ab::frames::Called>) {
        self.timing.called = at;
    }

    /// Whether the caller hands the next submissions' streams over after they are issued ([`Self::issued`]).
    pub(crate) fn streams_later(&mut self, later: bool) {
        self.streams_later = later;
    }

    /// Where the streams of submission `value` go, and what held those of the one before: for the caller to fill and to
    /// drop once it has let the locks go.
    pub(crate) fn issued(&mut self, value: u64) -> (Option<std::sync::Arc<Stuck>>, Option<std::sync::Arc<Stuck>>) {
        let at = self.last_submit.as_ref().filter(|(v, _)| *v == value).map(|(_, stuck)| std::sync::Arc::clone(stuck));
        (at, self.past_submit.take())
    }

    /// Puts the lists of `ready` into the ring's `range`. `false`: they are not what would be recorded now.
    pub(super) fn install_ahead(&mut self, ready: victory_vulkan::command::ahead::Ready, range: std::ops::Range<usize>) -> bool {
        let Some(lists) = crate::ahead::commit(ready, range.len()) else { return false };
        for (slot, mut spare) in range.zip(lists) {
            self.ring.swap(slot, &mut spare);
            self.timing.swap(self.ring.device(), slot, &mut spare.timing);
            spare.keep();
        }
        true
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
        let ahead = self.ahead.take();
        let fast_v2 = crate::queue_issue::fast_v2::on();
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
        let isolator_on = crate::isolator::active();
        let filtered;
        let base_streams: &[victory_vulkan::stream::Stream] = if isolator_on {
            filtered = crate::isolator::filter_streams(streams);
            &filtered
        } else {
            streams
        };
        let sanitized: smallvec::SmallVec<[std::borrow::Cow<'_, Stream>; 4]>;
        let mut active_streams: smallvec::SmallVec<[&Stream; 8]> = if is_compute {
            sanitized = base_streams
                .iter()
                .map(sanitize_stream_for_compute)
                .collect();
            sanitized.iter().map(std::borrow::Cow::as_ref).collect()
        } else {
            base_streams.iter().collect()
        };
        // Avoid cloning `self.crumbs` `Arc` when breadcrumbs are disabled.
        let marks_on = self.crumbs.is_some() && {
            use victory_core::ab::live;
            live::get(live::Live::Breadcrumbs) != Some(false)
        };
        let compacted_indices: Option<smallvec::SmallVec<[usize; 8]>> =
            if fast_v2 && ahead.is_none() && !isolator_on && !marks_on {
                if let Some((kept, idx)) = crate::queue_issue::fast_v2::compact_non_empty(&active_streams) {
                    let dropped = active_streams.len() - kept.len();
                    crate::queue_issue::fast_v2::note_empty_streams_dropped(dropped);
                    if kept.is_empty() {
                        let value = self.next + 1;
                        let sig = if is_compute {
                            self.timeline
                                .signal_compute_with_waits(self.ring.device(), waits, value)
                        } else {
                            self.timeline
                                .signal_with_waits(self.ring.device(), waits, value)
                        };
                        if let Err(e) = sig {
                            if e.to_lowercase().contains("lost") {
                                self.lost = true;
                                self.ring.device().log_fault();
                                tracing::warn!(%e, "the device was lost: later submissions advance the fence and send nothing");
                            }
                            return Err(e);
                        }
                        self.next = value;
                        return Ok(value);
                    }
                    active_streams = kept;
                    Some(idx)
                } else {
                    None
                }
            } else {
                None
            };
        let allow_timestamps = !is_compute || self.ring.device().compute_timestamps_supported();
        let value = self.next + 1;
        let n = active_streams.len();
        // A buffer is not recorded into again until the submission that last
        // used it has finished: waiting on the max timeline value once frees all
        // slots of the bank together for parallel recording (`banks`; with one
        // bank, slots `0..n` and the submission before this one). Before a
        // widening too, which moves the banks.
        let mut laps = exec_phase::Laps::start(value);
        let max_used = self.next_wait_value(n);
        let verified_slot = fast_v2 && super::shared::take_verified_slot(self, n, max_used);
        if max_used != 0 {
            if verified_slot {
                crate::queue_issue::fast_v2::note_slot_wait_reused();
            } else {
                self.wait(max_used)?;
            }
        }
        laps.lap(exec_phase::Phase::BankWait);
        let record_watch = exec_phase::watch(crate::list::stamp_stall::Kind::ExecRecord, value);
        self.note_record_start(is_compute);
        self.ensure_slots(n)?;
        let range = self.next_range(n);
        let base = range.start;
        // `VICTORY_BREADCRUMBS`: each list's marker slot, armed for this value (the slot wait
        // above made the GPU done with them).
        let marks = if marks_on { self.crumbs.clone() } else { None };
        let writers: smallvec::SmallVec<[Option<victory_vulkan::breadcrumbs::Writer>; 8]> = match marks.as_ref() {
            Some(c) => (0..n).map(|i| c.arm(base + i, value)).collect(),
            None => smallvec::SmallVec::new(),
        };
        // Serialize `target_layout::LAYOUTS` across graphics and async compute when a submission
        // touches image layouts (copies, clears, render passes, or layout-changing barriers).
        // Pure compute+buffer streams only bump `compute_epoch` via `max` and never block on graphics.
        static LAYOUT_ORDER: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        let _layout_guard = (async_compute_enabled() && submit2::touches_image_layouts(&active_streams))
            .then(|| LAYOUT_ORDER.lock());
        if ahead.is_some_and(|ready| self.install_ahead(ready, range.clone())) {
            // The ring holds the lists now, as either way below would have recorded them.
        } else if should_parallel_record_refs(&active_streams) {
            struct RecordTask<'a> {
                stream: &'a victory_vulkan::stream::Stream,
                timing: Option<&'a mut victory_vulkan::timestamps::TimestampPool>,
                seed: victory_vulkan::target_layout::LayoutMap,
                final_layouts: victory_vulkan::target_layout::LayoutMap,
            }
            let seeds = crate::queue_issue::fast_v2::remap_seeds(
                victory_vulkan::stream::Stream::plan_layouts(base_streams),
                compacted_indices.as_deref(),
            );
            let mut timing_slots = if allow_timestamps {
                self.timing
                    .prepare_many(self.ring.device(), range.clone())
            } else {
                None
            };
            let mut tasks: smallvec::SmallVec<[RecordTask<'_>; 8]> = match timing_slots.as_deref_mut() {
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
            let record_one = |slot: usize, task: &mut RecordTask<'_>, commands: &mut victory_vulkan::command::CommandBuffer<'_>| {
                // `slot` counts from `base` here: the first list of the submission, in any bank.
                if slot == 0 {
                    victory_vulkan::ptr_pagedir::prologue(commands, is_compute);
                }
                let writer = writers.get(slot).copied().flatten();
                let (res, final_layouts) = victory_vulkan::target_layout::with_local_layouts(
                    std::mem::take(&mut task.seed),
                    || victory_vulkan::breadcrumbs::with(writer, || task.stream.record_with(commands, task.timing.take())),
                );
                task.final_layouts = final_layouts;
                res
            };
            if victory_vulkan::command::inplace::enabled() {
                // `VICTORY_RECORD_INPLACE`: the longest list on this thread.
                let lengths: smallvec::SmallVec<[usize; 8]> = active_streams.iter().map(|s| s.len()).collect();
                self.ring.record_in_place_at(base, &mut tasks, &lengths, &record_one)?;
            } else {
                self.ring.record_zipped_at(base, &mut tasks, record_one)?;
            }
            let finals: smallvec::SmallVec<[_; 8]> = tasks.into_iter().map(|t| t.final_layouts).collect();
            victory_vulkan::target_layout::commit_layouts(&finals);
        } else {
            for (i, stream) in active_streams.iter().copied().enumerate() {
                let slot = base + i;
                let timing = if allow_timestamps {
                    self.timing.take(self.ring.device(), slot)
                } else {
                    None
                };
                self.ring
                    .record(slot, |commands| {
                        // `VICTORY_PTR_PAGEDIR` (staged): the directory words this queue has not copied yet, first,
                        // in the first list of the *submission* (`i`, not the ring slot: with banks
                        // `VICTORY_RING_DEPTH` a later bank starts at `base`, never at slot 0).
                        if i == 0 {
                            victory_vulkan::ptr_pagedir::prologue(commands, is_compute);
                        }
                        let writer = writers.get(i).copied().flatten();
                        victory_vulkan::breadcrumbs::with(writer, || stream.record_with(commands, timing))
                    })?;
            }
        }
        drop(_layout_guard);
        laps.lap(exec_phase::Phase::Record);
        drop(record_watch);
        // Three steps that can wait on something that is not ours (`exec_phase`, `list::stamp_stall`).
        let step = exec_phase::watch(crate::list::stamp_stall::Kind::ExecSeam, value);
        crate::phys::vram_tiles::seam_flush_before_submit();
        laps.sub(exec_phase::Phase::Seam);
        drop(step);
        let step = exec_phase::watch(crate::list::stamp_stall::Kind::ExecUrgent, value);
        crate::list::heap_roots::flush_urgent();
        crate::list::table_mirror::settle();
        laps.sub(exec_phase::Phase::Urgent);
        drop(step);
        let step = exec_phase::watch(crate::list::stamp_stall::Kind::ExecSparse, value);
        let sparse_wait = victory_vulkan::sparse_window::flush_for_submit(self.ring.device());
        laps.sub(exec_phase::Phase::Sparse);
        drop(step);
        let mut all_waits_buf = smallvec::SmallVec::<[Sem; 2]>::new();
        let all_waits = if let Some((sem, s_val)) = sparse_wait {
            all_waits_buf.extend_from_slice(waits);
            all_waits_buf.push(Sem::timeline(sem, s_val));
            &all_waits_buf[..]
        } else {
            waits
        };
        laps.lap(exec_phase::Phase::PreSubmit);
        let submit_watch = exec_phase::watch(crate::list::stamp_stall::Kind::ExecSubmit, value);
        if let Err(e) = self.ring.submit_with_waits(
            &self.slots_scratch[range.clone()],
            &self.timeline,
            all_waits,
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
        laps.lap(exec_phase::Phase::Submit);
        drop(submit_watch);
        // Only a submitted value names a slot: marked before the submit, a
        // failed record or submit left a value nothing will signal, and the
        // next submission waited on it forever, holding the queue.
        self.mark_submitted(range, value);
        let lane = if is_compute { "compute" } else { "graphics" };
        let table = crumbs::set(marks.as_ref(), lane, &active_streams, base);
        let stuck = std::sync::Arc::new(if self.streams_later { awaiting(table) } else { snapshot(base_streams, table) });
        if is_compute {
            crumbs::note_compute(value, &stuck, &self.timeline);
        }
        self.past_submit = self.last_submit.replace((value, stuck)).map(|(_, past)| past);
        crate::devmem::note_issued(is_compute, value);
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
