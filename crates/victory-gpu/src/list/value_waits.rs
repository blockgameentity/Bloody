//! In-list value waits and the labels they read.

use super::*;

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    /// Recording order among the waits and held writes of all lists (`crate::value_hold`).
    pub(crate) seq: u64,
    pub(super) address: u64,
    pub(super) comparison: u32,
    pub(super) reference: u64,
    pub(super) wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        let met = self.holds();
        met
    }

    /// The value at the address now (its low half for a 32-bit wait), if mapped: what the lane has
    /// issued a write of, though the title is not told it yet (`crate::fence_async::in_flight`),
    /// else what the memory holds.
    pub(crate) fn current(&self) -> Option<u64> {
        if let Some(v) = crate::fence_async::in_flight_for(self.address, self.wide) {
            return Some(v);
        }
        let bytes = if self.wide { 8 } else { 4 };
        let mut raw = [0u8; 8];
        (self.address != 0 && crate::host_read::read_value(self.address, &mut raw[..bytes]))
            .then(|| u64::from_le_bytes(raw))
    }

    pub(super) fn holds(&self) -> bool {
        self.address == 0 || self.current().is_none_or(|v| self.holds_for(v))
    }

    /// Blocks until this wait is met or `timeout` elapses, waking immediately when a label write
    /// lands at `self.address` (`VICTORY_FENCE_WAKE_V2`). Portable (Linux + Windows), zero `Sleep(0)`.
    #[allow(dead_code)]
    pub(crate) fn wait_until_met(&self, timeout: std::time::Duration) -> bool {
        if self.address == 0 {
            return true;
        }
        crate::fence_async::wait_for_value(self.address, timeout, || self.holds())
    }

    #[cfg(test)]
    pub(crate) fn for_test(address: u64, comparison: u32, reference: u64, wide: bool) -> Self {
        ValueWait { seq: 0, address, comparison, reference, wide }
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
pub(super) static VALUE_WAITS: parking_lot::Mutex<Vec<(usize, ValueWait)>> = parking_lot::Mutex::new(Vec::new());
pub(super) static VALUE_WAITS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let (_, taken) = take_waits_of(lists);
    taken.into_iter().filter(|t| !t.met_now()).map(|t| t.wait).collect()
}

/// A wait taken from [`VALUE_WAITS`], with the list's index and, when the lock scope is the old one
/// (`VICTORY_VALUE_WAIT_READ_UNLOCKED=0`), the answer read while the lock was held.
struct Taken {
    pub(super) index: usize,
    pub(super) wait: ValueWait,
    pub(super) read_locked: Option<bool>,
}

impl Taken {
    pub(super) fn met_now(&self) -> bool {
        self.read_locked.unwrap_or_else(|| self.wait.met())
    }

    /// Reads the value at most once (under `VICTORY_FENCE_WAKE_V2=1`), returning `(met, observed_value)`.
    /// Eliminates the redundant `wait.current()` call in `value_wait_diag::unmet_at_submit` and fixes
    /// the stale `reference=X now=Some(X)` log mismatch.
    pub(super) fn check_once(&self) -> (bool, Option<u64>) {
        if let Some(met) = self.read_locked {
            return (met, None);
        }
        if self.wait.address == 0 {
            return (true, None);
        }
        let cur = self.wait.current();
        let met = cur.is_none_or(|v| self.wait.holds_for(v));
        (met, cur)
    }
}

/// `VICTORY_VALUE_WAIT_READ_UNLOCKED` (on; `=0` = read the labels while `VALUE_WAITS` is held): the
/// waits of the lists are taken under the lock and read after it is released. The read can sleep in
/// the kernel on the address-space lock (w212: `submit.value_hold` / `submit.plan` asleep in
/// `process_vm_rw` up to 3.2 s), and every job thread's `wait_for` takes this lock to record a wait.
#[inline]
fn read_unlocked() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = !std::env::var("VICTORY_VALUE_WAIT_READ_UNLOCKED").is_ok_and(|v| v.trim() == "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Takes the waits of `lists` out of [`VALUE_WAITS`] (whether there were any, then them in recorded
/// order), reading their labels only after the lock is released unless [`read_unlocked`] is off.
fn take_waits_of(lists: &[This]) -> (bool, Vec<Taken>) {
    let hf = super::stamp_late::hitch_free();
    let any_may_wait = if hf {
        lists.iter().any(|&l| {
            // SAFETY: `l` is null or a live `List`; `wait_for_op` stores `has_value_wait=true`
            // with `Release` before pushing to `VALUE_WAITS`.
            l.is_null() || unsafe { (*l.cast::<List>()).has_value_wait.load(std::sync::atomic::Ordering::Acquire) }
        })
    } else {
        true
    };
    if !any_may_wait {
        return (false, Vec::new());
    }
    let candidates: smallvec::SmallVec<[(usize, usize); 8]> = if hf {
        lists
            .iter()
            .enumerate()
            .filter_map(|(i, &l)| {
                let may_wait = l.is_null()
                    || unsafe { (*l.cast::<List>()).has_value_wait.load(std::sync::atomic::Ordering::Relaxed) };
                may_wait.then_some((l as usize, i))
            })
            .collect()
    } else {
        smallvec::SmallVec::new()
    };
    let unlocked = read_unlocked();
    let mut taken = Vec::new();
    let mut waits = VALUE_WAITS.lock();
    if hf {
        waits.retain(|&(list, wait)| match candidates.iter().find(|&&(ptr, _)| ptr == list) {
            Some(&(_, index)) => {
                taken.push(Taken { index, wait, read_locked: (!unlocked).then(|| wait.met()) });
                false
            }
            None => true,
        });
    } else {
        waits.retain(|&(list, wait)| match lists.iter().position(|&l| l as usize == list) {
            Some(index) => {
                taken.push(Taken { index, wait, read_locked: (!unlocked).then(|| wait.met()) });
                false
            }
            None => true,
        });
    }
    VALUE_WAITS_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
    drop(waits);
    (!taken.is_empty(), taken)
}

/// `VICTORY_VALUE_WAIT_HOLD` (on; `=0` runs everything in call order): a submission whose lists wait for a value (`>=`) that no
/// submitted work has written yet is held behind it (`crate::record::xqueue`, as a queue `Wait`),
/// and every list's bottom-of-pipe writes are done when the list is issued, so the lane runs the
/// waiting work after the work that writes its value, as the console's GPU does. Not with
/// `VICTORY_FENCE_SERIALIZE` (which does the writes at completion and never holds).
#[inline]
pub(crate) fn value_wait_hold() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = !std::env::var("VICTORY_VALUE_WAIT_HOLD").is_ok_and(|v| v.trim() == "0") && !crate::fence_serial::on();
        if !on {
            tracing::warn!("VICTORY_VALUE_WAIT_HOLD=0: in-list value waits order nothing; queues run in call order");
        }
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// The xqueue fence that stands for the label at `address` (bit 63 set; bit 62 for a 32-bit one).
pub(crate) fn label_fence(address: u64, wide: bool) -> usize {
    (address | 1 << 63 | if wide { 0 } else { 1 << 62 }) as usize
}

/// The value of a label fence ([`label_fence`]) now; `None` for any other fence.
pub(crate) fn label_value(fence: usize) -> Option<u64> {
    let f = fence as u64;
    if f >> 63 == 0 {
        return None;
    }
    let wide = f >> 62 & 1 == 0;
    if let Some(v) = crate::fence_async::in_flight_for(f & !(3 << 62), wide) {
        return Some(v);
    }
    let mut raw = [0u8; 8];
    let bytes = if wide { 8 } else { 4 };
    crate::host_read::read_value(f & !(3 << 62), &mut raw[..bytes]).then(|| u64::from_le_bytes(raw))
}

impl ValueWait {
    /// The xqueue fence and value a hold for this wait names (`>=` only).
    pub(crate) fn hold(&self) -> (usize, u64, u64) {
        let mask = if self.wide { u64::MAX } else { 0xFFFF_FFFF };
        (label_fence(self.address, self.wide), self.reference & mask, self.current().unwrap_or(0) & mask)
    }

    /// Reads memory at most once: returns `None` when the wait is already met (or unmapped),
    /// else `Some((fence, reference, now))` ready for `xqueue::wait`.
    pub(crate) fn check_hold(&self) -> Option<(usize, u64, u64)> {
        if self.address == 0 {
            return None;
        }
        let now = self.current()?;
        if self.holds_for(now) {
            return None;
        }
        let mask = if self.wide { u64::MAX } else { 0xFFFF_FFFF };
        Some((label_fence(self.address, self.wide), self.reference & mask, now & mask))
    }
}

/// Drains any console `WaitOnValue` records attached to `lists` and returns
/// `true` if at least one wait was recorded (used on Linux to insert a GPU
/// cross-queue timeline wait between graphics and async compute).
pub(crate) fn take_value_waits_any(queue: usize, lists: &[This]) -> bool {
    take_value_waits(queue, lists).0
}

/// As [`take_value_waits_any`], with, per list, the waits a hold needs (`crate::value_hold`):
/// `>=` waits not met now and not met by a write the same list holds.
pub(crate) fn take_value_waits(queue: usize, lists: &[This]) -> (bool, Vec<Vec<ValueWait>>) {
    value_wait_diag::submission();
    let mut per = vec![Vec::new(); lists.len()];
    if VALUE_WAITS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return (false, per);
    }
    let (found, taken) = take_waits_of(lists);
    let wake_v2 = crate::fence_async::wake_v2_on();
    let (unmet, observed): (Vec<(usize, ValueWait)>, Vec<Option<u64>>) = if wake_v2 {
        let mut u = Vec::new();
        let mut obs = Vec::new();
        for t in taken {
            let (met, val) = t.check_once();
            if !met {
                u.push((t.index, t.wait));
                obs.push(val);
            }
        }
        (u, obs)
    } else {
        (taken.into_iter().filter(|t| !t.met_now()).map(|t| (t.index, t.wait)).collect(), Vec::new())
    };
    if !unmet.is_empty() {
        let all: Vec<ValueWait> = unmet.iter().map(|u| u.1).collect();
        let diag_holds = if wake_v2 {
            crate::fence_async::wake_v2::STATS
                .single_read_saved
                .fetch_add(all.len() as u64, std::sync::atomic::Ordering::Relaxed);
            value_wait_diag::unmet_at_submit_with_values(queue, lists, &all, Some(&observed))
        } else {
            value_wait_diag::unmet_at_submit(queue, lists, &all)
        };
        if super::stamp_late::hitch_free() {
            let ge_count = unmet.iter().filter(|(_, w)| w.comparison == 7).count();
            if diag_holds.len() == ge_count {
                // Every `>=` wait is class `other` or `none`: no list in `lists` holds a meeting write.
                for (i, wait) in unmet {
                    if wait.comparison == 7 {
                        per[i].push(wait);
                    }
                }
            } else {
                for (i, wait) in unmet {
                    if wait.comparison != 7 {
                        continue;
                    }
                    let known_not_same = diag_holds.iter().any(|h| h.seq == wait.seq && h.address == wait.address);
                    let own = !known_not_same
                        && crate::fence_serial::held_values_at(wait.address)
                            .iter()
                            .any(|&(l, v)| l == lists[i] as usize && wait.holds_for(v));
                    if !own {
                        per[i].push(wait);
                    }
                }
            }
        } else {
            for (i, wait) in unmet {
                let own = crate::fence_serial::held_values_at(wait.address)
                    .iter()
                    .any(|&(l, v)| l == lists[i] as usize && wait.holds_for(v));
                if wait.comparison == 7 && !own {
                    per[i].push(wait);
                }
            }
        }
    }
    (found, per)
}

pub(super) fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let seq = crate::fence_serial::next_seq();
    if defer::take(this, || defer::Op::Wait { address, reference, seq, comparison, wide }) {
        return;
    }
    wait_for_op(this, address, comparison, reference, wide, seq);
}

pub(crate) fn wait_for_op(this: This, address: u64, comparison: u32, reference: u64, wide: bool, seq: u64) {
    let wait = ValueWait {
        seq,
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    // The list is cut here, and the wait stands before what follows.
    if !this.is_null() {
        // SAFETY: `this` is one of our lists.
        unsafe { (*this.cast::<List>()).has_value_wait.store(true, std::sync::atomic::Ordering::Release) };
    }
    if value_wait_diag::logging_events() {
        let at = vulkan(this).map_or(0, |l| l.stream().len());
        value_wait_diag::event(this, at, 'W', address, reference);
        if !this.is_null() {
            // SAFETY: as above.
            unsafe { (*this.cast::<List>()).has_diag_event.store(true, std::sync::atomic::Ordering::Release) };
        }
    }
    let mut waits = VALUE_WAITS.lock();
    waits.push((this as usize, wait));
    VALUE_WAITS_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
}
pub(super) extern "win64" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_LABELS);
    wait_for(this, address, comparison, reference, false);
}
pub(super) extern "win64" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_LABELS);
    wait_for(this, address, comparison, reference, true);
}
