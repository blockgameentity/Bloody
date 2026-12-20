//! A title thread parked on a fault, in the critical-path trace (`VICTORY_CRIT_PATH`, `docs/status/fault-path-2026-12-20.md`).
//!
//! The faulting thread's park is a `wait_flags::FAULT` wait named by the kind of answer
//! (`fault.vram_tile.{snapshot,stale_retry,seam_dirty,demote,passed,gate_busy,other}`), woken by the service thread
//! that answered; the service thread's own stretches while it answers are exact spans (`fault.svc.{tile_gate,gpu_wait,
//! readback,tile_ready}`, opened and closed by `svc::phase`). The analyzer charges the wait to those families on the
//! faulting thread, so `perf crit` says how much of a "title blocked" stretch was a fault and what the answer waited for.
//!
//! Off, every entry point is one relaxed load.

use victory_core::critpath::{self, Stamp};
use victory_devmem::park::Answered;

use crate::critspan::Fam;

/// Tag of an answer nobody named: shadow, pool and executor faults, a freed granule.
const OTHER: u32 = 0;

pub(crate) static SNAPSHOT: Fam = Fam::prefixed("fault.vram_tile.", "snapshot");
pub(crate) static STALE_RETRY: Fam = Fam::prefixed("fault.vram_tile.", "stale_retry");
pub(crate) static SEAM_DIRTY: Fam = Fam::prefixed("fault.vram_tile.", "seam_dirty");
pub(crate) static DEMOTE: Fam = Fam::prefixed("fault.vram_tile.", "demote");
pub(crate) static PASSED: Fam = Fam::prefixed("fault.vram_tile.", "passed");
pub(crate) static GATE_BUSY: Fam = Fam::prefixed("fault.vram_tile.", "gate_busy");
pub(crate) static OTHER_FAM: Fam = Fam::prefixed("fault.vram_tile.", "other");

pub(crate) static SVC_TILE_GATE: Fam = Fam::prefixed("fault.svc.", "tile_gate");
pub(crate) static SVC_GPU_WAIT: Fam = Fam::prefixed("fault.svc.", "gpu_wait");
pub(crate) static SVC_READBACK: Fam = Fam::prefixed("fault.svc.", "readback");
pub(crate) static SVC_TILE_READY: Fam = Fam::prefixed("fault.svc.", "tile_ready");

/// The family of an answer's tag (`fault::Outcome` index + 1; 0 = other).
fn family_of(tag: u32) -> &'static Fam {
    match tag {
        1 => &SNAPSHOT,
        2 => &STALE_RETRY,
        3 => &SEAM_DIRTY,
        4 => &DEMOTE,
        5 => &PASSED,
        6 => &GATE_BUSY,
        _ => &OTHER_FAM,
    }
}

std::thread_local! {
    /// The kind of the answer the service thread is making (set by `fault::outcome`, taken when it is sent).
    static TAG: std::cell::Cell<u32> = const { std::cell::Cell::new(OTHER) };
}

/// The answer being made is of the kind `fault::Outcome` index `outcome`.
pub(crate) fn tag_outcome(outcome: usize) {
    let _ = TAG.try_with(|t| t.set(outcome as u32 + 1));
}

/// The tag of the answer being made, left in place (`said` takes it).
pub(crate) fn peek_tag() -> u32 {
    TAG.try_with(|t| t.get()).unwrap_or(OTHER)
}

/// What a service thread says with its answer: the time it answered and its own thread, and the kind of answer made.
pub(crate) fn said() -> Answered {
    let tag = TAG.try_with(|t| t.replace(OTHER)).unwrap_or(OTHER);
    if !critpath::on() {
        return Answered { tag, ..Answered::default() };
    }
    let s = critpath::stamp();
    Answered { ns: s.ns, tid: s.tid, tag }
}

/// The begin time of a fault wait (0 when off). Reached from the signal handler of the faulting thread.
#[inline]
pub(crate) fn begin() -> u64 {
    critpath::wait_begin()
}

/// The fault wait that began at `begin` ended: `rip` faulted, `ok` = retry the access, `said` is the answer's meta.
pub(crate) fn end(begin: u64, rip: u64, ok: bool, said: Answered) {
    if begin == 0 {
        return;
    }
    let fam = family_of(said.tag);
    critpath::fault_end(begin, fam.id(), rip, Stamp { ns: said.ns, tid: said.tid, fence: false }, ok);
}

std::thread_local! {
    /// The service phase span that is open on this thread: its begin and family.
    static OPEN: std::cell::Cell<(u64, u16)> = const { std::cell::Cell::new((0, 0)) };
}

/// The service thread moves to a new phase (`svc::phase`): the span of the one it leaves closes, and a phase that waits
/// opens its own.
pub(crate) fn phase(wait: Option<&'static Fam>) {
    if !critpath::on() {
        return;
    }
    let (begin, fam) = OPEN.try_with(|o| o.replace((0, 0))).unwrap_or((0, 0));
    if begin != 0 {
        critpath::stage_end(fam, begin, critpath::StageMode::Exact);
    }
    if let Some(f) = wait {
        let (id, begin) = (f.id(), critpath::stage_begin_exact());
        let _ = OPEN.try_with(|o| o.set((begin, id)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_outcome_names_its_family_and_the_answer_takes_the_tag_once() {
        // Outcome indices 0..=5 are tags 1..=6; anything else is `other`.
        let ids: Vec<u16> = (0..=5).map(|o| family_of(o as u32 + 1).id()).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 6, "six outcomes, six families");
        assert_eq!(family_of(0).id(), family_of(99).id());
        tag_outcome(3);
        assert_eq!(said().tag, 4);
        assert_eq!(said().tag, 0, "the tag is taken, not kept for the next fault");
    }
}
