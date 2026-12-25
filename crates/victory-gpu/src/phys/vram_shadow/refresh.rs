//! The small shadows' bytes back into the title's memory, all of them with one copy a tick.
//!
//! A small shadow has no traps: a CPU read of its range reads the host copy, which this keeps at most
//! `VICTORY_VRAM_SHADOW_SMALL_REFRESH` ticks old (never poison). The GPU may be writing the shadow meanwhile: the copy is then
//! a mix of two dispatches, which a CPU read of GPU scratch cannot tell from a race of its own.
//!
//! One submission per shadow, each with its own allocation, pool and fence, slowed every `vkQueueSubmit` of the title's
//! queue from 44 to 115 us (`victory_vulkan::gather`).

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use parking_lot::{Mutex, MutexGuard};
use victory_vulkan::gather::{Gather, Span};

use super::life::{Shadow, write_host};
use super::coherence::State;
use super::{C_SMALL_REFRESHES, edge};

static GATHER: Mutex<Option<Gather>> = Mutex::new(None);

/// Whether the CPU has stored nothing into the range since its baseline.
fn untouched(sh: &Shadow) -> bool {
    edge::changes(sh).is_some_and(|c| c.is_empty())
}

/// Refreshes every shadow of `due` that is live and that the CPU has not stored into (one it has is reconciled next tick).
pub(super) fn all(due: &[Arc<Shadow>]) {
    let held: Vec<(&Arc<Shadow>, MutexGuard<'_, State>)> = due
        .iter()
        .filter_map(|sh| sh.gate.try_lock().filter(|g| **g == State::Live).map(|g| (sh, g)))
        .filter(|(sh, _)| untouched(sh))
        .collect();
    if held.is_empty() {
        return;
    }
    let Some(device) = crate::record::shared().map(|q| q.device()) else { return };
    let spans: Vec<Span<'_>> = held.iter().map(|(sh, _)| sh.buf.span(sh.plan.len())).collect();
    let read = GATHER.lock().get_or_insert_default().read(device, &spans);
    let Ok(read) = read else { return };
    for ((sh, _gate), bytes) in held.iter().zip(read) {
        let same = sh.edges.lock().first().is_some_and(|(off, base)| *off == 0 && *base == bytes);
        // A store that landed while the copy ran stays, and is adopted next tick.
        if !same && (!untouched(sh) || write_host(&sh.segs, 0, &bytes).is_none()) {
            continue;
        }
        C_SMALL_REFRESHES.fetch_add(1, Relaxed);
        if !same {
            *sh.edges.lock() = vec![(0, bytes)];
        }
    }
}
