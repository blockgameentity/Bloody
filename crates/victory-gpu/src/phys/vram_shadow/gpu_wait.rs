//! The GPU wait of a shadow's creation and demotion, bounded.
//!
//! `Mover::wait_gpu` waits for every submission issued so far with no limit, on the vram-shadow worker (holding
//! the shadow's gate), on a fault service thread, on a recording thread (`check_view`) or on the title's own
//! thread (`on_remapped`). A submission that cannot finish (it waits on a sparse bind or another lane's
//! point that a thread parked behind this very gate has to make) then holds all of them for good: the title's
//! 30 s hang watchdog is the first thing to say so. Past the limit the wait gives up and the caller decides.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::record::QueueLane;

static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VRAM_SHADOW_GPU_WAIT_MS` (default 5000).
fn limit() -> Duration {
    static V: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_GPU_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(5000)))
}

/// Waits for the GPU to finish what was issued before now, at most [`limit`]. `true`: idle (or no device).
pub(super) fn idle() -> bool {
    let lanes = crate::devmem::issued_after_backlog();
    let Some(q) = crate::record::shared() else { return true };
    let limit = limit();
    let began = Instant::now();
    let graphics = q.wait_lane_value_for(QueueLane::Graphics, lanes[0], limit);
    let compute = q.wait_lane_value_for(QueueLane::Compute, lanes[1], limit.saturating_sub(began.elapsed()).max(Duration::from_millis(1)));
    let ok = graphics && compute;
    if !ok {
        TIMEOUTS.fetch_add(1, Relaxed);
    }
    ok
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.gpu_wait_timeouts".into(), TIMEOUTS.load(Relaxed)));
}
