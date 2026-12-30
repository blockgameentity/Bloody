//! Fence-synchronized reuse ledger and `VICTORY_RT_RETIRE_FIX` gate for
//! [`super`] (`rt_reuse`).
//!
//! Separated from `rt_reuse.rs` to keep every file well under the 600-line cap.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use rustc_hash::{FxHashMap, FxHashSet};

/// Minimum allocation size (bytes) eligible for cold RT reclamation.
/// Keeps small BRDF LUTs, SH probes, and exposure buffers pinned forever.
pub(super) const MIN_RT_BYTES: u64 = 1 << 20;
/// Grace period after world entry before pre-world transient RTs may be evicted.
pub(super) const PRE_WORLD_GRACE_FRAMES: u64 = 300;
pub(super) const PRE_WORLD_GRACE_MS: u64 = 5_000;
/// Steady-state idle horizon before an in-world cold transient RT may be evicted.
pub(super) const STEADY_COLD_FRAMES: u64 = 900;
pub(super) const STEADY_COLD_MS: u64 = 15_000;
/// Hard cap on tracked reuse ledger entries so host tracking stays tiny.
pub(super) const MAX_LEDGER_ENTRIES: usize = 4096;

/// Parses `VICTORY_RT_REUSE_EVICT_WRITTEN` (default ON under `VICTORY_MEM_BUDGET_V2=1`;
/// `0|off|false` restores legacy `made::copied::must_stay` blocking of GPU-written RTs).
#[inline]
pub(super) fn parse_evict_written(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether cold GPU-written RTs may be reclaimed past the idle grace horizon
/// (while read-only `is_copied` textures remain unconditionally protected).
#[inline]
pub(super) fn evict_written_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = parse_evict_written(
                std::env::var("VICTORY_RT_REUSE_EVICT_WRITTEN").ok().as_deref(),
            );
            STATE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Parses `VICTORY_RT_RETIRE_FIX` (`1|on|true`, trimmed ASCII case-insensitive).
/// Also activates automatically when `VICTORY_MEM_SLIM_V3=1` is enabled.
#[inline]
pub(super) fn parse_retire_fix(value: Option<&str>, mem_slim_v3: bool) -> bool {
    mem_slim_v3
        || matches!(
            value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "on" | "true")
        )
}

/// Process-wide cached `VICTORY_RT_RETIRE_FIX` env value (`0` = unset, `1` = off, `2` = on).
static RETIRE_FIX_ENV: AtomicU8 = AtomicU8::new(0);

/// Whether prompt fence-completion polling and exact `xqueue::gate()` tracking
/// are enabled for `rt_reuse` (default OFF unless `VICTORY_RT_RETIRE_FIX=1` or
/// `VICTORY_MEM_SLIM_V3=1`). Single relaxed atomic load on the hot path.
#[inline]
pub(super) fn retire_fix_enabled() -> bool {
    if victory_vulkan::blocks::mem_slim_v3() {
        return true;
    }
    match RETIRE_FIX_ENV.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_retire_fix(),
    }
}

#[cold]
fn init_retire_fix() -> bool {
    let on = parse_retire_fix(std::env::var("VICTORY_RT_RETIRE_FIX").ok().as_deref(), false);
    RETIRE_FIX_ENV.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!(
            "VICTORY_RT_RETIRE_FIX=1 enabled: prompt rt_reuse fence polling and xqueue::gate tracking"
        );
    }
    on
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RtShape {
    pub(super) format_raw: i32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) usage_raw: u32,
    pub(super) alloc_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingRetire {
    pub(super) key: usize,
    pub(super) shape: RtShape,
    pub(super) due_gfx: u64,
    pub(super) due_compute: u64,
    /// `crate::record::xqueue::gate()` captured alongside `(due_gfx, due_compute)`.
    /// Zero means no submissions were held behind a queue `Wait`.
    pub(super) gate: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EvictReason {
    PreWorld,
    SteadyCold,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RtProbe {
    pub(super) key: usize,
    pub(super) shape: RtShape,
    pub(super) last_used_frame: u64,
    pub(super) in_uploaded: bool,
    pub(super) gpu_writable: bool,
    pub(super) is_mapped: bool,
    pub(super) is_quiet: bool,
    pub(super) copied_must_stay: bool,
    pub(super) has_uav_twin: bool,
    pub(super) shared_image: bool,
    pub(super) is_2d: bool,
    pub(super) array_layers: u32,
    pub(super) mip_levels: u32,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct SkipTally {
    pub(super) uploaded: u64,
    pub(super) shared: u64,
    pub(super) small_or_shaped: u64,
    pub(super) young: u64,
    pub(super) pinned: u64,
    pub(super) protected: u64,
}

/// Tracks evicted keys, rebind-pinned keys, idle wall-clock timestamps, and
/// fence-gated retired RT shapes waiting for GPU completion.
#[derive(Default)]
pub(super) struct PoolLedger {
    evicted_keys: FxHashSet<usize>,
    pinned: FxHashSet<usize>,
    idle_since: FxHashMap<usize, (u64, u64)>,
    pending: Vec<PendingRetire>,
    pending_bytes: u64,
    completed_reused: u64,
    completed_reused_bytes: u64,
    recreated_pinned: u64,
}

impl PoolLedger {
    /// Marks keys still present after a previous eviction as permanently pinned
    /// so any persistent buffer is evicted at most once per run.
    pub(super) fn observe_live(&mut self, live_keys: &[usize]) -> u64 {
        if self.evicted_keys.is_empty() {
            return 0;
        }
        let mut newly_pinned = 0u64;
        for &key in live_keys {
            if self.evicted_keys.remove(&key) && self.pinned.insert(key) {
                newly_pinned += 1;
                self.recreated_pinned += 1;
            }
        }
        newly_pinned
    }

    pub(super) fn is_pinned(&self, key: usize) -> bool {
        self.pinned.contains(&key)
    }

    /// Updates and returns how long `key` has stayed at `last_used_frame` (ms).
    pub(super) fn idle_elapsed_ms(&mut self, key: usize, last_used_frame: u64, now_ms: u64) -> u64 {
        let entry = self.idle_since.entry(key).or_insert((last_used_frame, now_ms));
        if entry.0 != last_used_frame {
            *entry = (last_used_frame, now_ms);
            return 0;
        }
        now_ms.saturating_sub(entry.1)
    }

    /// Drops `idle_since` entries for keys no longer live in `TARGETS`.
    pub(super) fn prune_idle(&mut self, live: &FxHashSet<usize>) {
        if self.idle_since.len() > live.len().saturating_add(256) {
            self.idle_since.retain(|k, _| live.contains(k));
        }
    }

    /// Records a newly retired RT waiting on `(due_gfx, due_compute)` with no `xqueue` gate.
    #[cfg(test)]
    pub(super) fn note_retired(&mut self, key: usize, shape: RtShape, due_gfx: u64, due_compute: u64) {
        self.note_retired_with_gate(key, shape, due_gfx, due_compute, 0);
    }

    /// Records a newly retired RT waiting on `(due_gfx, due_compute, gate)`.
    /// Mirrors `crate::remap::take_due` so `completed_reused_bytes` is never
    /// credited before `remap` drops the retired `VkImage`.
    pub(super) fn note_retired_with_gate(
        &mut self,
        key: usize,
        shape: RtShape,
        due_gfx: u64,
        due_compute: u64,
        gate: u64,
    ) {
        self.evicted_keys.insert(key);
        self.idle_since.remove(&key);
        if self.pending.len() >= MAX_LEDGER_ENTRIES {
            let dropped = self.pending.remove(0);
            self.pending_bytes = self.pending_bytes.saturating_sub(dropped.shape.alloc_bytes);
        }
        self.pending_bytes = self.pending_bytes.saturating_add(shape.alloc_bytes);
        self.pending.push(PendingRetire {
            key,
            shape,
            due_gfx,
            due_compute,
            gate,
        });
    }

    /// Promotes retired RTs whose `(due_gfx, due_compute)` fence pair has
    /// strictly completed on both queues (assuming no `xqueue` gate is held).
    #[cfg(test)]
    pub(super) fn advance_fences(&mut self, completed_gfx: u64, completed_compute: u64) -> usize {
        self.advance_fences_with_gate(completed_gfx, completed_compute, |_| true, |g, c| (g, c))
    }

    /// Promotes retired RTs whose `xqueue` gate has passed (bumping `(due_gfx,
    /// due_compute)` identically to `crate::remap::take_due`) and whose fence
    /// pair has completed on both queues.
    pub(super) fn advance_fences_with_gate(
        &mut self,
        completed_gfx: u64,
        completed_compute: u64,
        gate_passed: impl Fn(u64) -> bool,
        bump_after_gate: impl Fn(u64, u64) -> (u64, u64),
    ) -> usize {
        let mut promoted = 0usize;
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].gate != 0 && gate_passed(self.pending[i].gate) {
                self.pending[i].gate = 0;
                let (ng, nc) = bump_after_gate(self.pending[i].due_gfx, self.pending[i].due_compute);
                self.pending[i].due_gfx = ng;
                self.pending[i].due_compute = nc;
            }
            let p = self.pending[i];
            if p.gate == 0 && p.due_gfx <= completed_gfx && p.due_compute <= completed_compute {
                self.pending.swap_remove(i);
                self.pending_bytes = self.pending_bytes.saturating_sub(p.shape.alloc_bytes);
                self.completed_reused = self.completed_reused.saturating_add(1);
                self.completed_reused_bytes =
                    self.completed_reused_bytes.saturating_add(p.shape.alloc_bytes);
                promoted += 1;
            } else {
                i += 1;
            }
        }
        promoted
    }

    pub(super) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub(super) fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }

    pub(super) fn gate_held_len(&self) -> usize {
        self.pending.iter().filter(|p| p.gate != 0).count()
    }

    pub(super) fn completed_reused(&self) -> u64 {
        self.completed_reused
    }

    pub(super) fn completed_reused_bytes(&self) -> u64 {
        self.completed_reused_bytes
    }

    #[cfg(test)]
    pub(super) fn recreated_pinned(&self) -> u64 {
        self.recreated_pinned
    }
}
