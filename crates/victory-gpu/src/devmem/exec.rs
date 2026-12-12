//! `VICTORY_DEVMEM=1` + `VICTORY_DEVMEM_EXEC=1`: the live executor. Two threads:
//! `devmem-svc` answers faults parked by the SIGSEGV hook, `devmem-tick` once a
//! second polls the write bitmap, plans and promotes a bounded amount.
//! Off unless both variables are set; `VICTORY_DEVMEM=1` alone only plans.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use parking_lot::Mutex;
use victory_devmem::exec::Executor;
use victory_devmem::policy;
use victory_devmem::{GRANULE, Mode};

use super::host::{HEAP_BYTES, TitleHost, TRAP, have_views};
use super::watch;

type Exec = Executor<TitleHost>;

static EXEC: OnceLock<Mutex<Exec>> = OnceLock::new();
/// `VICTORY_DEVMEM_RELEASE=1` took effect (the eviction guard asks this lock-free first).
static RELEASE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `VICTORY_DEVMEM_RELEASE_TEX=1` took effect.
static TEX_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PROMOTE_PER_TICK: AtomicU64 = AtomicU64::new(64 << 20);
pub(super) static FAULT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn wanted() -> bool {
    super::mode() == Mode::On && std::env::var_os("VICTORY_DEVMEM_EXEC").is_some_and(|v| v == "1")
}


/// Starts the threads once (idempotent). Needs the device and the books' view list.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !wanted() {
        return;
    }
    ONCE.call_once(|| {
        if !have_views() || crate::record::shared().is_none() {
            tracing::warn!("VICTORY_DEVMEM_EXEC: no view list or no device; executor stays off");
            return;
        }
        if !watch::start() {
            return;
        }
        let Ok(trap) = victory_devmem::park::Trap::new() else { return };
        let _ = TRAP.set(trap);
        // Windows: the vectored handler asks this hook first (Linux: victory-hle registers
        // `devmem_fault` with the loader's signal hook).
        #[cfg(windows)]
        victory_windows::devtrap::set(crate::devmem::fault);
        crate::devmem::set_active();
        let state = super::state().lock();
        let storm = std::env::var("VICTORY_DEVMEM_STORM").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let rel = victory_devmem::exec::RelCfg::parse(&|k| std::env::var(k).ok());
        let exec = Executor::new(TitleHost::new(), &state.policy, HEAP_BYTES, storm).with_release(rel);
        if rel.enabled {
            RELEASE_ON.store(true, Relaxed);
            TEX_ON.store(rel.tex, Relaxed);
            tracing::info!(?rel, "VICTORY_DEVMEM_RELEASE: host pages of migrated granules are released once the GPU is past them");
        }
        drop(state);
        let _ = EXEC.set(Mutex::new(exec));
        if let Some(mib) = std::env::var("VICTORY_DEVMEM_PROMOTE_MIB").ok().and_then(|v| v.parse::<u64>().ok()) {
            PROMOTE_PER_TICK.store(mib << 20, Relaxed);
        }
        std::thread::Builder::new().name("devmem-svc".into()).spawn(service).ok();
        std::thread::Builder::new().name("devmem-tick".into()).spawn(tick).ok();
        tracing::info!("VICTORY_DEVMEM_EXEC: executor on (budget {} MiB)", super::state().lock().policy.budget >> 20);
    });
}

fn service() {
    let trap = TRAP.get().expect("trap set before the thread");
    loop {
        trap.serve_once(true, |addr, held| match EXEC.get().and_then(|e| e.try_lock_for(Duration::from_secs(2))) {
            Some(mut e) => e.on_fault(addr, held),
            None => {
                FAULT_TIMEOUTS.fetch_add(1, Relaxed);
                false
            }
        });
    }
}

fn tick() {
    let views_host = TitleHost::new();
    loop {
        std::thread::sleep(Duration::from_secs(1));
        super::poll_bitmap();
        let Some(exec) = EXEC.get() else { continue };
        let frame = crate::frame::current();
        // CPU-write evidence first: a granule the title wrote through any view is not GPU-only.
        let runs = {
            let s = super::state().lock();
            let mut r = s.ledger.written_runs();
            // The alias pool is declared CPU-free: not scanned (its many alias views cost a walk each).
            if super::pool::enabled() {
                r.retain(|&(va, _)| !super::pool::contains(va));
            }
            // Read-hot granules are scanned too: a CPU write seen before the placement keeps them home.
            r.extend(s.ledger.hot_runs(frame, s.policy.hot_heat16.max(1)).into_iter().filter(|_| s.policy.hot_heat16 > 0));
            r
        };
        let written = watch::scan(&views_host, &runs);
        if !written.is_empty() {
            let mut s = super::state().lock();
            for g in &written {
                s.ledger.note_cpu(g * GRANULE, 1, frame);
            }
        }
        let plan = {
            let s = super::state().lock();
            let mut e = exec.lock();
            e.new_frame(frame);
            let left = s.policy.budget.saturating_sub(e.placed_bytes());
            let per_tick = left.min(PROMOTE_PER_TICK.load(Relaxed));
            let banned = |g: u64| {
                !(watch::ready(g) || super::pool::contains(g * GRANULE))
                    || crate::phys::run_at(g * GRANULE).is_none_or(|r| r.va > g * GRANULE || r.va + r.len < (g + 1) * GRANULE)
            };
            let mut plan = policy::candidates(&s.ledger, &s.policy, frame, per_tick, &banned);
            let used: u64 = plan.iter().map(|r| r.end - r.start).sum();
            // Read-hot buffers share the per-tick bytes and the driver-budget room with it.
            let hot_left = super::hot::room(left).min(per_tick.saturating_sub(used));
            plan.extend(policy::hot_candidates(&s.ledger, &s.policy, frame, hot_left, &banned));
            plan.sort_by_key(|r| r.start);
            plan
        };
        account_reads();
        let mut e = exec.lock();
        e.tick();
        crate::resource::apply_deferred_retracts();
        if !e.disabled() {
            e.run_plan(&plan);
        }
        let demoted = e.take_demoted();
        drop(e);
        if TEX_ON.load(Relaxed) {
            // The scan reads images: never under the executor lock; it locks per offer.
            super::texrel::scan(&mut |id, va, len| exec.lock().release_texture(id, va, len));
        }
        let mut s = super::state().lock();
        for g in demoted {
            s.ledger.note_cpu(g * GRANULE, 1, frame);
        }
    }
}

/// Attributes the read bytes counted since the last call to host or VRAM by the executor's state
/// (no executor, or it is busy: host).
pub(crate) fn account_reads() {
    let exec = EXEC.get();
    let mut s = super::state().lock();
    let guard = exec.and_then(|e| e.try_lock_for(Duration::from_millis(2)));
    super::hot::account(&mut s.ledger, &|va| guard.as_ref().is_some_and(|e| e.in_vram(va)));
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    watch::fields(out);
    super::texrel::fields(out);
    out.push(("devmem.exec.fault_timeouts".into(), FAULT_TIMEOUTS.load(Relaxed)));
    out.push(("devmem.exec.punch_kept_bytes".into(), super::backing::PUNCH_KEPT.load(Relaxed)));
    let Some(exec) = EXEC.get() else { return };
    let e = exec.lock();
    let s = &e.stats;
    for (k, v) in [
        ("promoted_granules", s.promoted_granules),
        ("upload_bytes", s.upload_bytes),
        ("demoted_granules", s.demoted_granules),
        ("readback_bytes", s.readback_bytes),
        ("faults_served", s.faults_served),
        ("faults_foreign", s.faults_foreign),
        ("faults_held", s.faults_held),
        ("promote_failed", s.promote_failed),
        ("evacuated", s.evacuated),
        ("release.granules_total", s.released_granules),
        ("release.bytes_now", s.released_bytes),
        ("release.faultback_granules", s.faultback_granules),
        ("release.faultback_ahead", s.faultback_ahead),
        ("release.blocked_pinned", s.release_blocked),
        ("release.failed", s.release_failed),
        ("release.over_cap", s.release_over_cap),
        ("release.lost_granules", s.lost_granules),
        ("tex.released_granules", s.tex_released_granules),
        ("tex.released_bytes_total", s.tex_released_granules * GRANULE),
        ("tex.faultback_granules", s.tex_faultback_granules),
        ("tex.refused_alias", s.tex_refused_alias),
        ("tex.refused_not_host", s.tex_refused_state),
        ("tex.refused_other", s.tex_refused_other),
        ("tex.released_now", e.textures_released() as u64),
        ("resident_granules", e.resident_granules() as u64),
        ("placed_bytes", e.placed_bytes()),
        ("disabled", u64::from(e.disabled())),
        ("alias_windows", s.alias_windows),
        ("alias_granules", s.alias_granules),
        ("alias_conflicts", s.alias_conflicts),
        ("alias_live", e.aliases().len() as u64),
    ] {
        out.push((format!("devmem.exec.{k}"), v));
    }
    if let Some(t) = TRAP.get() {
        let (parked, passed) = t.counts();
        out.push(("devmem.exec.parked".into(), parked));
        out.push(("devmem.exec.passed".into(), passed));
    }
}

/// Whether title memory `start..end` has released host pages (VRAM holds its only copy). An image
/// made from it must not be evicted without a fault-back first; busy executor = "yes" (skip).
pub(crate) fn released_overlaps(start: u64, end: u64) -> bool {
    if !RELEASE_ON.load(Relaxed) {
        return false;
    }
    match EXEC.get().and_then(|e| e.try_lock_for(Duration::from_millis(2))) {
        Some(e) => e.released_overlaps(start, end),
        None => true,
    }
}

pub(crate) fn on_remap(start: u64, end: u64) {
    if let Some(exec) = EXEC.get() {
        // The title thread asks: a bounded wait, and a granule that cannot be
        // brought home in time is left (counted) rather than deadlocking the remap.
        match exec.try_lock_for(Duration::from_secs(2)) {
            Some(mut e) => {
                e.evacuate_range(start, end);
            }
            None => {
                FAULT_TIMEOUTS.fetch_add(1, Relaxed);
            }
        }
    }
}
