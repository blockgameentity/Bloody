use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::TileRegistry;

use super::*;
use crate::phys::vram_ready::Ready;

fn with_force<R>(mode: u8, f: impl FnOnce() -> R) -> R {
    let _serial = crate::test_serial::lock();
    let prev = FORCE.swap(mode, Relaxed);
    let out = f();
    FORCE.store(prev, Relaxed);
    out
}

fn make_tile(born: [u64; 2], gpu_writable: bool, wrote: bool, punched: bool) -> Arc<TileState> {
    #[cfg(unix)]
    let (fd_num, keep): (i32, Arc<dyn std::any::Any + Send + Sync>) = {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open("/dev/null").unwrap();
        let raw = f.as_raw_fd();
        (raw, Arc::new(f))
    };
    #[cfg(not(unix))]
    let (fd_num, keep): (i32, Arc<dyn std::any::Any + Send + Sync>) = (-1, Arc::new(()));
    let run = crate::phys_run::PhysRun {
        va: 0,
        offset: 0,
        len: GRANULE,
        backing: 1,
        fd: fd_num,
        size: GRANULE,
        keep,
    };
    let fd = crate::devmem::backing::Held::of(&run).unwrap();
    let ready = Ready::pending();
    ready.set(true);
    Arc::new(TileState {
        slot: victory_vulkan::sparse_window::slabs::TileSlot {
            slab_id: 0,
            slot_idx: 0,
            memory: Default::default(),
            memory_type: 0,
            memory_offset: 0,
            buffer: Default::default(),
        },
        keep: Arc::downgrade(&run.keep),
        fd,
        ready,
        dead: AtomicBool::new(false),
        gpu_writable: AtomicBool::new(gpu_writable),
        wrote: AtomicBool::new(wrote),
        upload_failed: AtomicBool::new(false),
        punched: AtomicBool::new(punched),
        gate: Mutex::new(()),
        snapshot_started: AtomicBool::new(false),
        guest_snapshots: std::sync::atomic::AtomicU32::new(0),
        born,
        born_frame: 100,
    })
}

#[test]
fn switch_parsing_accepts_expected_values_and_defaults_off() {
    assert!(!parse_switch(None));
    assert!(!parse_switch(Some("")));
    assert!(!parse_switch(Some("0")));
    assert!(!parse_switch(Some("off")));
    assert!(!parse_switch(Some("false")));
    assert!(!parse_switch(Some("yes")));
    assert!(parse_switch(Some("1")));
    assert!(parse_switch(Some(" 1 ")));
    assert!(parse_switch(Some("on")));
    assert!(parse_switch(Some("ON")));
    assert!(parse_switch(Some("true")));
    assert!(parse_switch(Some("True")));
}

#[test]
fn coherency_clean_vs_gpu_dirty_demote_matrix() {
    let born = [10, 5];
    let same = [10, 5];
    let gfx_newer = [11, 5];
    let cmp_newer = [10, 6];

    // Pure clean tile never needs readback.
    assert!(!needs_readback(false, DemotePolicy::FaultCooldown, false, false, false, false, false, born, gfx_newer));
    assert!(!needs_readback(true, DemotePolicy::FaultCooldown, false, false, false, false, false, born, gfx_newer));

    // Pool / gpu_writable / prot_none tile with NO submission since born:
    // OFF still reads back conservatively; ON skips readback soundly.
    for (gw, pn, pool) in [(true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
        assert!(needs_readback(false, DemotePolicy::FaultCooldown, false, false, gw, pn, pool, born, same));
        assert!(!needs_readback(true, DemotePolicy::FaultCooldown, false, false, gw, pn, pool, born, same));
        // Any submission on EITHER lane since born MUST read back!
        assert!(needs_readback(true, DemotePolicy::FaultCooldown, false, false, gw, pn, pool, born, gfx_newer));
        assert!(needs_readback(true, DemotePolicy::FaultCooldown, false, false, gw, pn, pool, born, cmp_newer));
    }

    // Punched tile ALWAYS reads back (VRAM holds the only copy).
    assert!(needs_readback(true, DemotePolicy::FaultCooldown, true, false, false, false, false, born, same));
    assert!(needs_readback(true, DemotePolicy::HostViewed, true, false, false, false, false, born, same));

        // Explicitly GPU-written tile or policy ALWAYS reads back (W6-04 invariant).
        assert!(needs_readback(true, DemotePolicy::FaultCooldown, false, true, false, false, false, born, same));
        assert!(needs_readback(true, DemotePolicy::Written, false, false, false, false, false, born, same));
    assert!(!needs_readback(true, DemotePolicy::HostViewed, false, false, true, true, true, born, gfx_newer));
}

#[test]
fn coherency_snapshot_needs_readback_honors_born_wrote_and_punched() {
    let born = [20, 9];
    let clean = make_tile(born, false, false, false);
    let unborn_gw = make_tile(born, true, false, false);
    let wrote_gw = make_tile(born, true, true, false);
    let punched_clean = make_tile(born, false, false, true);

    with_force(2, || {
        assert!(snapshot_needs_readback(&clean, [20, 9]));
        assert!(snapshot_needs_readback(&unborn_gw, [20, 9]));
    });
    with_force(1, || {
        assert!(!snapshot_needs_readback(&clean, [25, 12]));
        assert!(!snapshot_needs_readback(&unborn_gw, [20, 9]));
        assert!(!snapshot_needs_readback(&unborn_gw, [19, 9]));
        assert!(snapshot_needs_readback(&unborn_gw, [21, 9]));
        assert!(snapshot_needs_readback(&unborn_gw, [20, 10]));
        assert!(snapshot_needs_readback(&wrote_gw, [20, 9]));
        assert!(snapshot_needs_readback(&punched_clean, [20, 9]));
    });
}

#[test]
fn read_ahead_only_runs_when_snapshot_exposed_when_enabled() {
    assert!(should_read_ahead(false, SnapshotOutcome::Exposed));
    assert!(should_read_ahead(false, SnapshotOutcome::StaleRetry));
    assert!(should_read_ahead(false, SnapshotOutcome::Skipped));
    assert!(should_read_ahead(true, SnapshotOutcome::Exposed));
    assert!(!should_read_ahead(true, SnapshotOutcome::StaleRetry));
    assert!(!should_read_ahead(true, SnapshotOutcome::Skipped));
}

#[test]
fn split_clean_dirty_partitions_mixed_batches_and_preserves_order() {
    with_force(2, || {
        assert_eq!(split_clean_dirty(8, &[1, 4]), (Vec::new(), false));
    });
    with_force(1, || {
        assert_eq!(split_clean_dirty(8, &[]), (Vec::new(), false));
        assert_eq!(split_clean_dirty(4, &[0, 1, 2, 3]), (Vec::new(), false));
        let (clean, split) = split_clean_dirty(8, &[1, 4, 6]);
        assert!(split);
        assert_eq!(clean, vec![0, 2, 3, 5, 7]);
    });
}

#[test]
fn concurrent_fault_threads_proceed_on_clean_tile_while_dirty_tile_waits_on_gpu() {
    with_force(1, || {
        let clean_tile = make_tile([1, 1], false, false, false);
        let dirty_tile = make_tile([1, 1], true, false, false);
        let clean_gate = Some(lock_gate(&clean_tile.gate));
        let dirty_gate = Some(lock_gate(&dirty_tile.gate));

        // Phase 1 releases the clean tile's gate before the dirty tile's simulated GPU wait.
        let (clean_idx, split) = split_clean_dirty(2, &[1]);
        assert!(split && clean_idx == vec![0]);
        drop(clean_gate);

        let completed = Arc::new(AtomicUsize::new(0));
        let began = Instant::now();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let c = clean_tile.clone();
                let done = completed.clone();
                thread::spawn(move || {
                    let _g = lock_gate(&c.gate);
                    done.fetch_add(1, Relaxed);
                })
            })
            .collect();

        // Simulate dirty tile blocked in GPU wait while clean fault handlers run.
        thread::sleep(Duration::from_millis(40));
        for h in handles {
            h.join().unwrap();
        }
        let clean_wait_ms = began.elapsed().as_millis();
        assert_eq!(completed.load(Relaxed), 4);
        assert!(clean_wait_ms < 200, "clean fault threads stalled behind dirty gate: {clean_wait_ms}ms");
        drop(dirty_gate);
    });
}

#[test]
fn cooling_decay_caps_collateral_without_weakening_cpu_strikes() {
    // Collateral hold is capped to now + COLLATERAL_MAX_HOLD (64) when enabled.
    assert_eq!(cap_collateral_hold_with(false, 500, 100), (500, 0));
    assert_eq!(cap_collateral_hold_with(true, 500, 100), (164, 336));
    assert_eq!(cap_collateral_hold_with(true, 120, 100), (120, 0));

    with_force(2, || {
        assert_eq!(mixedq_first_hold(60), 60);
        assert_eq!(first_probation(Some(120)), Some(120));
        assert_eq!(lease_frames(180), 180);
        assert_eq!(lease_frames(0), 0);
    });
    with_force(1, || {
        assert_eq!(mixedq_first_hold(60), MIXEDQ_FIRST_HOLD);
        assert_eq!(first_probation(Some(120)), Some(FIRST_PROBATION_HOLD));
        assert_eq!(first_probation(None), None);
        assert_eq!(lease_frames(180), LEASE_FRAMES);
        assert_eq!(lease_frames(0), 0);
    });

    // Registry-level proof: collateral page expires after 64 frames while CPU-struck page escalates.
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let now = 100u64;
    let collateral_key = (1, 1);
    let cpu_key = (1, 2);
    let (capped_until, _) = cap_collateral_hold_with(true, now + 180, now);
    reg.quarantine_pages(&[collateral_key], capped_until, now, now, 64);
    assert!(reg.is_host_or_cooling(collateral_key, now + COLLATERAL_MAX_HOLD - 1));
    assert!(!reg.is_host_or_cooling(collateral_key, now + COLLATERAL_MAX_HOLD));
    assert_eq!(reg.sweep_quarantine(now + COLLATERAL_MAX_HOLD), 1);

    // CPU-struck page keeps strikes and doubles cooldown (30 -> 60).
    reg.insert_tile(cpu_key, 0, &[2 * GRANULE], false);
    reg.demote_page_cooldown(cpu_key, now, 30, 3, false);
    assert!(reg.is_host_or_cooling(cpu_key, now + 29));
    assert!(!reg.is_host_or_cooling(cpu_key, now + 30));
    reg.insert_tile(cpu_key, 0, &[2 * GRANULE], false);
    reg.demote_page_cooldown(cpu_key, now + 40, 30, 3, false);
    assert!(reg.is_host_or_cooling(cpu_key, now + 99));
    assert!(!reg.is_host_or_cooling(cpu_key, now + 100));
}

#[test]
fn cpu_latency_bench_async_demote_fast_paths() {
    with_force(1, || {
        const ITERS: usize = 100_000;
        let t0 = Instant::now();
        let mut skip_count = 0usize;
        for i in 0..ITERS {
            let born = [i as u64, (i / 2) as u64];
            let issued = if i % 8 == 0 { [born[0] + 1, born[1]] } else { born };
            if !needs_readback(true, DemotePolicy::FaultCooldown, false, false, true, true, true, born, issued) {
                skip_count += 1;
            }
        }
        let readback_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
        assert_eq!(skip_count, ITERS - ITERS / 8);

        let dirty: [usize; 8] = [3, 9, 15, 21, 27, 33, 45, 60];
        let t1 = Instant::now();
        let mut total_clean = 0usize;
        for _ in 0..ITERS {
            let (clean, split) = split_clean_dirty(64, &dirty);
            if split {
                total_clean += clean.len();
            }
        }
        let split_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;
        assert_eq!(total_clean, ITERS * 56);

        let t2 = Instant::now();
        let mut saved_sum = 0u64;
        for i in 0..ITERS {
            let (_, saved) = cap_collateral_hold_with(true, i as u64 + 180, i as u64);
            saved_sum += saved;
        }
        let cap_ns = t2.elapsed().as_nanos() as f64 / ITERS as f64;
        assert_eq!(saved_sum, ITERS as u64 * (180 - COLLATERAL_MAX_HOLD));

        let gate = Mutex::new(());
        let t3 = Instant::now();
        for _ in 0..ITERS {
            let g = lock_gate(&gate);
            drop(g);
        }
        let gate_ns = t3.elapsed().as_nanos() as f64 / ITERS as f64;

        println!(
            "async_demote bench ({ITERS} iters): needs_readback={readback_ns:.1}ns split_clean_dirty(64)={split_ns:.1}ns cap_collateral={cap_ns:.1}ns lock_gate_uncontended={gate_ns:.1}ns"
        );
    });
}
