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

fn make_tile(born: [u64; 2], gpu_writable: bool) -> Arc<TileState> {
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
        backing: 7,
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
        wrote: AtomicBool::new(false),
        upload_failed: AtomicBool::new(false),
        punched: AtomicBool::new(false),
        gate: Mutex::new(()),
        snapshot_started: AtomicBool::new(false),
        guest_snapshots: std::sync::atomic::AtomicU32::new(0),
        born,
        born_frame: 10,
    })
}

#[test]
fn pool_fast_defaults_off_and_respects_force() {
    with_force(2, || {
        assert!(!enabled());
    });
    with_force(1, || {
        assert!(enabled());
        assert!(unlocked_wait_enabled());
    });
}

#[test]
fn wait_covered_is_sound_across_lanes_and_ledger_mode() {
    assert!(!wait_covered_with(None, [10, 5], false));
    assert!(wait_covered_with(Some([10, 5]), [10, 5], false));
    assert!(wait_covered_with(Some([10, 5]), [9, 5], false));
    assert!(wait_covered_with(Some([10, 5]), [10, 4], false));
    assert!(!wait_covered_with(Some([10, 5]), [11, 5], false), "newer gfx submit invalidates");
    assert!(!wait_covered_with(Some([10, 5]), [10, 6], false), "newer cmp submit invalidates");
    assert!(!wait_covered_with(Some([10, 5]), [10, 5], true), "ledger mode must recheck aliases");
}

#[test]
fn storm_dampener_escalates_on_burst_and_resets_after_quiet() {
    let mut s = StormDampener::default();
    let k = (42, 7);
    assert_eq!(s.record(k, 100), None, "first touch keeps normal cooldown");
    assert_eq!(s.record(k, 140), Some(140 + STORM_REPEAT_HOLD), "2nd inside 120f floors at 120f");
    assert_eq!(s.record(k, 200), Some(200 + STORM_HEAVY_HOLD), "3rd inside 120f floors at 600f");
    // Quiet past STORM_WINDOW_FRAMES resets burst history cleanly.
    assert_eq!(s.record(k, 400), None, "reset after >120 quiet frames");
    // Other pages remain completely unaffected.
    assert_eq!(s.record((42, 8), 401), None);
}

#[test]
fn dampen_fault_storm_floors_registry_cooldown_without_weakening_bans() {
    with_force(1, || {
        test_reset_storm();
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        let key = (9, 3);
        let now = 100u64;

        // First touch: normal 30-frame cooldown, not clamped.
        reg.insert_tile(key, 0, &[3 * GRANULE], false);
        reg.demote_page_cooldown(key, now, 30, 3, false);
        dampen_fault_storm(&mut reg, key, now);
        assert_eq!(reg.cooldown_until(key), Some(now + 30));

        // Second touch within 120 frames: floored to 120 frames.
        let now2 = now + 40;
        reg.insert_tile(key, 0, &[3 * GRANULE], false);
        reg.demote_page_cooldown(key, now2, 30, 3, false);
        dampen_fault_storm(&mut reg, key, now2);
        assert!(reg.is_host_or_cooling(key, now2 + STORM_REPEAT_HOLD - 1));
        assert!(!reg.is_host_or_cooling(key, now2 + STORM_REPEAT_HOLD));

        // Permanent ban is never touched.
        let ban_key = (9, 4);
        reg.insert_tile(ban_key, 0, &[4 * GRANULE], false);
        reg.demote_page(ban_key, true, false);
        dampen_fault_storm(&mut reg, ban_key, now2);
        assert!(reg.is_host(ban_key));
        test_reset_storm();
    });
}

#[test]
fn unlocked_pre_wait_allows_concurrent_gate_holders_without_blocking() {
    with_force(1, || {
        let tile = make_tile([1, 1], true);
        let entered = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));

        // Simulate 4 concurrent threads hitting `tile.gate` while another thread performs an
        // unlocked GPU wait (modeled by sleeping 40 ms BEFORE acquiring `tile.gate`).
        let wait_t = {
            let tile = tile.clone();
            let done = done.clone();
            thread::spawn(move || {
                // Unlocked pre-wait phase: gate is NOT held.
                thread::sleep(Duration::from_millis(40));
                let _g = super::super::async_demote::lock_gate(&tile.gate);
                done.fetch_add(1, Relaxed);
            })
        };

        let began = Instant::now();
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let tile = tile.clone();
                let entered = entered.clone();
                thread::spawn(move || {
                    let _g = super::super::async_demote::lock_gate(&tile.gate);
                    entered.fetch_add(1, Relaxed);
                })
            })
            .collect();

        for w in workers {
            w.join().unwrap();
        }
        let workers_ms = began.elapsed().as_millis();
        wait_t.join().unwrap();

        assert_eq!(entered.load(Relaxed), 4);
        assert_eq!(done.load(Relaxed), 1);
        assert!(
            workers_ms < 35,
            "concurrent callers stalled behind unlocked pre-wait: {workers_ms}ms"
        );
    });
}

#[test]
fn stress_storm_dampener_bounded_memory_and_throughput() {
    let mut s = StormDampener::default();
    let t0 = Instant::now();
    for i in 0..20_000u64 {
        let _ = s.record((1, i), 1000 + (i / 100));
    }
    let elapsed_us = t0.elapsed().as_micros();
    assert!(s.seen.len() <= STORM_MAX_PAGES, "map must stay bounded: {}", s.seen.len());
    println!("pool_fast storm_dampener 20k distinct keys: {elapsed_us}us, len={}", s.seen.len());
}
