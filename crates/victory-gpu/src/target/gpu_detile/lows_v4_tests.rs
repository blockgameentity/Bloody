//! Unit and multi-thread stress tests for `VICTORY_LOWS_V4`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::*;

#[test]
fn switch_parser_defaults_off_and_matches_contract() {
    assert!(!parse_switch(None));
    assert!(!parse_switch(Some("")));
    assert!(!parse_switch(Some("0")));
    assert!(!parse_switch(Some("false")));
    assert!(!parse_switch(Some("off")));
    assert!(!parse_switch(Some("yes")));
    for v in ["1", " 1 ", "on", "ON", "On", "true", "TrUe", "  TRUE  "] {
        assert!(parse_switch(Some(v)), "expected on for {v:?}");
    }
}

#[test]
fn counters_export_all_lows_v4_fields() {
    let mut fields = Vec::new();
    export_counters(&mut fields);
    for key in [
        "lows_v4.detile_fanout_runs",
        "lows_v4.detile_fanout_slices",
        "lows_v4.detile_heavy_waits",
        "lows_v4.detile_heavy_max_us",
        "lows_v4.detile_wc_buf_reuses",
        "lows_v4.detile_wc_bytes_reused",
        "lows_v4.detile_wc_parallel_pulls",
        "gpu_detile.fb_not_2d",
        "gpu_detile.fb_not_compat",
        "gpu_detile.fb_no_view_fmt",
        "gpu_detile.viewless_route_ok",
        "lows_v4.source_fast_retries",
        "lows_v4.source_fast_retry_hits",
        "lows_v4.source_slow_imports_over_10ms",
        "lows_v4.pending_ask_reprobes",
        "lows_v4.pending_wait_max_us",
        "lows_v4.publish_adaptive_shrinks",
        "lows_v4.publish_yields",
        "lows_v4.publish_subblock_skips",
        "lows_v4.fault_unlocked_snapshots",
        "lows_v4.fault_stack_skips",
        "lows_v4.fault_ready_retries",
    ] {
        assert!(
            fields.iter().any(|(k, _)| k == key),
            "missing counter {key}"
        );
    }
}

#[test]
fn adaptive_chunk_len_shrinks_on_slow_and_grows_on_fast() {
    let shrunk = next_chunk_len(32, PUBLISH_SLOW_CHUNK_US, 8, 64);
    assert_eq!(shrunk, 16);
    assert_eq!(next_chunk_len(8, PUBLISH_SLOW_CHUNK_US + 500, 8, 64), 8);
    assert_eq!(next_chunk_len(16, PUBLISH_FAST_CHUNK_US, 8, 64), 24);
    assert_eq!(next_chunk_len(64, 10, 8, 64), 64);
    assert_eq!(next_chunk_len(24, 900, 8, 64), 24);
}

#[test]
fn wc_pull_buf_reuses_capacity_preserves_bytes_and_caps_retention() {
    let _serial = crate::test_serial::lock();
    let src1: Vec<u8> = (0..4096usize).map(|i| (i * 13 ^ 0x5A) as u8).collect();
    let src2: Vec<u8> = (0..2048usize).map(|i| (i * 31 ^ 0xA5) as u8).collect();

    // First call allocates and populates TLS buffer.
    let ptr1 = with_wc_pull_buf(&src1, |s| {
        assert_eq!(s, src1.as_slice());
        s.as_ptr() as usize
    });
    let before = DETILE_WC_BUF_REUSES.load(Ordering::Relaxed);
    // Second smaller call reuses the exact same allocation with zero realloc.
    let ptr2 = with_wc_pull_buf(&src2, |s| {
        assert_eq!(s, src2.as_slice());
        s.as_ptr() as usize
    });
    assert_eq!(ptr1, ptr2, "smaller pull should reuse TLS buffer allocation");
    assert_eq!(DETILE_WC_BUF_REUSES.load(Ordering::Relaxed), before + 1);

    // Oversized buffer beyond cap still produces exact bytes without retaining > MAX_WC_BUF_BYTES.
    let big = vec![0x3Cu8; MAX_WC_BUF_BYTES + 4096];
    with_wc_pull_buf(&big, |s| {
        assert_eq!(s.len(), big.len());
        assert_eq!(s[0], 0x3C);
        assert_eq!(s[s.len() - 1], 0x3C);
    });
    WC_PULL_BUF.with(|c| assert!(c.borrow().capacity() <= MAX_WC_BUF_BYTES));
}

#[test]
fn fanout_preserves_exact_order_and_propagates_errors() {
    let _serial = crate::test_serial::lock();
    let specs: Vec<u32> = (0..16).collect();
    let out = run_detile_specs(&specs, HEAVY_DETILE_BYTES * 2, true, |x| {
        std::thread::sleep(Duration::from_micros(200));
        Ok::<_, &'static str>(x.wrapping_mul(3).wrapping_add(7))
    })
    .expect("fanout ok");
    let expected: Vec<u32> = specs.iter().map(|&x| x.wrapping_mul(3).wrapping_add(7)).collect();
    assert_eq!(out, expected);
    assert_eq!(fanout_active_for_test(), 0);
    assert_eq!(heavy_active_for_test(), 0);

    let err = run_detile_specs(&specs, HEAVY_DETILE_BYTES * 2, true, |x| {
        if x == 5 {
            Err("boom")
        } else {
            Ok(x)
        }
    });
    assert_eq!(err, Err("boom"));
    assert_eq!(fanout_active_for_test(), 0);
    assert_eq!(heavy_active_for_test(), 0);
}

#[test]
fn fanout_reduces_tail_latency_and_bounds_concurrency_under_8_thread_stress() {
    let _serial = crate::test_serial::lock();
    const SLICE_MS: u64 = 4;
    let specs: Vec<u32> = (0..8).collect();

    // Serial baseline for one 8-slice texture inside rayon.
    let serial_t0 = Instant::now();
    let serial_out = run_detile_specs(&specs, 0, true, |x| {
        std::thread::sleep(Duration::from_millis(SLICE_MS));
        Ok::<_, ()>(x + 1)
    })
    .unwrap();
    let serial_ms = serial_t0.elapsed().as_secs_f64() * 1000.0;

    // Fan-out for the same 8-slice heavy texture inside rayon.
    let fanout_t0 = Instant::now();
    let fanout_out = run_detile_specs(&specs, HEAVY_DETILE_BYTES * 2, true, |x| {
        std::thread::sleep(Duration::from_millis(SLICE_MS));
        Ok::<_, ()>(x + 1)
    })
    .unwrap();
    let fanout_ms = fanout_t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(fanout_out, serial_out);
    assert!(
        fanout_ms < serial_ms * 0.65,
        "expected fanout ({fanout_ms:.1} ms) to beat serial ({serial_ms:.1} ms) meaningfully"
    );

    // 8 concurrent threads hitting heavy detiles must never exceed MAX_HEAVY_DETILES / MAX_FANOUT_PERMITS.
    let peak_heavy = Arc::new(AtomicUsize::new(0));
    let peak_fanout = Arc::new(AtomicUsize::new(0));
    let bad = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        for t in 0..8usize {
            let peak_heavy = Arc::clone(&peak_heavy);
            let peak_fanout = Arc::clone(&peak_fanout);
            let bad = Arc::clone(&bad);
            scope.spawn(move || {
                let my_specs: Vec<usize> = (0..4).map(|i| t * 10 + i).collect();
                let res = run_detile_specs(&my_specs, HEAVY_DETILE_BYTES * 2, true, |x| {
                    let h = heavy_active_for_test();
                    let f = fanout_active_for_test();
                    peak_heavy.fetch_max(h, Ordering::Relaxed);
                    peak_fanout.fetch_max(f, Ordering::Relaxed);
                    if h > MAX_HEAVY_DETILES || f > MAX_FANOUT_PERMITS {
                        bad.store(true, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(2));
                    Ok::<_, ()>(x * 2)
                })
                .unwrap();
                assert_eq!(res, my_specs.iter().map(|&x| x * 2).collect::<Vec<_>>());
            });
        }
    });
    assert!(!bad.load(Ordering::Relaxed), "permit cap exceeded");
    assert_eq!(heavy_active_for_test(), 0);
    assert_eq!(fanout_active_for_test(), 0);
}

#[test]
fn test_override_is_thread_local_and_does_not_leak() {
    let before = enabled();
    TEST_ON.with(|c| c.set(Some(true)));
    assert!(enabled());
    let other = std::thread::spawn(enabled).join().unwrap();
    assert_eq!(other, before);
    TEST_ON.with(|c| c.set(Some(false)));
    assert!(!enabled());
    TEST_ON.with(|c| c.set(None));
    assert_eq!(enabled(), before);
}

#[test]
fn wc_pull_buf_avoids_doubling_drop_and_reuses_oversized_pool() {
    let _serial = crate::test_serial::lock();
    WC_PULL_BUF.with(|c| *c.borrow_mut() = Vec::new());
    *OVERSIZED_WC_BUF.lock() = None;

    // 9 MiB followed by 10 MiB used to double capacity to 18 MiB (> 16 MiB cap) and drop!
    let a = vec![0x11u8; 9 << 20];
    let b = vec![0x22u8; 10 << 20];
    with_wc_pull_buf(&a, |s| assert_eq!(s.len(), a.len()));
    let cap_a = WC_PULL_BUF.with(|c| c.borrow().capacity());
    assert!(cap_a >= a.len() && cap_a <= MAX_WC_BUF_BYTES, "cap_a={cap_a}");

    with_wc_pull_buf(&b, |s| {
        assert_eq!(s.len(), b.len());
        assert_eq!(s[0], 0x22);
        assert_eq!(s[s.len() - 1], 0x22);
    });
    let cap_b = WC_PULL_BUF.with(|c| c.borrow().capacity());
    assert!(cap_b >= b.len() && cap_b <= MAX_WC_BUF_BYTES, "cap_b={cap_b}");

    // Smaller pull reuses the 10 MiB buffer and increments reuse counters.
    let c_buf = vec![0x33u8; 4 << 20];
    let reuses_before = DETILE_WC_BUF_REUSES.load(Ordering::Relaxed);
    let bytes_before = DETILE_WC_BYTES_REUSED.load(Ordering::Relaxed);
    with_wc_pull_buf(&c_buf, |s| assert_eq!(s[0], 0x33));
    assert_eq!(DETILE_WC_BUF_REUSES.load(Ordering::Relaxed), reuses_before + 1);
    assert_eq!(
        DETILE_WC_BYTES_REUSED.load(Ordering::Relaxed) - bytes_before,
        c_buf.len() as u64
    );

    // Oversized (20 MiB > 16 MiB TLS cap) uses the single shared oversized slot and reuses it.
    let big = vec![0x44u8; 20 << 20];
    let p1 = with_wc_pull_buf(&big, |s| {
        assert_eq!(s.len(), big.len());
        assert_eq!(s[0], 0x44);
        assert_eq!(s[s.len() - 1], 0x44);
        s.as_ptr() as usize
    });
    let ov_reuses_before = DETILE_WC_BUF_REUSES.load(Ordering::Relaxed);
    let p2 = with_wc_pull_buf(&big, |s| s.as_ptr() as usize);
    assert_eq!(p1, p2, "second oversized pull must reuse shared buffer");
    assert_eq!(DETILE_WC_BUF_REUSES.load(Ordering::Relaxed), ov_reuses_before + 1);
    WC_PULL_BUF.with(|c| assert!(c.borrow().capacity() <= MAX_WC_BUF_BYTES));
    *OVERSIZED_WC_BUF.lock() = None;
}

#[test]
fn copy_from_wc_parallel_matches_bytes_and_handles_unaligned_tails() {
    let _serial = crate::test_serial::lock();
    let len = (6 << 20) + 1234;
    let src: Vec<u8> = (0..len).map(|i: usize| (i.wrapping_mul(37) ^ (i >> 9) ^ 0xA7) as u8).collect();
    let mut dst = vec![0u8; len];
    let pulls_before = DETILE_WC_PARALLEL_PULLS.load(Ordering::Relaxed);
    copy_from_wc_parallel(&mut dst, &src);
    assert_eq!(dst, src);
    assert!(
        DETILE_WC_PARALLEL_PULLS.load(Ordering::Relaxed) > pulls_before,
        "expected >= 2 MiB WC pull to fan out"
    );
}

#[test]
fn non_rayon_thread_fans_out_heavy_multi_slice_detile() {
    let _serial = crate::test_serial::lock();
    let runs_before = DETILE_FANOUT_RUNS.load(Ordering::Relaxed);
    let slices_before = DETILE_FANOUT_SLICES.load(Ordering::Relaxed);
    let (out, elapsed_ms) = std::thread::Builder::new()
        .name("fake-heap-publish".into())
        .spawn(|| {
            assert!(rayon::current_thread_index().is_none());
            let specs: Vec<u32> = (0..8).collect();
            let t0 = Instant::now();
            let res = run_detile_specs(&specs, HEAVY_DETILE_BYTES * 2, false, |x| {
                std::thread::sleep(Duration::from_millis(6));
                Ok::<_, ()>(x * 11 + 3)
            })
            .unwrap();
            (res, t0.elapsed().as_secs_f64() * 1000.0)
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(out, (0..8u32).map(|x| x * 11 + 3).collect::<Vec<_>>());
    assert!(DETILE_FANOUT_RUNS.load(Ordering::Relaxed) > runs_before);
    assert!(DETILE_FANOUT_SLICES.load(Ordering::Relaxed) >= slices_before + 8);
    assert!(
        elapsed_ms < 36.0,
        "non-rayon 8x6ms fanout should beat 48ms serial, got {elapsed_ms:.1} ms"
    );
}

#[test]
fn can_view_without_block_flag_accepts_only_vuid_safe_images() {
    use ash::vk;
    let mut d = victory_vulkan::image::Description::sampled_2d(vk::Format::R32_UINT, 64, 64);
    // No STORAGE usage -> must reject.
    d.usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    assert!(!can_view_without_block_flag_with(&d, vk::Format::R32_UINT, |_| true));

    // Same-format STORAGE -> legal without MUTABLE_FORMAT or block_view_compatible.
    d.usage |= vk::ImageUsageFlags::STORAGE;
    assert!(can_view_without_block_flag_with(&d, vk::Format::R32_UINT, |_| false));

    // Different format without MUTABLE_FORMAT -> must reject (avoid VUID).
    d.format = vk::Format::R8G8B8A8_UNORM;
    d.mutable_format = false;
    assert!(!can_view_without_block_flag_with(&d, vk::Format::R32_UINT, |_| true));

    // Different compatible format with MUTABLE_FORMAT + STORAGE_IMAGE support -> safe.
    d.mutable_format = true;
    assert!(can_view_without_block_flag_with(&d, vk::Format::R32_UINT, |_| true));
    assert!(!can_view_without_block_flag_with(&d, vk::Format::R32_UINT, |_| false));
}
