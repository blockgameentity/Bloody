
use victory_formats::block_view::BlockView;
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

use super::*;

#[test]
fn detile_spirv_all_widths_and_retile_pass_spirv_val() {
    let _serial = crate::test_serial::lock();
    assert_eq!(
        std::mem::size_of::<PushParams>(),
        victory_vulkan::detile::PUSH_BYTES
    );
    for elem_bytes in [1u32, 2, 4, 8, 16] {
        let spv = shader::detile_spirv_bytes(elem_bytes);
        assert_eq!(spv.len() % 4, 0);
        match victory_spirv_emit::validate::validate(&spv) {
            victory_spirv_emit::validate::Validity::Valid
            | victory_spirv_emit::validate::Validity::Unavailable => {}
            victory_spirv_emit::validate::Validity::Invalid(why) => {
                panic!("P5(b) detile SPIR-V ({elem_bytes}B) failed spirv-val: {why}");
            }
        }
    }
    for elem_bytes in [1u32, 2, 4, 8, 16] {
        let spv = shader::detile_to_buffer_spirv_bytes(elem_bytes);
        match victory_spirv_emit::validate::validate(&spv) {
            victory_spirv_emit::validate::Validity::Valid
            | victory_spirv_emit::validate::Validity::Unavailable => {}
            victory_spirv_emit::validate::Validity::Invalid(why) => {
                panic!("detile-to-buffer SPIR-V ({elem_bytes}B) failed spirv-val: {why}");
            }
        }
    }
    for view in [BlockView::R32G32, BlockView::R32G32B32A32] {
        for (kind, spv) in [("detile", detile_spirv(view)), ("retile", retile_spirv(view))] {
            assert_eq!(spv.len() % 4, 0);
            match victory_spirv_emit::validate::validate(&spv) {
                victory_spirv_emit::validate::Validity::Valid
                | victory_spirv_emit::validate::Validity::Unavailable => {}
                victory_spirv_emit::validate::Validity::Invalid(why) => {
                    panic!("P5(b)/P9 {kind} SPIR-V ({view:?}) failed spirv-val: {why}");
                }
            }
        }
    }
}

#[test]
fn expanded_uncompressed_and_scattered_push_params_match_layout() {
    let _serial = crate::test_serial::lock();
    // RGBA8 (4B), R16F (2B), R8 (1B), RGBA16F (8B), RGBA32F (16B) all have
    // matching `detile_view_format` <-> `layout.desc.element_bytes`.
    let cases = [
        (61u32, 1u32, Swizzle::SW_4KB_S),  // R8_UNORM
        (54, 2, Swizzle::SW_4KB_S),        // R16_FLOAT
        (28, 4, Swizzle::SW_4KB_S),        // R8G8B8A8_UNORM
        (28, 4, Swizzle::LINEAR),          // linear RGBA8
        (10, 8, Swizzle::SW_64KB_S),       // R16G16B16A16_FLOAT
        (2, 16, Swizzle::SW_64KB_S),       // R32G32B32A32_FLOAT
        (98, 16, Swizzle::SW_4KB_S),       // BC7_UNORM
    ];
    for (dxgi, expected_bytes, swizzle) in cases {
        let vk_fmt = victory_vulkan::format::from_console(dxgi).expect("vk fmt");
        let vf = victory_vulkan::image::detile_view_format(vk_fmt).expect("detile view");
        assert_eq!(
            victory_vulkan::image::detile_view_bytes(vf),
            Some(expected_bytes),
            "dxgi={dxgi}"
        );
        let tex = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 128,
            depth_or_array: 2,
            mips: 5,
            format: dxgi,
            samples: 1,
            swizzle,
        })
        .expect("texture layout");
        let layout = &tex.planes[0].layout;
        assert_eq!(layout.desc.element_bytes, expected_bytes);
        let tables = layout.pattern_tables();
        let p = layout.detile_params(2, 1).expect("detile params");
        let contig = PushParams::from_detile(0x1000, 0x2000, &p, tables, false, 0x400);
        assert_eq!(contig.flags & FLAG_SCATTERED, 0);
        assert_eq!(contig.first_offset, 0);
        assert_eq!(contig.elem_bytes, expected_bytes);
        let scat = PushParams::from_detile(0x3000, 0x2000, &p, tables, true, 0x400);
        assert_eq!(scat.flags & FLAG_SCATTERED, FLAG_SCATTERED);
        assert_eq!(scat.first_offset, 0x400);
        assert_eq!(scat.flags & FLAG_LINEAR, u32::from(swizzle == Swizzle::LINEAR));
    }
}

#[test]
fn scattered_span_stepping_handles_unaligned_first_page_and_multi_page_runs() {
    let p0 = Arc::new(0u32);
    let p1 = Arc::new(1u32);
    // Unaligned start: offset 0x2000 into page 0, covering 4 pages total:
    //   [0x1000_2000, 0x1003_5000) -> 0x3_3000 bytes
    //   Span 0 (p0): [0x1000_2000, 0x1002_0000) covers partial page 0 and full page 1.
    //   Span 1 (p1): [0x1002_0000, 0x1004_0000) covers full page 2 and final partial page 3.
    let addr = 0x1000_2000u64;
    let cover_len = 0x3_3000u64;
    let spans = [
        (0x1000_2000u64, 0x1002_0000u64, 0xA000_2000u64, Arc::clone(&p0)),
        (0x1002_0000u64, 0x1004_0000u64, 0xB000_0000u64, Arc::clone(&p1)),
    ];
    let mut calls = Vec::new();
    let mut page_bdas = Vec::new();
    let mut pins = PinVec::new();
    let first_offset = resolve_scattered_pages(addr, cover_len, &mut page_bdas, &mut pins, |va, min_len| {
        calls.push((va, min_len));
        let (start, end, bda, pin) = spans.iter().find(|(s, e, _, _)| va >= *s && va < *e)?;
        let avail = end - va;
        (avail >= min_len).then(|| (bda + (va - start), avail, Some(Arc::clone(pin))))
    })
    .expect("resolved");

    assert_eq!(first_offset, 0x2000);
    // Only 2 span lookups instead of 4 per-page lookups.
    assert_eq!(
        calls,
        vec![(0x1000_2000, 0xE000), (0x1002_0000, 0x1_0000)]
    );
    assert_eq!(
        page_bdas,
        vec![0xA000_0000, 0xA001_0000, 0xB000_0000, 0xB001_0000]
    );
    assert_eq!(pins.len(), 2);
    assert!(Arc::ptr_eq(&pins[0], &p0));
    assert!(Arc::ptr_eq(&pins[1], &p1));

    // A span ending mid-page 2 (at 0x1002_8000) covers pages 0..2 and stops at page 2.
    let mut short_calls = Vec::new();
    let short_res = resolve_scattered_pages(addr, cover_len, &mut page_bdas, &mut pins, |va, min_len| {
        short_calls.push((va, min_len));
        let (start, end, bda) = (0x1000_2000u64, 0x1002_8000u64, 0xA000_2000u64);
        let avail = end.saturating_sub(va);
        (va >= start && avail >= min_len).then(|| (bda + (va - start), avail, Some(Arc::clone(&p0))))
    });
    assert!(short_res.is_none());
    assert_eq!(short_calls, vec![(0x1000_2000, 0xE000), (0x1002_0000, 0x1_0000)]);
}

#[test]
fn scattered_span_stepping_handles_single_page_runs_and_many_deduped_pins() {
    // 12 pages across 10 distinct pins where pin 0 and pin 3 repeat non-consecutively.
    let all_pins: Vec<Arc<usize>> = (0..10).map(Arc::new).collect();
    let page_pin_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 3, 9, 0];
    let addr = 0x2000_0000u64;
    let cover_len = (page_pin_idx.len() as u64) * PAGE_BYTES;
    let mut calls = 0usize;
    let mut page_bdas = Vec::new();
    let mut pins = PinVec::new();
    let first_offset = resolve_scattered_pages(addr, cover_len, &mut page_bdas, &mut pins, |va, min_len| {
        calls += 1;
        let idx = ((va - addr) / PAGE_BYTES) as usize;
        assert_eq!(min_len, PAGE_BYTES);
        let pin = Arc::clone(&all_pins[page_pin_idx[idx]]);
        Some((0x5000_0000 + (idx as u64) * 0x2_0000, PAGE_BYTES, Some(pin)))
    })
    .expect("resolved");

    assert_eq!(first_offset, 0);
    assert_eq!(calls, page_pin_idx.len());
    assert_eq!(page_bdas.len(), page_pin_idx.len());
    for (i, &bda) in page_bdas.iter().enumerate() {
        assert_eq!(bda, 0x5000_0000 + (i as u64) * 0x2_0000);
    }
    assert_eq!(pins.len(), 10);
    for (i, expected) in all_pins.iter().enumerate() {
        assert!(pins.iter().any(|p| Arc::ptr_eq(p, expected)), "missing pin {i}");
    }
}

#[test]
fn scattered_span_stepping_handles_mixed_spans_and_failure_guards() {
    let p_a = Arc::new(10u32);
    let p_b = Arc::new(20u32);
    // 5 pages: [0..3) in one contiguous span (with offset 0x4000 in page 0),
    // [3..4) single page, [4..5) final partial page sharing p_a (duplicate pin).
    let addr = 0x3000_4000u64;
    let cover_len = 0x4_1000u64; // ends at 0x3004_5000 (5 pages)
    let spans = [
        (0x3000_4000u64, 0x3003_0000u64, 0xC000_4000u64, Arc::clone(&p_a)),
        (0x3003_0000u64, 0x3004_0000u64, 0xD000_0000u64, Arc::clone(&p_b)),
        (0x3004_0000u64, 0x3004_5000u64, 0xE000_0000u64, Arc::clone(&p_a)),
    ];
    let mut calls = 0usize;
    let mut page_bdas = Vec::new();
    let mut pins = PinVec::new();
    let first_offset = resolve_scattered_pages(addr, cover_len, &mut page_bdas, &mut pins, |va, min_len| {
        calls += 1;
        let (s, e, bda, pin) = spans.iter().find(|(s, e, _, _)| va >= *s && va < *e)?;
        let avail = e - va;
        (avail >= min_len).then(|| (bda + (va - s), avail, Some(Arc::clone(pin))))
    })
    .expect("resolved");

    assert_eq!(first_offset, 0x4000);
    assert_eq!(calls, 3);
    assert_eq!(
        page_bdas,
        vec![0xC000_0000, 0xC001_0000, 0xC002_0000, 0xD000_0000, 0xE000_0000]
    );
    assert_eq!(pins.len(), 2);

    // Fails cleanly when seg_bda < first_offset on page 0.
    let res = resolve_scattered_pages::<u32>(addr, cover_len, &mut page_bdas, &mut pins, |_, _| {
        Some((0x1000, cover_len, None))
    });
    assert!(res.is_none());

    // Fails cleanly when a middle page is missing.
    let res = resolve_scattered_pages::<u32>(0x4000_0000, 3 * PAGE_BYTES, &mut page_bdas, &mut pins, |va, _| {
        if va == 0x4001_0000 {
            None
        } else {
            Some((0xF000_0000, PAGE_BYTES, None))
        }
    });
    assert!(res.is_none());
}

#[test]
fn pattern_bda_cache_hits_and_resets_on_device_change() {
    let mut cache = PatternBdaCache::new(100);
    let k1 = PatternKey { p0: 0x1000, p1: 0x2000, lens: 16 | (8 << 32) };
    let k2 = PatternKey { p0: 0, p1: 0, lens: u64::MAX };
    assert_eq!(cache.get(100, k1), None);
    cache.insert(100, k1, 0xDEAD_0000);
    cache.insert(100, k2, 0xBEEF_0000);
    assert_eq!(cache.get(100, k1), Some(0xDEAD_0000));
    assert_eq!(cache.get(100, k2), Some(0xBEEF_0000));
    // Device change clears stale entries cleanly.
    assert_eq!(cache.get(200, k1), None);
    cache.insert(200, k1, 0xCAFE_0000);
    assert_eq!(cache.get(200, k1), Some(0xCAFE_0000));
    assert_eq!(cache.get(200, k2), None);
}

#[test]
#[ignore]
fn bench_gpu_detile_source_fast_vs_pinned() {
    use std::hint::black_box;
    use std::sync::{Arc, Barrier};
    use std::time::Instant;

    let _serial = crate::test_serial::lock();
    // Force `vram_tiles::owns` to walk the (empty) published map instead of short-circuiting on LIVE==0.
    struct ResetLive;
    impl Drop for ResetLive {
        fn drop(&mut self) {
            crate::phys::vram_tiles::test_set_live(0);
        }
    }
    crate::phys::vram_tiles::test_set_live(1);
    let _reset = ResetLive;

    use std::sync::atomic::{AtomicUsize, Ordering};
    let pins: Arc<parking_lot::Mutex<Vec<(u64, u64)>>> = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let active_pins = Arc::new(AtomicUsize::new(0));

    let addr = 0x2_0000_0000u64;
    const COVER_LEN: u64 = PAGE_BYTES;

    let fast_once = |va: u64| {
        let g0 = crate::phys::vram_tiles::generation();
        if (g0 & 1) == 0 && !crate::phys::vram_tiles::owns(va, COVER_LEN) {
            std::sync::atomic::fence(Ordering::Acquire);
            black_box(crate::phys::vram_tiles::generation() == g0)
        } else {
            false
        }
    };
    let pinned_once = |va: u64, pins: &parking_lot::Mutex<Vec<(u64, u64)>>, active: &AtomicUsize| {
        let lo = va & !(PAGE_BYTES - 1);
        let hi = lo + PAGE_BYTES;
        {
            let mut g = pins.lock();
            g.push((lo, hi));
            active.fetch_add(1, Ordering::SeqCst);
        }
        let owned = crate::phys::vram_tiles::owns(va, COVER_LEN);
        {
            let mut g = pins.lock();
            if let Some(i) = g.iter().position(|&p| p == (lo, hi)) {
                g.swap_remove(i);
                active.fetch_sub(1, Ordering::SeqCst);
            }
        }
        black_box(owned)
    };

    // Single-threaded baseline: 200_000 iterations.
    let iters_1t = 200_000usize;
    for _ in 0..10_000 {
        black_box(fast_once(addr));
        black_box(pinned_once(addr, &pins, &active_pins));
    }
    let t0 = Instant::now();
    for i in 0..iters_1t {
        black_box(fast_once(addr + ((i & 63) as u64) * PAGE_BYTES));
    }
    let fast_1t = t0.elapsed();

    let t1 = Instant::now();
    for i in 0..iters_1t {
        black_box(pinned_once(addr + ((i & 63) as u64) * PAGE_BYTES, &pins, &active_pins));
    }
    let pinned_1t = t1.elapsed();

    eprintln!(
        "gpu_detile/source guard (1T, {iters_1t} calls): pinned={:.1} ns/call | fast={:.1} ns/call | speedup={:.2}x",
        pinned_1t.as_nanos() as f64 / iters_1t as f64,
        fast_1t.as_nanos() as f64 / iters_1t as f64,
        pinned_1t.as_nanos() as f64 / fast_1t.as_nanos().max(1) as f64,
    );

    // 4-thread contention on `vram_tiles::PINS` mutex + `ACTIVE_PINS` SeqCst RMW.
    let threads = 4usize;
    let iters_mt = 100_000usize;
    let run_mt = |use_fast: bool| {
        let bar = Arc::new(Barrier::new(threads));
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                let bar = Arc::clone(&bar);
                let pins = Arc::clone(&pins);
                let active_pins = Arc::clone(&active_pins);
                std::thread::spawn(move || {
                    let base = addr + (tid as u64) * 0x1000_0000;
                    bar.wait();
                    let t = Instant::now();
                    for i in 0..iters_mt {
                        let va = base + ((i & 63) as u64) * PAGE_BYTES;
                        if use_fast {
                            black_box(fast_once(va));
                        } else {
                            black_box(pinned_once(va, &pins, &active_pins));
                        }
                    }
                    t.elapsed()
                })
            })
            .collect();
        let max_ns = handles
            .into_iter()
            .map(|h| h.join().unwrap().as_nanos())
            .max()
            .unwrap();
        max_ns as f64 / iters_mt as f64
    };
    let pinned_4t_ns = run_mt(false);
    let fast_4t_ns = run_mt(true);
    eprintln!(
        "gpu_detile/source guard (4T, {iters_mt} calls/thread): pinned={pinned_4t_ns:.1} ns/call | fast={fast_4t_ns:.1} ns/call | speedup={:.2}x",
        pinned_4t_ns / fast_4t_ns.max(0.01),
    );
}
