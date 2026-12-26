use std::sync::atomic::AtomicU64;

use parking_lot::Mutex;

use super::*;
use super::super::async_pool::background_should_wait;
use super::super::async_queue::Queue;

#[test]
fn a_panicking_job_does_not_stop_the_worker() {
    let _serial = crate::test_serial::lock();
    let (tx, rx) = std::sync::mpsc::channel();
    submit(Box::new(|| panic!("synthetic pipeline build panic")));
    submit(Box::new(move || tx.send(()).expect("test receiver")));
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("the queued pipeline should still run");
}

/// A graphics job runs while every compute worker is busy: the lanes do
/// not share workers.
#[test]
fn graphics_does_not_wait_behind_compute() {
    let _serial = crate::test_serial::lock();
    let (release, held) = std::sync::mpsc::channel::<()>();
    let held = std::sync::Arc::new(parking_lot::Mutex::new(held));
    for _ in 0..Lane::Compute.workers() + 1 {
        let held = std::sync::Arc::clone(&held);
        submit_to(Lane::Compute, Box::new(move || {
            let _ = held.lock().recv_timeout(std::time::Duration::from_secs(20));
        }));
    }
    let (tx, rx) = std::sync::mpsc::channel();
    submit(Box::new(move || tx.send(()).expect("test receiver")));
    let ran = rx.recv_timeout(std::time::Duration::from_secs(5));
    for _ in 0..Lane::Compute.workers() + 1 {
        let _ = release.send(());
    }
    ran.expect("a graphics job ran while compute was full");
}

#[test]
fn queue_runs_smaller_priority_first_and_preserves_fifo_ties() {
    let _serial = crate::test_serial::lock();
    let mut q = Queue::default();
    let order = std::sync::Arc::new(Mutex::new(Vec::new()));
    let push = |q: &mut Queue, priority: usize, binds: Option<Arc<AtomicU64>>, tag: &'static str| {
        let order = std::sync::Arc::clone(&order);
        q.push(priority, binds, Box::new(move || order.lock().push(tag)));
    };
    let hot = Arc::new(AtomicU64::new(1));
    push(&mut q, 65_000, None, "big-1");
    push(&mut q, 17_000, None, "med-1");
    push(&mut q, 65_000, None, "big-2");
    push(&mut q, 17_000, None, "med-2");
    push(&mut q, 24_000, Some(Arc::clone(&hot)), "hot");
    push(&mut q, 9_000, None, "small");
    // Simulate hot shader being re-bound on subsequent frames while queued.
    hot.store(4, Ordering::Relaxed);
    q.push_front(Box::new({
        let order = std::sync::Arc::clone(&order);
        move || order.lock().push("front")
    }));
    while let Some(job) = q.pop() {
        job();
    }
    assert_eq!(
        *order.lock(),
        vec!["front", "hot", "small", "med-1", "med-2", "big-1", "big-2"]
    );
}

#[test]
fn big_graphics_compile_lock_does_not_block_on_giant_compute_lock() {
    let _serial = crate::test_serial::lock();
    let _compute_guard = big_compile_lock();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _gfx_guard = big_graphics_compile_lock();
        tx.send(()).expect("test receiver");
    });
    rx.recv_timeout(std::time::Duration::from_secs(2))
        .expect("graphics compile lock should be decoupled from giant compute lock");
}

#[test]
fn big_compute_has_concurrent_workers() {
    let _serial = crate::test_serial::lock();
    assert_eq!(Lane::BigCompute.workers(), 3);
    assert_eq!(Lane::GiantCompute.workers(), 4);
    let (release, held) = std::sync::mpsc::channel::<()>();
    let held = std::sync::Arc::new(Mutex::new(held));
    submit_to(
        Lane::BigCompute,
        Box::new({
            let held = std::sync::Arc::clone(&held);
            move || {
                let _ = held.lock().recv_timeout(std::time::Duration::from_secs(10));
            }
        }),
    );
    let (tx, rx) = std::sync::mpsc::channel();
    submit_to(
        Lane::BigCompute,
        Box::new(move || tx.send(()).expect("test receiver")),
    );
    let ran = rx.recv_timeout(std::time::Duration::from_secs(5));
    let _ = release.send(());
    ran.expect("second BigCompute job should run while first BigCompute worker is blocked");
}

/// A link whose parts exist runs while every worker of the fast lane is inside an import: it
/// has its own lane (w208: 33 such links waited 13 ms median and 176 ms worst behind imports).
#[test]
fn a_link_runs_while_every_fast_worker_is_busy() {
    let _serial = crate::test_serial::lock();
    assert!(link_lane(), "VICTORY_LINK_LANE is on by default");
    let (release, gate) = std::sync::mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let (started_tx, started) = std::sync::mpsc::channel();
    let workers = Lane::FastGraphics.workers();
    for _ in 0..workers {
        let (gate, started_tx) = (Arc::clone(&gate), started_tx.clone());
        submit_to(
            Lane::FastGraphics,
            Box::new(move || {
                let _ = started_tx.send(());
                let _ = gate.lock().recv();
            }),
        );
    }
    for _ in 0..workers {
        started.recv_timeout(std::time::Duration::from_secs(5)).expect("every fast worker is in an import");
    }
    let (tx, rx) = std::sync::mpsc::channel();
    submit_link(Box::new(move || tx.send(()).expect("test receiver")));
    let ran = rx.recv_timeout(std::time::Duration::from_secs(5));
    for _ in 0..workers {
        let _ = release.send(());
    }
    ran.expect("the link lane runs it while the fast lane is busy");
    assert_eq!(Lane::Link.name(), "pipeline-link");
    assert!(is_foreground(Lane::Link), "a waiting bind counts the link lane as busy work");
}

#[test]
fn link_lane_scales_with_cores() {
    assert_eq!(Lane::Link.workers_for(28, Some(20_000), true), 4);
    assert_eq!(Lane::Link.workers_for(28, Some(20_000), false), 2);
    assert_eq!(Lane::Link.workers_for(4, Some(20_000), true), 2);
    assert_eq!(Lane::Link.workers_for(28, Some(8_000), true), 2);
}

/// Cheap (store-hit) builds queued on a lane whose workers are all busy are taken by the idle
/// workers of other lanes (`lane_borrow`), woken by the push that made the backlog.
#[test]
fn a_backed_up_lane_gets_its_cheap_jobs_taken_by_other_lanes() {
    let _serial = crate::test_serial::lock();
    // The borrowers' lanes are started (a lane's workers start with its first job).
    let (up_tx, up) = std::sync::mpsc::channel();
    for lane in [Lane::FastGraphics, Lane::Lighting] {
        let up_tx = up_tx.clone();
        submit_to(lane, Box::new(move || up_tx.send(()).expect("test receiver")));
        up.recv_timeout(std::time::Duration::from_secs(5)).expect("the lane started");
    }
    let (release, gate) = std::sync::mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let (started_tx, started) = std::sync::mpsc::channel();
    let workers = Lane::Graphics.workers();
    for _ in 0..workers {
        let (gate, started_tx) = (Arc::clone(&gate), started_tx.clone());
        submit_to(
            Lane::Graphics,
            Box::new(move || {
                let _ = started_tx.send(());
                let _ = gate.lock().recv();
            }),
        );
    }
    for _ in 0..workers {
        started.recv_timeout(std::time::Duration::from_secs(5)).expect("every graphics worker is busy");
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let jobs = super::super::lane_borrow::backlog_threshold() + 2;
    for n in 0..jobs {
        let tx = tx.clone();
        submit_graphics(
            Lane::Graphics,
            1_000 + n,
            Arc::new(AtomicU64::new(0)),
            true,
            Box::new(move || tx.send(n).expect("test receiver")),
        );
    }
    let mut ran = Vec::new();
    while ran.len() < jobs {
        match rx.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(n) => ran.push(n),
            Err(_) => break,
        }
    }
    for _ in 0..workers {
        let _ = release.send(());
    }
    assert_eq!(ran.len(), jobs, "the busy lane's cheap jobs ran on other lanes' workers: {ran:?}");
}

#[test]
fn note_frame_ms_tracks_rolling_p99_and_warm_lane_executes() {
    let _serial = crate::test_serial::lock();
    for _ in 0..8 {
        note_frame_ms(8.0);
    }
    assert!(frame_p99_ms() <= 16.6);
    assert!(!p99_exceeds_budget());

    let (tx, rx) = std::sync::mpsc::channel();
    submit_to(Lane::Warm, Box::new(move || tx.send(()).expect("warm ran")));
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("Lane::Warm runs when foreground and p99 budget are clear");
}

#[test]
fn graphics_lane_routing_splits_fast_medium_and_giant_spirv() {
    let _serial = crate::test_serial::lock();
    // The base counts (`workers()` scales four lanes with the cores, `async_workers::scaled`).
    assert_eq!(Lane::FastGraphics.default_workers(), 3);
    assert_eq!(Lane::Lighting.default_workers(), 2);
    assert_eq!(Lane::Graphics.default_workers(), 3);
    assert_eq!(Lane::GiantGraphics.default_workers(), 2);
    let fg_workers = Lane::FastGraphics.default_workers()
        + Lane::Lighting.default_workers()
        + Lane::Graphics.default_workers()
        + Lane::GiantGraphics.default_workers()
        + Lane::Compute.default_workers()
        + Lane::BigCompute.default_workers()
        + Lane::GiantCompute.default_workers()
        + Lane::Link.default_workers();
    assert!(fg_workers <= COMPILE_WORKER_CAP, "fg_workers={fg_workers} > {COMPILE_WORKER_CAP}");
    let sec = GraphicsClass::Secondary;
    let gb = GraphicsClass::GBuffer;
    assert_eq!(graphics_lane_for_spirv(0, true, gb), Lane::FastGraphics);
    assert_eq!(graphics_lane_for_spirv(FAST_GRAPHICS_SPIRV - 1, true, gb), Lane::FastGraphics);
    assert_eq!(graphics_lane_for_spirv(FAST_GRAPHICS_SPIRV, true, gb), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_GRAPHICS_SPIRV - 1, true, gb), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_GRAPHICS_SPIRV, true, gb), Lane::GiantGraphics);
    // Both mesh and non-mesh non-lighting stay on Graphics up to BIG_GRAPHICS_LOCK_SPIRV (512 KiB)
    // so 128..512 KiB GBuffer mesh shaders never stall behind >512 KiB compiles
    // serialized on big_graphics_compile_lock().
    assert_eq!(graphics_lane_for_spirv(192 * 1024, false, sec), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(500 * 1024, false, sec), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_NON_MESH_GRAPHICS_SPIRV - 1, false, sec), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_NON_MESH_GRAPHICS_SPIRV, false, sec), Lane::GiantGraphics);
    assert_eq!(graphics_lane_for_spirv(620 * 1024, false, sec), Lane::GiantGraphics);
    assert_eq!(graphics_lane_for_spirv(300 * 1024, true, gb), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(620 * 1024, true, gb), Lane::GiantGraphics);

    assert_eq!(graphics_next_tier(Lane::FastGraphics, 32 * 1024, false, sec), None);
    assert_eq!(graphics_next_tier(Lane::FastGraphics, 192 * 1024, false, sec), Some(Lane::Graphics));
    assert_eq!(graphics_next_tier(Lane::FastGraphics, 500 * 1024, false, sec), Some(Lane::Graphics));
    assert_eq!(
        graphics_next_tier(Lane::FastGraphics, GIANT_NON_MESH_GRAPHICS_SPIRV, false, sec),
        Some(Lane::GiantGraphics)
    );
    assert_eq!(graphics_next_tier(Lane::Graphics, 500 * 1024, false, sec), None);
    assert_eq!(graphics_next_tier(Lane::Graphics, 620 * 1024, false, sec), Some(Lane::GiantGraphics));
    // Never let any >= BIG_GRAPHICS_LOCK_SPIRV non-lighting shader sit on Lane::Graphics.
    assert_eq!(BIG_GRAPHICS_LOCK_SPIRV, 512 * 1024);
    assert_eq!(GIANT_GRAPHICS_SPIRV, BIG_GRAPHICS_LOCK_SPIRV);
    assert_eq!(GIANT_NON_MESH_GRAPHICS_SPIRV, BIG_GRAPHICS_LOCK_SPIRV);
    assert_eq!(graphics_next_tier(Lane::Graphics, GIANT_GRAPHICS_SPIRV, true, gb), Some(Lane::GiantGraphics));
    assert_eq!(graphics_next_tier(Lane::GiantGraphics, 512 * 1024, true, gb), None);

    // Verify GiantGraphics runs multiple jobs concurrently and never blocks FastGraphics/Graphics.
    let (release, held) = std::sync::mpsc::channel::<()>();
    let held = std::sync::Arc::new(Mutex::new(held));
    for _ in 0..Lane::GiantGraphics.workers() - 1 {
        let held = std::sync::Arc::clone(&held);
        submit_to(Lane::GiantGraphics, Box::new(move || {
            let _ = held.lock().recv_timeout(std::time::Duration::from_secs(10));
        }));
    }
    let (tx, rx) = std::sync::mpsc::channel();
    submit_to(Lane::GiantGraphics, Box::new({ let tx = tx.clone(); move || { let _ = tx.send("giant"); } }));
    submit_to(Lane::FastGraphics, Box::new({ let tx = tx.clone(); move || { let _ = tx.send("fast"); } }));
    submit_to(Lane::Graphics, Box::new(move || { let _ = tx.send("med"); }));
    let mut got = [
        rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker ran"),
        rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker ran"),
        rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker ran"),
    ];
    for _ in 0..Lane::GiantGraphics.workers() - 1 {
        let _ = release.send(());
    }
    got.sort_unstable();
    assert_eq!(got, ["fast", "giant", "med"]);
}

#[test]
fn final_composite_keeps_priority_after_translation() {
    for pass in ["PS_CompositeNMBNoise", "PS_CompositeNoise", "PS_CalculateExposure", "PS_ResetExposure"] {
        let class = classify_world_graphics(pass);
        assert_eq!(class, GraphicsClass::Lighting(0));
        assert_eq!(graphics_next_tier(Lane::FastGraphics, 168_472, false, class), Some(Lane::Lighting));
    }
}

#[test]
fn critical_world_graphics_sort_by_size_ordered_tiers() {
    let _serial = crate::test_serial::lock();
    for lighting in [
        "VS_TiledLighting",
        "TL_PS_PBR_MATERIAL_STANDARD",
        "TL_PS_PBR_MATERIAL_HAIR",
        "TL_PS_NoDir_PBR_MATERIAL_TERRAIN",
        "TL_PS_Deferred_Custom",
        "PS_TAA2_Resolve",
        "ps_sky_paraboloid_reflection",
        "PSPointLight",
        "PSSpotLight",
        "PSCapsuleLight",
        "PSQuadLight",
        "PS_SSSResolve",
    ] {
        let class = classify_world_graphics(lighting);
        assert!(is_critical_world_graphics(lighting), "{lighting}");
        assert!(class.is_lighting(), "{lighting}");
        assert!(graphics_priority(class, 600 * 1024) < TIER1_GBUFFER_OFFSET);
    }
    // Sub-tier ordering inside Lighting: sunlit+shadowed standard/sky/TAA2 (0) < other dir PBR (1) < other NoDir (2).
    assert_eq!(classify_world_graphics("TL_PS_PBR_MATERIAL_STANDARD"), GraphicsClass::Lighting(0));
    assert_eq!(
        classify_world_graphics("TL_PS_NoDir_PBR_MATERIAL_STANDARD"),
        GraphicsClass::Lighting(0)
    );
    assert_eq!(classify_world_graphics("TL_PS_PBR_MATERIAL_HAIR"), GraphicsClass::Lighting(1));
    assert_eq!(
        classify_world_graphics("TL_PS_NoDir_PBR_MATERIAL_TERRAIN"),
        GraphicsClass::Lighting(2)
    );
    assert!(
        graphics_priority(classify_world_graphics("TL_PS_PBR_MATERIAL_STANDARD"), 650 * 1024)
            < graphics_priority(classify_world_graphics("TL_PS_PBR_MATERIAL_HAIR"), 650 * 1024)
    );
    assert!(
        graphics_priority(classify_world_graphics("TL_PS_NoDir_PBR_MATERIAL_STANDARD"), 608 * 1024)
            < graphics_priority(classify_world_graphics("TL_PS_PBR_MATERIAL_HAIR"), 650 * 1024)
    );
    assert!(
        graphics_priority(classify_world_graphics("TL_PS_PBR_MATERIAL_HAIR"), 650 * 1024)
            < graphics_priority(classify_world_graphics("TL_PS_NoDir_PBR_MATERIAL_TERRAIN"), 600 * 1024)
    );
    for gbuffer in ["PS_DeferredTextured", "MS_VS_TransformD"] {
        assert!(is_critical_world_graphics(gbuffer), "{gbuffer}");
        assert_eq!(classify_world_graphics(gbuffer), GraphicsClass::GBuffer, "{gbuffer}");
        assert!(
            (TIER1_GBUFFER_OFFSET..TIER2_MONSTER_OFFSET)
                .contains(&graphics_priority(GraphicsClass::GBuffer, 300 * 1024))
        );
        assert!(
            (TIER2_MONSTER_OFFSET..TIER3_SECONDARY_OFFSET)
                .contains(&graphics_priority(GraphicsClass::GBuffer, 1_100 * 1024))
        );
    }
    for secondary in ["ptfx_VS", "PS_DecalWeathering", "VS_ShadowDepth", "PS_ParticleSoft"] {
        assert!(!is_critical_world_graphics(secondary), "{secondary}");
        assert_eq!(classify_world_graphics(secondary), GraphicsClass::Secondary, "{secondary}");
        assert!(graphics_priority(GraphicsClass::Secondary, 64 * 1024) >= TIER3_SECONDARY_OFFSET);
    }
    // Tier 0 (lighting sub-tiers) < Tier 1 (<768 KiB GBuffer) < Tier 2 (>=768 KiB monster) < Tier 3 (secondary).
    let mut q = Queue::default();
    let order = std::sync::Arc::new(Mutex::new(Vec::new()));
    let push = |q: &mut Queue, class: GraphicsClass, bytes: usize, tag: &'static str| {
        let o = std::sync::Arc::clone(&order);
        q.push(graphics_priority(class, bytes), None, Box::new(move || o.lock().push(tag)));
    };
    push(&mut q, GraphicsClass::Secondary, 64 * 1024, "particle");
    push(&mut q, GraphicsClass::GBuffer, 1_100 * 1024, "monster-gbuffer");
    push(&mut q, GraphicsClass::GBuffer, 300 * 1024, "fast-gbuffer");
    push(&mut q, GraphicsClass::Lighting(2), 600 * 1024, "nodir-lighting");
    push(&mut q, GraphicsClass::Lighting(1), 650 * 1024, "dir-other-lighting");
    push(&mut q, GraphicsClass::Lighting(0), 650 * 1024, "sunlit-standard");
    while let Some(job) = q.pop() {
        job();
    }
    assert_eq!(
        *order.lock(),
        vec![
            "sunlit-standard",
            "dir-other-lighting",
            "nodir-lighting",
            "fast-gbuffer",
            "monster-gbuffer",
            "particle",
        ]
    );
}

#[test]
fn background_lane_defers_while_foreground_is_busy() {
    let _serial = crate::test_serial::lock();
    let (fg_started_tx, fg_started_rx) = std::sync::mpsc::channel();
    let (fg_release_tx, fg_release_rx) = std::sync::mpsc::channel::<()>();
    submit_to(
        Lane::Compute,
        Box::new(move || {
            let _ = fg_started_tx.send(());
            let _ = fg_release_rx.recv_timeout(std::time::Duration::from_secs(5));
        }),
    );
    fg_started_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("foreground job started");
    assert!(foreground_busy());
    assert!(background_should_wait(false));
    assert!(background_should_wait(true));

    let (bg_tx, bg_rx) = std::sync::mpsc::channel();
    submit_to(Lane::Background, Box::new(move || { let _ = bg_tx.send(()); }));
    assert!(
        bg_rx.recv_timeout(std::time::Duration::from_millis(80)).is_err(),
        "Lane::Background must not start while a foreground lane is busy"
    );

    let _ = fg_release_tx.send(());
    bg_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("Lane::Background runs once foreground drains");
}

#[test]
fn giant_compute_pending_reflects_live_queue_depth() {
    let _serial = crate::test_serial::lock();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Arc::new(Mutex::new(release_rx));
    let workers = Lane::GiantCompute.workers();
    for _ in 0..workers {
        let tx = started_tx.clone();
        let rx = std::sync::Arc::clone(&release_rx);
        submit_to(Lane::GiantCompute, Box::new(move || {
            let _ = tx.send(());
            let _ = rx.lock().recv_timeout(std::time::Duration::from_secs(5));
        }));
    }
    for _ in 0..workers {
        started_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker started");
    }
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    submit_to(Lane::GiantCompute, Box::new(move || {
        let _ = done_tx.send(());
    }));
    assert!(pending(Lane::GiantCompute) >= 1, "queued job must show in live pending()");
    for _ in 0..workers {
        let _ = release_tx.send(());
    }
    done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("queued job drained");
    assert_eq!(pending(Lane::GiantCompute), 0, "pending() must drop back to 0 once drained");
}

#[test]
fn tiled_lighting_bypasses_giant_graphics_and_big_graphics_compile_lock() {
    let _serial = crate::test_serial::lock();
    let tl_class = classify_world_graphics("TL_PS_PBR_MATERIAL_STANDARD");
    assert_eq!(tl_class, GraphicsClass::Lighting(0));
    let tl_bytes = 650 * 1024;
    assert_eq!(graphics_lane_for_spirv(tl_bytes, false, tl_class), Lane::Lighting);
    assert_ne!(graphics_lane_for_spirv(tl_bytes, false, tl_class), Lane::GiantGraphics);
    assert_eq!(
        graphics_next_tier(Lane::FastGraphics, tl_bytes, false, tl_class),
        Some(Lane::Lighting)
    );
    assert_eq!(graphics_next_tier(Lane::Lighting, tl_bytes, false, tl_class), None);

    let monster_class = classify_world_graphics("MSNC_VS_TransformSkinD");
    assert!(!monster_class.is_lighting());
    let monster_bytes = 1_270 * 1024;
    assert_eq!(graphics_lane_for_spirv(monster_bytes, true, monster_class), Lane::GiantGraphics);

    // Saturate GiantGraphics with a 1.24 MiB MSNC_VS_TransformSkinD holding big_graphics_compile_lock().
    let (locked_tx, locked_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Arc::new(Mutex::new(release_rx));
    for i in 0..Lane::GiantGraphics.workers() {
        let locked_tx = locked_tx.clone();
        let release_rx = std::sync::Arc::clone(&release_rx);
        submit_to(
            Lane::GiantGraphics,
            Box::new(move || {
                let _guard = if i == 0 {
                    let g = graphics_compile_lock(monster_class, monster_bytes);
                    assert!(g.is_some(), "1.24 MiB mesh monster must take big_graphics_compile_lock");
                    let _ = locked_tx.send(());
                    g
                } else {
                    None
                };
                let _ = release_rx.lock().recv_timeout(std::time::Duration::from_secs(10));
            }),
        );
    }
    locked_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("GiantGraphics monster acquired big_graphics_compile_lock");

    // Two ~650 KiB TL_PS_PBR_MATERIAL_STANDARD compiles on Lane::Lighting must
    // both finish immediately without blocking on big_graphics_compile_lock()
    // or GiantGraphics, and even a >1 MiB lighting shader must not block on it.
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    for tag in ["tl-1", "tl-2"] {
        let done_tx = done_tx.clone();
        submit_to(
            Lane::Lighting,
            Box::new(move || {
                let guard = graphics_compile_lock(tl_class, tl_bytes);
                assert!(guard.is_none(), "650 KiB TL_PS_* should not take any compile lock");
                let _ = done_tx.send(tag);
            }),
        );
    }
    let mut got = [
        done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("TL_PS_* #1 should not block on MSNC_VS_TransformSkinD"),
        done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("TL_PS_* #2 should not block on MSNC_VS_TransformSkinD"),
    ];
    got.sort_unstable();
    assert_eq!(got, ["tl-1", "tl-2"]);

    let (big_tl_tx, big_tl_rx) = std::sync::mpsc::channel();
    submit_to(
        Lane::Lighting,
        Box::new(move || {
            let _guard = graphics_compile_lock(tl_class, 1_100 * 1024);
            assert!(_guard.is_some(), ">1 MiB lighting uses big_lighting_compile_lock");
            let _ = big_tl_tx.send(());
        }),
    );
    big_tl_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect(">1 MiB lighting must use big_lighting_compile_lock, not big_graphics_compile_lock");

    for _ in 0..Lane::GiantGraphics.workers() {
        let _ = release_tx.send(());
    }
}

/// Compute workers pop nothing while a hold is up, graphics workers do, and
/// the queued compute job runs once the hold is dropped.
#[test]
fn a_compute_hold_keeps_the_compute_lanes_from_popping() {
    let _serial = crate::test_serial::lock();
    let hold = hold_compute();
    let (tx, rx) = std::sync::mpsc::channel();
    let tx2 = tx.clone();
    submit_to(Lane::Compute, Box::new(move || tx.send("compute").expect("receiver")));
    submit(Box::new(move || tx2.send("graphics").expect("receiver")));
    let wait = std::time::Duration::from_secs(10);
    assert_eq!(rx.recv_timeout(wait).expect("graphics runs"), "graphics");
    assert!(
        rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(),
        "a held compute lane ran a job"
    );
    drop(hold);
    assert_eq!(rx.recv_timeout(wait).expect("compute runs after"), "compute");
}

/// With every giant permit taken, `GiantCompute` workers pass over the jobs
/// that need one (they used to pop them and sit in `giant_permit::acquire`, all
/// four of them) and a 0.5-1 MiB job queued behind them still runs.
#[test]
fn giant_permit_jobs_never_hold_a_worker_a_smaller_job_could_use() {
    use super::super::giant_permit;
    let _serial = crate::test_serial::lock();
    if !giant_permit::pop_reserving() {
        return;
    }
    giant_permit::set_max_parallel(1);
    // The only permit, held as a running 30-minute giant would.
    let Some(running) = giant_permit::try_acquire() else {
        giant_permit::set_max_parallel(0);
        return;
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let wanted = Arc::new(AtomicU64::new(1));
    let giants = Lane::GiantCompute.workers() + 2;
    for n in 0..giants {
        let tx = tx.clone();
        let job = Box::new(move || {
            let _permit = giant_permit::acquire();
            let _ = tx.send("giant");
        });
        submit_permit_job(Lane::GiantCompute, 1_500_000 + n, Arc::clone(&wanted), true, job);
    }
    let mid = Box::new(move || {
        let _ = tx.send("mid");
    });
    submit_permit_job(Lane::GiantCompute, 3_000_000, Arc::clone(&wanted), false, mid);
    let first = rx.recv_timeout(std::time::Duration::from_secs(5));
    drop(running);
    assert_eq!(first, Ok("mid"), "the smaller job ran while every permit was taken");
    for _ in 0..giants {
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(10)), Ok("giant"));
    }
    giant_permit::set_max_parallel(0);
}
