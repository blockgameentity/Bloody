use super::*;

#[test]
fn a_panicking_job_does_not_stop_the_worker() {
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
fn big_compute_has_two_concurrent_workers() {
    assert_eq!(Lane::BigCompute.workers(), 2);
    assert_eq!(Lane::GiantCompute.workers(), 2);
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

#[test]
fn note_frame_ms_tracks_rolling_p99_and_warm_lane_executes() {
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
    assert_eq!(Lane::FastGraphics.workers(), 4);
    assert_eq!(Lane::Graphics.workers(), 3);
    assert_eq!(Lane::GiantGraphics.workers(), 4);
    assert_eq!(graphics_lane_for_spirv(0, true), Lane::FastGraphics);
    assert_eq!(graphics_lane_for_spirv(FAST_GRAPHICS_SPIRV - 1, true), Lane::FastGraphics);
    assert_eq!(graphics_lane_for_spirv(FAST_GRAPHICS_SPIRV, true), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_GRAPHICS_SPIRV - 1, true), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_GRAPHICS_SPIRV, true), Lane::GiantGraphics);
    // Non-mesh VS+PS stay on Graphics up to BIG_GRAPHICS_LOCK_SPIRV (512 KiB) so
    // Lane::Graphics never serializes on big_graphics_compile_lock(); 620 KiB lighting
    // routes to GiantGraphics (where priority 0 puts it ahead of mesh variants).
    assert_eq!(graphics_lane_for_spirv(192 * 1024, false), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(500 * 1024, false), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_NON_MESH_GRAPHICS_SPIRV - 1, false), Lane::Graphics);
    assert_eq!(graphics_lane_for_spirv(GIANT_NON_MESH_GRAPHICS_SPIRV, false), Lane::GiantGraphics);
    assert_eq!(graphics_lane_for_spirv(620 * 1024, false), Lane::GiantGraphics);
    // Mesh pipelines at 300 KiB still go to GiantGraphics.
    assert_eq!(graphics_lane_for_spirv(300 * 1024, true), Lane::GiantGraphics);

    assert_eq!(graphics_next_tier(Lane::FastGraphics, 32 * 1024, false), None);
    assert_eq!(graphics_next_tier(Lane::FastGraphics, 192 * 1024, false), Some(Lane::Graphics));
    assert_eq!(graphics_next_tier(Lane::FastGraphics, 500 * 1024, false), Some(Lane::Graphics));
    assert_eq!(
        graphics_next_tier(Lane::FastGraphics, GIANT_NON_MESH_GRAPHICS_SPIRV, false),
        Some(Lane::GiantGraphics)
    );
    assert_eq!(graphics_next_tier(Lane::Graphics, 500 * 1024, false), None);
    assert_eq!(graphics_next_tier(Lane::Graphics, 620 * 1024, false), Some(Lane::GiantGraphics));
    // Never let any >= BIG_GRAPHICS_LOCK_SPIRV shader sit on Lane::Graphics.
    assert_eq!(BIG_GRAPHICS_LOCK_SPIRV, 512 * 1024);
    assert_eq!(GIANT_NON_MESH_GRAPHICS_SPIRV, BIG_GRAPHICS_LOCK_SPIRV);
    assert_eq!(graphics_next_tier(Lane::Graphics, GIANT_GRAPHICS_SPIRV, true), Some(Lane::GiantGraphics));
    assert_eq!(graphics_next_tier(Lane::GiantGraphics, 512 * 1024, true), None);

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
fn critical_world_graphics_get_priority_zero_ahead_of_secondary_passes() {
    for critical in [
        "VS_TiledLighting",
        "TL_PS_PBR_MATERIAL_STANDARD",
        "PS_DeferredTextured",
        "MS_VS_TransformD",
        "PS_TAA2_Resolve",
        "ps_sky_paraboloid_reflection",
    ] {
        assert!(is_critical_world_graphics(critical), "{critical}");
        assert_eq!(graphics_priority(is_critical_world_graphics(critical), 420 * 1024), 0, "{critical}");
    }
    for secondary in ["ptfx_VS", "PS_DecalWeathering", "VS_ShadowDepth", "PS_ParticleSoft"] {
        assert!(!is_critical_world_graphics(secondary), "{secondary}");
        assert!(graphics_priority(is_critical_world_graphics(secondary), 64 * 1024) > 0, "{secondary}");
    }
    // Critical 420 KiB lighting sorts ahead of a smaller 64 KiB particle job.
    let mut q = Queue::default();
    let order = std::sync::Arc::new(Mutex::new(Vec::new()));
    let o1 = std::sync::Arc::clone(&order);
    q.push(
        graphics_priority(is_critical_world_graphics("ptfx_VS"), 64 * 1024),
        None,
        Box::new(move || o1.lock().push("particle")),
    );
    let o2 = std::sync::Arc::clone(&order);
    q.push(
        graphics_priority(
            ["VS_TiledLighting", "TL_PS_PBR_MATERIAL_STANDARD"]
                .iter()
                .any(|n| is_critical_world_graphics(n)),
            420 * 1024,
        ),
        None,
        Box::new(move || o2.lock().push("lighting")),
    );
    while let Some(job) = q.pop() {
        job();
    }
    assert_eq!(*order.lock(), vec!["lighting", "particle"]);
}

#[test]
fn giant_compute_pending_reflects_live_queue_depth() {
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
