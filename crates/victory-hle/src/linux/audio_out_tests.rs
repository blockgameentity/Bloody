use super::*;
use crate::linux::audio_config::{AudioConfig, SourceStats};

fn test_cb() -> CallbackState {
    CallbackState {
        producers: Vec::new(),
        mix_buf: Vec::new(),
        temp_buf: Vec::new(),
        dump: None,
        limiter: audio_mix::SoftLimiter::new(),
        sample_rate: DEFAULT_RATE,
        layout: Layout::Stereo,
    }
}

fn test_producer(
    cons: ringbuf::HeapCons<f32>,
    cap: usize,
    period: usize,
    target: usize,
    event: Arc<AtomicUsize>,
    running: Arc<AtomicBool>,
) -> ActiveProducer {
    ActiveProducer {
        cons,
        capacity_samples: cap,
        period_samples: period,
        target_samples: Arc::new(AtomicUsize::new(target)),
        event,
        running,
        clear: Arc::new(AtomicBool::new(false)),
        dropped: Arc::new(AtomicBool::new(false)),
        last_frame: [0.0; 8],
        in_underrun: false,
        stats: Arc::new(SourceStats::default()),
    }
}

#[test]
fn mixer_sums_multiple_producers_and_respects_master_gain() {
    let mut cb = test_cb();
    let (mut p1, c1) = ringbuf::HeapRb::<f32>::new(64).split();
    let (mut p2, c2) = ringbuf::HeapRb::<f32>::new(64).split();
    for cons in [c1, c2] {
        cb.producers.push(test_producer(
            cons,
            64,
            8,
            16,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicBool::new(false)),
        ));
    }
    p1.push_slice(&[0.2, -0.4, 0.3, 0.1]);
    p2.push_slice(&[0.5, 0.1, -0.1, 0.4]);
    set_master_gain(0.5);
    let out = cb.mix_into(2);
    set_master_gain(1.0);
    assert!((out[0] - 0.35).abs() < 1e-6);
    assert!((out[1] - (-0.15)).abs() < 1e-6);
    assert!((out[2] - 0.10).abs() < 1e-6);
    assert!((out[3] - 0.25).abs() < 1e-6);
}

#[test]
fn stereo_downmix_gains_preserve_positions() {
    assert_eq!(stereo_gains(0x1, 2), (1.0, 0.0));
    assert_eq!(stereo_gains(0x2, 2), (0.0, 1.0));
    assert_eq!(stereo_gains(0x8, 2).0, 0.5);
}

#[test]
fn device_callback_signals_period_event_when_free_space_crosses_threshold() {
    use crate::linux::w32_synch;
    let ev = w32_synch::CreateEventW(std::ptr::null_mut(), 0, 0, std::ptr::null());
    assert_ne!(ev, 0);
    let (mut prod, cons) = ringbuf::HeapRb::<f32>::new(64).split();
    let event = Arc::new(AtomicUsize::new(ev));
    let running = Arc::new(AtomicBool::new(true));
    let mut cb = test_cb();
    cb.producers
        .push(test_producer(cons, 64, 8, 20, event, running));
    // Fill past target (32 > 20): mixing 2 frames leaves 28 > 20, no signal yet.
    assert_eq!(prod.push_slice(&[0.25_f32; 32]), 32);
    cb.mix_into(2);
    assert_ne!(w32_synch::WaitForSingleObject(ev, 0), 0);
    // Drain down to 12 occupied (12 + 8 <= 20): event signaled!
    cb.mix_into(8);
    assert_eq!(w32_synch::WaitForSingleObject(ev, 0), 0);
    w32_synch::CloseHandle(ev);
}

#[test]
fn multi_producer_full_scale_mix_stays_soft_limited_without_clipping() {
    let mut cb = test_cb();
    let mut prods = Vec::new();
    for _ in 0..4 {
        let (p, c) = ringbuf::HeapRb::<f32>::new(512).split();
        prods.push(p);
        cb.producers.push(test_producer(
            c,
            512,
            16,
            64,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicBool::new(false)),
        ));
    }
    let mut wave = Vec::with_capacity(400);
    for f in 0..200 {
        let v = ((f as f32) * 0.05).sin() * 0.9;
        wave.push(v);
        wave.push(-v);
    }
    for p in &mut prods {
        p.push_slice(&wave);
    }
    let out = cb.mix_into(200);
    assert_eq!(out.len(), 400);
    let mut prev_l = 0.0f32;
    for (i, frame) in out.as_chunks::<2>().0.iter().enumerate() {
        assert!(frame[0].is_finite() && frame[1].is_finite());
        assert!(frame[0].abs() <= audio_mix::SAFETY_CEILING);
        assert!(frame[1].abs() <= audio_mix::SAFETY_CEILING);
        if i > 0 {
            let delta = (frame[0] - prev_l).abs();
            assert!(delta < 0.25, "step discontinuity at frame {i}: {delta}");
        }
        prev_l = frame[0];
    }
}

#[test]
fn underrun_fades_out_smoothly_without_step_discontinuity() {
    let mut cb = test_cb();
    let (mut prod, cons) = ringbuf::HeapRb::<f32>::new(256).split();
    cb.producers.push(test_producer(
        cons,
        256,
        16,
        64,
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    ));
    // Push 16 constant-level frames (+0.8, -0.8) and ask for 64 frames (48-frame underrun).
    prod.push_slice(&[0.8_f32; 32]);
    let out = cb.mix_into(64);
    // Boundary frame 15 -> 16 must step gently (~0.8/32 = 0.025), never jump 0.8 -> 0.0!
    let step = (out[15 * 2] - out[16 * 2]).abs();
    assert!(step < 0.08, "hard click at underrun boundary: step={step}");
    // Fade completes to 0 by frame 48.
    assert!(out[50 * 2].abs() < 1e-6);
}

#[test]
fn mute_and_volume_apply_through_apply_config() {
    let cfg = AudioConfig {
        volume_pct: 25,
        mute: true,
        mute_unfocused: true,
        ..AudioConfig::default()
    };
    assert!(apply_config(&cfg).is_none(), "no mixer yet: nothing reopened");
    assert!((master_gain() - 0.25).abs() < 1e-6);
    assert!(is_muted());
    set_window_focused(false);
    assert!(hardware_silenced());
    apply_config(&AudioConfig::default());
    assert!((master_gain() - 1.0).abs() < 1e-6);
    assert!(!is_muted());
    // Unfocused with mute-when-unfocused off still plays.
    set_window_focused(false);
    assert!(!hardware_silenced());
    set_window_focused(true);
}

#[test]
fn headphones_layout_crossfeeds_the_mix() {
    let mut cb = test_cb();
    let (mut p, c) = ringbuf::HeapRb::<f32>::new(64).split();
    cb.producers.push(test_producer(
        c,
        64,
        8,
        16,
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    ));
    p.push_slice(&[0.5, 0.0, 0.5, 0.0]);
    apply_config(&AudioConfig {
        layout: LayoutPref::Headphones,
        ..AudioConfig::default()
    });
    let out = cb.mix_into(2).to_vec();
    apply_config(&AudioConfig::default());
    assert!(out[1] > 0.05, "right ear gets bleed: {out:?}");
    assert!(out[0] < 0.5);
}

#[test]
fn drops_and_pushes_are_counted() {
    let mut h = open_producer("count-test", 48_000, 480, 4800);
    let stats = audio_config::source_stats("count-test");
    let n = h.push_interleaved(48_000, 2, &[0.1; 2 * 480]);
    assert!(n > 0);
    assert_eq!(stats.pushed.load(Ordering::Relaxed), n as u64);
    // Overfill the ring: the excess is counted as dropped.
    for _ in 0..40 {
        h.push_interleaved(48_000, 2, &[0.1; 2 * 480]);
    }
    assert!(stats.dropped.load(Ordering::Relaxed) > 0);
}
