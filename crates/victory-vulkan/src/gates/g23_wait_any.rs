//! G23: the fence-async worker's wait (`fence_async`, `Timeline::wait_any` / `signal_host`) on the card.
//!
//! One `vkWaitSemaphores` with `ANY` over two lane timelines and a private wake timeline: it must return
//! at once when one value is already reached, time out when none is, and be woken by a *host*
//! `vkSignalSemaphore` of the wake timeline from another thread (what a push does) or by the lane
//! itself. Prints the median and p99 of the wake latency (signal call to wait return), 2000 rounds each.
//!
//! `scripts/gpu env VICTORY_GATES=G23 cargo nextest run -p victory-vulkan g23_ --no-capture`
//! (verdict: the `GATE G23 ...` line).

use std::time::{Duration, Instant};

use ash::vk;

use super::{Gate, say};

fn timeline(device: &ash::Device) -> vk::Semaphore {
    let typed = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
    let info = vk::SemaphoreCreateInfo {
        p_next: std::ptr::from_ref(&typed).cast::<std::ffi::c_void>(),
        ..Default::default()
    };
    // SAFETY: a timeline semaphore on a live device; `typed` outlives the call.
    unsafe { device.create_semaphore(&info, None) }.expect("vkCreateSemaphore")
}

fn wait_any(device: &ash::Device, items: &[(vk::Semaphore, u64)], timeout: Duration) -> Result<(), vk::Result> {
    let sems: Vec<_> = items.iter().map(|i| i.0).collect();
    let vals: Vec<_> = items.iter().map(|i| i.1).collect();
    let info = vk::SemaphoreWaitInfo::default().flags(vk::SemaphoreWaitFlags::ANY).semaphores(&sems).values(&vals);
    // SAFETY: the info borrows two vectors that outlive the call.
    unsafe { device.wait_semaphores(&info, timeout.as_nanos() as u64) }
}

fn signal(device: &ash::Device, s: vk::Semaphore, value: u64) {
    let info = vk::SemaphoreSignalInfo::default().semaphore(s).value(value);
    // SAFETY: the semaphore is ours; the value rises.
    unsafe { device.signal_semaphore(&info) }.expect("vkSignalSemaphore");
}

#[test]
fn g23_wait_any_and_host_signal() {
    let Some(g) = Gate::open("G23", &[]) else {
        return;
    };
    let device = g.device.clone();
    let (gfx, comp, wake) = (timeline(&device), timeline(&device), timeline(&device));
    // Nothing reached: a timeout, not an error.
    let t = wait_any(&device, &[(gfx, 5), (comp, 5), (wake, 1)], Duration::from_millis(20));
    let timed_out = t == Err(vk::Result::TIMEOUT);
    // One already reached: returns at once.
    signal(&device, comp, 5);
    let began = Instant::now();
    let reached = wait_any(&device, &[(gfx, 9), (comp, 5), (wake, 1)], Duration::from_secs(1));
    let at_once = reached.is_ok() && began.elapsed() < Duration::from_millis(50);
    // Woken by a host signal from another thread, many times; then by the lane itself.
    let mut wake_us = Vec::new();
    let mut lane_us = Vec::new();
    for round in 1..=2000u64 {
        let (d2, sent) = (device.clone(), std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)));
        let sent2 = std::sync::Arc::clone(&sent);
        let base = Instant::now();
        let signaller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_micros(200));
            sent2.store(base.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::SeqCst);
            signal(&d2, wake, round);
        });
        let r = wait_any(&device, &[(gfx, u64::MAX / 2), (wake, round)], Duration::from_secs(1));
        let woke = base.elapsed().as_nanos() as u64;
        signaller.join().unwrap();
        assert!(r.is_ok(), "round {round}: {r:?}");
        wake_us.push(woke.saturating_sub(sent.load(std::sync::atomic::Ordering::SeqCst)) as f64 / 1000.0);
        // The lane itself moves (host-signalled stands in for a submission's signal).
        let (d3, sent3) = (device.clone(), std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)));
        let sent4 = std::sync::Arc::clone(&sent3);
        let base = Instant::now();
        let target = 100 + round;
        let s = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_micros(200));
            sent4.store(base.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::SeqCst);
            signal(&d3, gfx, target);
        });
        let r = wait_any(&device, &[(gfx, target), (wake, u64::MAX / 2)], Duration::from_secs(1));
        let woke = base.elapsed().as_nanos() as u64;
        s.join().unwrap();
        assert!(r.is_ok(), "round {round}: {r:?}");
        lane_us.push(woke.saturating_sub(sent3.load(std::sync::atomic::Ordering::SeqCst)) as f64 / 1000.0);
    }
    for v in [&mut wake_us, &mut lane_us] {
        v.sort_by(|a, b| a.total_cmp(b));
    }
    let q = |v: &Vec<f64>, p: usize| v[v.len() * p / 100];
    let ok = timed_out && at_once;
    say(
        "G23",
        if ok { "PASS" } else { "FAIL" },
        &format!(
            "timeout {timed_out}, already-reached returns at once {at_once}; host-signal wake p50 {:.1} us p99 {:.1} us; lane wake p50 {:.1} us p99 {:.1} us",
            q(&wake_us, 50),
            q(&wake_us, 99),
            q(&lane_us, 50),
            q(&lane_us, 99)
        ),
    );
    // SAFETY: nothing waits on them any more.
    unsafe {
        for s in [gfx, comp, wake] {
            device.destroy_semaphore(s, None);
        }
    }
    assert!(ok);
}
