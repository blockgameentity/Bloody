//! What recording a list costs on our side of the driver (`device::mock` in its quiet mode: every `vkCmd*` is an
//! empty call), alone and with other threads recording at the same time. By hand, on one binary a side:
//! `cargo nextest run --release -p victory-vulkan --lib record_bench --run-ignored all --no-capture`.
//! `RECORD_PROFILE=<file>` writes sampled instruction addresses (CPU clock) for `addr2line`.

use std::sync::Barrier as Meet;

use super::Ring;
use super::shapes::{Shape, shapes};
use crate::device::mock;
use crate::stream::Stream;
use crate::target_layout::{LayoutMap, with_local_layouts};

/// This thread's CPU time: a wall clock would time the other programs of a busy machine.
fn cpu_ns() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is ours.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

/// Nanoseconds a command, the best of `rounds` runs, of `threads` threads recording their own copy.
fn time(shape: &Shape, threads: usize, rounds: usize) -> f64 {
    let meet = Meet::new(threads);
    let each: Vec<f64> = std::thread::scope(|s| {
        let all: Vec<_> = (0..threads)
            .map(|_| {
                let meet = &meet;
                s.spawn(move || {
                    mock::quiet(true);
                    let stream = [Stream::from_commands((shape.make)())];
                    let mut ring = Ring::new(mock::device(), 1).unwrap();
                    let n = stream[0].len();
                    let repeat = (20_000 / n).max(1);
                    let mut best = f64::MAX;
                    for _ in 0..rounds {
                        meet.wait();
                        let at = cpu_ns();
                        for _ in 0..repeat {
                            ring.record_in_place(&mut [()], &[n], &|_, (), c| {
                                with_local_layouts(LayoutMap::default(), || stream[0].record_with(c, None)).0
                            })
                            .unwrap();
                        }
                        best = best.min((cpu_ns() - at) as f64 / (repeat * n) as f64);
                    }
                    best
                })
            })
            .collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    each.iter().sum::<f64>() / threads as f64
}

#[test]
#[ignore = "a timing, by hand"]
fn the_cost_of_a_recorded_command() {
    super::shapes::register();
    let sampled = std::env::var_os("RECORD_PROFILE");
    let threads: Vec<usize> = std::env::var("RECORD_THREADS")
        .map_or(vec![1, 4], |v| v.split(',').filter_map(|n| n.parse().ok()).collect());
    if sampled.is_some() {
        profile::start();
    }
    println!(
        "RECORD lean={} slim_v2={}",
        crate::record_lean::enabled(),
        super::record_slim_v2::enabled()
    );
    let only = std::env::var("RECORD_SHAPE").unwrap_or_default();
    for shape in shapes().into_iter().filter(|s| s.name.contains(&only)) {
        let n = (shape.make)().len();
        let ns: Vec<String> = threads.iter().map(|&t| format!("{t} threads {:.1}", time(&shape, t, 40))).collect();
        println!("RECORD {:<14} {n:>5} commands, ns a command: {}", shape.name, ns.join(", "));
    }
    if let Some(file) = sampled {
        profile::write(file.as_ref());
    }
}

/// A `SIGPROF` sampler: the interrupted instruction of whichever thread runs.
mod profile {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    const MAX: usize = 1 << 16;
    static AT: [AtomicU64; MAX] = [const { AtomicU64::new(0) }; MAX];
    static N: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn sample(_: libc::c_int, _: *mut libc::siginfo_t, context: *mut libc::c_void) {
        // SAFETY: the kernel's own context of this signal.
        let rip = unsafe { (*context.cast::<libc::ucontext_t>()).uc_mcontext.gregs[libc::REG_RIP as usize] };
        if let Some(slot) = AT.get(N.fetch_add(1, Relaxed)) {
            slot.store(rip as u64, Relaxed);
        }
    }

    pub(super) fn start() {
        // SAFETY: the handler only touches atomics.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = sample as extern "C" fn(_, _, _) as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
            libc::sigaction(libc::SIGPROF, &action, std::ptr::null_mut());
            let every = libc::timeval { tv_sec: 0, tv_usec: 1000 };
            libc::setitimer(libc::ITIMER_PROF, &libc::itimerval { it_interval: every, it_value: every }, std::ptr::null_mut());
        }
    }

    pub(super) fn write(file: &std::path::Path) {
        // SAFETY: stops the timer above.
        unsafe { libc::setitimer(libc::ITIMER_PROF, &std::mem::zeroed(), std::ptr::null_mut()) };
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let exe = std::env::current_exe().unwrap();
        let exe = exe.to_str().unwrap();
        let base = maps.lines().find(|l| l.ends_with(exe)).and_then(|l| u64::from_str_radix(l.split('-').next()?, 16).ok()).unwrap();
        let n = N.load(Relaxed).min(MAX);
        let text: String = AT[..n].iter().map(|a| format!("{:#x}\n", a.load(Relaxed).wrapping_sub(base))).collect();
        std::fs::write(file, text).unwrap();
        println!("PROFILE {n} samples of {exe}");
    }
}
