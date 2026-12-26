//! This thread's scheduler accounting: CPU time actually run and the time spent runnable but not running. Read at the
//! begin and end of an exact span, a span's wall time then splits into *running* (CPU), *runnable* (waiting for a core:
//! the machine is loaded) and *blocked* (the rest: a lock, a futex, a syscall, and on a kernel with
//! `CONFIG_IRQ_TIME_ACCOUNTING` the interrupts taken meanwhile, TLB shootdowns among them).
//!
//! The run time comes from `CLOCK_THREAD_CPUTIME_ID`. `/proc/thread-self/schedstat` has it too, but as of the last
//! scheduler tick: on a running thread it lags by up to 1 ms, and until 2026-12-26 that lag was reported as "blocked" for
//! the stretch before a wait and as running time inside the wait. The runnable time is only in schedstat; it cannot
//! grow while the thread is on a core, so the file is read again only when the thread was off its core since the last read.

#[cfg(unix)]
use std::cell::RefCell;

/// One reading: the thread's cumulative run time and run-queue delay, in ns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sched {
    pub cpu_ns: u64,
    pub delay_ns: u64,
}

/// Wall less CPU time since the last read of the file that still counts as "never off the core". The base stays the
/// last read, so the delay is never short by more than this, however many readings lean on it.
#[cfg(target_os = "linux")]
const OFF_CORE_NS: u64 = 1_000;

#[cfg(unix)]
struct Source {
    /// `None` = this kernel has no schedstat (the spans carry no CPU split).
    file: Option<std::fs::File>,
    /// `(wall, cpu, delay)` at the last read of the file.
    #[cfg(target_os = "linux")]
    base: Option<(u64, u64, u64)>,
}

thread_local! {
    #[cfg(unix)]
    static SOURCE: RefCell<Option<Source>> = const { RefCell::new(None) };
}

#[cfg(target_os = "linux")]
fn clock(id: libc::clockid_t) -> Option<u64> {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out-pointer for the call.
    let ok = unsafe { libc::clock_gettime(id, &mut ts) } == 0;
    ok.then(|| ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64)
}

/// This thread's cumulative accounting, or `None` where the kernel does not keep it.
#[cfg(unix)]
pub fn thread_sched() -> Option<Sched> {
    SOURCE
        .try_with(|s| {
            // (Not entered twice: a fault handler's reading inside this one gives none.)
            let mut s = s.try_borrow_mut().ok()?;
            s.get_or_insert_with(|| Source {
                file: std::fs::File::open("/proc/thread-self/schedstat").ok(),
                #[cfg(target_os = "linux")]
                base: None,
            })
            .read()
        })
        .ok()
        .flatten()
}

#[cfg(unix)]
impl Source {
    fn stat(&self) -> Option<Sched> {
        use std::os::unix::fs::FileExt;
        let mut buf = [0u8; 96];
        let n = self.file.as_ref()?.read_at(&mut buf, 0).ok()?;
        parse(&buf[..n])
    }

    #[cfg(not(target_os = "linux"))]
    fn read(&mut self) -> Option<Sched> {
        self.stat()
    }

    #[cfg(target_os = "linux")]
    fn read(&mut self) -> Option<Sched> {
        self.file.as_ref()?;
        let cpu_ns = clock(libc::CLOCK_THREAD_CPUTIME_ID)?;
        let wall = clock(libc::CLOCK_MONOTONIC)?;
        if let Some((wall0, cpu0, delay_ns)) = self.base
            && (wall - wall0).saturating_sub(cpu_ns.saturating_sub(cpu0)) < OFF_CORE_NS
        {
            return Some(Sched { cpu_ns, delay_ns });
        }
        let delay_ns = self.stat()?.delay_ns;
        self.base = Some((wall, cpu_ns, delay_ns));
        Some(Sched { cpu_ns, delay_ns })
    }
}

#[cfg(not(unix))]
pub fn thread_sched() -> Option<Sched> {
    None
}

/// `"<cpu ns> <delay ns> <timeslices>\n"`.
pub fn parse(text: &[u8]) -> Option<Sched> {
    let text = std::str::from_utf8(text).ok()?;
    let mut it = text.split_ascii_whitespace();
    let cpu_ns = it.next()?.parse().ok()?;
    let delay_ns = it.next()?.parse().ok()?;
    Some(Sched { cpu_ns, delay_ns })
}

impl Sched {
    /// What ran between `self` (the earlier reading) and `later`.
    pub fn since(self, later: Sched) -> Sched {
        Sched { cpu_ns: later.cpu_ns.saturating_sub(self.cpu_ns), delay_ns: later.delay_ns.saturating_sub(self.delay_ns) }
    }
}

/// Busy work until this thread has *run* for `ms`. The tests assert on CPU time, and on a loaded machine a
/// spin of `ms` of wall time gets a fraction of that.
#[cfg(test)]
pub(crate) fn spin_cpu(ms: u64) {
    let wall = std::time::Instant::now();
    let start = thread_sched();
    loop {
        let ran = match (start, thread_sched()) {
            (Some(a), Some(b)) => a.since(b).cpu_ns,
            _ => wall.elapsed().as_nanos() as u64,
        };
        if ran >= ms * 1_000_000 {
            return;
        }
        assert!(wall.elapsed().as_secs() < 60, "no {ms} ms of CPU in a minute");
        for i in 0..1000u32 {
            std::hint::black_box(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedstat_text_parses_and_garbage_does_not() {
        assert_eq!(parse(b"123456 789 4\n"), Some(Sched { cpu_ns: 123_456, delay_ns: 789 }));
        assert_eq!(parse(b"abc"), None);
        assert_eq!(parse(b""), None);
    }

    /// A stretch much shorter than a scheduler tick reads as run, not as blocked.
    #[cfg(target_os = "linux")]
    #[test]
    fn short_work_is_seen_at_once() {
        if thread_sched().is_none() {
            return;
        }
        // The best of many: the machine may take the core away in some of them.
        let best = (0..200)
            .map(|_| {
                let (a, at) = (thread_sched().unwrap(), std::time::Instant::now());
                while at.elapsed().as_micros() < 100 {
                    std::hint::spin_loop();
                }
                a.since(thread_sched().unwrap()).cpu_ns
            })
            .filter(|ns| *ns < 150_000)
            .max();
        assert!(best.is_some_and(|ns| ns >= 90_000), "{best:?}");
    }

    /// The delay kept between two reads of the file is the file's.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_kept_delay_is_the_files_delay() {
        for i in 0..200 {
            let Some(now) = thread_sched() else { return };
            let file = SOURCE.with(|s| s.borrow().as_ref().unwrap().stat().unwrap());
            // (The core may be lost between the two reads: the file is then ahead.)
            assert!(now.delay_ns <= file.delay_ns, "{now:?} {file:?}");
            if i % 20 == 0 {
                std::thread::sleep(std::time::Duration::from_micros(200));
                let after = thread_sched().unwrap();
                let again = SOURCE.with(|s| s.borrow().as_ref().unwrap().base.unwrap().2);
                assert_eq!(after.delay_ns, again, "a sleep makes it read the file again");
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn busy_work_moves_the_cpu_counter() {
        let Some(a) = thread_sched() else { return };
        spin_cpu(20);
        let b = thread_sched().unwrap();
        assert!(a.since(b).cpu_ns >= 5_000_000, "{:?}", a.since(b));
    }
}
