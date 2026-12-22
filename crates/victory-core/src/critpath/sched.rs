//! This thread's scheduler accounting (`/proc/thread-self/schedstat`): CPU time actually run and the time spent
//! runnable but not running. Read at the begin and end of an exact span, a span's wall time then splits into
//! *running* (CPU), *runnable* (waiting for a core: the machine is loaded) and *blocked* (the rest: a lock, a
//! futex, a syscall). One `pread` of an open descriptor, ~1 us, only while the recorder is on.

#[cfg(unix)]
use std::cell::RefCell;

/// One reading: the thread's cumulative run time and run-queue delay, in ns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sched {
    pub cpu_ns: u64,
    pub delay_ns: u64,
}

thread_local! {
    /// `None` = not tried yet, `Some(None)` = this kernel has no schedstat (the spans carry no CPU split).
    #[cfg(unix)]
    static FILE: RefCell<Option<Option<std::fs::File>>> = const { RefCell::new(None) };
}

/// This thread's cumulative accounting, or `None` where the kernel does not keep it.
#[cfg(unix)]
pub fn thread_sched() -> Option<Sched> {
    use std::os::unix::fs::FileExt;
    FILE.try_with(|f| {
        let mut f = f.borrow_mut();
        let file = f.get_or_insert_with(|| std::fs::File::open("/proc/thread-self/schedstat").ok()).as_ref()?;
        let mut buf = [0u8; 96];
        let n = file.read_at(&mut buf, 0).ok()?;
        parse(&buf[..n])
    })
    .ok()
    .flatten()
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

    #[cfg(target_os = "linux")]
    #[test]
    fn busy_work_moves_the_cpu_counter() {
        let Some(a) = thread_sched() else { return };
        spin_cpu(20);
        let b = thread_sched().unwrap();
        assert!(a.since(b).cpu_ns >= 5_000_000, "{:?}", a.since(b));
    }
}
