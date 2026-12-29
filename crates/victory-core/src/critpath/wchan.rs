//! `VICTORY_CRIT_WCHAN` (default on with the recorder, `=0` off): what the kernel says a silent thread is blocked in.
//!
//! A thread that sits 200 ms inside one title function leaves nothing in its ring: no wait, no span. The analyzer then
//! says "title, blocked" and no more. This sampler names it: every [`PERIOD_MS`] it looks at each recorded thread whose
//! ring has not moved since the last look, reads `/proc/self/task/<tid>/stat` (state) and `.../wchan` (the kernel
//! function it sleeps in: `futex_do_wait`, `rwsem_down_read_slowpath` for a contended `mmap_lock`, `io_schedule`
//! for swap or a page fault on a file, `do_epoll_wait`, ...) and folds equal readings into one [`Kind::Block`] event.
//!
//! The events go to the sampler's own ring (a ring has one writer): `a` = begin, `t` = end, `b` = the sampled thread's
//! recorder id, `c` = the family id of the wchan name (`FAMILY_WCHAN` and up, named like every family), `d` = the state
//! letter (`S` sleeping, `D` uninterruptible, as in `proc(5)`). A run shorter than [`MIN_RUN_NS`] is not written. Time
//! resolution is the period: a boundary is only known to within one sample. Cost: two small file reads per silent thread per
//! period; threads that record events, or run (`R`), cost one `stat` read or none.

use std::collections::HashMap;

use super::dump::RINGS;
use super::event::{Event, Kind};
use super::{now_ns, push, register_family};

/// How often the silent threads are looked at.
pub const PERIOD_MS: u64 = 10;
/// A blocked run shorter than this is dropped.
pub const MIN_RUN_NS: u64 = 20_000_000;
/// First family id of wchan names (the HLE imports start at 1024 and stay far below).
pub const FAMILY_WCHAN: u16 = 0xF000;

/// One thread's open run of equal readings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub wchan: String,
    pub state: u8,
    pub begin: u64,
}

/// Folds one thread's readings, taken every period, into runs.
#[derive(Default)]
pub struct Folder {
    run: Option<Run>,
}

impl Folder {
    /// A reading at `now`: `None` = the thread was not blocked silently (it ran, or its ring moved). Returns the run
    /// that ended at `now` when it was long enough.
    pub fn feed(&mut self, now: u64, sample: Option<(u8, &str)>) -> Option<(Run, u64)> {
        if let (Some(run), Some((state, wchan))) = (&self.run, sample)
            && run.state == state
            && run.wchan == wchan
        {
            return None;
        }
        let done = self.run.take().filter(|r| now.saturating_sub(r.begin) >= MIN_RUN_NS).map(|r| (r, now));
        self.run = sample.map(|(state, wchan)| Run { wchan: wchan.to_owned(), state, begin: now });
        done
    }
}

/// The state letter of a `/proc/<pid>/stat` line (`pid (comm) S ...`; the name may hold anything, so after the last `)`).
pub fn parse_state(stat: &str) -> Option<u8> {
    stat.rsplit_once(')')?.1.trim_start().bytes().next()
}

/// `true` for a state that can sit in the kernel for long: `S` (sleeping), `D` (uninterruptible), `t`/`T` are stops.
fn blocked(state: u8) -> bool {
    matches!(state, b'S' | b'D')
}

pub fn enabled() -> bool {
    cfg!(target_os = "linux") && !matches!(std::env::var("VICTORY_CRIT_WCHAN").as_deref().map(str::trim), Ok("0" | "off"))
}

/// The OS thread id of the calling thread (`/proc/thread-self` -> `<pid>/task/<tid>`), 0 when unknown.
pub(super) fn os_tid() -> u32 {
    std::fs::read_link("/proc/thread-self").ok().and_then(|p| p.file_name()?.to_str()?.parse().ok()).unwrap_or(0)
}

/// Starts the sampler thread (the recorder calls this once, when it starts).
pub(super) fn start() {
    if !enabled() {
        return;
    }
    let _ = std::thread::Builder::new().name("critpath-wchan".into()).spawn(|| {
        let mut state = Sampler::default();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(PERIOD_MS));
            state.tick();
        }
    });
}

#[derive(Default)]
struct Sampler {
    folders: HashMap<u16, Folder>,
    heads: HashMap<u16, u64>,
    names: HashMap<String, u16>,
}

impl Sampler {
    fn family(&mut self, wchan: &str) -> u16 {
        if let Some(&id) = self.names.get(wchan) {
            return id;
        }
        let id = FAMILY_WCHAN.saturating_add(self.names.len() as u16);
        self.names.insert(wchan.to_owned(), id);
        // Names live as long as the process; there are a few dozen kernel functions.
        register_family(id, Box::leak(wchan.to_owned().into_boxed_str()));
        id
    }

    fn tick(&mut self) {
        let targets: Vec<(u16, u32, u64)> = RINGS.lock().iter().filter(|r| r.os_tid != 0 && r.name != "critpath-wchan").map(|r| (r.tid, r.os_tid, r.ring.written())).collect();
        let now = now_ns();
        for (tid, os, head) in targets {
            let silent = self.heads.insert(tid, head) == Some(head);
            let reading = silent.then(|| read(os)).flatten();
            if reading.as_ref().is_some_and(|(_, w)| crate::mmap_census::parse::is_lock_wchan(w)) {
                crate::mmap_census::poke();
            }
            let sample = reading.as_ref().map(|(s, w)| (*s, w.as_str()));
            if let Some((run, end)) = self.folders.entry(tid).or_default().feed(now, sample) {
                let mut e = Event::new(Kind::Block, end);
                (e.a, e.b, e.c, e.d) = (run.begin, u64::from(tid), u64::from(self.family(&run.wchan)), u64::from(run.state));
                push(e);
            }
        }
    }
}

/// `(state, wchan)` of an OS thread when it is blocked.
fn read(os: u32) -> Option<(u8, String)> {
    let state = parse_state(&std::fs::read_to_string(format!("/proc/self/task/{os}/stat")).ok()?)?;
    if !blocked(state) {
        return None;
    }
    let w = std::fs::read_to_string(format!("/proc/self/task/{os}/wchan")).ok()?;
    let w = w.trim();
    Some((state, if w.is_empty() || w == "0" { "?".to_owned() } else { w.to_owned() }))
}


#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn the_state_is_read_after_the_last_paren_of_the_name() {
        assert_eq!(parse_state("123 (guest-19) S 1 2 3"), Some(b'S'));
        assert_eq!(parse_state("123 (we) ird) D 1"), Some(b'D'));
        assert_eq!(parse_state("garbage"), None);
        assert!(blocked(b'S') && blocked(b'D') && !blocked(b'R'));
    }

    #[test]
    fn equal_readings_fold_into_one_run_that_ends_at_the_first_different_one() {
        let mut f = Folder::default();
        assert!(f.feed(10 * MS, Some((b'S', "futex_do_wait"))).is_none());
        assert!(f.feed(20 * MS, Some((b'S', "futex_do_wait"))).is_none());
        assert!(f.feed(30 * MS, Some((b'S', "futex_do_wait"))).is_none());
        let (run, end) = f.feed(40 * MS, Some((b'D', "rwsem_down_read_slowpath"))).expect("the futex run ended");
        assert_eq!((run.wchan.as_str(), run.state, run.begin, end), ("futex_do_wait", b'S', 10 * MS, 40 * MS));
        // The new run is open; the thread starts running at 70 ms.
        let (run, end) = f.feed(70 * MS, None).expect("the rwsem run ended");
        assert_eq!((run.wchan.as_str(), end - run.begin), ("rwsem_down_read_slowpath", 30 * MS));
        assert!(f.feed(80 * MS, None).is_none());
    }

    #[test]
    fn a_run_shorter_than_the_minimum_is_not_written() {
        let mut f = Folder::default();
        f.feed(10 * MS, Some((b'S', "futex_do_wait")));
        assert!(f.feed(20 * MS, None).is_none(), "10 ms is a normal wait");
        f.feed(30 * MS, Some((b'S', "futex_do_wait")));
        assert!(f.feed(50 * MS, None).is_some(), "20 ms is kept");
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn this_process_reads_its_own_thread_state() {
        let os = os_tid();
        assert!(os != 0);
        let stat = std::fs::read_to_string(format!("/proc/self/task/{os}/stat")).unwrap();
        assert_eq!(parse_state(&stat), Some(b'R'), "the reader is running");
        assert!(read(os).is_none(), "a running thread has no blocked reading");
        // A sleeping thread of ours shows a kernel function.
        let (tx, rx) = std::sync::mpsc::channel::<u32>();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let h = std::thread::spawn(move || {
            tx.send(os_tid()).unwrap();
            let _ = wait.recv();
        });
        let sleeper = rx.recv().unwrap();
        let mut got = None;
        for _ in 0..200 {
            got = read(sleeper);
            if got.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        drop(go);
        h.join().unwrap();
        let (state, wchan) = got.expect("the parked thread reads as blocked");
        assert_eq!(state, b'S');
        assert!(!wchan.is_empty());
    }
}
