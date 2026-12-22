//! The `mmap-census` thread: the detector, the episode sampler and the file writer.
//!
//! Reads go through cached descriptors and `pread` (the kernel regenerates a `/proc` file at offset 0 on every read), so a
//! sample of a thread is one to three syscalls: `stat` for the state, and for a sleeper `wchan` and `syscall`. A running
//! thread costs one read. The thread runs at nice 19: it competes with nothing the title does for a core.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write as _;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::file::{self, Stats};
use super::parse::{Sys, Thread, is_lock_wchan, parse_name, parse_state, parse_syscall};
use super::track::{Episode, Tracker};
use super::{DETECT_MS, Op, SAMPLE_US, tagged};

#[derive(Clone, Debug)]
pub struct Config {
    pub path: PathBuf,
    pub detect: Duration,
    pub sample: Duration,
    /// Also write every non-idle sample of an episode (`T` lines).
    pub raw: bool,
    /// Trigger on the recorder's kernel-wait sampler (`mmap_census::poke`) instead of scanning `wchan` here.
    pub piggyback: bool,
}

impl Config {
    /// `VICTORY_MMAP_CENSUS` = `raw` / a file path / anything else; `VICTORY_MMAP_CENSUS_DETECT_MS`, `_SAMPLE_US`.
    pub fn from_env(var: &str) -> Config {
        let num = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v > 0).unwrap_or(d);
        let path = if var.contains('/') || var.ends_with(".txt") { PathBuf::from(var) } else { super::default_path() };
        Config { path, detect: Duration::from_millis(num("VICTORY_MMAP_CENSUS_DETECT_MS", DETECT_MS)), sample: Duration::from_micros(num("VICTORY_MMAP_CENSUS_SAMPLE_US", SAMPLE_US)), raw: var == "raw", piggyback: piggyback() }
    }
}

/// `VICTORY_MMAP_CENSUS_DETECT=scan` scans here, `=crit` waits for the recorder's sampler, unset = the recorder's when it runs.
fn piggyback() -> bool {
    match std::env::var("VICTORY_MMAP_CENSUS_DETECT").as_deref().map(str::trim) {
        Ok("scan") => false,
        Ok("crit") => true,
        _ => crate::critpath::wchan_sampler_on(),
    }
}

/// How often a piggybacking sampler looks at its flag (a relaxed load).
const PIGGY_WAIT: Duration = Duration::from_millis(2);

/// The process-wide sampler of `VICTORY_MMAP_CENSUS` (lives until exit; dropped, a [`Handle`] leaves its thread running).
static RUNNING: parking_lot::Mutex<Option<Handle>> = parking_lot::Mutex::new(None);

#[cfg_attr(not(test), allow(dead_code))] // the process-wide sampler is never stopped; tests stop theirs
pub struct Handle {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Handle {
    /// Stops the sampler (the open episode is closed and written).
    pub fn stop(mut self) {
        self.stop.store(true, Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Starts the sampler for the process (`VICTORY_MMAP_CENSUS`).
pub(super) fn start(var: &str) -> bool {
    let cfg = Config::from_env(var);
    match spawn(cfg.clone()) {
        Some(h) => {
            *RUNNING.lock() = Some(h);
            tracing::info!(path = %cfg.path.display(), raw = cfg.raw, "VICTORY_MMAP_CENSUS: sampling the address-space lock's holders");
            true
        }
        None => {
            tracing::warn!(path = %cfg.path.display(), "VICTORY_MMAP_CENSUS: cannot create the file; the census is off");
            false
        }
    }
}

pub fn spawn(cfg: Config) -> Option<Handle> {
    let out = File::create(&cfg.path).ok()?;
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let join = std::thread::Builder::new().name("mmap-census".into()).spawn(move || run(cfg, out, &flag)).ok()?;
    Some(Handle { stop, join: Some(join) })
}

fn now_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
}

/// One thread's open `/proc` files.
#[derive(Default)]
struct Files {
    stat: Option<File>,
    wchan: Option<File>,
    syscall: Option<File>,
}

struct Reader {
    files: HashMap<u32, Files>,
    own: u32,
}

fn pread(slot: &mut Option<File>, tid: u32, name: &str, buf: &mut [u8]) -> Option<usize> {
    if slot.is_none() {
        *slot = Some(File::open(format!("/proc/self/task/{tid}/{name}")).ok()?);
    }
    slot.as_ref()?.read_at(buf, 0).ok()
}

impl Reader {
    fn tids(&self) -> Vec<u32> {
        let Ok(dir) = std::fs::read_dir("/proc/self/task") else { return Vec::new() };
        dir.filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok()).filter(|&t| t != self.own).collect()
    }

    fn forget_gone(&mut self, tids: &[u32]) {
        if self.files.len() > tids.len() + 16 {
            self.files.retain(|t, _| tids.contains(t));
        }
    }

    /// Is any thread asleep in a lock function? (one `wchan` read per thread)
    fn detect(&mut self) -> bool {
        let tids = self.tids();
        self.forget_gone(&tids);
        let mut buf = [0u8; 96];
        let mut hit = false;
        for tid in tids {
            let f = self.files.entry(tid).or_default();
            match pread(&mut f.wchan, tid, "wchan", &mut buf) {
                Some(n) => hit |= is_lock_wchan(std::str::from_utf8(&buf[..n]).unwrap_or("")),
                None => {
                    self.files.remove(&tid);
                }
            }
        }
        hit
    }

    /// Every thread, state first; sleepers also `wchan` and `syscall`.
    fn sample(&mut self, ops: &HashMap<u32, Op>) -> Vec<Thread> {
        let tids = self.tids();
        self.forget_gone(&tids);
        let mut out = Vec::with_capacity(tids.len());
        let mut buf = [0u8; 512];
        for tid in tids {
            let f = self.files.entry(tid).or_default();
            let Some(n) = pread(&mut f.stat, tid, "stat", &mut buf) else {
                self.files.remove(&tid);
                continue;
            };
            let line = String::from_utf8_lossy(&buf[..n]);
            let Some(state) = parse_state(&line) else { continue };
            // Read with every sample: a thread is often seen before it has named itself, and may rename later.
            let name = parse_name(&line).to_owned();
            let (mut wchan, mut sys) = (String::new(), Sys::Running);
            if matches!(state, b'S' | b'D') {
                if let Some(n) = pread(&mut f.wchan, tid, "wchan", &mut buf) {
                    let w = std::str::from_utf8(&buf[..n]).unwrap_or("").trim();
                    wchan = if w == "0" { String::new() } else { w.to_owned() };
                }
                sys = pread(&mut f.syscall, tid, "syscall", &mut buf).and_then(|n| std::str::from_utf8(&buf[..n]).ok().map(parse_syscall)).unwrap_or_default();
            }
            out.push(Thread { tid, name, state, wchan, sys, op: ops.get(&tid).copied().unwrap_or(Op::None) });
        }
        out
    }
}

fn set_nice() {
    // SAFETY: a thread's own priority (`PRIO_PROCESS` with a tid addresses one thread on Linux).
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 19);
    }
}

fn write_raw(out: &mut String, ep: u32, t_us: u64, threads: &[Thread]) {
    use std::fmt::Write as _;
    for t in threads.iter().filter(|t| t.state != b'S' || !t.wchan.contains("futex")) {
        let _ = writeln!(out, "T ep={ep} t_us={t_us} tid={} th={} state={} wchan={} op={} sys={} pc={:#x}", t.tid, t.name.replace(' ', "_"), t.state as char, if t.wchan.is_empty() { "-" } else { &t.wchan }, t.op.name(), t.sys.text(), t.sys.pc());
    }
}

fn run(cfg: Config, mut out: File, stop: &AtomicBool) {
    set_nice();
    let own = std::fs::read_link("/proc/thread-self").ok().and_then(|p| p.file_name()?.to_str()?.parse().ok()).unwrap_or(0);
    let _ = out.write_all(file::header(cfg.detect.as_millis() as u64, cfg.sample.as_micros() as u64).as_bytes());
    let mut reader = Reader { files: HashMap::new(), own };
    let mut tracker = Tracker::new(cfg.sample.as_micros() as u64);
    let mut stats = Stats::default();
    let finish = |ep: Episode, stats: &mut Stats, out: &mut File| {
        stats.episodes += 1;
        let _ = out.write_all((file::episode_text(&ep) + &file::stats_line(stats)).as_bytes());
    };
    let mut last_stats = Instant::now();
    let mut last_cost_us = 0u64;
    while !stop.load(Relaxed) {
        if last_stats.elapsed() >= Duration::from_secs(5) {
            last_stats = Instant::now();
            let _ = out.write_all(file::stats_line(&stats).as_bytes());
        }
        if !tracker.is_open() {
            if cfg.piggyback {
                // The recorder's sampler pokes (within its 10 ms period) when it saw a thread in a lock function.
                std::thread::sleep(PIGGY_WAIT);
                if !super::take_poke() {
                    continue;
                }
            } else {
                std::thread::sleep(cfg.detect);
                let t = Instant::now();
                let hit = reader.detect();
                stats.detects += 1;
                stats.busy_us += t.elapsed().as_micros() as u64;
                if !hit {
                    continue;
                }
            }
        } else {
            // Bounded duty: never sample more often than every 3 sample costs (a third of a core at the most).
            std::thread::sleep(cfg.sample.max(Duration::from_micros(2 * last_cost_us)));
        }
        let t = Instant::now();
        let ops: HashMap<u32, Op> = tagged().into_iter().collect();
        let threads = reader.sample(&ops);
        let at = now_us();
        stats.ticks += 1;
        let closed = tracker.tick(at, &threads);
        if cfg.raw {
            if let Some(id) = tracker.open_id().or(closed.as_ref().map(|e| e.id)) {
                let mut s = String::new();
                write_raw(&mut s, id, at, &threads);
                let _ = out.write_all(s.as_bytes());
            }
        }
        last_cost_us = t.elapsed().as_micros() as u64;
        stats.busy_us += last_cost_us;
        if let Some(ep) = closed {
            finish(ep, &mut stats, &mut out);
        }
    }
    if let Some(ep) = tracker.close() {
        finish(ep, &mut stats, &mut out);
    }
    let _ = out.write_all(file::stats_line(&stats).as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_renamed_after_it_was_first_sampled_is_reported_by_its_new_name() {
        let (to_thread, renamed_please) = std::sync::mpsc::channel::<()>();
        let (to_test, from_thread) = std::sync::mpsc::channel::<u32>();
        let thread = std::thread::Builder::new()
            .name("before".into())
            .spawn(move || {
                // SAFETY: no arguments; returns the caller's thread id.
                let tid = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
                to_test.send(tid).unwrap();
                renamed_please.recv().unwrap();
                // SAFETY: renames the calling thread to a NUL-terminated name.
                unsafe { libc::pthread_setname_np(libc::pthread_self(), c"after".as_ptr()) };
                to_test.send(tid).unwrap();
                renamed_please.recv().unwrap();
            })
            .unwrap();
        let tid = from_thread.recv().unwrap();
        let mut reader = Reader { files: HashMap::new(), own: 0 };
        let name = |r: &mut Reader| r.sample(&HashMap::new()).into_iter().find(|t| t.tid == tid).map(|t| t.name);
        assert_eq!(name(&mut reader).as_deref(), Some("before"));
        to_thread.send(()).unwrap();
        from_thread.recv().unwrap();
        assert_eq!(name(&mut reader).as_deref(), Some("after"));
        to_thread.send(()).unwrap();
        thread.join().unwrap();
    }
}
