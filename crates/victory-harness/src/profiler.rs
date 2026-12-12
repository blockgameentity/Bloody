//! `--profile-threads <name-glob,...> [--profile-hz 499]`: a sampling profiler for named child
//! threads, for the question "where does the title's submit thread spend its time in our code",
//! without `perf` call graphs (`perf_event_paranoid=2` allows no call graphs, and `perf` is not
//! installed here).
//!
//! How: during the steady window (second half of `--for`) a sampler thread of the soak wakes
//! `hz` times a second and, for each thread whose `comm` matches a glob, `PTRACE_SEIZE`s it,
//! `PTRACE_INTERRUPT`s it, reads `rip` and the stack's return-address candidates
//! (`ptrace_frames::scan`, the stall report's scan), and `PTRACE_DETACH`es. SEIZE/INTERRUPT, not
//! ATTACH: no SIGSTOP is sent, so a sampled thread's sleeps and syscalls are not interrupted with
//! EINTR. Stacks are folded and named after the run (`profile_fold`, `ptrace_frames::Namer` =
//! addr2line), written as `<out>/profile-<thread>.folded` and summarised in a `profile` section.
//!
//! Overhead, measured and reported (`profile` line: stopped ms, % per thread): the sampled thread is stopped for
//! ~90 us per sample (measured on a `sleep` child: 87 us), so 199 Hz (default, under 2 %) costs that thread ~1.7 %,
//! 499 Hz ~4.4 %, and every other thread nothing;
//! 99 Hz ~0.9 %. The tracee runs again as soon as the registers and stack are read.
//! Title (guest) code is not in a file mapping: its images come from the child's log
//! (`guest_images`) and print as `game_scarlett_master.exe+0xRVA`. Code ranges are merged over the
//! run, never replaced by an empty read (pl1: the last refresh read the maps of the exited child,
//! so every frame printed raw), and saved as `<out>/profile-maps.txt`. Threads that share a name
//! are kept apart as `name-<tid>` (pl1's two `title-main` threads read as one, at exactly 50 %).
//!
//! Windows: the same sampler with `SuspendThread` + `GetThreadContext` + `ReadProcessMemory`
//! (`winhost::stacks::sample_thread`) in place of the ptrace calls, thread names from
//! `GetThreadDescription`, modules from a Toolhelp snapshot; frames print as `module+0xoffset`.
//! The stopped time of each sample is measured and printed exactly as on Linux; a suspended
//! thread is held from suspend to resume, which is the same order of cost (~100 us) as ptrace.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::profile_fold::{Folded, Sample, glob};

pub const DEFAULT_HZ: u32 = 199;
const TOP: usize = 30;

/// What the sampler thread collected.
#[derive(Default)]
struct Raw {
    samples: BTreeMap<String, Vec<Sample>>,
    execs: Vec<crate::ptrace_frames::Exec>,
    maps: String,
    stopped: Duration,
    began: Option<Instant>,
}

/// The profile of a run: folded stacks per thread and the measured cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Profile {
    pub threads: Vec<Folded>,
    pub hz: u32,
    pub stopped_ms: f64,
    pub span_s: f64,
    pub files: Vec<PathBuf>,
}

impl Profile {
    /// Share of the span the sampled threads were stopped, summed over threads, per thread.
    pub fn overhead_pct(&self) -> f64 {
        let n = self.threads.len().max(1) as f64;
        if self.span_s > 0.0 { 100.0 * self.stopped_ms / 1000.0 / self.span_s / n } else { 0.0 }
    }

    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!(
            "profile       {} thread(s) at {} Hz over {:.1} s; sampled threads stopped {:.0} ms in total = {:.2}% overhead per thread, 0% elsewhere",
            self.threads.len(),
            self.hz,
            self.span_s,
            self.stopped_ms,
            self.overhead_pct()
        )];
        for t in &self.threads {
            out.extend(t.lines(TOP));
        }
        for f in &self.files {
            out.push(format!("  folded stacks {}", f.display()));
        }
        out
    }

    pub fn json(&self) -> String {
        let threads: Vec<String> = self
            .threads
            .iter()
            .map(|t| {
                let rows: Vec<String> = t
                    .table(TOP)
                    .iter()
                    .map(|(f, s, i)| format!("{{\"frame\":{},\"self\":{s},\"inclusive\":{i}}}", crate::report::json_quoted(f)))
                    .collect();
                format!("{{\"thread\":{},\"samples\":{},\"top\":[{}]}}", crate::report::json_quoted(&t.thread), t.samples, rows.join(","))
            })
            .collect();
        format!("{{\"hz\":{},\"span_s\":{:.2},\"stopped_ms\":{:.1},\"overhead_pct\":{:.3},\"threads\":[{}]}}", self.hz, self.span_s, self.stopped_ms, self.overhead_pct(), threads.join(","))
    }
}

/// The soak's handle: starts the sampler at the steady window and collects it at the end.
pub struct Profiler {
    globs: Vec<String>,
    hz: u32,
    start_at: Duration,
    stop: Arc<AtomicBool>,
    raw: Arc<Mutex<Raw>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Profiler {
    /// `start_at`: child time at which sampling begins (the `--for` midpoint).
    pub fn new(globs: &[String], hz: u32, start_at: Duration) -> Profiler {
        Profiler { globs: globs.to_vec(), hz: hz.clamp(1, 2000), start_at, stop: Arc::new(AtomicBool::new(false)), raw: Arc::default(), handle: None }
    }

    pub fn on(&self) -> bool {
        !self.globs.is_empty()
    }

    /// Called about once a second with the child's time.
    pub fn tick(&mut self, pid: u32, elapsed: Duration) {
        if self.on() && self.handle.is_none() && elapsed >= self.start_at {
            let (globs, hz, stop, raw) = (self.globs.clone(), self.hz, Arc::clone(&self.stop), Arc::clone(&self.raw));
            self.handle = std::thread::Builder::new().name("profiler".into()).spawn(move || sampler(pid, &globs, hz, &stop, &raw)).ok();
        }
    }

    /// Stops sampling, names and folds the stacks, writes the `.folded` files into `out`.
    pub fn finish(&mut self, out: &Path) -> Option<Profile> {
        self.stop.store(true, Ordering::Release);
        self.handle.take()?.join().ok()?;
        let raw = std::mem::take(&mut *self.raw.lock());
        let span_s = raw.began.map_or(0.0, |b| b.elapsed().as_secs_f64());
        if !raw.maps.is_empty() {
            let guest: String = raw
                .execs
                .iter()
                .filter(|e| crate::guest_images::is_guest(&e.path))
                .map(|e| format!("{:x}-{:x} r-xp 00000000 00:00 0 {}\n", e.start, e.end, e.path))
                .collect();
            let _ = std::fs::write(out.join("profile-maps.txt"), format!("{}# title images (from the child's log)\n{guest}", raw.maps));
        }
        let mut namer = crate::ptrace_frames::Namer::default();
        let mut p = Profile { hz: self.hz, stopped_ms: raw.stopped.as_secs_f64() * 1e3, span_s, ..Profile::default() };
        for (thread, samples) in &raw.samples {
            let folded = Folded::fold(thread, samples, &mut |a| namer.name(&raw.execs, a));
            let file = out.join(format!("profile-{}.folded", thread.replace(['/', ' '], "_")));
            if std::fs::write(&file, folded.text()).is_ok() {
                p.files.push(file);
            }
            p.threads.push(folded);
        }
        (!p.threads.is_empty()).then_some(p)
    }
}

fn sampler(pid: u32, globs: &[String], hz: u32, stop: &AtomicBool, raw: &Mutex<Raw>) {
    let period = Duration::from_secs_f64(1.0 / f64::from(hz));
    raw.lock().began = Some(Instant::now());
    let (mut targets, mut refreshed) = (Vec::new(), None::<Instant>);
    let mut mem: Option<HostMem> = None;
    let (mut guest, mut guest_tries): (Vec<crate::ptrace_frames::Exec>, u32) = (Vec::new(), 0);
    let mut next = Instant::now();
    while !stop.load(Ordering::Acquire) {
        if refreshed.is_none_or(|t| t.elapsed() >= Duration::from_secs(1)) {
            refreshed = Some(Instant::now());
            targets = targets_of(pid, globs);
            let (execs, maps, opened) = host_view(pid);
            if let Some(m) = opened {
                // The log is read at most 3 times (a run without title images names none).
                if guest.is_empty() && guest_tries < 3 {
                    guest_tries += 1;
                    guest = guest_view(pid, &m);
                }
                mem = Some(m);
            }
            let mut r = raw.lock();
            merge(&mut r.execs, execs.into_iter().chain(guest.iter().cloned()));
            if !maps.is_empty() {
                r.maps = maps;
            }
        }
        let execs = raw.lock().execs.clone();
        for (tid, name) in &targets {
            let t0 = Instant::now();
            let sample = mem.as_ref().and_then(|m| sample_one(*tid, m, &execs));
            let cost = t0.elapsed();
            let mut r = raw.lock();
            r.stopped += cost;
            if let Some(s) = sample {
                r.samples.entry(name.clone()).or_default().push(s);
            }
        }
        next += period;
        match next.checked_duration_since(Instant::now()) {
            Some(wait) => std::thread::sleep(wait),
            None => next = Instant::now(),
        }
    }
}

/// How the sampler reads the child's memory: `/proc/<pid>/mem` or `ReadProcessMemory`.
#[cfg(not(windows))]
type HostMem = std::fs::File;
#[cfg(windows)]
type HostMem = crate::winhost::proc::ProcMem;

/// Adds code ranges not known yet; a range seen once stays (a sample taken while a library was
/// there still points into it), unless a new mapping overlaps it.
fn merge(known: &mut Vec<crate::ptrace_frames::Exec>, new: impl Iterator<Item = crate::ptrace_frames::Exec>) {
    for e in new {
        if !known.iter().any(|k| k.start == e.start && k.end == e.end) {
            known.retain(|k| k.end <= e.start || k.start >= e.end);
            known.push(e);
        }
    }
}

/// The title's images, from the child's log and its PE headers (empty until the log names one).
#[cfg(not(windows))]
fn guest_view(pid: u32, mem: &HostMem) -> Vec<crate::ptrace_frames::Exec> {
    let log = crate::guest_images::log_path(pid).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    crate::guest_images::images(&log, mem)
}

#[cfg(windows)]
fn guest_view(_: u32, _: &HostMem) -> Vec<crate::ptrace_frames::Exec> {
    Vec::new()
}

/// The child's executable ranges, its maps text and an open handle on its memory.
#[cfg(not(windows))]
fn host_view(pid: u32) -> (Vec<crate::ptrace_frames::Exec>, String, Option<HostMem>) {
    let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).unwrap_or_default();
    (crate::ptrace_frames::executables(&maps), maps, std::fs::File::open(format!("/proc/{pid}/mem")).ok())
}

#[cfg(windows)]
fn host_view(pid: u32) -> (Vec<crate::ptrace_frames::Exec>, String, Option<HostMem>) {
    (crate::winhost::stacks::modules(pid), String::new(), crate::winhost::proc::ProcMem::open(pid))
}

/// Threads that share a name get `-<tid>`, so two `title-main`s are two profiles, not one.
fn apart(v: Vec<(i32, String)>) -> Vec<(i32, String)> {
    let count = |n: &str| v.iter().filter(|(_, m)| m == n).count();
    v.iter().map(|(t, n)| (*t, if count(n) > 1 { format!("{n}-{t}") } else { n.clone() })).collect()
}

/// `(tid, name)` of the threads whose name (`GetThreadDescription`) matches one of `globs`.
#[cfg(windows)]
fn targets_of(pid: u32, globs: &[String]) -> Vec<(i32, String)> {
    let mut v: Vec<(i32, String)> = crate::winhost::threads::snapshot(pid)
        .into_iter()
        .filter(|t| globs.iter().any(|g| glob(g, &t.name)))
        .map(|t| (t.tid as i32, t.name))
        .collect();
    v.sort();
    apart(v)
}

#[cfg(windows)]
fn sample_one(tid: i32, mem: &HostMem, execs: &[crate::ptrace_frames::Exec]) -> Option<Sample> {
    let r = crate::winhost::stacks::sample_thread(mem, execs, tid as u32)?;
    Some(Sample { rip: r.rip, rets: r.rets })
}

/// `(tid, comm)` of the threads whose name matches one of `globs`.
#[cfg(not(windows))]
fn targets_of(pid: u32, globs: &[String]) -> Vec<(i32, String)> {
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else { return Vec::new() };
    let mut v: Vec<(i32, String)> = tasks
        .flatten()
        .filter_map(|e| {
            let tid: i32 = e.file_name().to_string_lossy().parse().ok()?;
            let name = std::fs::read_to_string(e.path().join("comm")).ok()?.trim().to_owned();
            globs.iter().any(|g| glob(g, &name)).then_some((tid, name))
        })
        .collect();
    v.sort();
    apart(v)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn sample_one(tid: i32, mem: &HostMem, execs: &[crate::ptrace_frames::Exec]) -> Option<Sample> {
    let null = std::ptr::null_mut::<libc::c_void>;
    // SAFETY: the soak is the child's parent (Yama ptrace_scope=1 allows it); this thread seized
    // `tid`, stops it, reads registers and detaches before returning, as `procfs`' fallback does.
    unsafe {
        if libc::ptrace(libc::PTRACE_SEIZE, tid, null(), null()) != 0 {
            return None;
        }
        let mut sample = None;
        if libc::ptrace(libc::PTRACE_INTERRUPT, tid, null(), null()) == 0 && stopped(tid) {
            let mut regs: libc::user_regs_struct = std::mem::zeroed();
            if libc::ptrace(libc::PTRACE_GETREGS, tid, null(), (&raw mut regs).cast::<libc::c_void>()) == 0 {
                sample = Some(Sample { rip: regs.rip, rets: crate::ptrace_frames::scan(mem, execs, regs.rsp) });
            }
        }
        libc::ptrace(libc::PTRACE_DETACH, tid, null(), null());
        sample
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn stopped(tid: i32) -> bool {
    let until = Instant::now() + Duration::from_millis(20);
    let mut status: libc::c_int = 0;
    while Instant::now() < until {
        // SAFETY: the caller seized `tid`.
        match unsafe { libc::waitpid(tid, &mut status, libc::__WALL | libc::WNOHANG) } {
            r if r == tid => return libc::WIFSTOPPED(status),
            r if r < 0 => return false,
            _ => std::thread::yield_now(),
        }
    }
    false
}

#[cfg(all(not(windows), not(all(target_os = "linux", target_arch = "x86_64"))))]
fn sample_one(_: i32, _: &HostMem, _: &[crate::ptrace_frames::Exec]) -> Option<Sample> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_text_json_and_overhead() {
        let t = Folded::fold("title-main", &vec![Sample { rip: 1, rets: vec![] }; 4], &mut |_| "f".into());
        let p = Profile { threads: vec![t], hz: 499, stopped_ms: 200.0, span_s: 10.0, files: vec![] };
        assert!((p.overhead_pct() - 2.0).abs() < 1e-9);
        assert!(p.lines()[0].contains("2.00% overhead"));
        assert!(p.json().contains("\"thread\":\"title-main\""));
    }

    #[test]
    fn same_named_threads_are_kept_apart_and_ranges_only_grow() {
        let v = apart(vec![(7, "title-main".into()), (8, "guest-20".into()), (9, "title-main".into())]);
        assert_eq!(v, vec![(7, "title-main-7".into()), (8, "guest-20".into()), (9, "title-main-9".into())]);
        let e = |s: u64, n: &str| crate::ptrace_frames::Exec { start: s, end: s + 0x1000, base: s, path: n.into() };
        let mut known = vec![e(0x1000, "a")];
        merge(&mut known, std::iter::empty());
        assert_eq!(known.len(), 1, "an empty read (the child exited) keeps what was known");
        merge(&mut known, [e(0x1000, "a"), e(0x5000, "b")].into_iter());
        merge(&mut known, [e(0x1800, "c")].into_iter());
        assert_eq!(known.iter().map(|k| k.path.as_str()).collect::<Vec<_>>(), ["b", "c"], "an overlapping new mapping replaces the old one");
    }

    #[test]
    fn a_child_threads_stack_is_sampled_and_the_thread_keeps_running() {
        // `cmd` waits for `ping` on Windows: its threads are parked, like `sleep`'s.
        #[cfg(windows)]
        let mut child = std::process::Command::new("cmd").args(["/c", "ping -n 6 127.0.0.1 >nul"]).stdout(std::process::Stdio::null()).spawn().unwrap();
        #[cfg(not(windows))]
        let mut child = std::process::Command::new("sleep").arg("5").spawn().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let mut p = Profiler::new(&["*".to_owned()], 200, Duration::ZERO);
        p.tick(child.id(), Duration::from_secs(1));
        std::thread::sleep(Duration::from_millis(400));
        let dir = std::env::temp_dir().join(format!("victory-profile-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let alive = child.try_wait().unwrap().is_none();
        let _ = child.kill();
        let _ = child.wait();
        // As in a soak, `finish` runs after the child is gone and the sampler has refreshed once
        // more: the frames must still be named (pl1 printed every one raw).
        std::thread::sleep(Duration::from_millis(1200));
        let prof = p.finish(&dir);
        assert!(alive, "sampling must not kill or stop the child");
        let prof = prof.expect("samples from a sleeping child (ptrace is allowed on our own child)");
        #[cfg(not(windows))]
        {
            let named = prof.threads[0].table(5).iter().filter(|(f, _, _)| !f.starts_with("0x")).count();
            assert!(named > 0, "frames named after the child exited: {:?}", prof.threads[0].table(5));
            assert!(dir.join("profile-maps.txt").exists());
        }
        assert!(prof.threads[0].samples > 10, "{}", prof.threads[0].samples);
        eprintln!("profile test: {} samples, {:.0} ms stopped, {:.2}% overhead", prof.threads[0].samples, prof.stopped_ms, prof.overhead_pct());
        assert!(prof.overhead_pct() < 50.0);
        assert!(!prof.files.is_empty() && prof.files[0].exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
