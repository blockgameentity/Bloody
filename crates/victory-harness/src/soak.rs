//! The seed loop: run a session, mutate it, run that, and keep the ones that
//! found something.
//!
//! A single soak answers "does this run work". The interesting question is
//! "which *other* runs do not", and the only thing that differs between them
//! is input. So this module is a search over sessions:
//!
//! ```text
//! base.txt ──mutate(seed 1)──▶ run ──ok────────────▶ discard
//!          ├─mutate(seed 2)──▶ run ──crash/stall──▶ keep + shrink
//!          └─mutate(seed 3)──▶ run ──ok────────────▶ discard
//! ```
//!
//! Three properties make it worth running for hours:
//!
//! - **Every finding reproduces.** A kept session is a file with the seed that
//!   made it, and `--scenario` replays it, so the report of a bug is the event
//!   that caused it rather than "somewhere in a busy street".
//! - **Findings are reduced, not just kept.** A mutation touches every event,
//!   so the first session that crashes is usually 90% irrelevant. [`shrink`]
//!   walks it towards the smallest session that still fails, which is what
//!   turns "the game crashed" into "holding A for 41 frames on this corner
//!   crashes the renderer".
//! - **Progress is a rate, not a total.** The driver reports how many seeds it
//!   tried and how many were interesting, so a run that finds nothing is
//!   visibly a run that found nothing, and a change that makes the game crash
//!   *more* is visible too.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

// No poisoning. Every lock here is held across a `push` or a clock read, and a
// panic in one trial's reader thread must not take the search's bookkeeping
// with it: with `std::sync::Mutex` a single poisoned guard made every later
// `lock()` fail, which read as "the search recorded nothing" rather than "one
// thread panicked".
use parking_lot::Mutex;

use anyhow::{Context, Result};
use victory_core::scenario::{Scenario, mutate};

/// What one trial came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The run finished within its time, printed something, did not fault and
    /// did not grow without end.
    Fine,
    /// It faulted: a signal, a panic, or a non-zero exit that was not asked
    /// for.
    Crashed { why: String },
    /// Its output stopped.
    Stalled,
    /// It stayed alive but its memory kept growing past the allowance.
    Leaked { peak: u64 },
    /// It ran past the trial's time limit and was stopped. A run that never
    /// finishes is a finding, but it is not a crash and must not be reported
    /// as one: a harness that calls its own kill a `signal 9` has blamed the
    /// title for the harness's decision.
    TimedOut,
}

impl Verdict {
    /// Whether this trial is worth keeping.
    pub fn interesting(&self) -> bool {
        !matches!(self, Verdict::Fine)
    }

    /// One line for the log.
    pub fn line(&self) -> String {
        match self {
            Verdict::Fine => "fine".to_owned(),
            Verdict::Crashed { why } => format!("crashed: {why}"),
            Verdict::Stalled => "stalled".to_owned(),
            Verdict::Leaked { peak } => format!("leaked: {} MiB", peak >> 20),
            Verdict::TimedOut => "timed out".to_owned(),
        }
    }
}

/// How a search is run.
pub struct Search {
    /// The workload, as the harness takes it: program and arguments.
    pub command: Vec<std::ffi::OsString>,
    /// The session the mutations start from.
    pub base: Scenario,
    /// The first seed and how many to try.
    pub first_seed: u64,
    pub trials: u64,
    /// Where findings, reports and the log go.
    pub out: PathBuf,
    /// How long one trial may run.
    pub per_trial: Duration,
    /// How long without output counts as a stall.
    pub stall: Duration,
    /// How much resident memory may grow before a trial is a leak.
    pub leak: u64,
    /// How many shrink attempts per finding, and how long each may run.
    pub shrink_rounds: u32,
    /// The host budget a trial is admitted against: how many may run at
    /// once, and how much RAM and VRAM each needs.
    pub budget: crate::budget::Budget,
}

/// What a search found.
#[derive(Default)]
pub struct Found {
    /// How long the search took, for the throughput line.
    pub elapsed: Duration,
    /// How many seeds were tried.
    pub tried: u64,
    /// How many were not `Fine`.
    pub interesting: u64,
    /// The findings, by seed: the file that reproduces it and what it was.
    pub kept: Vec<(u64, PathBuf, Verdict)>,
}

impl Found {
    /// The lines a search prints.
    pub fn lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "tried         {} sessions, {} interesting ({:.1}%)",
            self.tried,
            self.interesting,
            if self.tried == 0 {
                0.0
            } else {
                100.0 * self.interesting as f64 / self.tried as f64
            }
        )];
        // Throughput, because a rate is what tells you whether the harness or
        // the workload is the thing to look at: 40 trials a second means the
        // loop overhead dominates and is worth attacking; 2 a second means the
        // title does.
        //
        // `as_secs()` truncated to whole seconds, so every search faster than a
        // second reported `seconds=0` and a change that made it ten times faster
        // was invisible in the report that is supposed to measure it.
        let seconds = self.elapsed.as_secs_f64();
        if self.tried > 0 && seconds > 0.0 {
            lines.push(format!(
                "rate          {:.1} trials/s ({:.2}s for {} trials, {:.1} ms each)",
                self.tried as f64 / seconds,
                seconds,
                self.tried,
                seconds * 1000.0 / self.tried as f64
            ));
        }
        for (seed, path, verdict) in &self.kept {
            lines.push(format!("  seed {seed:>6}  {}  {}", verdict.line(), path.display()));
        }
        lines
    }
}

/// The whole search: mutate, run, keep, shrink.
///
/// Each trial is a child process, so a crash costs one trial and the search
/// carries on — which is the point of doing this outside the title's own
/// process.
pub fn search(search: &Search) -> Result<Found> {
    std::fs::create_dir_all(&search.out)
        .with_context(|| format!("creating {}", search.out.display()))?;
    let findings = search.out.join("findings");
    std::fs::create_dir_all(&findings)?;
    let mut found = Found::default();
    let began = Instant::now();
    // The pool: `slots` workers, each taking seeds from a shared counter. The
    // budget is admitted inside the worker, so a machine that fills up stops
    // the pool rather than starting work it cannot finish.
    if search.budget.slots > 1 && search.trials > 1 {
        return pool(search, &findings, began);
    }
    for offset in 0..search.trials {
        let seed = search.first_seed.wrapping_add(offset);
        let session = mutate(&search.base, seed);
        // The guard, per trial: another process may have taken the card since
        // the last one, and the whole point is to never be the run that takes
        // the session down.
        // The budget, per trial: slots, VRAM and RAM together, so a search
        // cannot start more runs than the machine can hold however many it is
        // asked for. The refusal names the resource, which is what makes a
        // stopped search explainable.
        let place = match crate::budget::admit(&search.budget) {
            Ok(place) => place,
            Err(why) => {
                tracing::warn!(seed, %why, "stopping the search: the host is full");
                break;
            }
        };
        let verdict = trial(search, &session)?;
        drop(place);
        found.tried += 1;
        if !verdict.interesting() {
            continue;
        }
        found.interesting += 1;
        // Keep the session that failed, then reduce it: the smaller one is
        // what a bug report can hold.
        let smallest = shrink(search, &session, &verdict);
        let path = findings.join(format!("seed-{seed}.txt"));
        smallest.save(&path)?;
        tracing::info!(
            seed,
            // `%verdict` needs an identifier on the right; a call is a field.
            verdict = verdict.line(),
            path = %path.display(),
            events = smallest.events.len(),
            "kept a finding"
        );
        found.kept.push((seed, path, verdict));
        if offset > 0 && offset % 100 == 0 {
            tracing::info!(
                tried = found.tried,
                interesting = found.interesting,
                seconds = began.elapsed().as_secs(),
                "still searching"
            );
        }
    }
    Ok(found)
}

/// Several trials at once: one thread per slot, seeds from a shared counter.
///
/// The shape is a work queue and not a chunked split because trials are not
/// equal: one that hits a fault finishes in a second and one that runs to its
/// timeout takes a minute, so a fixed split would leave workers idle while one
/// grinds. Each worker takes the next seed when it is free.
///
/// A worker that fails to *start* a trial (the host is full) waits and tries
/// again rather than stopping: with several workers admitting inside the same
/// second the VRAM reservation makes them take turns, and treating the first
/// refusal as the end turned a sixty-trial search into a three-trial one. Only
/// `STARVE_LIMIT` consecutive refusals stop it, which is the difference between
/// a full host and a budget that can never be met.
///
/// Consecutive refusals a search tolerates before it stops.
///
/// A full host is a reason to wait — another run finishes and the slot comes
/// back — not a reason to abandon the seeds that were asked for. Long enough to
/// outlast a slow trial, short enough that a genuinely impossible budget (a
/// reserve larger than the card) still ends rather than spinning.
const STARVE_LIMIT: u64 = 2000;

fn pool(search: &Search, findings: &Path, began: Instant) -> Result<Found> {
    let next = std::sync::atomic::AtomicU64::new(0);
    let found = Mutex::new(Found::default());
    let stop = std::sync::atomic::AtomicBool::new(false);
    // Consecutive refusals, so a search waits out a full host instead of dying
    // on it. Reset on every successful admission.
    let starve = std::sync::atomic::AtomicU64::new(0);
    let workers = search.budget.slots.max(1) as usize;
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next = &next;
            let found = &found;
            let stop = &stop;
            let starve = &starve;
            scope.spawn(move || {
                loop {
                    if stop.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let offset = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if offset >= search.trials {
                        return;
                    }
                    let seed = search.first_seed.wrapping_add(offset);
                    let session = mutate(&search.base, seed);
                    // Reserved, not just admitted: the admission reading is
                    // cached for a second, so the place must also hold what this
                    // run was promised or every worker in the same second would
                    // be told the whole card was free.
                    let place = match crate::budget::admit_reserved(&search.budget) {
                        Ok(place) => place,
                        Err(why) => {
                            // A refusal is a *waiting* condition, not the end of
                            // the search. With several workers in one second the
                            // VRAM reservation is the thing that makes them take
                            // turns, and shutting the pool down on the first one
                            // turned a sixty-trial search into a three-trial one.
                            // Give the seed back and try again shortly; the loop
                            // only stops when nothing changes for `STARVE_LIMIT`
                            // consecutive refusals.
                            next.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                            starve.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if starve.load(std::sync::atomic::Ordering::Relaxed) > STARVE_LIMIT {
                                tracing::warn!(seed, %why, "the search stopped: the host stayed full");
                                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                            tracing::debug!(seed, %why, "waiting for the host to have room");
                            std::thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                    };
                    let verdict = match trial(search, &session) {
                        Ok(verdict) => verdict,
                        Err(why) => {
                            tracing::warn!(seed, %why, "a trial could not start");
                            drop(place);
                            continue;
                        }
                    };
                    // The tally is taken under the lock and the lock is then
                    // released: the reduction below runs many more trials of
                    // its own, and holding the counter across it made every
                    // worker wait behind whichever one was shrinking — so a
                    // "parallel" search ran one finding at a time, and the
                    // other slots sat idle with their places still taken.
                    let interesting = {
                        let mut found = found.lock();
                        found.tried += 1;
                        let interesting = verdict.interesting();
                        if interesting {
                            found.interesting += 1;
                        }
                        interesting
                    };
                    if !interesting {
                        drop(place);
                        continue;
                    }
                    // The reduction is the slow part and it is sequential: it
                    // is one finding, and the worker keeps its place so the
                    // machine does not over-admit while it runs.
                    let smallest = shrink(search, &session, &verdict);
                    let path = findings.join(format!("seed-{seed}.txt"));
                    if let Err(why) = smallest.save(&path) {
                        tracing::warn!(seed, %why, "a finding could not be written");
                        drop(place);
                        continue;
                    }
                    tracing::info!(
                        seed,
                        verdict = verdict.line(),
                        path = %path.display(),
                        events = smallest.events.len(),
                        "kept a finding"
                    );
                    found.lock().kept.push((seed, path, verdict));
                    drop(place);
                }
            });
        }
    });
    let mut found = found.into_inner();
    found.elapsed = began.elapsed();
    tracing::info!(
        tried = found.tried,
        interesting = found.interesting,
        seconds = began.elapsed().as_secs(),
        workers,
        "the search finished"
    );
    Ok(found)
}

/// Runs one session and classifies it.
fn trial(search: &Search, session: &Scenario) -> Result<Verdict> {
    // A file per trial, not one shared one: the search runs several trials at
    // once, and two workers writing `current.txt` would run each other's
    // session. The seed is in the name so a file left behind names itself.
    let path = search
        .out
        .join(format!("trial-{}.txt", session.seed));
    session.save(&path)?;
    let began = Instant::now();
    let mut child = Command::new(&search.command[0])
        .args(&search.command[1..])
        .env("VICTORY_SCENARIO", &path)
        .envs(crate::headless_setting().map(|v| ("VICTORY_HEADLESS", v)))
        // Its own trace file, beside its own scenario: a search runs several
        // trials at once, and a shared `target/calls.txt` was whichever trial
        // finished last. The child writes this at exit, including a fault.
        .env("VICTORY_TRACE_FILE", search.out.join(format!("calls-{}.txt", session.seed)))
        .env("RUST_BACKTRACE", "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .with_context(|| format!("spawning {}", search.command[0].to_string_lossy()))?;
    // The output is read to the end, so a child that fills its pipe does not
    // block; what is kept is only the tail.
    // The output, and when it last arrived. A stall is "nothing new for a
    // while", not "started a while ago": the clock is the last line, so a
    // run that is printing steadily is alive however long it has been going.
    // Measuring from the trial's start instead made every trial in a search
    // report as stalled the moment it outlived `--stall`, and the kill that
    // followed was then read back as the title's own `signal 9` — a healthy
    // run blamed for the harness's decision.
    let text = std::sync::Arc::new(Mutex::new(String::new()));
    let last = std::sync::Arc::new(Mutex::new(Instant::now()));
    let mut sinks: Vec<Box<dyn std::io::Read + Send>> = Vec::new();
    if let Some(out) = child.stdout.take() {
        sinks.push(Box::new(out));
    }
    if let Some(err) = child.stderr.take() {
        sinks.push(Box::new(err));
    }
    let running = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let readers: Vec<_> = sinks
        .into_iter()
        .map(|sink| {
            let text = std::sync::Arc::clone(&text);
            let last = std::sync::Arc::clone(&last);
            let running = std::sync::Arc::clone(&running);
            running.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            std::thread::spawn(move || {
                use std::io::BufRead;
                let mut reader = std::io::BufReader::new(sink);
                let mut line = Vec::new();
                loop {
                    line.clear();
                    match reader.read_until(b'\n', &mut line) {
                        Ok(0) | Err(_) => {
                            running.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                            return;
                        }
                        Ok(_) => {
                            *last.lock() = Instant::now();
                            text.lock().push_str(&String::from_utf8_lossy(&line));
                        }
                    }
                }
            })
        })
        .collect();
    // Watch for the two failures a child cannot report itself: a hang and a
    // leak.
    let mut peak = 0u64;
    let mut sampled = Instant::now();
    let mut stalled = false;
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        // Sampled on its own clock, not per poll: the poll is 1 ms while a trial
        // is young, and a `/proc` read at that rate would cost more than the poll
        // it sits in. A leak is something that grows over the run; 20 ms resolves
        // that as finely as anything watches it.
        if sampled.elapsed() >= Duration::from_millis(20) {
            peak = peak.max(resident_of(child.id()));
            sampled = Instant::now();
        }
        if began.elapsed() > search.per_trial {
            // Stopped for taking too long, which is a finding of its own and
            // not a fault of the title.
            timed_out = true;
            let _ = child.kill();
            break child.wait().ok();
        }
        let quiet = last.lock().elapsed();
        if quiet > search.stall {
            stalled = true;
            let _ = child.kill();
            break child.wait().ok();
        }
        // Poll tight while a trial is young and coarse once it is off the
        // ground. Trials in a bring-up or bring-up-like search are short, and a
        // fixed 50 ms poll is paid in full by every one of them: a `true` child
        // exits in a millisecond and still cost 13 ms a trial, almost all of it
        // this sleep.
        std::thread::sleep(if began.elapsed() < Duration::from_millis(500) {
            Duration::from_millis(1)
        } else {
            Duration::from_millis(50)
        });
    };
    // The output is drained with a short grace period and then left alone.
    // Joining outright is a hang waiting to happen: a trial we killed may have
    // spawned children of its own, and those children hold this pipe open — a
    // title that forks a worker would make a one-second stall cost a minute
    // per trial, and the search would appear to be stuck. Whatever arrived in
    // the grace period is what the verdict is read from.
    // The stay is short: a reader that has hit end-of-file is already done, and
    // this loop exists for the one that is still inside a line when the child
    // exited. 500 ms was paid by every trial of a search, including the ones
    // whose child printed nothing — a quarter of a second per trial of pure
    // waiting adds up to minutes over a thousand seeds.
    let grace = Instant::now() + Duration::from_millis(50);
    while running.load(std::sync::atomic::Ordering::Acquire) > 0 && Instant::now() < grace {
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(readers);
    let text = text.lock().clone();
    // The session file was for this child only: a long search would otherwise
    // leave one file per tried seed beside the findings, which are the files
    // someone actually reads.
    let _ = std::fs::remove_file(&path);
    let signal = status.and_then(|s| {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            s.signal()
        }
        #[cfg(not(unix))]
        {
            None
        }
    });
    let panicked = text.contains("panicked at");
    // A non-zero exit is a failure too: a workload that answers `1` has said
    // so itself, and a soak that ignored it would report a broken run as
    // fine. (The one exception is a trial the harness killed, which is the
    // stall and timeout paths above and is handled before this.)
    let failed = status.and_then(|s| s.code()).is_some_and(|code| code != 0);
    // Our own kill first: the child dies of `SIGKILL` either way, and reading
    // that back as a crash would report the harness's timeout as the title's
    // fault.
    let verdict = if timed_out {
        Verdict::TimedOut
    } else if stalled {
        Verdict::Stalled
    } else if let Some(signal) = signal {
        Verdict::Crashed {
            why: format!("signal {signal}"),
        }
    } else if panicked {
        let line = text
            .lines()
            .find(|l| l.contains("panicked at"))
            .unwrap_or("panicked")
            .trim()
            .to_owned();
        Verdict::Crashed { why: line }
    } else if failed {
        let code = status.and_then(|s| s.code()).unwrap_or(-1);
        // The last line a failing child printed is usually its reason.
        let why = text
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("no output")
            .trim()
            .to_owned();
        Verdict::Crashed {
            why: format!("exit {code}: {why}"),
        }
    } else if peak > search.leak && search.leak > 0 {
        Verdict::Leaked { peak }
    } else {
        Verdict::Fine
    };
    Ok(verdict)
}

/// The resident set size of `pid`, or 0 where the host does not say.
/// The resident set size of `pid`, in bytes, or 0 where the host does not say.
///
/// `pub(crate)` because the single-run path needs the same numbers: a report
/// that measured the harness's own memory instead of the child's would say a
/// run used four MiB.
pub(crate) fn resident_of(pid: u32) -> u64 {
    let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    status
        .lines()
        .find(|l| l.starts_with("VmRSS:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kib| kib.parse::<u64>().ok())
        .map(|kib| kib * 1024)
        .unwrap_or(0)
}

/// Where `pid`'s main thread is waiting, as the kernel names it.
///
/// When a run stalls, the question is never "did it hang" — the clock already
/// said that — it is "what was it waiting for". `/proc/<pid>/wchan` answers it
/// with the kernel function the thread is parked in (`futex_wait`, `do_epoll_wait`,
/// `pipe_read`, ...), which separates "blocked on a lock we hold wrong" from
/// "waiting for input that will never come" without a debugger. This host has no
/// `gdb`, `lldb` or `eu-stack`, so it is the only such answer available.
///
/// Empty or `0` where the host does not say, which is also a legitimate answer:
/// a thread that is running rather than sleeping has no wait channel.
pub(crate) fn wchan_of(pid: u32) -> String {
    std::fs::read_to_string(format!("/proc/{pid}/wchan"))
        .map(|text| text.trim().to_owned())
        .unwrap_or_default()
}

/// Every thread's wait channel, as `name channel`, sorted.
///
/// `/proc/<pid>/wchan` reports the *main* thread only, which cannot tell a
/// deadlock from a healthy worker: a process whose main thread sits in a futex
/// while its audio thread works looks identical to one whose audio thread is
/// wedged. Walking `/proc/<pid>/task/*/wchan` names each thread, so the answer
/// is "which one is stuck", not just "something is".
///
/// Thread names come from each task's `comm`; an unnamed thread gets its tid.
/// Sorted, so the line is stable across runs rather than reflecting whatever
/// order the kernel listed tasks in.
pub(crate) fn threads_of(pid: u32) -> Vec<String> {
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
        return Vec::new();
    };
    let mut out: Vec<String> = Vec::new();
    for task in tasks.flatten() {
        let tid = task.file_name().to_string_lossy().into_owned();
        let channel = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/wchan"))
            .map(|text| text.trim().to_owned())
            .unwrap_or_default();
        // A thread that is running, not sleeping, has an empty or `0` channel;
        // naming it would bury the ones that are actually waiting.
        if channel.is_empty() || channel == "0" {
            continue;
        }
        let name = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm"))
            .map(|text| text.trim().to_owned())
            .unwrap_or_else(|_| tid.clone());
        // The blocked syscall and its arguments. For a futex that is the address
        // being waited on, which is the one fact a wait *channel* cannot give:
        // "parked on a lock" names no lock.
        let syscall = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/syscall"))
            .map(|text| text.trim().to_owned())
            .unwrap_or_default();
        // The run state as well as the channel. A healthy run shows
        // `title-main R` (running) while its guest threads sit in `S`; a stalled
        // run shows `title-main S` too. That difference is the diagnosis, and the
        // channel alone cannot express it.
        let state = std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/stat"))
            .ok()
            .and_then(|text| {
                let close = text.rfind(')')?;
                text[close + 1..].split_whitespace().next().map(str::to_owned)
            })
            .unwrap_or_default();
        // `running` is what /proc says for a thread that is not blocked; it adds
        // nothing to a report and would bury the rows that matter.
        if syscall == "running" || syscall.is_empty() {
            out.push(format!("{name} {state} {channel}"));
        } else {
            out.push(format!("{name} {state} {channel} [{syscall}]"));
        }
    }
    out.sort();
    out
}

/// Whether `address` is mapped in `pid`'s address space, and with what
/// permissions, sampled while the process is still running.
///
/// A title that faults on a pointer needs one question answered before any of
/// the disassembly: is the address it touched mapped at all, and writable if
/// it wrote it? `/proc/<pid>/maps` says so, but only while the process lives —
/// after it exits the file is gone, which is why this is sampled in the loop
/// that already samples `resident_of` rather than after the run.
/// The eight bytes at `address` in `pid`, while it runs.
///
/// A mapping tells you a page exists and is writable; it does not tell you
/// what the title read. A guard flag whose value decides whether the run
/// continues is exactly that case, and `/proc/<pid>/mem` is the only place
/// that answers it — `.data`'s BSS tail is never in the file, so nothing
/// static can say what it holds at the first instruction that reads it.
pub(crate) fn word_of(pid: u32, address: u64) -> Option<u64> {
    use std::os::unix::fs::FileExt;
    let file = std::fs::File::open(format!("/proc/{pid}/mem")).ok()?;
    let mut word = [0u8; 8];
    file.read_exact_at(&mut word, address).ok()?;
    Some(u64::from_le_bytes(word))
}

pub(crate) fn mapping_of(pid: u32, address: u64) -> Option<String> {
    let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).ok()?;
    for line in maps.lines() {
        // A line that does not parse is skipped, not a reason to give up: the
        // file's shape is the kernel's, and one odd entry says nothing about
        // the address asked for.
        let Some((range, rest)) = line.split_once(' ') else {
            continue;
        };
        let Some((lo, hi)) = range.split_once('-') else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) else {
            continue;
        };
        if address >= lo && address < hi {
            return Some(format!("{range} {}", rest.trim()));
        }
    }
    None
}

/// Reduces `session` towards the smallest session that still fails the same
/// way.
///
/// The reduction is deliberately dumb and cheap: drop half the events, then
/// quarter, and keep whatever still fails. That turns "a mutated session of
/// 400 events" into "three events", which is the difference between a bug
/// report someone can act on and one nobody reads. The verdict must match the
/// original's *kind* (a crash stays a crash), because a different failure
/// after a reduction is a different bug.
pub fn shrink(search: &Search, session: &Scenario, original: &Verdict) -> Scenario {
    let mut best = session.clone();
    let mut budget = search.shrink_rounds;
    let mut step = best.events.len() / 2;
    while budget > 0 && step > 0 && !best.events.is_empty() {
        budget -= 1;
        let mut changed = false;
        let mut at = 0;
        while at < best.events.len() && budget > 0 {
            let mut candidate = best.clone();
            let end = (at + step).min(candidate.events.len());
            candidate.events.drain(at..end);
            // A crash that becomes a different crash is a different bug, and a
            // reduction that stops crashing is a reduction too far.
            if let Ok(verdict) = trial(search, &candidate) {
                budget = budget.saturating_sub(1);
                if same_kind(&verdict, original) {
                    best = candidate;
                    changed = true;
                    continue;
                }
            }
            at += step;
        }
        if !changed {
            step /= 2;
        }
    }
    best
}

/// Whether two verdicts are the same *kind*, which is what a reduction must
/// preserve.
fn same_kind(a: &Verdict, b: &Verdict) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}
