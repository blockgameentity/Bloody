//! `victory-soak`: run something, headless, and report what went wrong.
//!
//! The harness is deliberately *not* a test runner. A test asserts what a
//! developer thought of; this runs a workload for as long as asked and watches
//! the things a developer does not think of:
//!
//! - **crashes** — a signal, an abort, a panic, with the exit status and the
//!   last output, so a fault in the title or in our own code is a line in a
//!   report rather than a scrollback;
//! - **hotspots** — `pprof` samples the CPU of the whole process tree and
//!   writes a flamegraph, so "where does the time go" is answered by the
//!   profiler rather than by a guess;
//! - **heap** — `dhat` records every allocation with its stack, so a leak has
//!   a call site;
//! - **resident memory** — RSS at start, at the end and at its peak;
//! - **liveness** — the workload must make progress: a run whose output stops
//!   growing for `--stall` seconds is a hang, and the harness says where it
//!   stopped rather than waiting out the timeout.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
// `process_group(0)`, so the child is its own group leader and one signal
// reaches everything it starts.
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use parking_lot::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

// The recorded-session format is `victory-core`'s: the harness writes it,
// the title's input layer reads it, and one definition keeps the two in step.
use victory_core::scenario;

mod budget;
mod run;
mod sample;
use run::{end, Watchdog, EXIT_ERROR, EXIT_OK};
mod soak;
mod vram;

/// What a run is asked to do.
struct Options {
    /// The command to run, and its arguments.
    command: Vec<std::ffi::OsString>,
    /// How long to run at most.
    for_duration: Duration,
    /// How long with no output before the run counts as stalled.
    stall: Duration,
    /// Where the report and the profilers' files go.
    out: PathBuf,
    /// Whether to sample the CPU.
    cpu: bool,
    /// Whether to track the heap.
    heap: bool,
    /// A recorded session to replay instead of the host's input, which is how
    /// a run reaches a place the developer cannot walk to.
    scenario: Option<PathBuf>,
    /// Search instead of a single run: mutate `scenario` for `--trials` seeds
    /// and keep what fails. This is the mode that finds the street.
    trials: Option<u64>,
    /// The first seed of a search.
    seed: u64,
    /// How many runs may be in flight at once.
    slots: u64,
    /// MiB of host RAM each run needs, on top of the reserve.
    ram: u64,
    /// MiB of RAM that must always be left for everything else.
    reserve_ram: u64,
    /// MiB of RSS above which a run is killed; zero turns that off.
    max_rss: u64,
    /// The resident-memory growth that makes a trial a leak, in MiB.
    leak_mib: u64,
    /// How many reduction attempts per finding.
    shrink: u32,
    /// The VRAM a run must find free before it starts, in MiB. `None` turns the
    /// guard off; any other value refuses to start a run that would not have
    /// it, so a card shared with other work (training, a game, a browser) is
    /// never the card this harness pushes over the edge.
    vram: Option<u64>,
    /// The timeline `victory-gpu` wrote, for frame times and FPS: a file the
    /// child produces, not a channel the harness opens.
    timeline: Option<PathBuf>,
    /// Sample period in milliseconds.
    period: Duration,
    /// Whether `--period` was given. A caller who names a period gets exactly
    /// that period: the fast-start poll is a default, not a policy, and
    /// overriding an explicit value makes the flag untestable and the A/B
    /// meaningless.
    period_set: bool,
    /// An address to report the child's mapping for, sampled while it runs
    /// (`--watch 0x1471c1560`). A fault report names a pointer; whether that
    /// pointer was mapped, and writable, is the first thing to know about it,
    /// and `/proc/<pid>/maps` only answers while the process is alive.
    watch: Option<u64>,
    /// How many times to run the identical command and count how it ended.
    /// `None` or 1 is the single run. This exists because a boot that
    /// sometimes faults and sometimes hangs cannot be driven to a fix one run
    /// at a time: the two outcomes need different work, and a single run picks
    /// one at random. Asking "is it flaky" needs a rate, not a verdict.
    repeat: Option<u64>,
    /// A previous batch's `report.json` to compare this one against.
    ///
    /// The question after every fix is "did that change anything", and answering
    /// it by eye means re-reading two batches and diffing by hand. With a
    /// baseline the harness answers it: which fault sites are gone, which are
    /// new, and which are still there and how often.
    baseline: Option<PathBuf>,
    /// How many of a `--repeat`'s runs may be in flight at once.
    ///
    /// One is the careful mode: two of the same title at once contend for the
    /// card and the cache, which adds a difference that is not the title's.
    /// More is the fast mode, and it is the right one for the question this
    /// mode exists to answer -- "does this fault every time" is answered by
    /// eight runs at once in the time one takes. What it may not be used for is
    /// a *number*: a frame time measured with other runs on the card is not
    /// comparable, so timing work stays at one.
    parallel: u64,
}

fn main() {
    // The exit code is the contract, so it is decided in one place: a panic
    // becomes `EXIT_ERROR` rather than Rust's 101, and so does an error out of
    // `run`. A soak driver reads the code, not the log.
    let code = match std::panic::catch_unwind(run) {
        Ok(Ok(())) => EXIT_OK,
        Ok(Err(why)) => {
            eprintln!("VIctory: {why:#}");
            EXIT_ERROR
        }
        Err(panic) => {
            // The panic hook has already printed whatever it knows; say the
            // one thing the hook cannot, which is that this is an exit code.
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic".into());
            eprintln!("VIctory: the harness panicked ({what}); exiting {}", EXIT_ERROR);
            EXIT_ERROR
        }
    };
    std::process::exit(code);
}

/// The work behind [`main`], so its errors are the exit code.
fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();
    let options = parse(std::env::args_os().skip(1))?;
    std::fs::create_dir_all(&options.out)
        .with_context(|| format!("creating {}", options.out.display()))?;
    // One deadline for the whole invocation, armed before any run starts.
    //
    // The budget is the work plus a generous margin: a trial gets `--for` and
    // then `--stall` of silence before it is killed, and a search has
    // `--trials` of them. Anything past that is not the title being slow, it is
    // the harness stuck, and the point of the watchdog is that the answer is
    // the same either way -- an exit code, never a job that never ends.
    {
        let per_trial = options.for_duration + options.stall;
        let trials = options.trials.unwrap_or(options.repeat.unwrap_or(1));
        let work = per_trial.saturating_mul(u32::try_from(trials).unwrap_or(u32::MAX));
        // The margin covers process start, the report and the joins; it is a
        // backstop, not a schedule, so it errs long.
        let budget = work.saturating_add(Duration::from_secs(60));
        let _watchdog = Watchdog::arm(budget);
        std::mem::forget(_watchdog);
    }
    // A search replaces the single run: it is the same trial, repeated over
    // mutated sessions, and it writes its own findings.
    if let Some(trials) = options.trials {
        let base = match &options.scenario {
            Some(path) => scenario::Scenario::load(path)
                .map_err(|why| anyhow::anyhow!("--scenario: {why}"))?,
            None => anyhow::bail!(
                "--trials needs --scenario: a search mutates a recorded session, so there \
                 has to be one to mutate"
            ),
        };
        let search = soak::Search {
            command: options.command.clone(),
            base,
            first_seed: options.seed,
            trials,
            out: options.out.clone(),
            per_trial: options.for_duration,
            stall: options.stall,
            leak: options.leak_mib << 20,
            shrink_rounds: options.shrink,
            budget: budget::Budget {
                vram: options.vram.unwrap_or(0),
                ram: options.ram,
                reserve_ram: options.reserve_ram,
                slots: options.slots,
                max_rss: options.max_rss,
            },
        };
        let found = soak::search(&search)?;
        for line in found.lines() {
            println!("{line}");
        }
        std::fs::write(options.out.join("search.txt"), found.lines().join("\n"))?;
        // A search exits zero whatever it found: "these seeds crash" is its
        // result, not its failure. A caller that wants the opposite reads
        // `search.txt`.
        return Ok(());
    }
    // The guard, before anything is launched: by the time a run has failed
    // an allocation the driver's decision is made, so the only useful moment
    // to check is this one.
    // `--vram 0` is "off", the same as `--no-vram`: zero is what the budget
    // uses for a guard that should not guard, and a caller that writes 0 to
    // mean "no minimum" should not be refused before every run.
    if let Some(reserve) = options.vram.filter(|reserve| *reserve > 0) {
        vram::may_run(reserve).map_err(|why| anyhow::anyhow!("--vram {reserve}: {why}"))?;
        if let Some(card) = vram::now() {
            println!(
                "vram          {} MiB free of {} MiB (reserving {reserve})",
                card.free(),
                card.total
            );
        }
    }
    // The host's own numbers, so a search's log says what it was admitted
    // against rather than leaving it to be inferred from a refusal.
    let budget = budget::Budget {
        vram: options.vram.unwrap_or(0),
        ram: options.ram,
        reserve_ram: options.reserve_ram,
        slots: options.slots,
        max_rss: options.max_rss,
    };
    for line in budget::lines(&budget) {
        println!("{line}");
    }
    // A repeat is the same single run, counted. It is not a search: nothing is
    // mutated, so every run is the same command and any difference between them
    // is the title's (or ours), which is the question.
    if let Some(times) = options.repeat
        && times > 1
    {
        return repeat(&options, &budget, times);
    }
    // The same admission a trial gets: a single run out of a full machine is
    // refused before it starts, not killed halfway.
    let place = budget::admit(&budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
    let report = soak(&options, budget.max_rss << 20)?;
    drop(place);
    write_report(&options.out, &report)?;
    for line in report.lines() {
        println!("{line}");
    }
    // A crash, a stall or a run we had to stop is a failure a script wants in
    // the exit code.
    if report.crashed || report.stalled || report.status.is_none_or(|s| !s.success()) {
        std::process::exit(EXIT_ERROR);
    }
    Ok(())
}

/// Runs the same command `times` times, `parallel` of them at a time, and
/// answers each attempt with its report.
///
/// One at a time is the careful mode: two runs of the same title at once
/// contend for the card and the cache, which adds a difference that is not the
/// title's, and a *number* measured that way is not comparable. More than one
/// is for the other question this mode exists to answer -- "does this fault
/// every time" -- where eight runs at once say it in the time one takes and the
/// contention is beside the point.
///
/// Results come back in attempt order whatever order they finished in, so the
/// printed log is stable and a diff of two soaks lines up.
fn batch(
    options: &Options,
    budget: &budget::Budget,
    times: u64,
    parallel: u64,
) -> Result<Vec<(u64, Report)>> {
    use std::sync::atomic::Ordering;
    let workers = parallel.clamp(1, times);
    if workers == 1 {
        let mut out = Vec::with_capacity(usize::try_from(times).unwrap_or(0));
        for attempt in 1..=times {
            let place = budget::admit(budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
            let report = soak(options, budget.max_rss << 20)?;
            drop(place);
            out.push((attempt, report));
        }
        return Ok(out);
    }
    // One admission for the whole batch, not one per run: the budget's slots
    // are what `--parallel` is spending, and admitting each run against a
    // machine that is already full of this batch's own runs would refuse the
    // second one.
    let place = budget::admit(budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
    let next = std::sync::atomic::AtomicU64::new(1);
    let collected: Mutex<Vec<(u64, Report)>> = Mutex::new(Vec::new());
    // The first failure stops the batch: one bad spawn is not something to
    // repeat seven more times, and the error has to reach the caller rather
    // than being swallowed by a worker thread.
    let failure: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next = &next;
            let collected = &collected;
            let failure = &failure;
            scope.spawn(move || loop {
                let attempt = next.fetch_add(1, Ordering::Relaxed);
                if attempt > times || failure.lock().is_some() {
                    break;
                }
                match soak(options, budget.max_rss << 20) {
                    Ok(report) => collected.lock().push((attempt, report)),
                    Err(why) => {
                        failure.lock().replace(why);
                        break;
                    }
                }
            });
        }
    });
    drop(place);
    if let Some(why) = failure.into_inner() {
        return Err(why);
    }
    let mut out = collected.into_inner();
    out.sort_by_key(|(attempt, _)| *attempt);
    Ok(out)
}

/// The mode that answers "is this flaky, and in what ratio", which a single
/// verdict cannot.
fn repeat(options: &Options, budget: &budget::Budget, times: u64) -> Result<()> {
    let mut seen: Vec<(&'static str, u64)> = Vec::new();
    // Where the stalled runs were waiting, and how often. A hang is only
    // actionable once it says what it was blocked on, and one run in eight is
    // far too rare to catch by watching the per-run lines scroll.
    let mut waits: Vec<(String, u64)> = Vec::new();
    let mut threads: Vec<(String, u64)> = Vec::new();
    let mut slowest = Duration::ZERO;
    // Where each run stopped, by name: `faulted` is not a diagnosis, and
    // "faulted at game+0x56a2090, 8 of 8" is. The site comes out of the
    // report's own first `VIctory:` line, which is the one that names the
    // module, the offset and the access.
    let mut sites: Vec<(String, u64)> = Vec::new();
    for (attempt, report) in batch(options, budget, times, options.parallel)? {
        slowest = slowest.max(report.ran);
        let reason = report.stop_reason();
        match seen.iter_mut().find(|(name, _)| *name == reason) {
            Some((_, count)) => *count += 1,
            None => seen.push((reason, 1)),
        }
        if !report.waiting_in.is_empty() {
            match waits.iter_mut().find(|(name, _)| *name == report.waiting_in) {
                Some((_, count)) => *count += 1,
                None => waits.push((report.waiting_in.clone(), 1)),
            }
        }
        // The same for each waiting thread: which one is stuck is the question
        // a stall raises, and `/proc/<pid>/wchan` only ever answered it for the
        // main thread.
        for thread in &report.waiting_threads {
            match threads.iter_mut().find(|(name, _)| name == thread) {
                Some((_, count)) => *count += 1,
                None => threads.push((thread.clone(), 1)),
            }
        }
        // One line per run, so a hang is visible while the loop is still going
        // rather than only in the summary.
        println!(
            "run {attempt}/{times}  {reason}  {:.1}s",
            report.ran.as_secs_f64()
        );
        if let Some(first) = report.tail.iter().find(|line| line.contains("VIctory:")) {
            println!("           {}", first.trim());
            // Tallied as well as printed: a hundred runs print the same line a
            // hundred times, and the question at the end is which sites, and
            // how many runs each. Normed to the text after `VIctory: ` so two
            // runs of one fault read as one row.
            let site = first
                .trim()
                .split_once("VIctory: ")
                .map_or("", |(_, rest)| rest)
                .to_owned();
            match sites.iter_mut().find(|(name, _)| *name == site) {
                Some((_, count)) => *count += 1,
                None => sites.push((site, 1)),
            }
        }
        // A stall's detail, at the moment it happens. The summary carries the
        // same rows, but a hundred-run search prints them minutes later, and the
        // question a watcher has is what THIS run was blocked on.
        for thread in &report.waiting_threads {
            println!("           {thread}");
        }
    }
    // Most frequent first, then by name, so the output is stable.
    seen.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let mut lines = vec![format!("repeat        {times} runs of the same command")];
    for (reason, count) in &seen {
        lines.push(format!(
            "  {reason:<24} {count:>4} of {times}  ({:.0}%)",
            100.0 * *count as f64 / times as f64
        ));
    }
    lines.push(format!(
        "verdict       {}",
        if seen.len() == 1 {
            "the same outcome every time".to_owned()
        } else {
            format!("NONDETERMINISTIC: {} different outcomes", seen.len())
        }
    ));
    // The waits, most frequent first: the answer to "what was it stuck on".
    waits.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (wait, count) in &waits {
        lines.push(format!("  waiting in    {wait} ({count} of {times})"));
    }
    threads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (thread, count) in &threads {
        lines.push(format!("  thread        {thread} ({count} of {times})"));
    }
    // Which fault, and in how many runs: the one line a bring-up reads first.
    sites.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (site, count) in &sites {
        lines.push(format!("  fault         {site} ({count} of {times})"));
    }
    // A batch's own fault sites, as a file the next batch can compare
    // against. `report.json` is the single-run report, so it cannot be the
    // baseline for a batch: a batch has many runs and many sites.
    let mut faults = std::fs::File::create(options.out.join("faults.txt"))?;
    for (site, count) in &sites {
        writeln!(faults, "{site}\t{count}\t{times}")?;
    }
    faults.flush()?;
    // Against a previous batch: what changed. The three answers a fix needs,
    // and each one is a line rather than a paragraph.
    if let Some(baseline) = &options.baseline {
        lines.extend(compare(baseline, &sites, times));
    }
    // The calls every traced run made in the same order, nearest the end: the
    // chain that led to where the batch stopped. Only from runs that wrote a
    // trace (`VICTORY_TRACE_CALLS=1`), and only when two or more did.
    let common = common_calls(&options.out);
    if !common.is_empty() {
        lines.push("common calls  (every traced run, nearest the end)".to_owned());
        for call in &common {
            lines.push(format!("  {call}"));
        }
    }
    lines.push(format!("slowest run   {:.1}s", slowest.as_secs_f64()));
    lines.push(format!(
        "budget        {} MiB VRAM, {} MiB RAM each",
        budget.vram, budget.ram
    ));
    for line in &lines {
        println!("{line}");
    }
    std::fs::write(options.out.join("repeat.txt"), lines.join("\n"))?;
    // A repeat exits non-zero only when the runs disagree: one outcome, however
    // bad, is a fact about the title and not a failure of the measurement.
    if seen.len() > 1 {
        std::process::exit(EXIT_ERROR);
    }
    Ok(())
}

/// What the harness saw.
struct Report {
    /// How long the workload ran.
    ran: Duration,
    /// The exit status, when it ended on its own.
    status: Option<std::process::ExitStatus>,
    /// Whether it faulted (a signal, or a panic in its output).
    crashed: bool,
    /// The last lines it printed, which is what a crash report needs.
    tail: VecDeque<String>,
    /// Whether its output stopped growing.
    stalled: bool,
    /// Where the child's main thread was waiting when it stalled, as
    /// `/proc/<pid>/wchan` names it. Empty when it did not stall, or where the
    /// host does not say.
    waiting_in: String,
    /// Every waiting thread at the moment of the stall, as `name channel`.
    /// Empty on a run that did not stall.
    waiting_threads: Vec<String>,
    /// Whether we stopped it ourselves, and why. A run we killed dies of
    /// `SIGKILL`, and reporting that signal back as the title's own fault
    /// would call a timeout a crash.
    stopped: Option<&'static str>,
    /// RSS at the start, the end, and the peak seen while sampling.
    rss_start: u64,
    rss_end: u64,
    rss_peak: u64,
    /// What the run cost on the CPU and on disk, as the difference between
    /// the sample taken when it started and the one taken when it ended.
    cost: sample::Sample,
    /// The frames it drew, from the timeline it wrote. Empty when it drew
    /// none, which is normal for a headless run.
    frames: sample::Frames,
    /// The signal it died of, when it did.
    signal: Option<i32>,
    /// What `--watch`'s address was mapped as, from the sample the reader
    /// thread took while the child was alive. It is `None` both when no
    /// address was asked about and when the process was never alive long
    /// enough to answer, so the report can only tell those apart by looking
    /// at the flag: a missing answer for an address someone asked about is
    /// itself the news.
    mapping: Option<String>,
    /// The address `--watch` asked about, so the report says *what was asked*
    /// as well as the answer: an address in no region is a fact, and a blank
    /// would not say which address it was blank for.
    watched: Option<u64>,
    /// Every distinct value the eight bytes at that address took while the
    /// run lasted, in order: what a guard held before it was tested.
    words: Vec<u64>,
}

impl Report {
    /// How this run ended, in a phrase stable enough to count.
    ///
    /// The single-run report is prose; counting needs one key per outcome, or
    /// "sometimes it faults and sometimes it hangs" cannot be said as a rate.
    /// The fault site is deliberately not in the key: a title that stops at two
    /// different int3s is one behaviour for this question.
    fn stop_reason(&self) -> &'static str {
        if let Some(reason) = self.stopped {
            return reason;
        }
        if self.crashed {
            return "faulted";
        }
        if self.stalled {
            return "stalled";
        }
        "exited"
    }

    /// The lines the report prints, one fact each.
    fn lines(&self) -> Vec<String> {
        let mut lines = vec![
            format!("ran           {:.1}s", self.ran.as_secs_f64()),
            match (self.status, self.signal) {
                (Some(status), _) => format!("exit          {status}"),
                (None, Some(signal)) => format!("signal        {signal}"),
                (None, None) => "exit          still running".to_owned(),
            },
            format!(
                "rss           {} MiB at start, {} MiB at end, {} MiB peak",
                self.rss_start >> 20,
                self.rss_end >> 20,
                self.rss_peak >> 20
            ),
        ];
        // What the run cost, formatted where a `Sample` is understood.
        lines.extend(self.cost.report_lines());
        // Frames only when the run drew some: a headless boot that never
        // presents has no rate, and "0.0 fps" would read as a stall.
        if let Some(frames) = sample::frame_line(&self.frames) {
            lines.push(format!("frames        {frames}"));
        }
        if self.stalled {
            lines.push(format!(
                "stalled       no output for {:.1}s",
                self.ran.as_secs_f64()
            ));
            // The clock says it hung; this says what for. Without a debugger on
            // this host there is no other answer to "what was it waiting on".
            if !self.waiting_in.is_empty() {
                lines.push(format!("waiting in    {}", self.waiting_in));
            }
            // Which threads, not just the main one: a process whose main thread
            // waits in a futex while a helper works is not stuck, and one field
            // cannot tell those apart.
            for thread in &self.waiting_threads {
                lines.push(format!("  thread      {thread}"));
            }
        }
        if let Some(reason) = self.stopped {
            lines.push(format!("stopped       {reason}"));
        }
        // Only printed when an address was asked about: a mapping line in
        // every report would be a fact nobody requested, and "not mapped" is
        // the answer for an address in no region rather than the absence of
        // one.
        if let Some(address) = self.watched {
            lines.push(format!(
                "mapping       {address:#x} -> {}",
                self.mapping.as_deref().unwrap_or("not mapped")
            ));
            let words: Vec<String> = self.words.iter().map(|w| format!("{w:#x}")).collect();
            if !words.is_empty() {
                lines.push(format!("word          {address:#x} was {}", words.join(" -> ")));
            }
        }
        // A crash report names the fault and the stack; these name the runtime
        // calls that led there, which is what a diagnosis actually needs. The
        // child prints them with the report, so they are already in the tail --
        // picking them out here is the difference between reading them and
        // scrolling a soak's output.
        if self.crashed {
            let calls: Vec<&String> = self
                .tail
                .iter()
                .filter(|l| l.trim().contains('!') && !l.trim().starts_with("last output"))
                .collect();
            if !calls.is_empty() {
                lines.push("runtime calls  (oldest first)".to_owned());
                for call in calls.iter().rev().take(8).rev() {
                    lines.push(format!("  {}", call.trim()));
                }
            }
            lines.push("verdict       CRASHED".to_owned());
        } else if self.stalled {
            lines.push("verdict       STALLED".to_owned());
        } else if let Some(reason) = self.stopped {
            lines.push(format!("verdict       STOPPED ({reason})"));
        } else {
            lines.push("verdict       ran".to_owned());
        }
        // What to do next, in one line each. This is the part a reader (or a
        // model) needs and cannot get from the raw report: the fault, the
        // stack and the arguments say *what happened*, and none of them says
        // *what that means*. Each hint below is a conclusion this harness can
        // actually draw from what it saw, and only printed when it applies.
        lines.extend(self.diagnosis());
        if !self.tail.is_empty() {
            // Colour escapes are stripped here too: the report is read by a
            // person or a model, and `\e[2m2026-…\e[0m` is neither. It also
            // makes two reports of two runs diffable.
            lines.push("last output:".to_owned());
            for line in &self.tail {
                lines.push(format!("  {}", strip_ansi(line)));
            }
        }
        lines
    }

    /// This report as one JSON object, so a script or a model reads facts
    /// instead of prose.
    ///
    /// `lines` is the same text `report.txt` holds; the fields beside it are
    /// the ones a caller branches on -- how it stopped, the fault site, the
    /// hints, and the cost. Everything here is what the harness measured;
    /// nothing is inferred about the title beyond what its own output said.
    fn json(&self, lines: &[String]) -> String {
        // Escaped by hand: the harness has no serde, and a report is one object
        // of strings and numbers.
        fn quoted(text: &str) -> String {
            let mut out = String::with_capacity(text.len() + 2);
            out.push('"');
            for c in text.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\t' => out.push_str("\\t"),
                    '\r' => out.push_str("\\r"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        }
        fn list(items: &[String]) -> String {
            let quoted: Vec<String> = items.iter().map(|i| quoted(i)).collect();
            format!("[{}]", quoted.join(","))
        }
        let hints: Vec<String> = lines
            .iter()
            .filter_map(|l| l.strip_prefix("hint          "))
            .map(strip_ansi)
            .collect();
        let fault = lines
            .iter()
            .find_map(|l| l.strip_prefix("fault at      "))
            .map(strip_ansi);
        format!(
            "{{\"verdict\":{},\"stopped\":{},\"fault\":{},\"hints\":{},\"lines\":{},\
             \"ran_s\":{:.3},\"exit\":{},\"signal\":{},\"crashed\":{},\"stalled\":{},\
             \"rss_start\":{},\"rss_end\":{},\"rss_peak\":{},\"cpu_s\":{:.3}}}",
            quoted(self.stop_reason()),
            quoted(self.stopped.unwrap_or("")),
            fault.map_or_else(|| "null".to_owned(), |f| quoted(&f)),
            list(&hints),
            list(lines),
            self.ran.as_secs_f64(),
            self.status
                .map(|s| s.code().unwrap_or(-1).to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.signal
                .map(|s| s.to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.crashed,
            self.stalled,
            self.rss_start,
            self.rss_end,
            self.rss_peak,
            self.cost.cpu_ticks as f64 / 100.0,
        )
    }

    /// What the run's own output means, one hint per conclusion.
    ///
    /// Deliberately narrow: a hint is printed only when the evidence for it is
    /// in the output this run captured, because a wrong hint costs more than no
    /// hint -- it sends the reader somewhere the fault is not.
    fn diagnosis(&self) -> Vec<String> {
        // Colour is stripped first. The child writes ANSI escapes through
        // `tracing`, so the raw text is `the title called _exit \e[3mcode\e[0m\e[2m=\e[0m-1`
        // and every `contains` below would miss: a hint that cannot match the
        // line it is about is worse than no hint, because it looks like the
        // fault has no explanation.
        let all = strip_ansi(&self.tail.iter().cloned().collect::<Vec<_>>().join("\n"));
        let mut out = Vec::new();
        // A fault site, named once: every later hint refers to it.
        if let Some(site) = all
            .lines()
            .find_map(|l| l.split_once("unhandled exception ").map(|(_, rest)| rest.to_owned()))
        {
            out.push(format!("fault at      {site}"));
        }
        if all.contains("0xc00000fd") {
            out.push(
                "hint          stack overflow: an unbounded recursion, not a bad pointer -- \
                 the frames above repeat, or a traced import recursed into itself"
                    .to_owned(),
            );
            out.push(
                "hint          if this build has VICTORY_TRACE_CALLS=1 set, re-run it with \
                 `VICTORY_TRACE_CALLS=0`: the trampoline is in every import's path"
                    .to_owned(),
            );
        }
        if all.contains("(read 0x0)") {
            out.push(
                "hint          a read at address 0: the callee dereferenced a null it was \
                 handed. The trace's argument column names which one"
                    .to_owned(),
            );
        }
        if all.contains("0x80000003") {
            out.push(
                "hint          an int3: the title's own __debugbreak. Its assert condition is \
                 what to find, not the break at this pc"
                    .to_owned(),
            );
        }
        if all.contains("unimplemented import") {
            out.push(
                "hint          an unimplemented import was called: that name is the work to do"
                    .to_owned(),
            );
        }
        // The title's own `_exit`, with the status it chose. A console status is
        // a number nobody can read; the name is the whole message, and a
        // deliberate exit with a failure status is a *different* problem from
        // a fault, which is what this line makes visible.
        if let Some(code) = all.lines().find_map(|l| {
            l.split_once("the title called _exit code=")
                .and_then(|(_, rest)| rest.trim().parse::<i64>().ok())
        }) {
            let status = code as u32;
            out.push(format!(
                "hint          the title exited deliberately with {status:#010x} ({}), \
                 not a fault",
                status_name(status)
            ));
        }
        if all.contains("(in ") {
            out.push(
                "hint          an export was resolved for a frame: that name is where to look"
                    .to_owned(),
            );
        }
        if let Some(signal) = self.signal {
            if signal == 9 || signal == 15 {
                out.push(format!(
                    "hint          signal {signal}: the harness stopped it (stall or timeout), \
                     so the exit is not the title's own"
                ));
            }
        }
        out
    }
}

/// `text` with ANSI SGR escapes removed.
///
/// A child's log is coloured when it thinks it is on a terminal, and a soak's
/// pipe still gets the escapes. They are noise for a reader and they break
/// string matching, so they go before anything looks at the text.
fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        // `ESC [` … a final byte in `@`..=`~` ends the sequence.
        if chars.next() == Some('[') {
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
        }
    }
    out
}

/// What every run that faulted did in common, from the traces it left.
///
/// The traces are the import trace's output, one file per run, and the chain
/// they share is the answer to "what led here": the calls a failing run and a
/// passing run differ on are the ones to suspect, and the calls *every* failing
/// run made are the ones that cannot be a coincidence.
///
/// Common-prefix-of-the-tail, not longest common subsequence: the end of the
/// list is the call nearest the fault, and a fault's cause is nearest its own
/// last call. Reading from the end, the first line that differs ends it.
fn common_calls(out: &Path) -> Vec<String> {
    let mut traces: Vec<Vec<String>> = Vec::new();
    let Ok(entries) = std::fs::read_dir(out) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("calls-") || !name.ends_with(".txt") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let lines: Vec<String> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.to_owned())
            .collect();
        if !lines.is_empty() {
            traces.push(lines);
        }
    }
    if traces.len() < 2 {
        // One trace is not a common chain, and calling it one would be a claim
        // the data does not support.
        return Vec::new();
    }
    let mut common: Vec<String> = Vec::new();
    let shortest = traces.iter().map(|t| t.len()).min().unwrap_or(0);
    for back in 1..=shortest {
        let candidate = &traces[0][traces[0].len() - back];
        if traces.iter().all(|t| &t[t.len() - back] == candidate) {
            common.push(candidate.clone());
        } else {
            break;
        }
    }
    common.reverse();
    // The tail nearest the fault is the part that explains it; a hundred lines
    // of startup chatter is a list nobody reads. Eight is what a reader (or a
    // model) can hold at once, and it is the end of the chain.
    let keep = common.len().saturating_sub(8);
    common.split_off(keep)
}

/// This batch's fault sites against a previous one's, as lines to print.
///
/// The baseline is a `report.json` (or the `repeat.txt` beside it): anything
/// with `"fault"` strings in it. Counting is by the fault's *text*, which
/// carries the module, the offset and the function's bounds -- so a fault that
/// merely moved by a byte is a new row, which is honest: it is a different
/// instruction.
///
/// Three answers, because those are the three the next decision needs:
///
/// - **gone**: sites the baseline had and this batch does not -- a fix landed,
///   or the fault moved earlier;
/// - **new**: sites this batch has and the baseline did not -- the fix moved
///   the fault, which is progress but not a fix;
/// - **still there**: sites in both, with how often each, so a rate that fell
///   from 6/6 to 1/6 reads as progress instead of "unchanged".
fn compare(baseline: &Path, sites: &[(String, u64)], times: u64) -> Vec<String> {
    // A batch writes `faults.txt` (site, count, runs); an older output has
    // only `report.json`, whose per-run lines spell a site after `fault at`.
    // Both are read, so a baseline can be either.
    let dir = if baseline.is_dir() {
        baseline.to_path_buf()
    } else {
        baseline.parent().unwrap_or(Path::new(".")).to_path_buf()
    };
    let mut before: Vec<String> = Vec::new();
    let faults = dir.join("faults.txt");
    if let Ok(text) = std::fs::read_to_string(&faults) {
        for line in text.lines() {
            if let Some((site, _)) = line.split_once('\t') {
                before.push(site.to_owned());
            }
        }
    } else {
        let report = if baseline.is_dir() {
            baseline.join("report.json")
        } else {
            baseline.to_path_buf()
        };
        let Ok(text) = std::fs::read_to_string(&report) else {
            return vec![format!(
                "baseline      {} could not be read, so there is nothing to compare",
                dir.display()
            )];
        };
        before = strip_ansi(&text)
            .lines()
            .filter_map(|l| l.trim().strip_prefix("fault at      "))
            .map(|l| l.to_owned())
            .collect();
    }
    // A batch's own summary rows live in `sites`, and its report.json may be
    // the single run's; take whichever is non-empty.
    let mut out = vec![format!("baseline      {}", dir.display())];
    let mut gone = 0;
    for old in &before {
        if !sites.iter().any(|(site, _)| site.trim_end_matches(|c: char| c == ')' || c.is_ascii_digit()) .contains(old.trim())) {
            out.push(format!("  gone        {old}"));
            gone += 1;
        }
    }
    let mut fresh = 0;
    for (site, count) in sites {
        let seen = before.iter().any(|old| site.contains(old.trim()));
        if seen {
            out.push(format!("  still there {site} ({count} of {times})"));
        } else {
            out.push(format!("  new         {site} ({count} of {times})"));
            fresh += 1;
        }
    }
    if gone == 0 && fresh == 0 && sites.is_empty() {
        out.push("  (no faults in either batch)".to_owned());
    }
    out
}

/// A console status code's name, for the statuses a bring-up actually meets.
///
/// `0x80000003` in an exit status reads as "-2147483645" until someone looks
/// it up; the name is the whole diagnosis and costs one match.
fn status_name(status: u32) -> &'static str {
    match status {
        0xC000_0005 => "access violation",
        0xC000_000D => "invalid parameter",
        0xC000_001D => "illegal instruction",
        0xC000_0094 => "integer divide by zero",
        0xC000_00FD => "stack overflow",
        0xC000_013A => "control-C exit",
        0xC000_0409 => "no memory",
        0x8000_0003 => "breakpoint / __debugbreak, which the title turned into _exit",
        0x8000_0004 => "single step",
        _ => "unrecognised status",
    }
}

/// The headless setting to give a child.
///
/// The harness runs headless by default -- no window, no surface, so a soak
/// can run on a machine with no display -- but it must not *override* an
/// explicit choice. It used to set VICTORY_HEADLESS=1 unconditionally, which
/// made the windowed path untestable from the harness even when the caller
/// exported VICTORY_HEADLESS=0. That path is where a boot that stops after
/// input setup needs looking at, so the value is inherited when set and
/// defaults to headless otherwise.
pub(crate) fn headless_setting() -> Option<String> {
    match std::env::var_os("VICTORY_HEADLESS") {
        Some(value) => Some(value.to_string_lossy().into_owned()),
        None => Some("1".to_owned()),
    }
}
/// Runs the workload and watches it.
fn soak(options: &Options, max_rss: u64) -> Result<Report> {
    let rss_start = resident();
    let began = Instant::now();
    let mut child = Command::new(&options.command[0])
        .args(&options.command[1..])
        // Its own process group, so the kill below reaches everything the
        // child started. `child.kill()` signals one process, and a workload
        // that forks -- a shell running the title, a launcher, anything that
        // daemonises -- leaves a grandchild holding the pipe open. The reader
        // thread then blocks on a pipe that will never close, and the harness
        // waits for a join that cannot finish. That is a hang with no exit
        // code, which is exactly what this must never do.
        .process_group(0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("RUST_BACKTRACE", "1")
        // A workload that draws into a window is not what this runs: the
        // harness is headless, so the child is told so and the layer honours
        // it (`VICTORY_HEADLESS` skips window creation).
        .envs(headless_setting().map(|v| ("VICTORY_HEADLESS", v)))
        // Each run's trace, in the output directory, named by when it started
        // so two runs never share a file. It is the *only* thing that says
        // which imports a run called and in what order, and a batch of them is
        // what `common_calls` reduces to the chain a fault has in common.
        .env("VICTORY_TRACE_FILE", options.out.join(format!(
            "calls-{}.txt",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_micros())
                .unwrap_or(0)
        )))
        // The title's input comes from the file when one was given, which is
        // what makes a soak finding reproducible rather than "it happened
        // once, in a street".
        .envs(
            options
                .scenario
                .as_ref()
                .map(|path| ("VICTORY_SCENARIO", path)),
        )
        .spawn()
        .with_context(|| format!("spawning {}", options.command[0].to_string_lossy()))?;

    // The output, kept as a ring so the report has the last lines and the
    // stall detector has a clock.
    let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let last = Arc::new(Mutex::new(Instant::now()));
    // The child's peak RSS. Sampled from the reader thread as well as the
    // polling loop below: a run shorter than one `--period` is never seen
    // alive by the loop, and its memory would be reported as the harness's
    // own.
    let peak = Arc::new(std::sync::atomic::AtomicU64::new(0));
    // The mapping of `--watch`'s address, taken the first time the child is
    // seen with it mapped. `None` means "not mapped when last sampled", which
    // is itself an answer once the run has ended.
    let seen_mapping: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let seen_word: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let watch = options.watch;
    let collector = {
        let tail = Arc::clone(&tail);
        let last = Arc::clone(&last);
        let peak = Arc::clone(&peak);
        let seen_mapping = Arc::clone(&seen_mapping);
        let seen_word = Arc::clone(&seen_word);
        let pid = child.id();
        let mut sinks: Vec<Box<dyn std::io::Read + Send>> = Vec::new();
        if let Some(out) = child.stdout.take() {
            sinks.push(Box::new(out));
        }
        if let Some(err) = child.stderr.take() {
            sinks.push(Box::new(err));
        }
        std::thread::spawn(move || {
            let readers: Vec<_> = sinks
                .into_iter()
                .map(|sink| {
                    let tail = Arc::clone(&tail);
                    let last = Arc::clone(&last);
                    let peak = Arc::clone(&peak);
                    let seen_mapping = Arc::clone(&seen_mapping);
                    // No `seen_word` clone here: the reader thread never
                    // records a watched word, and the clone it used to take
                    // shadowed the outer one (an unused variable warning) while
                    // costing an Arc bump per output sink.
                    std::thread::spawn(move || {
                        // RSS is sampled on a clock, not per line: reading
                        // `/proc/<pid>/status` for every line a chatty title prints
                        // is a file read per line, and the value cannot change
                        // faster than the sampler can read it anyway.
                        let mut last_sample = Instant::now() - RSS_SAMPLE;
                        for line in BufReader::new(sink).lines() {
                            let Ok(line) = line else { break };
                            if last_sample.elapsed() >= RSS_SAMPLE {
                                peak.fetch_max(soak::resident_of(pid), std::sync::atomic::Ordering::Relaxed);
                                last_sample = Instant::now();
                            }
                            // `--watch`: what the child has at that address,
                            // sampled here because this is the only moment
                            // `/proc/<pid>/maps` exists to answer.
                            if let Some(address) = watch {
                                let seen = seen_mapping.lock().clone();
                                if seen.is_none() {
                                    if let Some(what) = soak::mapping_of(pid, address) {
                                        *seen_mapping.lock() = Some(what);
                                    }
                                }

                            }
                            *last.lock() = Instant::now();
                            let mut tail = tail.lock();
                            // A ring buffer, not `Vec::remove(0)`: removing the
                            // front is a memmove of the whole tail, on every line.
                            if tail.len() == TAIL_LINES {
                                tail.pop_front();
                            }
                            tail.push_back(line);
                        }
                    })
                })
                .collect();
            for reader in readers {
                let _ = reader.join();
            }
        })
    };

    let profiled = options.cpu.then(|| Hotspots::start(options));
    // The counters a run is measured by, taken once here and once at the end:
    // the difference is what the run cost, and a running total would include
    // whatever the harness itself did.
    let cost_start = sample::Sample::take(child.id()).unwrap_or_default();
    // The last reading taken while the child was still alive. It has to be
    // captured *in* the loop: on the `--for` and stall paths the loop kills
    // the child, and a sample taken after that reads nothing (a `yes` that
    // burned a whole core for three seconds reported 0.00s of CPU).
    let mut cost_last = cost_start;
    let mut cost_sampled = Instant::now();
    let mut rss_peak = rss_start;
    let mut stalled = false;
    let mut waiting_in = String::new();
    let mut waiting_threads: Vec<String> = Vec::new();
    let mut stopped = None;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        rss_peak = rss_peak
            .max(soak::resident_of(child.id()))
            .max(peak.load(std::sync::atomic::Ordering::Relaxed));
        // On its own clock, not the poll's. The counters are cumulative, so
        // the *last* reading is the run's total -- but on the `--for` and
        // stall paths the loop kills the child, and whatever it read before
        // the kill is what the run is reported as having cost. With the poll
        // at its 250 ms default that made a killed run's CPU and I/O up to a
        // quarter second short. Ten milliseconds is two small file reads, so
        // it costs nothing a trial can notice and bounds the error.
        if cost_sampled.elapsed() >= SAMPLE_CLOCK {
            if let Some(now) = sample::Sample::take(child.id()) {
                cost_last = now;
            }
            cost_sampled = Instant::now();
        }
        // `--watch`: sampled here and not from the output readers, because a
        // title that prints nothing for 200 ms never reaches them — and the
        // value a guard holds in that window is the whole question. Every
        // distinct value is kept, in order: a flag that changes from 0 to 1
        // before it is tested says one thing, and one that is already 1 says
        // another.
        if let Some(address) = watch {
            if let Some(word) = soak::word_of(child.id(), address) {
                let mut seen = seen_word.lock();
                if seen.last() != Some(&word) {
                    seen.push(word);
                }
            }
        }
        // A run past its own ceiling is a leak, and killing it here is what
        // keeps one leak from being the machine's problem.
        if max_rss > 0 && soak::resident_of(child.id()) > max_rss {
            tracing::warn!(ceiling = max_rss, "killed a run past its RSS ceiling");
            end(&mut child);
            stopped = Some("past its RSS ceiling");
            break child.wait().ok();
        }
        if began.elapsed() > options.for_duration {
            end(&mut child);
            stopped = Some("ran past --for");
            break child.wait().ok();
        }
        // The stall clock is the last line that arrived, not the start of the
        // run: a run that is printing steadily is alive however long it goes.
        if last.lock().elapsed() > options.stall {
            stalled = true;
            // Sampled before the kill: `/proc/<pid>/wchan` is gone once the
            // process is.
            waiting_in = soak::wchan_of(child.id());
            waiting_threads = soak::threads_of(child.id());
            end(&mut child);
            // The kill is ours, so `stopped` has to say so: without it the
            // `SIGKILL` below reads as the title's own crash and the verdict
            // blames a hang on a fault, which are different bugs to chase.
            stopped = Some("stalled: no output");
            break child.wait().ok();
        }
        // Poll faster while the run is young. A fixed period is paid in full by
        // every short run, and a bring-up loop is made of short runs: at 250 ms
        // a batch of fifty 0.2 s boots costs twelve seconds of pure sleeping,
        // and every one of them is a number the loop is waiting on.
        std::thread::sleep(if options.period_set || began.elapsed() >= Duration::from_secs(2) {
            options.period
        } else {
            // The first two seconds are where a bring-up loop lives: a batch of
            // fifty 0.2 s boots would otherwise pay 250 ms of sleeping each,
            // and every one of them is a number the loop is waiting on. An
            // explicit `--period` opts out.
            options.period.min(Duration::from_millis(5))
        });
    };
    let ran = began.elapsed();
    // The child's last RSS, not this process's: the loop above samples the
    // child into `rss_peak`, so the last sample is the child's size at the
    // end. `resident()` reads the *harness's* own memory, which says the run
    // used four MiB however much the title took.
    let rss_peak = rss_peak
        .max(peak.load(std::sync::atomic::Ordering::Relaxed))
        .max(soak::resident_of(child.id()));
    let rss_end = if rss_peak > 0 { rss_peak } else { rss_start };
    // What the run cost: CPU and disk as the difference between the two
    // samples. Taken before `collector.join` so the child is still there to
    // read; `default()` covers a run that exited faster than one poll.
    let cost = cost_last.since(&cost_start);
    // Frames, from the timeline the child wrote. Absent is normal for a
    // headless run that drew nothing, and `frame_line` says nothing then
    // rather than reporting 0 fps.
    let frames = options
        .timeline
        .as_deref()
        .map(sample::Frames::load)
        .unwrap_or_default();
    let tail = tail.lock().clone();
    let _ = collector.join();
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
    // A panic in our own code prints `panicked at`, and it is a crash even
    // when the process then exits zero.
    let panicked = tail.iter().any(|l| l.contains("panicked at"));
    if let Some(profiler) = profiled {
        profiler.stop();
    }
    Ok(Report {
        ran,
        status,
        // A signal or a non-zero exit we did not cause is the title's own
        // fault. One we did cause — a timeout, a stall, an RSS kill — is not:
        // the child dies of `SIGKILL` either way, and blaming it for our
        // decision would make every long run look broken.
        crashed: (stopped.is_none()
            && (signal.is_some() || status.is_some_and(|s| !s.success())))
            || panicked,
        stopped,
        tail,
        stalled,
        waiting_in,
        waiting_threads,
        rss_start,
        rss_end,
        rss_peak,
        cost,
        frames,
        signal,
        watched: options.watch,
        // Taken from the sample the reader threads left behind: the child is
        // gone by now, so `/proc` has no answer left to give.
        mapping: seen_mapping.lock().clone(),
        words: seen_word.lock().clone(),
    })
}

/// How many of the child's last lines the report keeps.
///
/// A bring-up fault is diagnosed from the lines *before* it: which HLE calls
/// the title made, in what order, with what sizes. Forty is enough to see a
/// fault and too few to see its cause — the startup trace alone is longer —
/// so the report was throwing away the evidence it kept the fault for.
const TAIL_LINES: usize = 2000;

/// How often the reader thread samples the child's RSS.
///
/// A run's memory does not move faster than this, and a sample is a file read:
/// per-line sampling charged a chatty title for its verbosity and measured
/// nothing the next sample would not say again.
const RSS_SAMPLE: Duration = Duration::from_millis(50);


/// How often a run's own CPU and I/O counters are read while it is alive.
///
/// Tighter than the poll period, because the last reading before a killed run
/// is what that run is reported as having cost (see the loop in `soak`).
const SAMPLE_CLOCK: Duration = Duration::from_millis(10);

/// This process's resident set size, or 0 where the host does not say.
fn resident() -> u64 {
    memory_stats::memory_stats()
        .map(|stats| stats.physical_mem as u64)
        .unwrap_or(0)
}

/// The hotspot report, written when the run ends. The guard's `Drop`
/// writes it, which is `hotpath`'s contract: there is no accessor, so the
/// report happens when the guard goes out of scope.
///
/// `hotpath` measures the functions that were *instrumented* (`hotpath::main`
/// on an entry point, `measure_block!` around a section), and ranks them by
/// wall time and by time per call. That is the right shape for this harness:
/// what a soak wants is "which of our functions held the frame", not a signal
/// sampler's guess from an interrupted instruction pointer — and it costs
/// nothing on a build where it is not enabled.
///
/// The report is written to `hotspots.txt` (the ranking) and `hotspots.json`
/// (the same, for a script); a run with no instrumentation writes "nothing
/// instrumented" rather than an empty file, because an empty file looks like
/// a clean run.
struct Hotspots {
    /// Held so the guard lives as long as the run; dropping it writes the
    /// report beside `out`.
    guard: Option<hotpath::HotpathGuard>,
    out: PathBuf,
}

impl Hotspots {
    /// Starts sampling. `build` is the whole API: the guard samples while it
    /// lives and writes its report when dropped, which is why it is kept in a
    /// field rather than returned and forgotten.
    fn start(options: &Options) -> Hotspots {
        Hotspots {
            guard: Some(hotpath::HotpathGuardBuilder::new("victory-soak").build()),
            out: options.out.join("hotspots"),
        }
    }

    /// Drops the guard, which writes the report. The field is an `Option` so
    /// this can move out of `self`; no `drop` call is needed, because the value
    /// going out of scope at the end of this function *is* the drop.
    fn stop(self) {
        let _guard = self.guard;
        tracing::info!(
            dir = %self.out.display(),
            "hotspot report written (hotpath names its files)"
        );
    }
}

/// Writes `report` as `report.txt` beside the profilers' files, and a
/// machine-readable `report.json` a CI job can read.
fn write_report(out: &Path, report: &Report) -> Result<()> {
    let lines = report.lines();
    let mut text = std::fs::File::create(out.join("report.txt"))?;
    for line in &lines {
        writeln!(text, "{line}")?;
    }
    text.flush()?;
    std::fs::write(out.join("report.json"), report.json(&lines))?;
    Ok(())
}

/// The command line, with no dependencies: `--for`, `--stall`, `--out`,
/// `--no-cpu`, `--heap`, `--period`, then `--` and the workload.
fn parse(argv: impl Iterator<Item = std::ffi::OsString>) -> Result<Options> {
    let mut options = Options {
        command: Vec::new(),
        for_duration: Duration::from_secs(60),
        stall: Duration::from_secs(20),
        out: PathBuf::from("soak"),
        cpu: true,
        heap: false,
        scenario: None,
        trials: None,
        seed: 1,
        leak_mib: 4096,
        shrink: 40,
        slots: budget::Budget::default().slots,
        ram: budget::Budget::default().ram,
        reserve_ram: budget::Budget::default().reserve_ram,
        max_rss: budget::Budget::default().max_rss,
        // On by default at a gigabyte: a 4090 shared with a training job has
        // ~9 GiB free, and a run that wants more than it can have is the one
        // that takes the session with it.
        vram: Some(1024),
        timeline: None,
        period: Duration::from_millis(250),
        period_set: false,
        watch: None,
        repeat: None,
        parallel: 1,
        baseline: None,
    };
    let mut argv = argv.peekable();
    while let Some(arg) = argv.next() {
        let arg = arg.to_string_lossy().into_owned();
        let mut value = |what: &str| -> Result<String> {
            argv.next()
                .map(|v| v.to_string_lossy().into_owned())
                .with_context(|| format!("{what} needs a value"))
        };
        // A duration in seconds, fractions included: a bring-up run dies in a
        // fifth of a second, so a whole-second floor is most of what a stalled
        // batch costs. Only `value` reads `argv`; this parses what it returned.
        let mut seconds = |what: &str| -> Result<Duration> {
            duration_of(what, &value(what)?)
        };
        match arg.as_str() {
            "--" => {
                options.command.extend(argv);
                break;
            }
            "--for" => options.for_duration = seconds("--for")?,
            // Fractional, because a bring-up run dies in a fifth of a second:
            // `--stall 0.25` notices a hang before the next boot would start,
            // where `--stall 1` makes every stalled run cost a whole second.
            "--stall" => options.stall = seconds("--stall")?,
            "--out" => options.out = PathBuf::from(value("--out")?),
            "--timeline" => options.timeline = Some(PathBuf::from(value("--timeline")?)),
            "--period" => {
                options.period = Duration::from_millis(value("--period")?.parse()?);
                options.period_set = true;
            }
            "--watch" => {
                let text = value("--watch")?;
                let text = text.trim_start_matches("0x");
                options.watch = Some(
                    u64::from_str_radix(text, 16)
                        .with_context(|| format!("--watch wants a hex address, not `{text}`"))?,
                );
            }
            "--repeat" => options.repeat = Some(value("--repeat")?.parse()?),
            "--parallel" => options.parallel = value("--parallel")?.parse::<u64>()?.max(1),
            "--baseline" => options.baseline = Some(PathBuf::from(value("--baseline")?)),
            "--scenario" => options.scenario = Some(PathBuf::from(value("--scenario")?)),
            "--trials" => options.trials = Some(value("--trials")?.parse()?),
            "--seed" => options.seed = value("--seed")?.parse()?,
            "--leak" => options.leak_mib = value("--leak")?.parse()?,
            "--shrink" => options.shrink = value("--shrink")?.parse()?,
            "--slots" => options.slots = value("--slots")?.parse()?,
            "--ram" => options.ram = value("--ram")?.parse()?,
            "--reserve-ram" => options.reserve_ram = value("--reserve-ram")?.parse()?,
            "--max-rss" => options.max_rss = value("--max-rss")?.parse()?,
            "--vram" => options.vram = Some(value("--vram")?.parse()?),
            "--no-vram" => options.vram = None,
            "--no-cpu" => options.cpu = false,
            "--heap" => options.heap = true,
            "--help" | "-h" => {
                println!(
                    "victory-soak --for SECONDS --stall SECONDS --out DIR [--repeat N] [--parallel N] [--no-cpu] [--heap] \
                     [--scenario FILE] [--trials N] [--seed N] [--leak MiB] \
                     [--shrink N] [--vram MiB | --no-vram] [--slots N] \
                     [--ram MiB] [--reserve-ram MiB] [--max-rss MiB] [--period MS] \
                     -- COMMAND [ARGS...]"
                );
                std::process::exit(EXIT_OK);
            }
            other => anyhow::bail!("unknown argument {other}: see --help"),
        }
    }
    if options.command.is_empty() {
        anyhow::bail!("no command: pass `-- COMMAND [ARGS...]`");
    }
    Ok(options)
}

/// Whether this process is running under the harness, which is how a layer
/// knows not to create a window.
///
/// **No layer reads it today.** `VICTORY_HEADLESS` is set on every child, and
/// a scan of the workspace finds no reader outside this crate: the variable is
/// documented in `docs/architecture.md` as skipping window creation, but
/// nothing acts on it. So a soak of a title that opens a window will open one,
/// and the run will fail on a host with no display for a reason the report
/// calls the title's fault.
///
/// Kept because the contract is the right one and a consumer should use this
/// rather than re-reading the variable; the day one exists, this comment has to
/// change with it.
pub fn headless() -> bool {
    std::env::var_os("VICTORY_HEADLESS").is_some_and(|v| v != "0")
}

/// `text` as a duration in seconds, fractions included.
///
/// `--stall 0.25` is the point: a run that dies in 0.2 s has to be noticed
/// before the next one starts, and a whole-second floor makes every stalled
/// run in a batch cost a second of waiting.
fn duration_of(what: &str, text: &str) -> Result<Duration> {
    let secs: f64 = text
        .parse()
        .with_context(|| format!("{what} wants a number of seconds, not `{text}`"))?;
    if !(secs.is_finite() && secs >= 0.0) {
        anyhow::bail!("{what} wants a number of seconds >= 0, not `{text}`");
    }
    Ok(Duration::from_secs_f64(secs))
}

#[allow(dead_code)]
fn unused(_: AtomicBool) {}
