//! What one trial of a soak search costs before its child has done anything.
//!
//! A search pays the per-trial setup on every seed, and for a trial whose child
//! exits at once it is most of the trial. This measures the setup on its own,
//! the child with no setup at all (`true` spawned from a command built
//! once), and the two together, so the setup is a number rather than a guess:
//!
//! - `fresh`  what `soak::trial` does: `Command::new`, the argv, two `format!`
//!   paths, an env-var read, the pipes and the process group, per trial.
//! - `cached` the same with the one env var printed once (`OnceLock`), to show
//!   what the per-trial read alone is worth.
//! - `child`  a pre-built command spawned and waited for, 20 times: what a
//!   trial costs with no setup, so `fresh+child - child` is the setup's share.
//!
//! `Command` is not `Clone` (measured: `base.clone()` clones the `&Command`),
//! so a search cannot build one command and clone it per trial. What is left of
//! the list in `PLAN`'s trial work is timed here; the rest is not there to take.
//!
//! Run: `cargo bench -p victory-harness -- trial` (three times: median + spread).
#![allow(dead_code)]

use std::ffi::OsString;
use std::hint::black_box;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Instant;

#[cfg(unix)]
use std::os::unix::process::CommandExt;

/// Trials one sample runs.
const TRIALS: u64 = 20;
/// Samples timed; the report is the median and the range.
const ROUNDS: usize = 11;

struct Ctx {
    out: PathBuf,
    argv: Vec<OsString>,
    once: OnceLock<String>,
}

impl Ctx {
    fn new() -> Ctx {
        Ctx {
            out: std::env::temp_dir().join("victory-trial-bench"),
            argv: vec![OsString::from("true")],
            once: OnceLock::new(),
        }
    }

    fn headless(&self) -> Option<String> {
        match std::env::var_os("VICTORY_HEADLESS") {
            Some(value) => Some(value.to_string_lossy().into_owned()),
            None => Some("1".to_owned()),
        }
    }

    fn headless_once(&self) -> Option<String> {
        Some(self.once.get_or_init(|| "1".to_owned()).clone())
    }

    /// The command every trial starts from, without the two seed-named names.
    fn base(&self, headless: Option<String>) -> Command {
        let mut cmd = Command::new(&self.argv[0]);
        cmd.args(&self.argv[1..])
            .envs(headless.map(|v| ("VICTORY_HEADLESS", v)))
            .env("RUST_BACKTRACE", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);
        cmd
    }

    /// The command for one trial, everything built per trial (what it was).
    fn fresh(&self, seed: u64) -> (Command, PathBuf) {
        let path = self.out.join(format!("trial-{seed}.txt"));
        let mut cmd = Command::new(&self.argv[0]);
        cmd.args(&self.argv[1..])
            .env("VICTORY_SCENARIO", &path)
            .envs(self.headless().map(|v| ("VICTORY_HEADLESS", v)))
            .env(
                "VICTORY_TRACE_FILE",
                self.out.join(format!("calls-{seed}.txt")),
            )
            .env("RUST_BACKTRACE", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);
        (cmd, path)
    }

    /// The same with the env var printed once.
    fn cached(&self, seed: u64) -> (Command, PathBuf) {
        let path = self.out.join(format!("trial-{seed}.txt"));
        let mut cmd = self.base(self.headless_once());
        cmd.env("VICTORY_SCENARIO", &path).env(
            "VICTORY_TRACE_FILE",
            self.out.join(format!("calls-{seed}.txt")),
        );
        (cmd, path)
    }
}

/// Median and range of `ROUNDS` samples of `f`, each one `TRIALS` trials, in ms
/// per trial.
fn sample(mut f: impl FnMut()) -> (f64, f64, f64) {
    f();
    let mut samples = [f64::NAN; ROUNDS];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..TRIALS {
            f();
        }
        *sample = start.elapsed().as_secs_f64() * 1000.0 / TRIALS as f64;
    }
    samples.sort_by(f64::total_cmp);
    (
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
    )
}

fn report(name: &str, (m, lo, hi): (f64, f64, f64)) {
    println!(
        "{name:<22} {m:8.3} ms/trial   (min {lo:.3}, max {hi:.3}, spread {:.3})",
        hi - lo
    );
}

fn main() {
    let ctx = Ctx::new();
    let _ = std::fs::create_dir_all(&ctx.out);
    // One command, spawned again and again: `Command::spawn` takes `&mut self`,
    // so this is the child with no per-trial setup at all.
    let mut built = ctx.base(ctx.headless_once());

    report(
        "fresh setup",
        sample(|| {
            black_box(ctx.fresh(black_box(0)));
        }),
    );
    report(
        "cached-env setup",
        sample(|| {
            black_box(ctx.cached(black_box(0)));
        }),
    );
    report(
        "child only",
        sample(|| {
            let mut child = built.spawn().expect("true");
            black_box(child.wait().expect("reaped"));
        }),
    );
    report(
        "fresh + child",
        sample(|| {
            let (mut cmd, path) = ctx.fresh(black_box(0));
            let mut child = cmd.spawn().expect("true");
            black_box((child.wait().expect("reaped"), path));
        }),
    );
    report(
        "cached-env + child",
        sample(|| {
            let (mut cmd, path) = ctx.cached(black_box(0));
            let mut child = cmd.spawn().expect("true");
            black_box((child.wait().expect("reaped"), path));
        }),
    );
}
