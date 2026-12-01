//! `victory-soak`: run something, headless, and report what went wrong.

use std::time::Duration;

use anyhow::{Context, Result};
use victory_core::scenario;

mod budget;
mod cli;
mod gpu_lines;
mod procfs;
mod repeat;
mod report;
mod run;
mod sample;
mod soak;
mod soak_run;
mod vram;

use run::{EXIT_ERROR, EXIT_OK, Watchdog};

fn main() {
    let code = match std::panic::catch_unwind(run) {
        Ok(Ok(())) => EXIT_OK,
        Ok(Err(why)) => {
            eprintln!("VIctory: {why:#}");
            EXIT_ERROR
        }
        Err(panic) => {
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic".into());
            eprintln!(
                "VIctory: the harness panicked ({what}); exiting {}",
                EXIT_ERROR
            );
            EXIT_ERROR
        }
    };
    std::process::exit(code);
}

fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();
    let options = cli::parse(std::env::args_os().skip(1))?;
    std::fs::create_dir_all(&options.out)
        .with_context(|| format!("creating {}", options.out.display()))?;

    {
        let per_trial = options.for_duration + options.stall;
        let trials = options.trials.unwrap_or(options.repeat.unwrap_or(1));
        let work = per_trial.saturating_mul(u32::try_from(trials).unwrap_or(u32::MAX));
        let budget = work.saturating_add(Duration::from_secs(60));
        let _watchdog = Watchdog::arm(budget);
        std::mem::forget(_watchdog);
    }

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
            dedup: options.dedup,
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
        return Ok(());
    }

    if let Some(reserve) = options.vram.filter(|reserve| *reserve > 0) {
        vram::may_run(reserve).map_err(|why| anyhow::anyhow!("--vram {reserve}: {why}"))?;
        if let Some(card) = vram::cached() {
            println!(
                "vram          {} MiB free of {} MiB (reserving {reserve})",
                card.free(),
                card.total
            );
        }
    }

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

    if let Some(times) = options.repeat
        && times > 1
    {
        return repeat::repeat(&options, &budget, times);
    }

    let place = budget::admit(&budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
    let report = soak_run::soak(&options, budget.max_rss << 20, 1)?;
    drop(place);
    report::write_report(&options.out, &report)?;
    for line in report.lines() {
        println!("{line}");
    }
    if !report.passed_early
        && (report.crashed || report.stalled || report.status.is_none_or(|s| !s.success()))
    {
        std::process::exit(EXIT_ERROR);
    }
    Ok(())
}

/// The headless setting to give a child (`1` by default unless caller exported `VICTORY_HEADLESS`).
pub(crate) fn headless_setting() -> Option<String> {
    match std::env::var_os("VICTORY_HEADLESS") {
        Some(value) => Some(value.to_string_lossy().into_owned()),
        None => Some("1".to_owned()),
    }
}

/// Whether this process is running under the harness in headless mode.
#[allow(dead_code)]
pub fn headless() -> bool {
    std::env::var_os("VICTORY_HEADLESS").is_some_and(|v| v != "0")
}
