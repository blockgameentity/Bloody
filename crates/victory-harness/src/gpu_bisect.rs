//! GPU submission bisection (`--bisect-gpu`).
//!
//! First classify the fault by removing one command group, then binary-search
//! the command indices in that group. Every attempt uses the same gates and
//! timing as the baseline and leaves its complete report for inspection.

use std::time::Duration;

use anyhow::{Result, bail};

use crate::budget::Budget;
use crate::cli::Options;
use crate::report::{Report, json_list, json_quoted};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Group {
    All,
    Passes,
    Draws,
    Clears,
    Barriers,
}

impl Group {
    fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Passes => "passes",
            Self::Draws => "draws",
            Self::Clears => "clears",
            Self::Barriers => "barriers",
        }
    }
}

struct Trial {
    spec: String,
    bad: bool,
    verdict: String,
    submission: String,
    frames: u64,
}

pub fn run(options: &Options, budget: &Budget) -> Result<()> {
    std::fs::create_dir_all(&options.out)?;
    let mut log = Vec::new();
    let baseline = trial(options, budget, "baseline", None)?;
    if !baseline.bad {
        bail!(
            "--bisect-gpu needs a failing baseline; this run was {}",
            baseline.verdict
        );
    }
    log.push(line(&baseline));
    if !baseline.submission.is_empty() {
        log.push(format!("stuck         {}", baseline.submission));
    }

    let mut useful = Vec::new();
    for group in [Group::Passes, Group::Draws, Group::Clears, Group::Barriers] {
        let spec = format!("{}:all", group.name());
        let result = trial(options, budget, &spec, Some(&spec))?;
        log.push(line(&result));
        if !result.bad {
            useful.push(group);
        }
    }
    let mut first_bad = None;
    for group in useful {
        let count = command_count(&baseline.submission, group);
        if count == 0 {
            log.push(format!("note          {} disappeared without {} commands, but the baseline summary names none", group.name(), group.name()));
            continue;
        }
        let found = isolate(options, budget, group, count, &mut log)?;
        first_bad.get_or_insert(found);
    }
    if first_bad.is_none() {
        let result = trial(options, budget, "all:all", Some("all:all"))?;
        log.push(line(&result));
        if !result.bad {
            log.push("verdict       NON-GPU: removing the whole submission clears the failure; inspect CPU-side command recording or resource lifetime".to_owned());
        } else {
            log.push("verdict       INCONCLUSIVE: no command group removes the failure".to_owned());
        }
    } else {
        if let Some((group, range)) = first_bad {
            log.push(format!("first_bad     {group}:{range}"));
        }
    }
    let text = log.join("\n") + "\n";
    print!("{text}");
    std::fs::write(options.out.join("gpu-bisect.txt"), &text)?;
    std::fs::write(
        options.out.join("gpu-bisect.json"),
        format!(
            "{{\"baseline\":{},\"steps\":{}}}",
            json_quoted(&baseline.verdict),
            json_list(&log)
        ),
    )?;
    Ok(())
}

fn isolate(
    options: &Options,
    budget: &Budget,
    group: Group,
    count: usize,
    log: &mut Vec<String>,
) -> Result<(String, String)> {
    let mut lower = 0usize;
    let mut upper = count - 1;
    while lower < upper {
        let middle = lower + (upper - lower) / 2;
        let spec = format!("{}:{lower}..{middle}", group.name());
        let result = trial(options, budget, &spec, Some(&spec))?;
        log.push(line(&result));
        if result.bad {
            lower = middle + 1;
        } else {
            upper = middle;
        }
    }
    let spec = format!("{}:{lower}..{lower}", group.name());
    let result = trial(options, budget, &spec, Some(&spec))?;
    log.push(line(&result));
    if result.bad {
        log.push(format!(
            "note          {spec} is required to reproduce, not sufficient alone"
        ));
    }
    Ok((group.name().to_owned(), lower.to_string()))
}

fn trial(base: &Options, budget: &Budget, name: &str, filter: Option<&str>) -> Result<Trial> {
    let mut options = base.clone();
    options.out = base.out.join(safe_name(name));
    options.for_duration = options.for_duration.min(Duration::from_secs(20));
    options.stall = options.stall.min(options.for_duration);
    options.disasm = false;
    options.diff = None;
    options.baseline = None;
    options.frame_dump = true;
    std::fs::create_dir_all(&options.out)?;
    let env = filter
        .map(|value| vec![("VICTORY_GPU_FILTER", value)])
        .unwrap_or_default();
    let report = crate::soak_run::soak_with_env(&options, budget.max_rss << 20, 1, &env)?;
    crate::report::write_report(&options.out, &report, &[], &[])?;
    let bad = failed(&report, &options);
    Ok(Trial {
        spec: filter.unwrap_or("baseline").to_owned(),
        bad,
        verdict: report.stop_reason().to_owned(),
        submission: report.stuck_submission().unwrap_or_default(),
        frames: report.presented(),
    })
}

pub(crate) fn failed(report: &Report, options: &Options) -> bool {
    report.crashed
        || report.stalled
        || report.lost.any()
        || !report.gates_passed(options)
        || (report.stopped != Some("ran past --for")
            && report.status.is_none_or(|status| !status.success()))
}

fn command_count(submission: &str, group: Group) -> usize {
    if group == Group::All {
        return 1;
    }
    let counts = submission.split_whitespace().next().unwrap_or_default();
    let needle = match group {
        Group::Passes => "begin_target",
        Group::Draws => "draw",
        Group::Clears => "clear_target",
        Group::Barriers => "barrier",
        Group::All => unreachable!(),
    };
    counts
        .split(',')
        .filter_map(|part| {
            let (name, count) = part.trim().split_once('=')?;
            let is_draw = matches!(
                name,
                "draw" | "draw_indexed" | "multi_draw" | "multi_draw_indexed"
            );
            (name == needle || (group == Group::Draws && is_draw))
                .then(|| count.parse::<usize>().ok())
                .flatten()
        })
        .sum()
}

fn line(trial: &Trial) -> String {
    format!(
        "step          {:<24} {:<12} frames={} {}",
        trial.spec,
        if trial.bad { "bad" } else { "good" },
        trial.frames,
        trial.verdict
    )
}

fn safe_name(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::process::Command;

    #[test]
    fn reads_the_first_nonempty_stuck_submission() {
        let mut report = Report::empty_for_tests();
        report.tail = VecDeque::from([
            "WARN still waiting for a timeline value wanted=4 at=3 submission=\"\"".to_owned(),
            "WARN still waiting for a timeline value wanted=4 at=3 submission=\"begin_target=2,draw=3,clear_target=1 list0=[draw]\"".to_owned(),
        ]);
        let submission = report.stuck_submission().unwrap_or_default();
        assert_eq!(command_count(&submission, Group::Passes), 2);
        assert_eq!(command_count(&submission, Group::Draws), 3);
        assert_eq!(command_count(&submission, Group::Clears), 1);
        assert_eq!(command_count(&submission, Group::Barriers), 0);
        assert_eq!(command_count("draw=2,draw_indexed=4", Group::Draws), 6);
    }

    #[test]
    fn a_timeout_is_good_but_a_stall_or_crash_is_bad() {
        let mut report = Report::empty_for_tests();
        report.stopped = Some("ran past --for");
        report.status = Command::new("false").status().ok();
        let options = crate::cli::parse(
            [
                std::ffi::OsString::from("--"),
                std::ffi::OsString::from("false"),
            ]
            .into_iter(),
        )
        .unwrap();
        assert!(!failed(&report, &options));
        report.stalled = true;
        assert!(failed(&report, &options));
        report.stalled = false;
        report.crashed = true;
        assert!(failed(&report, &options));
    }

    #[test]
    fn empty_summary_has_no_commands() {
        assert_eq!(command_count("", Group::Draws), 0);
        assert_eq!(command_count("begin_target=1", Group::Draws), 0);
    }
}
