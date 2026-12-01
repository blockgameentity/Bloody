//! Command-line parsing for `victory-soak`.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};

use crate::budget;
use crate::run::EXIT_OK;

/// An address to watch in the child's address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchSpec {
    /// Absolute virtual address (`0x1471c1560`).
    Absolute(u64),
    /// RVA relative to the title's `mapped at 0x...` base (`+0x123456`).
    Rva(u64),
}

impl WatchSpec {
    pub fn parse(text: &str) -> Result<Self> {
        let trimmed = text.trim();
        if let Some(rest) = trimmed.strip_prefix('+') {
            let hex = rest.trim_start_matches("0x").trim_start_matches("0X");
            let rva = u64::from_str_radix(hex, 16)
                .with_context(|| format!("--watch wants a hex RVA after '+', not `{text}`"))?;
            return Ok(WatchSpec::Rva(rva));
        }
        let hex = trimmed.trim_start_matches("0x").trim_start_matches("0X");
        let addr = u64::from_str_radix(hex, 16)
            .with_context(|| format!("--watch wants a hex address or +RVA, not `{text}`"))?;
        Ok(WatchSpec::Absolute(addr))
    }

    pub fn label(&self) -> String {
        match self {
            WatchSpec::Absolute(addr) => format!("{addr:#x}"),
            WatchSpec::Rva(rva) => format!("+{rva:#x}"),
        }
    }

    pub fn resolve(&self, image_base: Option<u64>) -> Option<u64> {
        match self {
            WatchSpec::Absolute(addr) => Some(*addr),
            WatchSpec::Rva(rva) => image_base.map(|base| base.wrapping_add(*rva)),
        }
    }
}

/// What a run is asked to do.
pub struct Options {
    pub command: Vec<std::ffi::OsString>,
    pub for_duration: Duration,
    pub stall: Duration,
    pub out: PathBuf,
    pub cpu: bool,
    pub heap: bool,
    pub scenario: Option<PathBuf>,
    pub trials: Option<u64>,
    pub seed: u64,
    pub slots: u64,
    pub ram: u64,
    pub reserve_ram: u64,
    pub max_rss: u64,
    pub leak_mib: u64,
    pub shrink: u32,
    pub dedup: bool,
    pub vram: Option<u64>,
    pub timeline: Option<PathBuf>,
    pub period: Duration,
    pub period_set: bool,
    pub watches: Vec<WatchSpec>,
    pub stop_on: Option<String>,
    pub fail_fast: bool,
    pub repeat: Option<u64>,
    pub baseline: Option<PathBuf>,
    pub parallel: u64,
    pub disasm: bool,
    pub break_rva: Option<String>,
    pub hle_ret: Option<String>,
    pub patch: Option<String>,
    pub build: bool,
}

/// Parses CLI arguments for `victory-soak`.
pub fn parse(argv: impl Iterator<Item = std::ffi::OsString>) -> Result<Options> {
    let default_budget = budget::Budget::default();
    let mut options = Options {
        command: Vec::new(),
        for_duration: Duration::from_secs(60),
        stall: Duration::from_secs(20),
        out: PathBuf::from("soak"),
        // Opt-in: `hotpath` instruments `victory-soak` itself, not the child.
        cpu: false,
        heap: false,
        scenario: None,
        trials: None,
        seed: 1,
        leak_mib: 4096,
        shrink: 40,
        dedup: true,
        slots: default_budget.slots,
        ram: default_budget.ram,
        reserve_ram: default_budget.reserve_ram,
        max_rss: default_budget.max_rss,
        vram: Some(1024),
        timeline: None,
        period: Duration::from_millis(250),
        period_set: false,
        watches: Vec::new(),
        stop_on: None,
        fail_fast: false,
        repeat: None,
        parallel: 1,
        baseline: None,
        disasm: true,
        break_rva: None,
        hle_ret: None,
        patch: None,
        build: false,
    };
    let mut argv = argv.peekable();
    while let Some(arg) = argv.next() {
        let arg = arg.to_string_lossy().into_owned();
        let mut value = |what: &str| -> Result<String> {
            argv.next()
                .map(|v| v.to_string_lossy().into_owned())
                .with_context(|| format!("{what} needs a value"))
        };
        let mut seconds = |what: &str| -> Result<Duration> { duration_of(what, &value(what)?) };
        match arg.as_str() {
            "--" => {
                options.command.extend(argv);
                break;
            }
            "--for" => options.for_duration = seconds("--for")?,
            "--stall" => options.stall = seconds("--stall")?,
            "--out" => options.out = PathBuf::from(value("--out")?),
            "--timeline" => options.timeline = Some(PathBuf::from(value("--timeline")?)),
            "--period" => {
                options.period = Duration::from_millis(value("--period")?.parse()?);
                options.period_set = true;
            }
            "--watch" => {
                let text = value("--watch")?;
                for part in text.split(',').filter(|p| !p.trim().is_empty()) {
                    options.watches.push(WatchSpec::parse(part)?);
                }
            }
            "--repeat" => options.repeat = Some(value("--repeat")?.parse()?),
            "--parallel" => options.parallel = value("--parallel")?.parse::<u64>()?.max(1),
            "--stop-on" => options.stop_on = Some(value("--stop-on")?),
            "--fail-fast" => options.fail_fast = true,
            "--baseline" => options.baseline = Some(PathBuf::from(value("--baseline")?)),
            "--scenario" => options.scenario = Some(PathBuf::from(value("--scenario")?)),
            "--trials" => options.trials = Some(value("--trials")?.parse()?),
            "--seed" => options.seed = value("--seed")?.parse()?,
            "--leak" => options.leak_mib = value("--leak")?.parse()?,
            "--shrink" => options.shrink = value("--shrink")?.parse()?,
            "--dedup" => options.dedup = true,
            "--no-dedup" => options.dedup = false,
            "--slots" => options.slots = value("--slots")?.parse()?,
            "--ram" => options.ram = value("--ram")?.parse()?,
            "--reserve-ram" => options.reserve_ram = value("--reserve-ram")?.parse()?,
            "--max-rss" => options.max_rss = value("--max-rss")?.parse()?,
            "--vram" => options.vram = Some(value("--vram")?.parse()?),
            "--no-vram" => options.vram = None,
            "--cpu" => options.cpu = true,
            "--no-cpu" => options.cpu = false,
            "--disasm" => options.disasm = true,
            "--no-disasm" => options.disasm = false,
            "--break" => options.break_rva = Some(value("--break")?),
            "--hle-ret" => options.hle_ret = Some(value("--hle-ret")?),
            "--patch" => options.patch = Some(value("--patch")?),
            "--build" => options.build = true,
            "--heap" => options.heap = true,
            "--help" | "-h" => {
                println!(
                    "victory-soak --for SECONDS --stall SECONDS --out DIR [--repeat N] [--parallel N] \
                     [--baseline PATH] [--watch ADDR|+RVA[,...]] [--cpu | --no-cpu] [--heap] \
                     [--scenario FILE] [--trials N] [--seed N] [--leak MiB] [--shrink N] \
                     [--dedup | --no-dedup] [--vram MiB | --no-vram] [--slots N] \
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

/// `text` as a duration in seconds, fractions included.
pub fn duration_of(what: &str, text: &str) -> Result<Duration> {
    let secs: f64 = text
        .parse()
        .with_context(|| format!("{what} wants a number of seconds, not `{text}`"))?;
    if !(secs.is_finite() && secs >= 0.0) {
        anyhow::bail!("{what} wants a number of seconds >= 0, not `{text}`");
    }
    Ok(Duration::from_secs_f64(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_spec_parses_absolute_and_rva() {
        assert_eq!(
            WatchSpec::parse("0x1471c1560").unwrap(),
            WatchSpec::Absolute(0x1471c1560)
        );
        assert_eq!(WatchSpec::parse("+0x1234").unwrap(), WatchSpec::Rva(0x1234));
        assert_eq!(
            WatchSpec::Rva(0x100).resolve(Some(0x140000000)),
            Some(0x140000100)
        );
        assert_eq!(WatchSpec::Rva(0x100).resolve(None), None);
    }

    #[test]
    fn duration_of_accepts_fractions_and_rejects_negatives() {
        assert_eq!(
            duration_of("--stall", "0.25").unwrap(),
            Duration::from_millis(250)
        );
        assert!(duration_of("--stall", "-1").is_err());
        assert!(duration_of("--stall", "nan").is_err());
    }
}
