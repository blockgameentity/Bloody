//! `victory sass-board`: the near-native SASS scoreboard from a run's
//! `VICTORY_GPL=0 VICTORY_SHADER_STATS=1` log lines, joined with the console
//! program sizes in `shaders.rpf`. CPU only: reads logs and the archive.
//!
//! ```
//! victory sass-board <run-dir> [--top 25] [--json]
//! victory sass-board --diff <runA> <runB> [--json]
//! victory sass-board <run> --gate <baseline> --max-regress 5
//! ```

mod board;
pub(crate) mod console;
mod diff;
pub(crate) mod parse;

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Result;

#[derive(clap::Args, Debug)]
pub struct Args {
    /// Run directories (or run logs): one to rank, two with `--diff`.
    pub runs: Vec<PathBuf>,
    /// Per-pipeline deltas of `<runA> <runB>` over the shared set.
    #[arg(long)]
    pub diff: bool,
    /// Compare the run against this baseline; exit non-zero on regression.
    #[arg(long, value_name = "BASELINE")]
    pub gate: Option<PathBuf>,
    /// Gate threshold in percent (total SASS, total spills, any top-50 shader).
    #[arg(long, default_value_t = 0.0)]
    pub max_regress: f64,
    /// Rows to print.
    #[arg(long, default_value_t = 25)]
    pub top: usize,
    /// Machine-readable output.
    #[arg(long)]
    pub json: bool,
    /// `shaders.rpf` for the console sizes (default: the configured game's).
    #[arg(long)]
    pub rpf: Option<PathBuf>,
    /// Skip the console size (no archive scan).
    #[arg(long)]
    pub no_console: bool,
    /// Cache of console sizes by hash, read and extended by this tool.
    #[arg(long)]
    pub console_cache: Option<PathBuf>,
}

fn build(path: &Path, a: &Args) -> Result<Vec<board::Row>> {
    let run = parse::load(path)?;
    let mut table = console::Table::new();
    if !a.no_console {
        let hashes: HashSet<String> = run
            .stats
            .iter()
            .flat_map(|s| parse::components(&s.pipeline))
            .map(|c| c.hash)
            .collect();
        table = a.console_cache.as_deref().map(console::load_cache).unwrap_or_default();
        let missing: HashSet<String> = hashes.into_iter().filter(|h| !table.contains_key(h)).collect();
        if !missing.is_empty() {
            match console::find_rpf(a.rpf.clone()) {
                Some(rpf) => {
                    table.extend(console::scan(&rpf, &missing)?);
                    if let Some(c) = &a.console_cache {
                        console::save_cache(c, &table)?;
                    }
                }
                None => eprintln!("sass-board: no shaders.rpf found; console sizes left out (--rpf)"),
            }
        }
    }
    let mut rows = board::rows(&run, &table);
    board::rank(&mut rows);
    Ok(rows)
}

/// Returns the process exit code.
pub fn run(a: Args) -> Result<i32> {
    if a.diff {
        anyhow::ensure!(a.runs.len() == 2, "--diff takes <runA> <runB>");
        let d = diff::diff(&build(&a.runs[0], &a)?, &build(&a.runs[1], &a)?);
        if a.json {
            println!("{}", serde_json::to_string_pretty(&d)?);
        } else {
            print!("{}", diff::render(&d, a.top));
        }
        return Ok(0);
    }
    anyhow::ensure!(a.runs.len() == 1, "give one run directory (two with --diff)");
    let rows = build(&a.runs[0], &a)?;
    let Some(base) = &a.gate else {
        if a.json {
            let t = board::totals(&rows);
            let top: Vec<_> = rows.iter().take(a.top).collect();
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({"totals": t, "top": top, "rows": rows}))?);
        } else {
            print!("{}", board::render(&rows, a.top));
        }
        return Ok(0);
    };
    let d = diff::diff(&build(base, &a)?, &rows);
    let fails = diff::gate(&d, a.max_regress, 50);
    if a.json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({"diff": d, "failures": fails}))?);
    } else {
        print!("{}", diff::render(&d, 10));
        for f in &fails {
            println!("GATE FAIL: {f}");
        }
        println!("{}", if fails.is_empty() { "GATE PASS" } else { "GATE FAILED" });
    }
    Ok(i32::from(!fails.is_empty()))
}
