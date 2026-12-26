//! What `VICTORY_HOOK_PMC` costs a record hook with three parts: `cargo bench -p victory-core --bench hook_pmc`.
//!
//! The switch is read once a process, so each row but the first runs in a child. `=2` samples every other hook, the
//! default one in 64: `(row 2 - row 64) * 2` is about one sampled hook (five readings). Run it on a P core
//! (`taskset -c 2`): on an E core no sample is kept.

use std::time::Instant;

use victory_core::critpath::{self, event::{FAM_PIPELINE_BOOKS, FAM_PIPELINE_KEY, FAM_PIPELINE_ROOTS, FAM_RECORD_PIPELINE}};

const N: u32 = 400_000;

fn row(name: &str) {
    let mut best = f64::MAX;
    for _ in 0..7 {
        let t = Instant::now();
        for _ in 0..N {
            let _hook = critpath::record_hook(FAM_RECORD_PIPELINE);
            for part in [FAM_PIPELINE_BOOKS, FAM_PIPELINE_KEY, FAM_PIPELINE_ROOTS] {
                critpath::record_part(std::hint::black_box(part));
            }
        }
        best = best.min(t.elapsed().as_nanos() as f64 / f64::from(N));
    }
    println!("VICTORY_HOOK_PMC={name:<4} {best:8.1} ns/hook");
    let c = victory_core::hook_pmc::counts();
    let shown = ["threads", "events", "rdpmc", "read_cost_ns", "set_pipeline.key.samples", "set_pipeline.key.lost", "set_pipeline.key.wall_ns"];
    let cells: Vec<String> = shown.iter().filter_map(|k| c.iter().find(|(n, _)| n.strip_prefix("hook_pmc.") == Some(k))).map(|(n, v)| format!("{n}={v}")).collect();
    if !cells.is_empty() {
        println!("    {}", cells.join(" "));
    }
}

fn main() {
    if let Ok(v) = std::env::var("VICTORY_HOOK_PMC") {
        return row(&v);
    }
    row("0");
    for v in ["2", "64"] {
        let me = std::env::current_exe().expect("own path");
        assert!(std::process::Command::new(me).env("VICTORY_HOOK_PMC", v).status().expect("child").success());
    }
}
