//! `sass-stats.tsv`: the driver statistics `victory shader-stats` measured
//! offline (one device, no title). A run directory that holds one fills the
//! `sass` cells of its `tax` lines, with no `VICTORY_SHADER_STATS=1
//! VICTORY_GPL=0` game load. The file's format is `victory_vulkan::shader_stats::table`.

use std::collections::HashMap;
use std::path::Path;

use victory_vulkan::shader_stats::table::{self, Row};

use super::{Executable, LogFacts, aggregate};

/// The file a run directory keeps its offline statistics in.
pub const FILE: &str = "sass-stats.tsv";

/// An executable of the driver's statistics, from one row (`None` for a row that holds only a reason).
fn executable(r: &Row) -> Option<Executable> {
    (!r.executable.is_empty() && r.counters != Default::default()).then(|| Executable {
        name: r.executable.clone(),
        index: r.index,
        subgroup: r.subgroup,
        stages: (!r.stages.is_empty()).then(|| r.stages.clone()),
        regs: r.counters.regs,
        vgprs: r.counters.vgprs,
        sgprs: r.counters.sgprs,
        spilled_vgprs: r.counters.spilled_vgprs,
        spilled_sgprs: r.counters.spilled_sgprs,
        stack: r.counters.stack,
        local: r.counters.local,
        scratch: r.counters.scratch,
        shared: r.counters.shared,
        binary: r.counters.binary,
        insts: r.sass_insts,
    })
}

/// The executables of every pipeline in `text`, by the hash key a perf table uses.
pub fn executables(text: &str) -> HashMap<String, Vec<Executable>> {
    let mut by: HashMap<String, Vec<Executable>> = HashMap::new();
    for row in table::parse_tsv(text) {
        if let Some(e) = executable(&row) {
            e.record(by.entry(row.pipeline.clone()).or_default());
        }
    }
    by
}

impl LogFacts {
    /// Adds what a `sass-stats.tsv` holds. A pipeline it measured replaces what the log said of it:
    /// the file is a measurement made for this purpose, a log line a side effect of a run.
    pub fn merge_sass_file(&mut self, text: &str) {
        for (key, entries) in executables(text) {
            match aggregate(&entries) {
                Some(s) => {
                    self.sass.insert(key.clone(), s);
                }
                None => {
                    self.sass.remove(&key);
                }
            }
            self.executables.insert(key, entries);
        }
    }

    /// [`Self::merge_sass_file`] of `<dir>/sass-stats.tsv`, when there is one.
    pub fn merge_sass_dir(&mut self, dir: &Path) {
        if let Ok(text) = std::fs::read_to_string(dir.join(FILE)) {
            self.merge_sass_file(&text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tax_find::Sass;

    fn file() -> String {
        let rows = [
            Row {
                pipeline: "3476ab1802095759".into(),
                kind: "compute".into(),
                executable: "CS".into(),
                index: Some(0),
                stages: "COMPUTE".into(),
                subgroup: Some(32),
                counters: victory_vulkan::shader_stats::Counters {
                    regs: Some(96),
                    binary: Some(43008),
                    local: Some(0),
                    shared: Some(16),
                    ..Default::default()
                },
                status: "ok".into(),
                ..Row::default()
            }
            .with_instruction_estimate(),
            Row { pipeline: "ffffffffffffffff".into(), status: "skipped: giant".into(), ..Row::default() },
        ];
        table::render_tsv(&rows)
    }

    #[test]
    fn the_file_fills_the_sass_cell_and_keeps_the_instruction_estimate() {
        let mut facts = LogFacts::default();
        facts.merge_sass_file(&file());
        assert_eq!(facts.sass["3476ab1802095759"], Sass { regs: 96, spill: 0, bytes: 43008, insts: Some(2688) });
        let e = &facts.executables["3476ab1802095759"][0];
        assert_eq!((e.name.as_str(), e.subgroup, e.shared, e.stages.as_deref()), ("CS", Some(32), Some(16), Some("COMPUTE")));
        assert!(!facts.sass.contains_key("ffffffffffffffff"), "a row with only a reason is no statistics");
    }

    #[test]
    fn the_file_wins_over_the_log() {
        let mut facts = LogFacts::read(r#"shader stats pipeline="compute:3476ab1802095759(x)" executable=CS stats=Register Count=200, Binary Size=1000, Local Memory Size=68719476736 exec_index=0 subgroup=32"#);
        assert_eq!(facts.sass["3476ab1802095759"].regs, 200);
        facts.merge_sass_file(&file());
        assert_eq!(facts.sass["3476ab1802095759"].regs, 96);
        assert_eq!(facts.executables["3476ab1802095759"].len(), 1);
    }

    #[test]
    fn a_missing_file_changes_nothing() {
        let mut facts = LogFacts::default();
        facts.merge_sass_dir(Path::new("/nonexistent-run-dir"));
        assert!(facts.sass.is_empty() && facts.executables.is_empty());
    }
}
