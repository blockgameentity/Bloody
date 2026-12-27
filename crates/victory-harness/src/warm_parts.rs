//! `warm parts` line: how far the programs no load has bound are prepared (`victory translate --warm-parts`), and how many
//! this run bound for that. Read from the files the step leaves in the SPIR-V folder; the run itself knows nothing of it.

use std::collections::HashSet;
use std::io::BufRead;
use std::path::{Path, PathBuf};

/// The run's SPIR-V folder, which its log names early.
fn spirv_dir(log: impl BufRead) -> Option<PathBuf> {
    log.split(b'\n').map_while(Result::ok).find_map(|line| {
        let line = String::from_utf8_lossy(&line);
        let (_, dir) = line.split_once("the SPIR-V cache of this translator build dir=")?;
        dir.split_whitespace().next().map(PathBuf::from)
    })
}

/// The programs `index` lists as prepared.
fn prepared(index: &str) -> HashSet<&str> {
    index.lines().filter_map(|l| l.strip_prefix("= ")).collect()
}

/// The programs of a run's `hot-pipelines.txt`.
fn bound(hot: &str) -> HashSet<&str> {
    hot.split(|c: char| !c.is_ascii_hexdigit()).filter(|w| w.len() == 16).collect()
}

/// `None`: the step never ran for this translator.
pub fn line(log: &Path, out: &Path) -> Option<String> {
    let dir = spirv_dir(std::io::BufReader::new(std::fs::File::open(log).ok()?))?;
    let said = std::fs::read_to_string(dir.join("warm-parts.txt")).ok()?;
    let index = std::fs::read_to_string(dir.join("warm-parts.idx")).unwrap_or_default();
    let hot = std::fs::read_to_string(out.join("hot-pipelines.txt")).unwrap_or_default();
    let (prepared, bound) = (prepared(&index), bound(&hot));
    let served = bound.intersection(&prepared).count();
    Some(format!("warm parts    {}; {served} of the {} programs this run bound were prepared by it", said.trim(), bound.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_counts_what_the_run_bound_of_what_was_prepared() {
        let dir = std::env::temp_dir().join(format!("warm-parts-line-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("run.log");
        std::fs::write(&log, format!("x\nINFO a: the SPIR-V cache of this translator build dir={}\ny", dir.display())).unwrap();
        assert_eq!(line(&log, &dir), None);
        std::fs::write(dir.join("warm-parts.txt"), "2 of 3 programs").unwrap();
        std::fs::write(dir.join("warm-parts.idx"), "identity a\n+ 00000000000000aa\n= 00000000000000aa\n= 00000000000000bb\n! 00000000000000cc\n").unwrap();
        std::fs::write(dir.join("hot-pipelines.txt"), "hot-pipeline|c|00000000000000aa\nhot-pipeline|c|00000000000000cc\n").unwrap();
        assert_eq!(line(&log, &dir).unwrap(), "warm parts    2 of 3 programs; 1 of the 2 programs this run bound were prepared by it");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `victory-gpu` names the files; this crate only reads them.
    #[test]
    fn the_file_names_are_those_the_step_writes() {
        let source = include_str!("../../victory-gpu/src/pipeline/warm_parts/index.rs");
        assert!(source.contains("\"warm-parts.idx\"") && source.contains("\"warm-parts.txt\""));
    }

    /// The step runs only when asked for, on a plain translator, and never holds up a game load.
    #[test]
    fn warmd_runs_the_step_after_the_book() {
        let warmd = include_str!("../../../scripts/warmd");
        let step = warmd.split_once("parts_step() {").expect("the step").1.split_once("\n}").unwrap().0;
        assert!(step.contains("--warm-parts \"$book\""));
        assert!(step.trim_start().starts_with("[ \"$parts\" != 0 ] || return 0") && warmd.contains("wait_min=; parts=0\n"), "a plain warm is as short as ever");
        assert!(!include_str!("../../../scripts/load").contains("--parts"));
        assert!(step.contains("[ -z \"$keyed\" ]"), "an experiment's own folder is not filled");
        assert!(step.contains("blocked=\n"), "a GPU run that stops it does not make the pass start again");
        assert!(warmd.matches("parts_step\n").count() + warmd.matches("parts_step;").count() >= 2, "after a warm and when up to date");
    }
}
