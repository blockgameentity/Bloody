//! `<cache>/recent-pipelines.txt`: the pipelines the last loads bound, for the boot prefetch of the next one (`victory_gpu::pipeline::recent_book`).
//!
//! `waited-pipelines.txt` names what a run *waited* for, so a pipeline the prefetch served was missing from the next plan; `hot-pipelines.txt` only
//! grows and says nothing about what is still bound. This one is `<age> <token>` a line: the pipelines of the newest load first, in the order of
//! their first binds (age 0), then what earlier loads bound and this one did not. After [`KEEP_LOADS`] loads without a bind a pipeline leaves.
//!
//! A run that bound less than half of what the newest load did (it ended in the menu) ages nothing: it says nothing about the world.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const FILE: &str = "recent-pipelines.txt";
/// w400..w406: the last eight loads name all but 16 of the 1,759 to 1,988 graphics pipelines the next one bound; the last one alone misses up to 519.
const KEEP_LOADS: u32 = 8;
const CAP: usize = 6000;

fn parse(text: &str) -> Vec<(u32, String)> {
    text.lines()
        .filter_map(|l| {
            let (age, token) = l.trim().split_once(' ')?;
            Some((age.parse().ok()?, token.to_owned()))
        })
        .collect()
}

/// The book after a load that bound `run` (first binds first).
pub fn merge(book: &str, run: &[String]) -> String {
    let old = parse(book);
    let newest = old.iter().filter(|(age, _)| *age == 0).count();
    let older = u32::from(run.len() * 2 >= newest);
    let mut seen = HashSet::new();
    let mut out = String::new();
    let run = run.iter().map(|t| (0, crate::hot_pipelines::canonical_token(t)));
    let old = old.into_iter().map(|(age, t)| (age + older, t)).filter(|(age, _)| *age < KEEP_LOADS);
    for (age, token) in run.chain(old).filter(|(_, t)| seen.insert(t.clone())).take(CAP) {
        out.push_str(&format!("{age} {token}\n"));
    }
    out
}

fn write(book: &Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = book.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = book.with_extension(format!("{}.new", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, book)
}

fn tokens(run: &Path) -> Vec<String> {
    std::fs::read_to_string(run).map(|t| crate::hot_pipelines::list_tokens(&t)).unwrap_or_default()
}

/// Enters a finished run (its `hot-pipelines.txt`).
pub fn update(out: &Path, book: &Path) -> std::io::Result<()> {
    let run = tokens(&out.join(crate::hot_pipelines::FILE));
    if run.is_empty() {
        return Ok(());
    }
    write(book, &merge(&std::fs::read_to_string(book).unwrap_or_default(), &run))
}

/// Before a run: a book from the runs beside `out`, oldest first, when there is none. How many runs it was made from.
pub fn seed(out: &Path, book: &Path) -> std::io::Result<usize> {
    if book.exists() {
        return Ok(0);
    }
    let parent = out.parent().map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p });
    let mut runs: Vec<(std::time::SystemTime, PathBuf)> = parent
        .and_then(|p| std::fs::read_dir(p).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name() != out.file_name())
        .map(|p| p.join(crate::hot_pipelines::FILE))
        .filter_map(|f| Some((std::fs::metadata(&f).ok()?.modified().ok()?, f)))
        .collect();
    runs.sort();
    let from = runs.len().saturating_sub(KEEP_LOADS as usize);
    let mut text = String::new();
    for (_, run) in &runs[from..] {
        let run = tokens(run);
        if !run.is_empty() {
            text = merge(&text, &run);
        }
    }
    if text.is_empty() {
        return Ok(0);
    }
    write(book, &text)?;
    Ok(runs.len() - from)
}

/// The shared book.
pub fn path() -> Option<PathBuf> {
    victory_core::Config::load().ok().map(|c| c.cache_dir.join(FILE))
}

/// [`seed`] for a game load about to start; says so when it made a book.
pub fn seed_before(options: &crate::cli::Options) {
    if !crate::warm_auto::loads_game(&options.command) {
        return;
    }
    let Some(book) = path() else { return };
    match seed(&options.out, &book) {
        Ok(0) => {}
        Ok(runs) => println!("recent book   made from {runs} runs beside this one"),
        Err(why) => tracing::warn!(%why, "could not seed recent-pipelines.txt"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| format!("hot-pipeline|c|{n:0>16}")).collect()
    }

    fn lines(text: &str) -> Vec<(u32, String)> {
        parse(text).into_iter().map(|(a, t)| (a, t.trim_start_matches("hot-pipeline|c|").trim_start_matches('0').to_owned())).collect()
    }

    fn of(want: &[(u32, &str)]) -> Vec<(u32, String)> {
        want.iter().map(|(a, t)| (*a, (*t).to_owned())).collect()
    }

    #[test]
    fn the_newest_load_leads_in_its_own_order_and_the_rest_ages() {
        let one = merge("", &run(&["a", "b", "c"]));
        assert_eq!(lines(&one), of(&[(0, "a"), (0, "b"), (0, "c")]));
        let two = merge(&one, &run(&["c", "d"]));
        assert_eq!(lines(&two), of(&[(0, "c"), (0, "d"), (1, "a"), (1, "b")]));
    }

    #[test]
    fn a_pipeline_leaves_after_eight_loads_without_a_bind() {
        let mut book = merge("", &run(&["a", "b"]));
        for _ in 0..KEEP_LOADS - 1 {
            book = merge(&book, &run(&["b"]));
        }
        assert_eq!(lines(&book), of(&[(0, "b"), (KEEP_LOADS - 1, "a")]));
        assert_eq!(lines(&merge(&book, &run(&["b"]))), of(&[(0, "b")]));
    }

    #[test]
    fn a_run_that_ended_in_the_menu_ages_nothing() {
        let world = merge("", &run(&["a", "b", "c", "d", "e"]));
        let menu = merge(&world, &run(&["b", "f"]));
        assert_eq!(lines(&menu), of(&[(0, "b"), (0, "f"), (0, "a"), (0, "c"), (0, "d"), (0, "e")]));
    }

    #[test]
    fn a_missing_book_is_seeded_from_the_runs_beside_and_a_present_one_is_left() {
        let root = std::env::temp_dir().join(format!("recent-book-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (i, names) in [["a", "b"], ["b", "c"]].iter().enumerate() {
            let dir = root.join(format!("r{i}"));
            std::fs::create_dir_all(&dir).unwrap();
            let f = dir.join(crate::hot_pipelines::FILE);
            std::fs::write(&f, run(names).join("\n")).unwrap();
            let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1000 + i as u64);
            std::fs::File::options().append(true).open(&f).unwrap().set_modified(at).unwrap();
        }
        let (out, book) = (root.join("new"), root.join("cache").join(FILE));
        assert_eq!(seed(&out, &book).unwrap(), 2);
        let text = std::fs::read_to_string(&book).unwrap();
        assert_eq!(lines(&text), of(&[(0, "b"), (0, "c"), (1, "a")]));
        assert_eq!(seed(&out, &book).unwrap(), 0);
        update(&root.join("r0"), &book).unwrap();
        assert_eq!(lines(&std::fs::read_to_string(&book).unwrap()), of(&[(0, "a"), (0, "b"), (1, "c")]));
        let _ = std::fs::remove_dir_all(&root);
    }
}
