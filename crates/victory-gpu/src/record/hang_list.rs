//! A submission kept for the timeline-wait warning, and every pipeline of it once it is stuck.
//!
//! A title submission leaves its streams here once it is issued ([`Stuck::attach`]) in place of freeing them, and they are
//! counted ([`super::hang::collect`]) if it is ever reported; other callers, and every one with `VICTORY_STUCK_LATER=0`
//! (runtime, no warm), have them counted at each submission, one walk under the submit lock. Naming and formatting happen on the warning path, once
//! per submission, when the GPU has stayed inside it past `SAMPLE`. The one-line description
//! (`hang::format`, the 24 busiest pipelines) goes into the warning as before; the whole list,
//! every distinct pipeline with its label (hash and title name), goes to
//! `hung-submission-<value>.txt` beside the run log (`VICTORY_LOG_FILE`'s folder), at most
//! [`MAX_LINES`] lines, or, with no log file, into warning lines of [`CHUNK`] pipelines.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use victory_vulkan::stream::Stream;

use super::crumbs::CrumbSet;
use super::hang::{Entry, Summary, collect, format};
use crate::shader_traits::Traits;

/// Pipelines per warning line when there is no folder to write to.
pub(super) const CHUNK: usize = 50;
/// Pipelines written to the file at most.
pub(super) const MAX_LINES: usize = 8192;

/// One submission's composition, kept until the next one replaces it.
#[derive(Default)]
pub(crate) struct Stuck {
    summary: OnceLock<Summary>,
    /// What `summary` is made of when it is asked for.
    streams: OnceLock<Vec<Stream>>,
    /// The submission's breadcrumb table (`VICTORY_BREADCRUMBS`, `crumbs`), when it has markers.
    pub(super) crumbs: Option<CrumbSet>,
    /// Whether the full list was written (once per submission, whichever wait saw it).
    reported: AtomicBool,
}

/// The composition of `streams`, counts only, and its breadcrumb table.
pub(super) fn snapshot(streams: &[Stream], crumbs: Option<CrumbSet>) -> Stuck {
    Stuck { summary: OnceLock::from(collect(streams)), crumbs, ..Stuck::default() }
}

/// The same for a submission whose streams come later ([`Stuck::attach`]).
pub(super) fn awaiting(crumbs: Option<CrumbSet>) -> Stuck {
    Stuck { crumbs, ..Stuck::default() }
}

/// Whether title submissions are counted only when reported.
pub(crate) fn later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STUCK_LATER").is_none_or(|v| v != "0")) && !crate::isolator::active()
}

/// One pipeline as the list words it.
fn line(e: &Entry, name: &str, t: Traits) -> String {
    let mut out = format!("#{} {name} draws={} dispatches={}", e.first_list, e.draws, e.dispatches);
    if t.machine {
        out.push_str(" machine");
    } else if t.loops > 0 {
        out.push_str(&format!(" loops={}", t.loops));
    }
    if e.max_work > 0 {
        out.push_str(&format!(" max_work={}", e.max_work));
    }
    if e.indirect > 0 {
        out.push_str(&format!(" indirect={} max_indirect={}", e.indirect, e.max_indirect));
        for (buf, off, count) in &e.args {
            out.push_str(&format!(" args={buf:#x}@{off:#x}*{count}"));
        }
    }
    out
}

/// Every pipeline of `s`, busiest first.
pub(super) fn lines(s: &Summary, label: &dyn Fn(u64) -> String, traits: &dyn Fn(&str) -> Traits) -> Vec<String> {
    let mut order: Vec<&Entry> = s.entries.iter().collect();
    order.sort_by_key(|e| std::cmp::Reverse(e.draws + e.dispatches));
    order
        .into_iter()
        .map(|e| {
            let name = label(e.raw);
            let t = traits(&name);
            line(e, &name, t)
        })
        .collect()
}

/// The file text: a header naming the submission, then [`MAX_LINES`] pipelines at most.
pub(super) fn file_text(value: u64, s: &Summary, all: &[String]) -> String {
    let mut text = format!(
        "stuck submission value={value} lists={} pipelines={} unbound_work={}\n",
        s.lists,
        all.len(),
        s.unbound
    );
    for l in all.iter().take(MAX_LINES) {
        text.push_str(l);
        text.push('\n');
    }
    if all.len() > MAX_LINES {
        text.push_str(&format!("...+{}\n", all.len() - MAX_LINES));
    }
    text
}

/// Where the list goes: the run log's folder.
fn folder() -> Option<PathBuf> {
    let log = std::env::var_os("VICTORY_LOG_FILE")?;
    let dir = Path::new(&log).parent()?.to_path_buf();
    dir.is_dir().then_some(dir)
}

impl Stuck {
    /// The streams of the submission. One that is counted already, or has them, keeps what it has.
    pub(crate) fn attach(&self, streams: Vec<Stream>) {
        if self.summary.get().is_none() {
            let _ = self.streams.set(streams);
        }
    }

    /// `None`: its streams are not here yet (they come within the call that issued it).
    fn summary(&self) -> Option<&Summary> {
        if self.summary.get().is_none() {
            let streams = self.streams.get()?;
            return Some(self.summary.get_or_init(|| collect(streams)));
        }
        self.summary.get()
    }

    /// The breadcrumb lines of this submission and, for a graphics submission, of the async
    /// compute lane's last one when that has not finished either (each also logged once).
    fn crumb_lines(&self, value: u64, label: &dyn Fn(u64) -> String) -> Vec<String> {
        let mut out = self.crumbs.as_ref().map(|c| c.report(value, label)).unwrap_or_default();
        if self.crumbs.as_ref().is_none_or(|c| c.lane != "compute") {
            out.extend(super::crumbs::compute_lane(label));
        }
        if out.is_empty() && !victory_vulkan::breadcrumbs::enabled() {
            out.push("no breadcrumbs in this run: VICTORY_BREADCRUMBS=1 names the command".to_owned());
        }
        out
    }

    /// The warning's one-line description of the submission at `value`; the first call also
    /// writes the full list (`dir`, else warning lines). Later calls answer the short form.
    pub(super) fn report_with(
        &self,
        value: u64,
        label: &dyn Fn(u64) -> String,
        traits: &dyn Fn(&str) -> Traits,
        dir: Option<&Path>,
    ) -> String {
        let Some(summary) = self.summary() else { return String::new() };
        let one = format(summary, label, traits);
        if self.reported.swap(true, Ordering::Relaxed) {
            return one;
        }
        let all = lines(summary, label, traits);
        let crumbs = self.crumb_lines(value, label);
        if let Some(dir) = dir {
            let path = dir.join(format!("hung-submission-{value}.txt"));
            let mut text = file_text(value, summary, &all);
            for l in &crumbs {
                text.push_str(l);
                text.push('\n');
            }
            match std::fs::write(&path, text) {
                Ok(()) => {
                    tracing::warn!(wanted = value, pipelines = all.len(), path = %path.display(), "stuck submission: every pipeline written");
                    return one;
                }
                Err(e) => tracing::warn!(%e, path = %path.display(), "stuck submission: the pipeline list could not be written"),
            }
        }
        let parts = all.len().div_ceil(CHUNK);
        for (k, chunk) in all.chunks(CHUNK).enumerate() {
            tracing::warn!(wanted = value, part = k + 1, of = parts, pipelines = chunk.join(" | "), "stuck submission pipelines");
        }
        for l in &crumbs {
            tracing::warn!(wanted = value, line = l.as_str(), "stuck submission breadcrumbs");
        }
        one
    }

    /// [`Self::report_with`] with the run's labels, traits and folder.
    pub(super) fn report(&self, value: u64) -> String {
        self.report_with(
            value,
            &|raw| {
                let mut name = String::new();
                crate::frame_dump::write_label(&mut name, raw);
                name
            },
            &crate::shader_traits::of_label,
            folder().as_deref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use victory_vulkan::stream::{Command, handles};

    use super::*;

    fn bind(raw: u64) -> Command {
        Command::BindPipeline { point: handles::compute(), pipeline: handles::pipeline(raw), layout: handles::no_layout() }
    }

    fn many(n: u64) -> Stuck {
        let mut a = Stream::new();
        for raw in 1..=n {
            a.push(bind(raw));
            for _ in 0..raw {
                a.push(Command::Dispatch { x: 1, y: 1, z: 1 });
            }
        }
        snapshot(&[a], None)
    }

    fn label(raw: u64) -> String {
        format!("compute:{raw:016x}(CS_{raw})")
    }

    #[test]
    fn every_pipeline_is_written_once_beside_the_log() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join(format!("hang-list-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stuck = many(120);
        let one = stuck.report_with(77, &label, &|_| Traits::default(), Some(&dir));
        assert!(one.contains("pipelines=120 [") && one.contains("...+96"), "{one}");
        let path = dir.join("hung-submission-77.txt");
        let text = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows[0], "stuck submission value=77 lists=1 pipelines=120 unbound_work=0");
        assert_eq!(rows.len(), 122, "header, the breadcrumb hint and every pipeline");
        assert_eq!(rows[1], "#0 compute:0000000000000078(CS_120) draws=0 dispatches=120 max_work=1");
        for raw in 1..=120u64 {
            assert!(text.contains(&format!("(CS_{raw}) ")), "pipeline {raw} missing");
        }
        // Once per submission: a second wait does not write again.
        std::fs::remove_file(&path).unwrap();
        let again = stuck.report_with(77, &label, &|_| Traits::default(), Some(&dir));
        assert_eq!(again, one);
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streams_that_come_later_are_described_the_same() {
        let _serial = crate::test_serial::lock();
        let streams = || {
            let mut a = Stream::new();
            a.push(Command::Dispatch { x: 9, y: 1, z: 1 });
            a.push(bind(4));
            a.push(Command::Dispatch { x: 2, y: 3, z: 1 });
            a.push(Command::DispatchIndirect { buffer: handles::buffer(3), offset: 64 });
            vec![a, Stream::new()]
        };
        let text = |s: &Stuck| s.report_with(6, &label, &|_| Traits::default(), None);
        let later = awaiting(None);
        assert_eq!(text(&later), "", "nothing to say yet, and nothing is settled by asking");
        later.attach(streams());
        later.attach(Vec::new());
        let now = snapshot(&streams(), None);
        now.attach(Vec::new());
        assert_eq!(text(&later), text(&now));
        assert!(text(&now).contains("dispatches=2"));
    }

    #[test]
    fn the_file_is_bounded() {
        let _serial = crate::test_serial::lock();
        let all: Vec<String> = (0..MAX_LINES + 5).map(|k| format!("p{k}")).collect();
        let text = file_text(3, &Summary::default(), &all);
        assert_eq!(text.lines().count(), MAX_LINES + 2);
        assert!(text.ends_with("...+5\n"));
    }

    #[test]
    fn without_a_folder_the_list_goes_to_chunked_lines() {
        let _serial = crate::test_serial::lock();
        let stuck = many(3);
        let all = lines(stuck.summary().unwrap(), &label, &|_| Traits { loops: 2, machine: false });
        assert_eq!(all.len(), 3);
        assert!(all[0].ends_with("(CS_3) draws=0 dispatches=3 loops=2 max_work=1"), "{}", all[0]);
        assert_eq!(130usize.div_ceil(CHUNK), 3);
        let one = stuck.report_with(5, &label, &|_| Traits::default(), None);
        assert!(one.starts_with("bind_pipeline=3,dispatch=6 lists=1"), "{one}");
    }

    #[test]
    #[ignore = "a bench"]
    fn stuck_walk_cost() {
        use crate::submit_walk_cost::{frame, time};
        let frame = frame();
        time("what is in flight, counted", || frame.iter().for_each(|s| drop(std::hint::black_box(snapshot(s, None)))));
    }
}
