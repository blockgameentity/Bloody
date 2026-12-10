//! `victory replay`: a captured frame (`framecap`) run again.
//!
//! [`inspect`] is CPU-only: it reads, checks and describes a capture. [`run`]
//! opens a Vulkan device, rebuilds the capture's world and executes its command
//! streams again, then writes the pass targets as PNG. A capture that
//! [`validate`](victory_vulkan::capture::validate) refuses is refused here,
//! unless the caller says `allow_incomplete` (and then the gaps are printed
//! first, in the report, not buried).

mod handoff;
mod reloc;
mod retranslate;
mod memory;
mod run;
#[cfg(test)]
mod tests;

use std::fmt::Write as _;
use std::fs::File;
use std::path::{Path, PathBuf};

use victory_vulkan::capture::{Opened, validate};

pub use run::run;

/// What a replay is asked to do.
#[derive(Clone, Debug)]
pub struct Options {
    pub capture: PathBuf,
    /// Where PNGs go; none = no read back.
    pub out: Option<PathBuf>,
    /// How many times to execute the frame (timing is per execution).
    pub frames: u32,
    /// Replay a capture that says it is incomplete.
    pub allow_incomplete: bool,
    /// Move device addresses found in memory to the replay's imports.
    pub relocate: bool,
    /// `shaders.rpf` to translate captured stages from again, under the replay's environment.
    pub retranslate: Option<PathBuf>,
    /// Which stages (`StageRec::stage`) `retranslate` covers.
    pub retranslate_stages: Vec<String>,
}

impl Options {
    pub fn new(capture: impl Into<PathBuf>) -> Options {
        Options { capture: capture.into(), out: None, frames: 1, allow_incomplete: false, relocate: true, retranslate: None, retranslate_stages: vec!["pixel".into(), "compute".into()] }
    }
}

pub(crate) fn open(path: &Path) -> Result<Opened<std::io::BufReader<File>>, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Opened::open(std::io::BufReader::new(f)).map_err(|e| format!("{}: {e}", path.display()))
}

/// Describes a capture and checks it, without a device.
pub fn inspect(path: &Path) -> Result<String, String> {
    let open = open(path)?;
    Ok(describe(&open))
}

/// The capture's pipelines as `hot-pipelines.txt` lines (`pipeline::hot_pipelines`),
/// for `victory translate --warm-pipelines`: a replay's compiles can then be warmed
/// off the GPU lock. Vertex input is not captured, so a graphics line has none
/// (mesh pipelines have none anyway).
pub fn hot_pipelines(path: &Path) -> Result<String, String> {
    Ok(hot_lines(&open(path)?.meta.pipelines))
}

pub(crate) fn hot_lines(pipelines: &[victory_vulkan::capture::model::PipelineRec]) -> String {
    let mut lines = std::collections::BTreeSet::new();
    for p in pipelines {
        if p.compute {
            for st in &p.stages {
                lines.insert(format!("hot-pipeline|c|{}", st.hash));
            }
            continue;
        }
        let colors: Vec<String> = p.color_formats.iter().map(i32::to_string).collect();
        let stages: Vec<String> = p.stages.iter().map(|s| format!("{}:{}", s.stage, s.hash)).collect();
        lines.insert(format!(
            "hot-pipeline|g|{}|{}|{}|-|{}",
            colors.join(","),
            p.depth_format.map_or("-".to_owned(), |d| d.to_string()),
            p.topology,
            stages.join(",")
        ));
    }
    lines.into_iter().map(|l| l + "\n").collect()
}

pub(crate) fn describe<R: std::io::Read + std::io::Seek>(open: &Opened<R>) -> String {
    let m = &open.meta;
    let report = validate::validate(m, &open.submissions, &|n| open.has_blob(n));
    let mut s = String::new();
    let _ = writeln!(
        s,
        "capture v{}: frame {} ({}), {} MiB on disk, {} MiB raw",
        m.format_version,
        m.frame,
        m.trigger,
        open.file_size() >> 20,
        m.raw_bytes >> 20
    );
    let _ = writeln!(
        s,
        "{} submissions, {} commands; {} images, {} views, {} buffers, {} pipelines, {} memory ranges ({} MiB), {} + {} descriptor slots",
        open.submissions.len(),
        open.submissions.iter().map(Vec::len).sum::<usize>(),
        m.images.len(),
        m.views.len(),
        m.buffers.len(),
        m.pipelines.len(),
        m.memory.len(),
        m.memory.iter().map(|r| r.len).sum::<u64>() >> 20,
        m.sampled_slots.len(),
        m.storage_slots.len()
    );
    let with_contents = m.images.iter().filter(|i| i.content.is_some()).count();
    let _ = writeln!(s, "image contents: {with_contents} of {} images ({} initial, {} final)", m.images.len(), m.images.iter().filter(|i| i.phase == "initial").count(), m.images.iter().filter(|i| i.phase == "final").count());
    for l in &m.accepted_limits {
        let _ = writeln!(s, "accepted limit: {l}");
    }
    for r in &open.repairs {
        let _ = writeln!(s, "repaired on open: {r}");
    }
    let counts: Vec<String> = report.counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let _ = writeln!(s, "commands: {}", counts.join(" "));
    if report.ok() {
        let _ = writeln!(s, "replayable: yes");
    } else {
        let _ = writeln!(s, "replayable: NO ({} problems)", report.problems.len());
        for p in &report.problems {
            let _ = writeln!(s, "  - {p}");
        }
    }
    s
}
