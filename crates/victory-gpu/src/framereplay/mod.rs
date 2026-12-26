//! `victory replay`: a captured frame (`framecap`) run again.
//!
//! [`inspect`] is CPU-only: it reads, checks and describes a capture. [`run`]
//! opens a Vulkan device, rebuilds the capture's world and executes its command
//! streams again, then writes the pass targets as PNG. A capture that
//! [`validate`](victory_vulkan::capture::validate) refuses is refused here,
//! unless the caller says `allow_incomplete` (and then the gaps are printed
//! first, in the report, not buried).

pub mod cb;
mod after;
mod dump_format;
mod exec;
mod fidelity;
mod handoff;
mod keep;
mod reloc;
pub(crate) mod retranslate;
mod memguard;
mod memory_dl;
mod memory;
pub mod passes;
pub mod states;
mod pipes;
mod run;
mod samplers;
mod skip;
mod split;
#[cfg(test)]
mod tests;

use std::fmt::Write as _;
use std::fs::File;
use std::path::{Path, PathBuf};

use victory_vulkan::capture::{Opened, validate};

pub use pipes::prepare;
pub use run::run;

/// `--streams` text to an inclusive range.
pub fn parse_streams(text: &str) -> Result<(usize, usize), String> {
    exec::parse_streams(text)
}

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
    /// Only these submissions, both ends included (`--streams a..b`).
    pub streams: Option<(usize, usize)>,
    /// One submission per render pass and per command outside a pass, the bound state re-sent
    /// before each: a stream that runs long names its slow command (`--split`).
    pub split: bool,
}

impl Options {
    pub fn new(capture: impl Into<PathBuf>) -> Options {
        Options { capture: capture.into(), out: None, frames: 1, allow_incomplete: false, relocate: true, retranslate: None, retranslate_stages: vec!["pixel".into(), "compute".into()], streams: None, split: false }
    }
}

pub(crate) fn open(path: &Path) -> Result<Opened<std::io::BufReader<File>>, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Opened::open(std::io::BufReader::new(f)).map_err(|e| format!("{}: {e}", path.display()))
}

/// Describes a capture and checks it, without a device.
pub fn inspect(path: &Path) -> Result<String, String> {
    let mut open = open(path)?;
    let mut text = describe(&open);
    let ranges: Vec<(u64, u64)> = open.meta.memory.iter().filter_map(|m| m.device_address.map(|d| (d, m.len))).collect();
    for ring in open.meta.ring.clone() {
        let bytes = open.blob(&ring.section).map_err(|e| e.to_string())?;
        for line in victory_vulkan::capture::slots::audit(&bytes, &ranges) {
            let _ = writeln!(text, "ring {line}");
        }
    }
    // The replay's address audit, against the captured regions (a run also splits at import slices).
    use victory_vulkan::capture::rebase::{Placed, Rebase};
    let windows = memory::groups(&open.meta.memory);
    let rebase = Rebase::new(windows.iter().map(|g| Placed { buffer: g.buffer, offset: g.offset, len: g.len, new_buffer: 0, new_offset: 0 }));
    let bad: Vec<String> = open.submissions.iter().enumerate().flat_map(|(si, sub)| {
        let rebase = &rebase;
        sub.iter().enumerate().filter_map(move |(ci, rec)| rebase.audit(rec).map(|why| format!("submission {si} command {ci} {}: {why}", rec.name())))
    }).collect();
    let _ = writeln!(text, "address audit: {} command(s) name a range outside the captured windows (dropped at replay)", bad.len());
    for b in bad.iter().take(20) {
        let _ = writeln!(text, "  {b}");
    }
    Ok(text)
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
    for t in &m.transients {
        let _ = writeln!(s, "at submission vs after the frame: {t}");
    }
    if !m.pointer_check_ranges.is_empty() || !m.guard_imports.is_empty() {
        let r: Vec<String> = m.pointer_check_ranges.iter().map(|(b, n)| format!("{b:#x}..{:#x}", b + n)).collect();
        let _ = writeln!(s, "guard table at capture: {} ranges, {} imports: {}", r.len(), m.guard_imports.len(), r.join(" "));
    }
    if !m.host_args.is_empty() {
        let _ = writeln!(s, "indirect arguments kept at submission: {} commands", m.host_args.len());
    } else if open.submissions.iter().flatten().any(|c| victory_vulkan::capture::args::of(c).is_some()) {
        let _ = writeln!(s, "WARNING: no indirect arguments were kept at submission (an older capture): a record the title rewrote before the capture read memory is dropped at replay, and listed");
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

/// One line per submission: index, lane, command counts, and the labels of the
/// pipelines its dispatches ran (what `--streams` and a hung submission are matched by).
pub fn submissions(path: &Path) -> Result<String, String> {
    use victory_vulkan::capture::CmdRec;
    let open = open(path)?;
    let label = |h: u64| open.meta.pipelines.iter().find(|p| p.handle == h).map_or_else(|| format!("{h:#x}"), |p| p.label.clone());
    let mut totals: std::collections::BTreeMap<String, (u64, u64, u64)> = std::collections::BTreeMap::new();
    let mut s = String::new();
    for (i, sub) in open.submissions.iter().enumerate() {
        let mut counts: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        let (mut bound, mut ran) = (0u64, Vec::<String>::new());
        for c in sub {
            *counts.entry(c.name()).or_default() += 1;
            match c {
                CmdRec::BindPipeline { compute: true, pipeline, .. } => bound = *pipeline,
                CmdRec::Dispatch { x, y, z } => {
                    ran.push(format!("{} {x}x{y}x{z}", label(bound)));
                    let t = totals.entry(label(bound)).or_default();
                    t.0 += 1;
                    t.1 += u64::from(*x) * u64::from(*y) * u64::from(*z);
                }
                CmdRec::DispatchIndirect { .. } => {
                    ran.push(format!("{} indirect", label(bound)));
                    totals.entry(label(bound)).or_default().2 += 1;
                }
                _ => {}
            }
        }
        let lane = open.meta.submissions.get(i).map_or("?", |m| m.lane.as_str());
        let counts: Vec<String> = counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let _ = writeln!(s, "{i:4} {lane:8} {}", counts.join(","));
        // `VICTORY_REPLAY_LIST_ALL=1`: every dispatch, not the first eight.
        let shown = if std::env::var_os("VICTORY_REPLAY_LIST_ALL").is_some_and(|v| v == "1") { ran.len() } else { 8 };
        for r in ran.iter().take(shown) {
            let _ = writeln!(s, "       dispatch {r}");
        }
        if ran.len() > shown {
            let _ = writeln!(s, "       ... {} more dispatches", ran.len() - shown);
        }
    }
    if std::env::var_os("VICTORY_LIST_TOTALS").is_some() {
        let _ = writeln!(s, "dispatch totals by pipeline (direct dispatches, workgroups, indirect dispatches):");
        for (k, (n, g, ind)) in &totals {
            let _ = writeln!(s, "  {k}  direct={n} groups={g} indirect={ind}");
        }
    }
    Ok(s)
}

/// The captured indirect arguments of submission `index`'s draws and dispatches: the bytes the
/// capture's memory holds at each `(buffer, offset)` (read after the frame, so the values the
/// live GPU produced), five `u32`s for an indexed draw, four otherwise, three for a dispatch.
pub fn indirect_args(path: &Path, index: usize) -> Result<String, String> {
    use victory_vulkan::capture::CmdRec;
    let mut open = open(path)?;
    let sub = open.submissions.get(index).cloned().ok_or_else(|| format!("no submission {index}"))?;
    let mut cache: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
    let mut s = String::new();
    for (ci, c) in sub.iter().enumerate() {
        let (buffer, offset, words, what) = match c {
            CmdRec::DrawIndirect { buffer, offset, count, indexed } => {
                (*buffer, *offset, if *indexed { 5 } else { 4 }, format!("draw_indirect count={count} indexed={indexed}"))
            }
            CmdRec::DispatchIndirect { buffer, offset } => (*buffer, *offset, 3, "dispatch_indirect".to_owned()),
            // The first record's three group counts (a run of `count` records at stride 12).
            CmdRec::DrawMeshTasksIndirect { buffer, offset, count } => (*buffer, *offset, 3, format!("draw_mesh_tasks_indirect count={count}")),
            CmdRec::DrawMeshTasks { x, y, z } | CmdRec::Dispatch { x, y, z } => {
                let _ = writeln!(s, "  #{ci} {} {x}x{y}x{z} (direct)", c.name());
                continue;
            }
            CmdRec::BindPipeline { compute, pipeline, .. } => {
                let label = open.meta.pipelines.iter().find(|p| p.handle == *pipeline).map_or("(not captured)", |p| p.label.as_str());
                let _ = writeln!(s, "  #{ci} bind_pipeline compute={compute} {pipeline:#x} {label}");
                continue;
            }
            // Blend and write-mask state: which equation the draws after it ran under.
            CmdRec::Dynamic(
                d @ (victory_vulkan::capture::cmd::DynRec::BlendEnable { .. }
                | victory_vulkan::capture::cmd::DynRec::BlendEquation { .. }
                | victory_vulkan::capture::cmd::DynRec::WriteMask { .. }
                | victory_vulkan::capture::cmd::DynRec::DepthTest(_)
                | victory_vulkan::capture::cmd::DynRec::DepthWrite(_)
                | victory_vulkan::capture::cmd::DynRec::DepthCompare(_)
                | victory_vulkan::capture::cmd::DynRec::StencilTest(_)
                | victory_vulkan::capture::cmd::DynRec::StencilOp { .. }
                | victory_vulkan::capture::cmd::DynRec::StencilCompareMask(_)
                | victory_vulkan::capture::cmd::DynRec::DepthBoundsTest(_)
                | victory_vulkan::capture::cmd::DynRec::DepthBiasEnable(_)
                | victory_vulkan::capture::cmd::DynRec::DepthBias(_)
                | victory_vulkan::capture::cmd::DynRec::CullMode(_)),
            ) => {
                let _ = writeln!(s, "  #{ci} {d:?}");
                continue;
            }
            CmdRec::BeginTarget { color, depth, extent, .. } => {
                let atts: Vec<String> = color.iter().map(|(image, _, format)| format!("{image:#x} fmt {format}")).collect();
                let _ = writeln!(s, "  #{ci} begin_target {extent:?} [{}] depth {depth:x?}", atts.join(", "));
                continue;
            }
            CmdRec::SetViewport(v) => {
                let _ = writeln!(s, "  #{ci} viewport {v:?}");
                continue;
            }
            CmdRec::SetScissor(v) => {
                let _ = writeln!(s, "  #{ci} scissor {v:?}");
                continue;
            }
            CmdRec::SetStencilReference(r) => {
                let _ = writeln!(s, "  #{ci} stencil_reference {r:#x}");
                continue;
            }
            CmdRec::Draw { .. } | CmdRec::DrawIndexed { .. } => {
                let _ = writeln!(s, "  #{ci} {}", c.name());
                continue;
            }
            _ => continue,
        };
        let Some(m) = open.meta.memory.iter().find(|m| m.buffer == buffer && offset >= m.buffer_offset && offset < m.buffer_offset + m.len).cloned() else {
            let _ = writeln!(s, "  #{ci} {what} {buffer:#x}+{offset:#x}: no captured range");
            continue;
        };
        if !cache.contains_key(&m.section) {
            let bytes = open.blob(&m.section).map_err(|e| e.to_string())?;
            cache.insert(m.section.clone(), bytes);
        }
        let at = (offset - m.buffer_offset) as usize;
        let bytes = &cache[&m.section];
        let vals: Vec<u32> = (0..words).filter_map(|i| bytes.get(at + i * 4..at + i * 4 + 4)).map(|b| u32::from_le_bytes(b.try_into().unwrap_or_default())).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bad = |b: &[u8]| victory_vulkan::capture::args::of(c).is_some_and(|(k, ..)| victory_vulkan::capture::args::absurd(k, b));
        let mark = if bad(&raw) { "  ABSURD" } else { "" };
        let _ = writeln!(s, "  #{ci} {what} title {:#x}: {vals:?}{mark}", m.base + (offset - m.buffer_offset));
        if let Some(h) = open.meta.host_args.iter().find(|h| h.submission as usize == index && h.command as usize == ci) {
            let kept: Vec<u32> = h.bytes.chunks_exact(4).take(words).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            let mark = if bad(&h.bytes[..(words * 4).min(h.bytes.len())]) { "  ABSURD" } else { "" };
            let _ = writeln!(s, "      kept at submission: {kept:?}{mark}");
        }
        let writers: Vec<String> = open.submissions[..=index].iter().enumerate().flat_map(|(si, sb)| sb.iter().enumerate().filter_map(move |(k, w)| match w {
            CmdRec::CopyBuffer { dst, dst_offset, size, .. } if *dst == buffer && offset >= *dst_offset && offset < dst_offset + size => Some(format!("{si}#{k}")),
            _ => None,
        })).collect();
        if !writers.is_empty() {
            let _ = writeln!(s, "      written in-frame by copy_buffer at {}", writers.join(" "));
        }
    }
    Ok(s)
}
