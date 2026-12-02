//! One-frame pass and draw table for blank-screen diagnosis (`VICTORY_FRAME_DUMP`).
//!
//! When `VICTORY_FRAME_DUMP=<path>` is set, this module records every render
//! pass and draw/dispatch submitted during a frame and writes a compact,
//! human-readable summary on present (throttled to ~1/s, like `--screenshot
//! last`, so the dump always describes the latest presented frame). It also
//! writes `.spv` binaries for *only* the pipelines that drew into the
//! presented render target into `<dir>/frame-shaders/`.
//!
//! Completely inert (one `OnceLock` check) when `VICTORY_FRAME_DUMP` is unset.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_vulkan::stream::{Command, Stream, handles};

/// Dump destination path (`VICTORY_FRAME_DUMP`), or `None` when disabled.
fn dump_path() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let raw = std::env::var_os("VICTORY_FRAME_DUMP")?;
        if raw.is_empty() || raw == "0" {
            return None;
        }
        Some(PathBuf::from(raw))
    })
    .as_ref()
}

/// Metadata recorded for each built Vulkan pipeline so draws can name their
/// vertex/pixel shaders and dump SPIR-V for presented passes.
#[derive(Clone)]
struct PipelineMeta {
    label: String,
    topology: u32,
    stages: Vec<(String, String, Vec<u8>)>,
}

static PIPELINES: OnceLock<Mutex<HashMap<u64, PipelineMeta>>> = OnceLock::new();

fn pipelines() -> &'static Mutex<HashMap<u64, PipelineMeta>> {
    PIPELINES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Registers a newly built Vulkan pipeline with its stage names, hashes, and
/// SPIR-V bytes (only stored when `VICTORY_FRAME_DUMP` is enabled).
pub(crate) fn register_pipeline(
    pipeline_raw: u64,
    topology: u32,
    stages: Vec<(String, String, Vec<u8>)>,
) {
    if dump_path().is_none() {
        return;
    }
    let label = stages
        .iter()
        .map(|(st, hash, _)| format!("{st}:{hash}"))
        .collect::<Vec<_>>()
        .join("+");
    pipelines().lock().insert(
        pipeline_raw,
        PipelineMeta {
            label,
            topology,
            stages,
        },
    );
}

#[derive(Clone, Debug)]
struct PassRecord {
    target_key: Option<usize>,
    target_image_raw: Option<u64>,
    extent: (u32, u32),
    formats: Vec<i32>,
    depth_format: Option<i32>,
    clear: [f32; 4],
    draws: Vec<DrawRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DrawKey {
    pipeline_raw: u64,
    kind: &'static str,
    count: u32,
    instances: u32,
}

#[derive(Clone, Debug)]
struct DrawRecord {
    key: DrawKey,
    param_offset: Option<u64>,
}

struct FrameState {
    passes: Vec<PassRecord>,
    dispatches: usize,
    last_written: Option<Instant>,
    written_shaders: BTreeSet<String>,
}

impl FrameState {
    fn new() -> Self {
        Self {
            passes: Vec::new(),
            dispatches: 0,
            last_written: None,
            written_shaders: BTreeSet::new(),
        }
    }
}

static STATE: OnceLock<Mutex<FrameState>> = OnceLock::new();

fn state() -> &'static Mutex<FrameState> {
    STATE.get_or_init(|| Mutex::new(FrameState::new()))
}

/// Records all passes and draws in `streams` into the current frame buffer.
pub(crate) fn record_submission(streams: &[Stream]) {
    if dump_path().is_none() {
        return;
    }
    let mut st = state().lock();
    for stream in streams {
        let mut active_pipeline: u64 = 0;
        let mut active_param_offset: Option<u64> = None;
        for cmd in stream.commands() {
            match cmd {
                Command::BeginTarget {
                    color,
                    depth,
                    extent,
                    clear,
                } => {
                    let first_raw = color.first().map(|(img, _, _)| handles::image_raw(*img));
                    let target_key = first_raw.and_then(crate::target::key_of_image);
                    let formats = color
                        .iter()
                        .map(|(_, _, fmt)| handles::format_bits(*fmt))
                        .collect();
                    let depth_format = depth.map(|(_, _, fmt)| handles::format_bits(fmt));
                    st.passes.push(PassRecord {
                        target_key,
                        target_image_raw: first_raw,
                        extent: (extent.width, extent.height),
                        formats,
                        depth_format,
                        clear: *clear,
                        draws: Vec::new(),
                    });
                }
                Command::BeginRendering { extent, .. } => {
                    st.passes.push(PassRecord {
                        target_key: None,
                        target_image_raw: None,
                        extent: (extent.width, extent.height),
                        formats: Vec::new(),
                        depth_format: None,
                        clear: [0.0; 4],
                        draws: Vec::new(),
                    });
                }
                Command::BindPipeline { pipeline, .. } => {
                    active_pipeline = handles::pipeline_raw(*pipeline);
                }
                Command::PushDescriptorBuffer { offset, .. } => {
                    active_param_offset = Some(*offset);
                }
                Command::BindDescriptorSets {
                    dynamic_offsets, ..
                } => {
                    if let Some(&off) = dynamic_offsets.first() {
                        active_param_offset = Some(u64::from(off));
                    }
                }
                Command::Draw {
                    vertex_count,
                    instance_count,
                    ..
                } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw",
                                count: *vertex_count,
                                instances: *instance_count,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::DrawIndexed {
                    index_count,
                    instance_count,
                    ..
                } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indexed",
                                count: *index_count,
                                instances: *instance_count,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::DrawIndirect { count, .. } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indirect",
                                count: *count,
                                instances: 1,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::Dispatch { .. } => {
                    st.dispatches += 1;
                }
                _ => {}
            }
        }
    }
}

/// Flushes the completed frame's pass/draw summary on present, throttled to
/// ~1/s so `frame-dump.txt` tracks the latest presented frame with low overhead.
pub(crate) fn on_present(frame: u64, shown: Option<usize>) {
    let Some(path) = dump_path() else {
        return;
    };
    let mut st = state().lock();
    let passes = std::mem::take(&mut st.passes);
    let dispatches = std::mem::take(&mut st.dispatches);
    let total_draws: usize = passes.iter().map(|p| p.draws.len()).sum();
    if passes.is_empty() && dispatches == 0 {
        return;
    }
    let should_write = st
        .last_written
        .is_none_or(|t| t.elapsed() >= Duration::from_secs(1) && total_draws > 0);
    if !should_write {
        return;
    }
    st.last_written = Some(Instant::now());

    let pipes = pipelines().lock();
    let mut out = String::new();
    let shown_str = shown.map_or_else(|| "none".to_owned(), |k| format!("{k:#x}"));
    out.push_str(&format!(
        "frame={frame} shown={shown_str} passes={} draws={total_draws} dispatches={dispatches}\n",
        passes.len()
    ));

    let shader_dir = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("frame-shaders");
    let mut presented_pipes: BTreeSet<u64> = BTreeSet::new();

    for (idx, pass) in passes.iter().enumerate() {
        let is_presented = shown.is_some() && pass.target_key == shown;
        let target_label = match (pass.target_key, pass.target_image_raw) {
            (Some(k), _) => format!("{k:#x}"),
            (None, Some(img)) => format!("img:{img:#x}"),
            (None, None) => "unknown".to_owned(),
        };
        let tag = if is_presented { " [PRESENTED]" } else { "" };
        out.push_str(&format!(
            "pass #{idx}: target={target_label} {}x{} fmts={:?} depth={:?} clear=[{:.2},{:.2},{:.2},{:.2}] draws={}{tag}\n",
            pass.extent.0,
            pass.extent.1,
            pass.formats,
            pass.depth_format,
            pass.clear[0],
            pass.clear[1],
            pass.clear[2],
            pass.clear[3],
            pass.draws.len(),
        ));

        // Collapse identical (pipeline, draw_kind, count, instances) inside the pass.
        let mut grouped: BTreeMap<DrawKey, (usize, Option<u64>)> = BTreeMap::new();
        for d in &pass.draws {
            if is_presented && d.key.pipeline_raw != 0 {
                presented_pipes.insert(d.key.pipeline_raw);
            }
            let entry = grouped.entry(d.key.clone()).or_insert((0, d.param_offset));
            entry.0 += 1;
            entry.1 = d.param_offset;
        }
        for (k, (times, off)) in grouped {
            let pipe_str = pipes
                .get(&k.pipeline_raw)
                .map(|m| format!("{} topo={}", m.label, m.topology))
                .unwrap_or_else(|| format!("pipe:{:#x}", k.pipeline_raw));
            let off_str = off.map_or_else(|| "none".to_owned(), |o| format!("+{o}"));
            out.push_str(&format!(
                "  {}x {}({}x{}) param={off_str} {pipe_str}\n",
                times, k.kind, k.count, k.instances
            ));
        }
    }

    // Write SPIR-V binaries for only the pipelines that drew to the presented target.
    if !presented_pipes.is_empty() {
        let _ = std::fs::create_dir_all(&shader_dir);
        let mut dumped = Vec::new();
        for pipe_raw in presented_pipes {
            if let Some(meta) = pipes.get(&pipe_raw) {
                for (stage, hash, spv) in &meta.stages {
                    let fname = format!("{stage}-{hash}.spv");
                    if st.written_shaders.insert(fname.clone()) {
                        let _ = std::fs::write(shader_dir.join(&fname), spv);
                    }
                    dumped.push(fname);
                }
            }
        }
        if !dumped.is_empty() {
            dumped.sort();
            dumped.dedup();
            out.push_str(&format!(
                "presented shaders ({}): {}\n",
                shader_dir.display(),
                dumped.join(", ")
            ));
        }
    }

    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, out);
}
