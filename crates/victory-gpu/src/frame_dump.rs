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
//!
//! `VICTORY_RANGE_PROBE` also asks for the pass list, because the range-probe
//! table a report prints is a table of *passes*, and this is where a frame's
//! passes are recorded with their format and extent: the list is written beside
//! the dump (`range-probe.txt`) and no reduction runs (`victory_gpu::range_probe`)
//! — every row reads `not probed`.

mod convert;
// The image rules of a per-pass dump (PLAN §24 R3): what picture a target is
// made into, decided from the console format. Pure, and not yet called by the
// readback that would use it (`passes::dump_passes`).
mod dump;
mod image;
mod order;
mod passes;
mod plan;
mod png;
mod preview;

pub(crate) use preview::{capture_draw_inputs, record_draw_inputs};
mod quads;


use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_vulkan::stream::{Command, Stream, handles};

/// Whether `VICTORY_FRAME_DUMP` is enabled (one cached `OnceLock` check).
#[inline]
pub(crate) fn active() -> bool {
    dump_path().is_some()
}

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

/// Whether `VICTORY_FRAME_DUMP` is enabled.
pub(crate) fn enabled() -> bool {
    dump_path().is_some()
}

/// Metadata recorded for each built Vulkan pipeline so draws can name their
/// vertex/pixel shaders and dump SPIR-V for presented passes.
#[derive(Clone)]
struct PipelineMeta {
    label: String,
    topology: u32,
    /// The title state it was built with (blend, depth/stencil words),
    /// printed beside the topology: a draw that paints nothing over black
    /// is often a blend, and this is where it shows.
    state: String,
    stages: Vec<(String, String, Vec<u8>)>,
}

static PIPELINES: OnceLock<Mutex<HashMap<u64, PipelineMeta>>> = OnceLock::new();

fn pipelines() -> &'static Mutex<HashMap<u64, PipelineMeta>> {
    PIPELINES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Every Vulkan pipeline's shaders (`stage:name+...`), by handle, always: a
/// submission that never completes is named by the pipelines it binds
/// (`record::describe`), and that line is printed in runs that asked for no
/// frame dump.
static LABELS: OnceLock<Mutex<HashMap<u64, String>>> = OnceLock::new();

/// Notes the shaders of a built pipeline under its handle.
pub(crate) fn label_pipeline(pipeline_raw: u64, label: String) {
    LABELS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .insert(pipeline_raw, label);
}

/// Returns the recorded `stage:name+...` label for pipeline handle `pipeline_raw`, if known.
pub(crate) fn pipeline_label(pipeline_raw: u64) -> Option<String> {
    LABELS.get()?.lock().get(&pipeline_raw).cloned()
}

/// Appends the shaders of the pipeline with this handle to `out`, or the
/// handle itself when it was not built here.
pub(crate) fn write_label(out: &mut String, pipeline_raw: u64) {
    use std::fmt::Write;
    match LABELS
        .get()
        .and_then(|labels| labels.lock().get(&pipeline_raw).map(|l| out.push_str(l)))
    {
        Some(()) => {}
        None => {
            let _ = write!(out, "{pipeline_raw:#x}");
        }
    }
}

/// Registers a newly built Vulkan pipeline with its stage names, hashes, and
/// SPIR-V bytes (only stored when `VICTORY_FRAME_DUMP` is enabled).
pub(crate) fn register_pipeline(
    pipeline_raw: u64,
    topology: u32,
    state: String,
    stages: Vec<(String, String, Vec<u8>)>,
) {
    // The title names its containers (`shader names`, PLAN §24 R2), so a pass
    // and a pipeline read as an effect rather than as 16 hex digits.
    let label = stages
        .iter()
        .map(|(st, hash, _)| format!("{st}:{}", victory_shaders::names::label(hash)))
        .collect::<Vec<_>>()
        .join("+");
    label_pipeline(pipeline_raw, label.clone());
    if dump_path().is_none() {
        return;
    }
    pipelines().lock().insert(
        pipeline_raw,
        PipelineMeta {
            label,
            topology,
            state,
            stages,
        },
    );
}

/// Whether `VICTORY_PASS_TARGETS=1` is set (dump offscreen pass targets).
fn pass_targets_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_PASS_TARGETS").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// Where the range probe's pass list goes (`VICTORY_RANGE_PROBE`), or `None`.
///
/// The switch carries the path the way `VICTORY_FRAME_DUMP` does: `1` alone
/// turns the probe on but names no file, and a report with no file has no
/// section. `victory-soak` passes its own path here.
fn probe_path() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let raw = std::env::var_os(crate::range_probe::SWITCH)?;
        if raw.is_empty() || raw == "0" {
            return None;
        }
        Some(PathBuf::from(raw))
    })
    .as_ref()
}

/// Writes the pass list a range-probe table is built from (`VICTORY_RANGE_PROBE`).
///
/// One line per pass of the presented frame, in the columns
/// [`victory_formats::range_probe::Report`]'s table needs: index, the pixel
/// shader that wrote it, its extent and its destination's format number (the
/// depth format for a pass with no colour target). Nothing is reduced — the
/// device half is [`crate::range_probe`]'s and answers `None` — so every row of
/// the report built from this reads `not probed`.
fn write_probe_list(path: &Path, passes: &[PassRecord]) {
    let pipes = pipelines().lock();
    let mut list = String::new();
    for (index, pass) in passes.iter().enumerate() {
        list.push_str(&format!(
            "{index}|{}|{}|{}|{}\n",
            passes::pixel_shader(pass, &pipes).unwrap_or_else(|| format!("pass_{index}")),
            pass.extent.0,
            pass.extent.1,
            pass.formats.first().copied().or(pass.depth_format).unwrap_or(0),
        ));
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, list);
}
/// Metadata for each unique offscreen render pass target in the most recent frame.
#[derive(Clone, Debug)]
pub(crate) struct PassTargetMeta {
    pub(crate) pass_idx: usize,
    pub(crate) target_key: usize,
    pub(crate) format_bits: i32,
    pub(crate) shaders: String,
}

/// Unique render-target metadata from the most recent frame, for `VICTORY_PASS_TARGETS`.
pub(crate) fn last_pass_metas() -> Vec<PassTargetMeta> {
    state().lock().last_pass_metas.clone()
}

#[derive(Clone, Debug)]
struct PassRecord {
    target_key: Option<usize>,
    target_image_raw: Option<u64>,
    extent: (u32, u32),
    formats: Vec<i32>,
    depth_format: Option<i32>,
    clear: [f32; 4],
    depth_test: Option<bool>,
    depth_write: Option<bool>,
    depth_compare: Option<String>,
    cull_mode: Option<String>,
    stencil_test: Option<bool>,
    stencil_compare: Option<String>,
    clear_ds: Option<(Option<f32>, Option<u8>)>,
    draws: Vec<DrawRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DrawKey {
    pipeline_raw: u64,
    kind: &'static str,
    count: u32,
    instances: u32,
    first_index: u32,
    vertex_offset: i32,
}

#[derive(Clone, Debug)]
struct DrawRecord {
    key: DrawKey,
    param_offset: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot4Value {
    Constants([u32; 2]),
    Address(u64),
}

const MAX_SLOT4_ENTRIES: usize = 65_536;

struct FrameState {
    passes: Vec<PassRecord>,
    dispatches: usize,
    last_written: Option<Instant>,
    written_shaders: BTreeSet<String>,
    draw_inputs: HashMap<(u32, u32, i32), String>,
    /// Each queued draw with the vertex/index binding it was recorded under
    /// (`list::views::captured_draw_bind`): read at submission, the global
    /// "last bind" made every draw of a frame show the last draw's buffers.
    queued_draw_inputs: Vec<((u32, u32, i32), Option<(u64, u64, u32)>)>,
    queued_roots: Vec<String>,
    last_pass_metas: Vec<PassTargetMeta>,
    root_constants_slot4: HashMap<u64, Slot4Value>,
    pass_indirects: BTreeMap<usize, Vec<(&'static str, victory_vulkan::stream::handles::Buffer, u64)>>,
}

impl FrameState {
    fn new() -> Self {
        Self {
            passes: Vec::new(),
            dispatches: 0,
            last_written: None,
            written_shaders: BTreeSet::new(),
            draw_inputs: HashMap::new(),
            queued_draw_inputs: Vec::new(),
            queued_roots: Vec::new(),
            last_pass_metas: Vec::new(),
            root_constants_slot4: HashMap::new(),
            pass_indirects: BTreeMap::new(),
        }
    }

    fn insert_slot4(&mut self, offset: u64, value: Slot4Value) {
        if self.root_constants_slot4.len() >= MAX_SLOT4_ENTRIES
            && !self.root_constants_slot4.contains_key(&offset)
        {
            self.root_constants_slot4.clear();
        }
        self.root_constants_slot4.insert(offset, value);
    }
}

/// Records the first two dwords of inline root constants for `slot 4` at
/// parameter-ring offset `offset` (only when `VICTORY_FRAME_DUMP` is active).
pub(crate) fn record_root_constants_slot4(offset: u32, words: [u32; 2]) {
    if dump_path().is_none() {
        return;
    }
    state()
        .lock()
        .insert_slot4(u64::from(offset), Slot4Value::Constants(words));
}

/// Records a `Root::Address` on `slot 4` at parameter-ring offset `offset`
/// so `frame-dump.txt` distinguishes `Root::Address` (`r4=addr`) from `Root::None`.
pub(crate) fn record_root_address_slot4(offset: u32, addr: u64) {
    if dump_path().is_none() {
        return;
    }
    state()
        .lock()
        .insert_slot4(u64::from(offset), Slot4Value::Address(addr));
}

static STATE: OnceLock<Mutex<FrameState>> = OnceLock::new();

fn state() -> &'static Mutex<FrameState> {
    STATE.get_or_init(|| Mutex::new(FrameState::new()))
}

/// Records all passes and draws in `streams` into the current frame buffer.
pub(crate) fn record_submission(streams: &[Stream]) {
    if dump_path().is_none() && !pass_targets_enabled() && probe_path().is_none() {
        return;
    }
    let mut st = state().lock();
    capture_draw_inputs(&mut st);
    for stream in streams {
        let mut active_pipeline: u64 = 0;
        let mut active_param_offset: Option<u64> = None;
        let mut cur_depth_test: Option<bool> = None;
        let mut cur_depth_write: Option<bool> = None;
        let mut cur_depth_compare: Option<String> = None;
        let mut cur_cull_mode: Option<String> = None;
        let mut cur_stencil_test: Option<bool> = None;
        let mut cur_stencil_compare: Option<String> = None;
        let mut pending_clear_ds: Option<(Option<f32>, Option<u8>)> = None;
        for cmd in stream.commands() {
            match cmd {
                Command::ClearTarget {
                    value:
                        victory_vulkan::target_layout::ClearValue::DepthStencil { depth, stencil },
                    ..
                } => {
                    let pair = (*depth, *stencil);
                    pending_clear_ds = Some(pair);
                    if let Some(p) = st.passes.last_mut() {
                        p.clear_ds = Some(pair);
                    }
                }
                Command::Dynamic(d) => {
                    use victory_vulkan::dynamic::DynamicState;
                    match d {
                        DynamicState::DepthTest(v) => {
                            cur_depth_test = Some(*v);
                            if let Some(p) = st.passes.last_mut() {
                                p.depth_test = Some(*v);
                            }
                        }
                        DynamicState::DepthWrite(v) => {
                            cur_depth_write = Some(*v);
                            if let Some(p) = st.passes.last_mut() {
                                p.depth_write = Some(*v);
                            }
                        }
                        DynamicState::DepthCompare(op) => {
                            let s = format!("{op:?}");
                            cur_depth_compare = Some(s.clone());
                            if let Some(p) = st.passes.last_mut() {
                                p.depth_compare = Some(s);
                            }
                        }
                        DynamicState::CullMode(c) => {
                            let s = format!("{c:?}");
                            cur_cull_mode = Some(s.clone());
                            if let Some(p) = st.passes.last_mut() {
                                p.cull_mode = Some(s);
                            }
                        }
                        DynamicState::StencilTest(v) => {
                            cur_stencil_test = Some(*v);
                            if let Some(p) = st.passes.last_mut() {
                                p.stencil_test = Some(*v);
                            }
                        }
                        DynamicState::StencilOp { faces, compare, .. }
                            if faces.as_raw() & 1 != 0 =>
                        {
                            let s = format!("{compare:?}");
                            cur_stencil_compare = Some(s.clone());
                            if let Some(p) = st.passes.last_mut() {
                                p.stencil_compare = Some(s);
                            }
                        }
                        _ => {}
                    }
                }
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
                        depth_test: cur_depth_test,
                        depth_write: cur_depth_write,
                        depth_compare: cur_depth_compare.clone(),
                        cull_mode: cur_cull_mode.clone(),
                        stencil_test: cur_stencil_test,
                        stencil_compare: cur_stencil_compare.clone(),
                        clear_ds: pending_clear_ds.take(),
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
                        depth_test: cur_depth_test,
                        depth_write: cur_depth_write,
                        depth_compare: cur_depth_compare.clone(),
                        cull_mode: cur_cull_mode.clone(),
                        stencil_test: cur_stencil_test,
                        stencil_compare: cur_stencil_compare.clone(),
                        clear_ds: pending_clear_ds.take(),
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
                    first_vertex,
                    ..
                } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw",
                                count: *vertex_count,
                                instances: *instance_count,
                                first_index: *first_vertex,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::DrawIndexed {
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    ..
                } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indexed",
                                count: *index_count,
                                instances: *instance_count,
                                first_index: *first_index,
                                vertex_offset: *vertex_offset,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::DrawIndirect { buffer, offset, count }
                | Command::DrawIndirectCount { buffer, offset, max_count: count, .. } => {
                    if !st.passes.is_empty() {
                        let pass_idx = st.passes.len() - 1;
                        st.pass_indirects.entry(pass_idx).or_default().push(("draw_indirect", *buffer, *offset));
                    }
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indirect",
                                count: *count,
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::DrawIndexedIndirect { buffer, offset, count }
                | Command::DrawIndexedIndirectCount { buffer, offset, max_count: count, .. } => {
                    if !st.passes.is_empty() {
                        let pass_idx = st.passes.len() - 1;
                        st.pass_indirects.entry(pass_idx).or_default().push(("draw_indexed_indirect", *buffer, *offset));
                    }
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indexed_indirect",
                                count: *count,
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::DrawMeshTasks { x, y, z } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_mesh",
                                count: x.saturating_mul(*y).saturating_mul(*z),
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::DrawMeshTasksIndirect { buffer, offset, count }
                | Command::DrawMeshTasksIndirectCount { buffer, offset, max_count: count, .. } => {
                    if !st.passes.is_empty() {
                        let pass_idx = st.passes.len() - 1;
                        st.pass_indirects.entry(pass_idx).or_default().push(("draw_mesh_indirect", *buffer, *offset));
                    }
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_mesh_indirect",
                                count: *count,
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                        });
                    }
                }
                Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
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
    let dump = dump_path();
    if dump.is_none() && !pass_targets_enabled() && probe_path().is_none() {
        return;
    }
    let mut st = state().lock();
    let passes = std::mem::take(&mut st.passes);
    let dispatches = std::mem::take(&mut st.dispatches);
    let draw_inputs = std::mem::take(&mut st.draw_inputs);
    let pass_indirects = std::mem::take(&mut st.pass_indirects);
    // Retain `root_constants_slot4` across presents: frame N+1 command lists
    // are often recorded before Present(N) runs, so wiping on present drops
    // frame N+1's slot-4 metadata. Growth is bounded by `MAX_SLOT4_ENTRIES`.
    if !passes.is_empty() {
        let labels = LABELS.get().map(|m| m.lock());
        st.last_pass_metas = passes::collect_pass_metas(&passes, labels.as_deref());
    }
    let Some(path) = dump else {
        // A probe asked for alone needs no dump: the pass list is the whole
        // of what it writes, and it is rewritten at the dump's own pace.
        if let Some(probe) = probe_path()
            && st
                .last_written
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            st.last_written = Some(Instant::now());
            write_probe_list(probe, &passes);
        }
        return;
    };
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
    let mut frame_pipes: BTreeSet<u64> = BTreeSet::new();

    for (idx, pass) in passes.iter().enumerate() {
        let is_presented = shown.is_some() && pass.target_key == shown;
        let target_label = match (pass.target_key, pass.target_image_raw) {
            (Some(k), _) => format!("{k:#x}"),
            (None, Some(img)) => format!("img:{img:#x}"),
            (None, None) => "unknown".to_owned(),
        };
        let tag = if is_presented { " [PRESENTED]" } else { "" };
        let clear_ds_str = pass.clear_ds.map_or_else(String::new, |(d, s)| {
            format!(" clear_ds=({d:?},{s:?})")
        });
        let ds_str = format!(
            " depth_test={:?} depth_write={:?} depth_cmp={} stencil_test={:?} stencil_cmp={} cull={}{clear_ds_str}",
            pass.depth_test,
            pass.depth_write,
            pass.depth_compare.as_deref().unwrap_or("none"),
            pass.stencil_test,
            pass.stencil_compare.as_deref().unwrap_or("none"),
            pass.cull_mode.as_deref().unwrap_or("none"),
        );
        out.push_str(&format!(
            "pass #{idx}: target={target_label} {}x{} fmts={:?} depth={:?} clear=[{:.2},{:.2},{:.2},{:.2}]{ds_str} draws={}{tag}\n",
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

        out.push_str(&order::order_line(pass, &pipes));
        if let Some(refs) = pass_indirects.get(&idx) {
            for audit in crate::indirect_audit::summarize_pass_indirects(idx, refs) {
                out.push_str(&crate::indirect_audit::format_audit_line(&audit));
            }
        }
        let mut grouped: BTreeMap<DrawKey, (usize, Option<u64>)> = BTreeMap::new();
        for d in &pass.draws {
            if d.key.pipeline_raw != 0 {
                frame_pipes.insert(d.key.pipeline_raw);
            }
            let entry = grouped.entry(d.key.clone()).or_insert((0, d.param_offset));
            entry.0 += 1;
            entry.1 = d.param_offset;
        }
        for (k, (times, off)) in grouped {
            let pipe_str = pipes
                .get(&k.pipeline_raw)
                .map(|m| format!("{} topo={} {}", m.label, m.topology, m.state))
                .unwrap_or_else(|| format!("pipe:{:#x}", k.pipeline_raw));
            let off_str = off.map_or_else(|| "none".to_owned(), |o| format!("+{o}"));
            let rc4_str = off
                .and_then(|o| st.root_constants_slot4.get(&o))
                .map_or_else(String::new, |v| match *v {
                    Slot4Value::Constants([w0, w1]) => format!(" rc4=[{w0:#x},{w1:#x}]"),
                    Slot4Value::Address(addr) => format!(" r4={addr:#x}"),
                });
            let range = if k.kind == "draw_indexed" {
                format!(" first={} base={}", k.first_index, k.vertex_offset)
            } else if k.first_index != 0 {
                format!(" first={}", k.first_index)
            } else {
                String::new()
            };
            out.push_str(&format!(
                "  {}x {}({}x{}{range}) param={off_str}{rc4_str} {pipe_str}\n",
                times, k.kind, k.count, k.instances
            ));
            if k.kind == "draw_indexed"
                && let Some(preview) = draw_inputs.get(&(k.count, k.first_index, k.vertex_offset))
            {
                out.push_str(&format!("    inputs: {preview}\n"));
            }
        }
    }

    // Write SPIR-V binaries for every pipeline used in the dumped frame.
    if !frame_pipes.is_empty() {
        let _ = std::fs::create_dir_all(&shader_dir);
        let mut dumped = Vec::new();
        for pipe_raw in frame_pipes {
            if let Some(meta) = pipes.get(&pipe_raw) {
                for (stage, hash, spv) in &meta.stages {
                    let fname = format!("{stage}-{hash}.spv");
                    if st.written_shaders.insert(fname.clone()) {
                        let _ = std::fs::write(shader_dir.join(&fname), spv);
                        if let Some(asm) = victory_spirv_emit::disasm::disassemble_spv(spv) {
                            let _ = std::fs::write(
                                shader_dir.join(format!("{stage}-{hash}.spvasm")),
                                asm,
                            );
                        }
                    }
                    dumped.push(fname);
                }
            }
        }
        if !dumped.is_empty() {
            dumped.sort();
            dumped.dedup();
            out.push_str(&format!(
                "frame shaders ({}): {}\n",
                shader_dir.display(),
                dumped.join(", ")
            ));
        }
    }

    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
        crate::buffer_dump::dump_on_present(frame, parent);
    } else {
        crate::buffer_dump::dump_on_present(frame, Path::new("."));
    }
    let _ = std::fs::write(path, out);
}

#[cfg(test)]
mod tests;

