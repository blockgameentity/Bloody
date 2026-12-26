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
pub(crate) mod dispatches;
// Image rules of a per-pass dump (PLAN §24 R3); not yet called by `passes::dump_passes`.
mod dump;
mod image;
pub(crate) mod jobs;
mod draw_ds;
mod order;
mod rects;
mod view;
mod wanted;
mod views;
pub(crate) mod views_top;
pub(crate) use views::host_and_full;
mod views_bin;
use view::{refresh_view, view_note};
mod passes;
mod plan;
mod png;
mod present;
mod probe;
mod proxy_audit;
use probe::{probe_path, write_probe_list};
mod preview;
pub(crate) use present::on_present;
pub(crate) use preview::{capture_draw_inputs, record_draw_inputs};
mod quads;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use ash::vk;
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
    stages: Vec<(String, String, crate::spv_intern::Spv)>,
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
    stages: Vec<(String, String, crate::spv_intern::Spv)>,
) {
    // The title names its containers (`shader names`, PLAN §24 R2), so a pass
    // and a pipeline read as an effect rather than as 16 hex digits.
    let label = stages
        .iter()
        .map(|(st, hash, _)| format!("{st}:{}", victory_shaders::names::label(hash)))
        .collect::<Vec<_>>()
        .join("+");
    label_pipeline(pipeline_raw, label.clone());
    crate::framecap::pipes::note_graphics(pipeline_raw, topology, &state, &stages, &label);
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

/// Whether pass targets are recorded: `VICTORY_PASS_TARGETS=1`, or any `VICTORY_DUMP_AT`.
pub(crate) fn pass_targets_enabled() -> bool {
    wanted::enabled()
}

#[derive(Clone, Debug)]
pub(crate) struct PassTargetMeta {
    pub(crate) pass_idx: usize,
    pub(crate) target_key: usize,
    pub(crate) format_bits: i32,
    pub(crate) shaders: String,
    pub(crate) later_passes: Vec<(usize, String)>,
}

/// Unique render-target metadata from the most recent frame, for `VICTORY_PASS_TARGETS`.
pub(crate) fn last_pass_metas() -> Vec<PassTargetMeta> {
    state().lock().last_pass_metas.clone()
}

#[derive(Clone, Debug)]
struct PassRecord {
    target_key: Option<usize>,
    target_image_raw: Option<u64>,
    color_keys: Vec<(usize, i32)>,
    extent: (u32, u32),
    formats: Vec<i32>,
    depth_format: Option<(i32, Option<usize>)>,
    clear: [f32; 4],
    depth_test: Option<bool>,
    depth_write: Option<bool>,
    depth_compare: Option<vk::CompareOp>,
    cull_mode: Option<vk::CullModeFlags>,
    stencil_test: Option<bool>,
    stencil_compare: Option<vk::CompareOp>,
    write_masks: Option<Arc<[u8]>>,
    blend_enable: Option<Arc<[bool]>>,
    clear_ds: Option<(Option<f32>, Option<u8>)>,
    /// The viewport and scissor in force at the pass's first draw and where they came from.
    view: String,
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
    /// The scissor (x, y, w, h) in force at the draw: where a rect-list draw may write.
    rect: Option<[i32; 4]>,
    /// The depth/stencil/viewport-z state in force at the draw (`draw_ds::tag`).
    ds: draw_ds::Tag,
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
    root_constants_slot4: rustc_hash::FxHashMap<u64, Slot4Value>,
    root_tables: rustc_hash::FxHashMap<u64, [u64; 3]>,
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
            root_constants_slot4: Default::default(),
            root_tables: Default::default(),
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

    fn insert_root_tables(&mut self, offset: u64, r012: [u64; 3]) {
        if self.root_tables.len() >= MAX_SLOT4_ENTRIES && !self.root_tables.contains_key(&offset) {
            self.root_tables.clear();
        }
        self.root_tables.insert(offset, r012);
    }
}

/// Records `[r0, r1, r2]` host addresses for parameter-ring offset `offset`.
pub(crate) fn record_root_tables(offset: u32, r012: [u64; 3]) {
    if dump_path().is_none() {
        return;
    }
    state().lock().insert_root_tables(u64::from(offset), r012);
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
pub(crate) fn record_submission(streams: &[Stream], lane: &'static str) -> u64 {
    let seq = dispatches::record_streams(streams, lane);
    if jobs::enabled() {
        jobs::record_streams(streams, lane, seq);
    }
    if dump_path().is_none() && !pass_targets_enabled() && probe_path().is_none() {
        return seq;
    }
    // `--dump-at t:..` walks only the frames next to a dump time (`settled::timed_window_open`).
    if dump_path().is_none() && probe_path().is_none() && !crate::settled::timed_window_open() {
        return seq;
    }
    crate::list::stamp_census::enable();
    let mut st = state().lock();
    capture_draw_inputs(&mut st);
    for stream in streams {
        let mut active_pipeline: u64 = 0;
        let mut active_param_offset: Option<u64> = None;
        let mut active_rect: Option<[i32; 4]> = None;
        let mut cur_depth_test: Option<bool> = None;
        let mut cur_depth_write: Option<bool> = None;
        let mut cur_depth_compare: Option<vk::CompareOp> = None;
        let mut cur_cull_mode: Option<vk::CullModeFlags> = None;
        let mut cur_stencil_test: Option<bool> = None;
        let mut cur_stencil_compare: Option<vk::CompareOp> = None;
        let mut cur_write_masks: Option<Arc<[u8]>> = None;
        let mut cur_blend_enable: Option<Arc<[bool]>> = None;
        let mut cur_vz: Option<(f32, f32)> = None;
        let mut cur_bias: Option<[f32; 3]> = None;
        let mut pending_clear_ds: Option<(Option<f32>, Option<u8>)> = None;
        let mut trail = victory_vulkan::viewport_trail::Trail::new(victory_vulkan::viewport_trail::Policy::from_env());
        for cmd in stream.commands() {
            if victory_vulkan::stream_opt::is_draw(cmd) {
                trail.draw();
            }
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
                            cur_depth_compare = Some(*op);
                            if let Some(p) = st.passes.last_mut() {
                                p.depth_compare = cur_depth_compare;
                            }
                        }
                        DynamicState::DepthBias { constant, clamp, slope } => cur_bias = Some([*constant, *clamp, *slope]),
                        DynamicState::DepthBiasEnable(false) => cur_bias = None,
                        DynamicState::CullMode(c) => {
                            cur_cull_mode = Some(*c);
                            if let Some(p) = st.passes.last_mut() {
                                p.cull_mode = cur_cull_mode;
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
                            cur_stencil_compare = Some(*compare);
                            if let Some(p) = st.passes.last_mut() {
                                p.stencil_compare = cur_stencil_compare;
                            }
                        }
                        DynamicState::ColorWriteMask { masks, .. } => {
                            let m: Arc<[u8]> = masks.iter().map(|f| f.as_raw() as u8).collect();
                            cur_write_masks = Some(m.clone());
                            if let Some(p) = st.passes.last_mut() {
                                p.write_masks = Some(m);
                            }
                        }
                        DynamicState::ColorBlendEnable { enable, .. } => {
                            let e: Arc<[bool]> = enable.iter().copied().collect();
                            cur_blend_enable = Some(e.clone());
                            if let Some(p) = st.passes.last_mut() {
                                p.blend_enable = Some(e);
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
                    let mut target_key = None;
                    let mut color_keys: Vec<(usize, i32)> = Vec::with_capacity(color.len());
                    for (at, (img, _, fmt)) in color.iter().enumerate() {
                        let key = crate::target::key_of_image(handles::image_raw(*img));
                        if at == 0 {
                            target_key = key;
                        }
                        color_keys.extend(key.map(|k| (k, handles::format_bits(*fmt))));
                    }
                    let formats = color
                        .iter()
                        .map(|(_, _, fmt)| handles::format_bits(*fmt))
                        .collect();
                    let depth_format = depth.map(|(img, _, fmt)| (handles::format_bits(fmt), crate::target::key_of_image(handles::image_raw(img))));
                    st.passes.push(PassRecord {
                        target_key,
                        target_image_raw: first_raw,
                        color_keys,
                        extent: (extent.width, extent.height),
                        formats,
                        depth_format,
                        clear: *clear,
                        depth_test: cur_depth_test,
                        depth_write: cur_depth_write,
                        depth_compare: cur_depth_compare,
                        cull_mode: cur_cull_mode,
                        stencil_test: cur_stencil_test,
                        stencil_compare: cur_stencil_compare,
                        write_masks: cur_write_masks.clone(),
                        blend_enable: cur_blend_enable.clone(),
                        clear_ds: pending_clear_ds.take(),
                        view: String::new(),
                        draws: Vec::new(),
                    });
                    let verdict = trail.begin((extent.width, extent.height));
                    if let Some(p) = st.passes.last_mut() {
                        p.view = view_note(&trail, p.extent, verdict.other_extent);
                    }
                    // Rect-list draws write inside the scissor the pass really had.
                    active_rect = Some(trail.effective_scissor((extent.width, extent.height)));
                }
                Command::SetViewport(v) => {
                    cur_vz = v.first().map(|v| (v.min_depth, v.max_depth));
                    trail.set_viewport(v);
                    refresh_view(&mut st, &trail);
                }
                Command::BeginRendering { extent, .. } => {
                    st.passes.push(PassRecord {
                        target_key: None,
                        target_image_raw: None,
                        color_keys: Vec::new(),
                        extent: (extent.width, extent.height),
                        formats: Vec::new(),
                        depth_format: None,
                        clear: [0.0; 4],
                        depth_test: cur_depth_test,
                        depth_write: cur_depth_write,
                        depth_compare: cur_depth_compare,
                        cull_mode: cur_cull_mode,
                        stencil_test: cur_stencil_test,
                        stencil_compare: cur_stencil_compare,
                        write_masks: cur_write_masks.clone(),
                        blend_enable: cur_blend_enable.clone(),
                        clear_ds: pending_clear_ds.take(),
                        view: String::new(),
                        draws: Vec::new(),
                    });
                }
                Command::SetScissor(rects) => {
                    trail.set_scissor(rects);
                    refresh_view(&mut st, &trail);
                    active_rect = rects.first().map(|r| [r.offset.x, r.offset.y, r.extent.width as i32, r.extent.height as i32]);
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
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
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
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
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
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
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
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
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
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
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
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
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
    seq
}

#[cfg(test)]
mod tests;
