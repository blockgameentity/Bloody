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

mod submission;
pub(crate) use submission::record_submission;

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
    // The driver gives a destroyed pipeline's handle out again.
    crate::ab::variants::forget(pipeline_raw);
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

#[cfg(test)]
mod tests;
