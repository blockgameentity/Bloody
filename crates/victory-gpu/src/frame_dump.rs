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

mod convert;
mod order;
mod passes;
mod plan;
mod quads;

pub(crate) use plan::{PassInput, Stats, plan as plan_pass_dump};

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

/// Unique render-target keys from the most recent frame, for `VICTORY_PASS_TARGETS`.
pub(crate) fn last_pass_targets() -> Vec<usize> {
    state().lock().last_pass_targets.clone()
}

/// Queues a compact VB/CBV input preview for one `DrawIndexed` call when
/// `VICTORY_FRAME_DUMP` is active (at most 160 draws per frame). The title can
/// still be filling the buffers here, so the bytes are read at submission.
pub(crate) fn record_draw_inputs(indices: u32, first: u32, base: i32, list_stride: Option<u32>) {
    if dump_path().is_none() {
        return;
    }
    let mut st = state().lock();
    let key = (indices, first, base);
    if st.queued_draw_inputs.len() >= 160
        || st.draw_inputs.contains_key(&key)
        || st.queued_draw_inputs.iter().any(|(k, _)| *k == key)
    {
        return;
    }
    st.queued_draw_inputs
        .push((key, Some(crate::list::views::live_draw_bind())));
    st.queued_roots
        .push(format!(" list_stride={list_stride:?}{}", roots_summary()));
}

/// The root arguments in force at record time: per root its first descriptor's
/// eight words, then each of the next seven 32-byte slots as `tag:texslot`.
fn roots_summary() -> String {
    let mut out = String::new();
    for (slot, at) in crate::list::roots::parameters(false) {
        if at < 0x10000 {
            continue;
        }
        let rd = |off: u64| -> u32 {
            // SAFETY: a root argument addresses title memory that holds at
            // least a few descriptors; only a dump reads it.
            unsafe { ((at + off) as *const u32).read_unaligned() }
        };
        let w: Vec<String> = (0..112u64).map(|i| format!("{:x}", rd(i * 4))).collect();
        out.push_str(&format!(" r{slot}@{at:#x}=[{}]", w.join(" ")));
    }
    out
}

/// Reads the queued previews now that the title has submitted their draws.
fn capture_draw_inputs(st: &mut FrameState) {
    let queued = std::mem::take(&mut st.queued_draw_inputs);
    let roots = std::mem::take(&mut st.queued_roots);
    for ((key, bind), roots) in queued.into_iter().zip(roots) {
        let mut summary = preview_draw_inputs(key.0, key.1, key.2, bind);
        summary.push_str(&roots);
        st.draw_inputs.insert(key, summary);
    }
}

fn preview_draw_inputs(count: u32, first: u32, base: i32, bind: Option<(u64, u64, u32)>) -> String {
    let (vb, ib, stride) = bind.unwrap_or((0, 0, 0));
    let root0 = crate::list::roots::parameters(false)
        .into_iter()
        .find(|(s, _)| *s == 0)
        .map(|(_, a)| a)
        .unwrap_or(0);
    let cb_host = match crate::descriptor::view(root0) {
        Some(crate::descriptor::View::Constant(buf, _)) => buf,
        _ => 0,
    };
    let idx0 = if ib >= 0x10000 {
        // SAFETY: `ib` is the title's bound index buffer memory.
        unsafe { *((ib + u64::from(first) * 2) as *const u16) }
    } else {
        0
    };
    let v_idx = (i64::from(base) + i64::from(idx0)).max(0) as u64;
    let stride_u64 = u64::from(stride.max(16));
    let v_words = if vb >= 0x10000 {
        // SAFETY: `vb` is the title's bound vertex buffer memory.
        unsafe { std::slice::from_raw_parts((vb + v_idx * stride_u64) as *const u32, 4) }
    } else {
        &[0, 0, 0, 0]
    };
    let batch = (v_words[1] & 0xff) as u64;
    // The vertices the draw's indices span (16-bit indices, as `idx0`): a
    // draw whose glyphs are missing shows which part of the buffer it reads.
    let span = if ib >= 0x10000 && count > 0 {
        // SAFETY: the title's bound index buffer holds `first + count` indices.
        let indices = unsafe {
            std::slice::from_raw_parts((ib + u64::from(first) * 2) as *const u16, count as usize)
        };
        let (lo, hi) = indices
            .iter()
            .fold((u16::MAX, 0), |(lo, hi), &i| (lo.min(i), hi.max(i)));
        format!(" verts={lo}..={hi}")
    } else {
        String::new()
    };
    let mut summary = format!(
        "vb={vb:#x} ib={ib:#x} stride={stride} idx0={idx0}{span} v0=[{:08x} {:08x} ({:.1},{:.1})]",
        v_words[0],
        v_words[1],
        f32::from_bits(v_words[2]),
        f32::from_bits(v_words[3]),
    );
    if ib >= 0x10000 && vb >= 0x10000 && (count == 774 || count == 870) && stride == 24 {
        // Every index triple of a rect-list draw with its vertices
        // (x y z color u v), to `rects-<count>.txt` beside the dump.
        let mut text = String::new();
        // SAFETY: the title's bound index buffer holds `first + count` indices.
        let all = unsafe {
            std::slice::from_raw_parts((ib + u64::from(first) * 2) as *const u16, count as usize)
        };
        for tri in all.chunks(3) {
            for &i in tri {
                let at = vb + (i64::from(base) + i64::from(i)).max(0) as u64 * 24;
                // SAFETY: a probe read of the bound vertex buffer.
                let w: [u32; 6] = std::array::from_fn(|k| unsafe {
                    ((at + k as u64 * 4) as *const u32).read_unaligned()
                });
                text.push_str(&format!(
                    "{i}:({:.1},{:.1},{:.1}) {:08x} uv({:.4},{:.4})  ",
                    f32::from_bits(w[0]),
                    f32::from_bits(w[1]),
                    f32::from_bits(w[2]),
                    w[3],
                    f32::from_bits(w[4]),
                    f32::from_bits(w[5])
                ));
            }
            text.push('\n');
        }
        if let Some(dir) = dump_path().and_then(|p| p.parent()) {
            let _ = std::fs::write(dir.join(format!("rects-{count}.txt")), text);
        }
    }
    if ib >= 0x10000 && vb >= 0x10000 && count >= 6 && stride >= 8 {
        // SAFETY: the title's bound index and vertex buffers; a probe read.
        let idx =
            unsafe { std::slice::from_raw_parts((ib + u64::from(first) * 2) as *const u16, 9) };
        summary.push_str(&format!(" idx={idx:?} verts:"));
        for &i in &idx[..6] {
            let at = vb + (i64::from(base) + i64::from(i)).max(0) as u64 * u64::from(stride);
            let w: Vec<String> = (0..(stride / 4).min(6) as u64)
                // SAFETY: as above.
                .map(|k| {
                    format!("{:08x}", unsafe {
                        ((at + k * 4) as *const u32).read_unaligned()
                    })
                })
                .collect();
            summary.push_str(&format!(" [{}]", w.join(" ")));
        }
    }
    summary.push_str(&quads::cells(vb, ib, first, count, base, stride));
    if cb_host >= 0x10000 {
        let mut cb = [0.0f32; 16];
        // SAFETY: `cb_host` is the title's bound constant buffer memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (cb_host + batch * 64) as *const f32,
                cb.as_mut_ptr(),
                16,
            );
        }
        summary.push_str(&format!(
            " cb[b={batch} add=({:.2},{:.2},{:.2},{:.2}) mul=({:.2},{:.2},{:.2},{:.2}) tx={:.3} ty={:.3}]",
            cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7], cb[11], cb[15],
        ));
    }
    summary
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
    first_index: u32,
    vertex_offset: i32,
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
    draw_inputs: HashMap<(u32, u32, i32), String>,
    /// Each queued draw with the vertex/index binding it was recorded under
    /// (`list::views::captured_draw_bind`): read at submission, the global
    /// "last bind" made every draw of a frame show the last draw's buffers.
    queued_draw_inputs: Vec<((u32, u32, i32), Option<(u64, u64, u32)>)>,
    queued_roots: Vec<String>,
    last_pass_targets: Vec<usize>,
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
            last_pass_targets: Vec::new(),
        }
    }
}

static STATE: OnceLock<Mutex<FrameState>> = OnceLock::new();

fn state() -> &'static Mutex<FrameState> {
    STATE.get_or_init(|| Mutex::new(FrameState::new()))
}

/// Records all passes and draws in `streams` into the current frame buffer.
pub(crate) fn record_submission(streams: &[Stream]) {
    if dump_path().is_none() && !pass_targets_enabled() {
        return;
    }
    let mut st = state().lock();
    capture_draw_inputs(&mut st);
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
                Command::DrawIndirect { count, .. } => {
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
    let dump = dump_path();
    if dump.is_none() && !pass_targets_enabled() {
        return;
    }
    let mut st = state().lock();
    let passes = std::mem::take(&mut st.passes);
    let dispatches = std::mem::take(&mut st.dispatches);
    let draw_inputs = std::mem::take(&mut st.draw_inputs);
    if !passes.is_empty() {
        let mut unique_targets = Vec::new();
        for p in &passes {
            if let Some(k) = p.target_key
                && !unique_targets.contains(&k)
            {
                unique_targets.push(k);
            }
        }
        st.last_pass_targets = unique_targets;
    }
    let Some(path) = dump else {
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

        out.push_str(&order::order_line(pass, &pipes));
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
            let range = if k.kind == "draw_indexed" {
                format!(" first={} base={}", k.first_index, k.vertex_offset)
            } else if k.first_index != 0 {
                format!(" first={}", k.first_index)
            } else {
                String::new()
            };
            out.push_str(&format!(
                "  {}x {}({}x{}{range}) param={off_str} {pipe_str}\n",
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
    }
    let _ = std::fs::write(path, out);
}
