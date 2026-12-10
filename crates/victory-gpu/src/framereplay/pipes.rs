//! A replay's pipelines: one per (captured handle, pass formats), made against
//! the shared on-disk pipeline caches (`pipeline::vk_cache`, `<cache>/vulkan-pipelines`
//! and its `compute/`), so a `--prepare` run (no GPU lock: it submits nothing)
//! pays the compiles and the locked replay finds them cached.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use victory_vulkan::capture::build;
use victory_vulkan::capture::{CmdRec, Opened};
use victory_vulkan::pipeline::{Layout, Pipeline};

use super::{Options, retranslate};

/// A graphics bind's variant: `(id, captured handle, colour formats, depth format)`.
pub(super) type Variant = (u64, u64, Vec<i32>, Option<i32>);

/// Gives each graphics bind a variant id for the formats of the pass it belongs to (rewriting
/// the bind); returns the variants.
pub(super) fn variants(subs: &mut [Vec<CmdRec>]) -> Vec<Variant> {
    let mut ids: HashMap<(u64, Vec<i32>, Option<i32>), u64> = HashMap::new();
    let mut out = Vec::new();
    for sub in subs.iter_mut() {
        let formats = build::bind_formats(sub);
        for (c, f) in sub.iter_mut().zip(formats) {
            if let CmdRec::BindPipeline { compute: false, pipeline, .. } = c
                && *pipeline != 0
            {
                match f {
                    Some((color, depth)) => {
                        let next = (1u64 << 62) | out.len() as u64;
                        let id = *ids.entry((*pipeline, color.clone(), depth)).or_insert_with(|| {
                            out.push((next, *pipeline, color, depth));
                            next
                        });
                        *pipeline = id;
                    }
                    // A bind no pass follows draws nothing.
                    None => *pipeline = 0,
                }
            }
        }
    }
    out
}

/// The pipelines made, by variant id (0 = refused), and a report line.
pub(super) struct Made {
    pub ids: HashMap<u64, u64>,
    pub pipelines: Vec<Pipeline>,
    pub text: String,
}

/// Makes every pipeline `subs` binds (after [`variants`]) and every compute pipeline.
pub(super) fn make<R: std::io::Read + std::io::Seek>(
    device: &victory_vulkan::device::Device,
    layout: &Layout,
    open: &mut Opened<R>,
    wanted: Vec<Variant>,
    opts: &Options,
) -> Result<Made, String> {
    let meta = &open.meta;
    let stage_keys: Vec<(String, String)> =
        meta.pipelines.iter().flat_map(|p| p.stages.iter().map(|s| (s.stage.clone(), s.hash.clone()))).collect();
    let mut swap = retranslate::Swap::new(opts.retranslate.as_deref(), &opts.retranslate_stages, &stage_keys)?;
    let graphics = crate::pipeline::vk_cache::cache(device);
    let compute = crate::pipeline::vk_cache::compute_cache(device);
    let (mut built, mut refused) = (0usize, 0usize);
    let began = Instant::now();
    let mut jobs = wanted;
    for p in meta.pipelines.iter().filter(|p| p.compute) {
        jobs.push((p.handle, p.handle, Vec::new(), None));
    }
    let records: HashMap<u64, victory_vulkan::capture::model::PipelineRec> =
        meta.pipelines.iter().map(|p| (p.handle, p.clone())).collect();
    let mut blobs: HashMap<String, Vec<u8>> = HashMap::new();
    let mut out = Made { ids: HashMap::new(), pipelines: Vec::new(), text: String::new() };
    for (id, handle, color, depth) in jobs {
        let Some(rec) = records.get(&handle) else { continue };
        let mut spirv = Vec::new();
        for s in &rec.stages {
            if !blobs.contains_key(&s.spirv) {
                blobs.insert(s.spirv.clone(), open.blob(&s.spirv).map_err(|e| e.to_string())?);
            }
            spirv.push(swap.apply(&s.stage, &s.hash, &blobs[&s.spirv]));
        }
        let cache = if rec.compute { compute } else { graphics };
        match build::pipeline(device, layout, rec, &spirv, &color, depth, cache) {
            Ok(p) => {
                // GPU time by pipeline (`VICTORY_GPU_TIMESTAMPS`) names replayed pipelines like live ones.
                crate::frame_dump::label_pipeline(build::raw_of(p.handle()), rec.label.clone());
                out.ids.insert(id, build::raw_of(p.handle()));
                out.pipelines.push(p);
                built += 1;
            }
            Err(e) => {
                tracing::warn!(%e, label = %rec.label, "replay: pipeline refused; its binds become null");
                out.ids.insert(id, 0);
                refused += 1;
            }
        }
    }
    let secs = began.elapsed().as_secs_f64();
    let saved = std::time::Instant::now();
    crate::pipeline::vk_cache::flush_all();
    let _ = writeln!(out.text, "{}", swap.summary());
    let _ = writeln!(
        out.text,
        "pipelines: {built} built, {refused} refused, {secs:.1} s (caches written in {:.1} s)",
        saved.elapsed().as_secs_f64()
    );
    Ok(out)
}

/// `--prepare`: the pipelines only, into the on-disk caches. Opens a device and submits nothing,
/// so it runs under `scripts/heavy`, not the GPU lock.
pub fn prepare(opts: &Options) -> Result<String, String> {
    let mut open = super::open(&opts.capture)?;
    let shared = crate::record::shared().ok_or("no Vulkan device on this machine")?;
    let device = shared.device();
    let (layout, _) = crate::pipeline::vulkan::world(device).ok_or("no pipeline layout / descriptor sets")?;
    let mut subs = open.submissions.clone();
    let wanted = variants(&mut subs);
    let made = make(device, layout, &mut open, wanted, opts)?;
    Ok(format!("prepare: {}", made.text))
}
