//! The device half of a replay.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::time::Instant;

use victory_vulkan::capture::build::{self, raw_of};
use victory_vulkan::capture::decode::{RawMap, stream_of};
use victory_vulkan::capture::rebase::{Rebase, key_of};
use victory_vulkan::capture::{CmdRec, model::*, validate};
use victory_vulkan::image::{Image, ImageView};
use victory_vulkan::pipeline::Pipeline;

use super::{Options, describe, memory, reloc, retranslate};

#[derive(Default)]
struct Maps {
    images: HashMap<u64, u64>,
    views: HashMap<u64, u64>,
    buffers: HashMap<u64, u64>,
    pipelines: HashMap<u64, u64>,
    layout: u64,
    sets: HashMap<u64, u64>,
}

impl RawMap for Maps {
    fn image(&self, raw: u64) -> Option<u64> { self.images.get(&raw).copied() }
    fn view(&self, raw: u64) -> Option<u64> { self.views.get(&raw).copied() }
    fn buffer(&self, raw: u64) -> Option<u64> { self.buffers.get(&raw).copied() }
    fn pipeline(&self, raw: u64) -> Option<u64> { self.pipelines.get(&raw).copied() }
    fn layout(&self, _: u64) -> Option<u64> { Some(self.layout) }
    fn set(&self, raw: u64) -> Option<u64> { self.sets.get(&raw).copied() }
}

/// Gives each graphics bind a variant id for the formats of the pass it
/// belongs to; returns the variants `(id, captured handle, colour, depth)`.
type Variant = (u64, u64, Vec<i32>, Option<i32>);

fn variants(subs: &mut [Vec<CmdRec>]) -> Vec<Variant> {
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

pub fn run(opts: &Options) -> Result<String, String> {
    let mut open = super::open(&opts.capture)?;
    let mut text = describe(&open);
    let report = validate::validate(&open.meta, &open.submissions, &|n| open.has_blob(n));
    if !report.ok() && !opts.allow_incomplete {
        return Err(format!(
            "{text}refusing to replay: the capture is not whole (use --allow-incomplete to run it anyway; the picture will not be the title's)"
        ));
    }
    let shared = crate::record::shared().ok_or("no Vulkan device on this machine")?;
    let device = shared.device();
    let (layout, bound) = crate::pipeline::vulkan::world(device).ok_or("no pipeline layout / descriptor sets")?;
    let meta = open.meta.clone();
    let mut maps = Maps { layout: raw_of(layout.handle()), ..Default::default() };

    // Descriptor sets, by the role the capture recorded.
    for (raw, role) in &meta.sets {
        let new = match role.as_str() {
            "sampled" => bound.sampled_set(),
            "storage" => bound.storage_set(),
            "parameters" => bound.parameters(),
            r => r.strip_prefix("all:").and_then(|i| i.parse::<usize>().ok()).and_then(|i| bound.all().get(i).copied()),
        };
        if let Some(new) = new {
            maps.sets.insert(*raw, raw_of(new));
        }
    }

    // Images and views.
    let mut images: HashMap<u64, Image> = HashMap::new();
    let mut views: HashMap<u64, ImageView> = HashMap::new();
    for rec in &meta.images {
        images.insert(rec.handle, build::image(device, rec).map_err(|e| format!("image {:#x}: {e}", rec.handle))?);
    }
    for rec in &meta.views {
        let image = images.get(&rec.image).ok_or_else(|| format!("view {:#x}: image {:#x} missing", rec.handle, rec.image))?;
        views.insert(rec.handle, build::view(device, image, rec)?);
    }
    maps.images = images.iter().map(|(k, v)| (*k, raw_of(v.handle()))).collect();
    maps.views = views.iter().map(|(k, v)| (*k, v.raw())).collect();

    super::handoff::check_images(&meta.images)?;
    // Slot tables: a sampled image is made readable (empty: contents are not captured).
    let image_of: HashMap<u64, u64> = meta.views.iter().map(|v| (v.handle, v.image)).collect();
    let mut filled: BTreeSet<u64> = BTreeSet::new();
    let mut uploaded = (0usize, 0u64);
    for rec in meta.images.iter().filter(|r| r.content.is_some()) {
        let bytes = open.blob(rec.content.as_deref().unwrap_or_default()).map_err(|e| e.to_string())?;
        // Read-only layout stays read-only; anything else (attachments, UAVs, `GENERAL`) goes in `GENERAL`, which a pass loads from.
        let general = super::handoff::handoff(rec)? == super::handoff::Handoff::General;
        build::upload_contents(device, &images[&rec.handle], &bytes, general)
            .map_err(|e| format!("image {:#x} contents: {e}", rec.handle))?;
        filled.insert(rec.handle);
        uploaded.0 += 1;
        uploaded.1 += bytes.len() as u64;
    }
    let _ = writeln!(text, "image contents: {} images, {} MiB restored", uploaded.0, uploaded.1 >> 20);
    let mut skipped_slots = 0usize;
    for &(slot, view, layout_raw) in &meta.sampled_slots {
        let (Some(&image), Some(v)) = (image_of.get(&view), views.get(&view)) else { skipped_slots += 1; continue };
        if filled.insert(image) {
            build::zero_fill(device, &images[&image], layout_raw == 1)?;
        }
        bound.update_sampled_raw(slot, v.raw(), layout_raw != 1);
    }
    for &(slot, view) in &meta.storage_slots {
        let (Some(&image), Some(v)) = (image_of.get(&view), views.get(&view)) else { skipped_slots += 1; continue };
        if filled.insert(image) {
            build::zero_fill(device, &images[&image], true)?;
        }
        bound.update_storage_raw(slot, v.raw());
    }
    // Depth twins the frame writes before copying: start them zeroed in `GENERAL`, as the live twin starts.
    for rec in meta.images.iter().filter(|r| r.label.starts_with(victory_vulkan::capture::twins::LABEL)) {
        if filled.insert(rec.handle) {
            build::zero_fill(device, &images[&rec.handle], true)?;
        }
    }

    if skipped_slots > 0 {
        let _ = writeln!(text, "WARNING: {skipped_slots} descriptor slot(s) name a view or image the capture does not hold and were left unset");
    }
    // Memory and the parameter ring.
    let (loaded, mapped) = memory::load(&meta, |name, dst| open.blob_into(name, dst).map_err(|e| e.to_string()))?;
    let rebase = Rebase::new(loaded.placed.iter().copied());
    for raw in rebase.replay_buffers() {
        maps.buffers.insert(key_of(raw), raw);
    }
    let mut relocated = 0;
    let moves = if opts.relocate { loaded.moves.clone() } else { Vec::new() };
    if !moves.is_empty() {
        relocated += memory::relocate_mapped(&mapped, &moves);
    }
    for ring in &meta.ring {
        let mut bytes = open.blob(&ring.section).map_err(|e| e.to_string())?;
        relocated += reloc::words(&mut bytes, &moves);
        if !victory_vulkan::pipeline::restore_parameters(&bytes) {
            return Err("the parameter ring could not be restored".into());
        }
    }
    for b in meta.buffers.iter().filter(|b| b.kind == "ring") {
        maps.buffers.insert(b.handle, raw_of(bound.parameters_buffer()));
    }
    let _ = writeln!(
        text,
        "memory: {} windows in {} regions, {} MiB mapped and imported; {} device ranges moved, {} words relocated{}",
        loaded.ranges,
        loaded.regions,
        loaded.bytes >> 20,
        loaded.moved_ranges,
        relocated,
        if opts.relocate { "" } else { " (relocation off)" }
    );

    // Pipelines, one per (handle, pass formats).
    let mut subs = open.submissions.clone();
    let applied = rebase.apply(&mut subs);
    let _ = writeln!(text, "buffers: {} command offsets moved into their windows, {} in no window", applied.rewritten, applied.miss_count);
    if applied.miss_count > 0 {
        let first: Vec<String> = applied.misses.iter().map(|(b, o)| format!("{b:#x}+{o:#x}")).collect();
        if !opts.allow_incomplete {
            return Err(format!("{text}{} command offsets name no captured window (first {}); --allow-incomplete runs it anyway", applied.miss_count, first.join(", ")));
        }
        let _ = writeln!(text, "WARNING: offsets in no window (first {}); those commands will not resolve", first.join(", "));
    }
    let wanted = variants(&mut subs);
    let mut blobs: HashMap<String, Vec<u8>> = HashMap::new();
    let stage_keys: Vec<(String, String)> = meta.pipelines.iter().flat_map(|p| p.stages.iter().map(|s| (s.stage.clone(), s.hash.clone()))).collect();
    let mut swap = retranslate::Swap::new(opts.retranslate.as_deref(), &opts.retranslate_stages, &stage_keys)?;
    let (mut built, mut refused) = (0usize, 0usize);
    let began = Instant::now();
    let mut jobs: Vec<(u64, u64, Vec<i32>, Option<i32>)> = wanted;
    for p in meta.pipelines.iter().filter(|p| p.compute) {
        jobs.push((p.handle, p.handle, Vec::new(), None));
    }
    let mut pipelines: Vec<Pipeline> = Vec::new();
    for (id, handle, color, depth) in jobs {
        let Some(rec) = meta.pipelines.iter().find(|p| p.handle == handle) else { continue };
        let mut spirv = Vec::new();
        for s in &rec.stages {
            if !blobs.contains_key(&s.spirv) {
                blobs.insert(s.spirv.clone(), open.blob(&s.spirv).map_err(|e| e.to_string())?);
            }
            spirv.push(swap.apply(&s.stage, &s.hash, &blobs[&s.spirv]));
        }
        match build::pipeline(device, layout, rec, &spirv, &color, depth) {
            Ok(p) => {
                maps.pipelines.insert(id, raw_of(p.handle()));
                pipelines.push(p);
                built += 1;
            }
            Err(e) => {
                tracing::warn!(%e, label = %rec.label, "replay: pipeline refused; its binds become null");
                maps.pipelines.insert(id, 0);
                refused += 1;
            }
        }
    }
    let _ = writeln!(text, "{}", swap.summary());
    let _ = writeln!(text, "pipelines: {built} built, {refused} refused, {:.1} s", began.elapsed().as_secs_f64());

    // Execute.
    let streams = subs
        .iter()
        .map(|s| stream_of(s, &maps))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("{text}decode: {e}"))?;
    let mut ms = Vec::new();
    for _ in 0..opts.frames.max(1) {
        let t = Instant::now();
        let mut last = 0;
        for s in &streams {
            last = shared.lock().execute_streams_with_waits(std::slice::from_ref(s), &[])?;
        }
        shared.lock().wait(last)?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    let _ = writeln!(
        text,
        "executed {} time(s): first {:.2} ms, min {:.2} ms, median {:.2} ms (host wall, submit to completion)",
        ms.len(),
        ms[0],
        sorted[0],
        sorted[sorted.len() / 2]
    );

    // Pass targets.
    if let Some(dir) = &opts.out {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut seen = BTreeSet::new();
        let mut order = Vec::new();
        for c in open.submissions.iter().flatten() {
            if let CmdRec::BeginTarget { color, .. } = c
                && let Some(a) = color.first()
                && seen.insert(a.0)
            {
                order.push(a.0);
            }
        }
        let (mut wrote, mut skipped) = (0, 0);
        for (i, raw) in order.iter().enumerate() {
            let Some(image) = images.get(raw) else { continue };
            match victory_vulkan::readback::read_image_rgba_tracked(device, image) {
                Ok((w, h, rgba)) => {
                    let png = victory_vulkan::png::rgba_png(w, h, &rgba);
                    let name = format!("pass-{i:03}-{raw:x}.png");
                    std::fs::write(dir.join(&name), &png).map_err(|e| e.to_string())?;
                    if meta.presented_image == Some(*raw) {
                        std::fs::write(dir.join("presented.png"), &png).map_err(|e| e.to_string())?;
                    }
                    wrote += 1;
                }
                Err(e) => {
                    skipped += 1;
                    tracing::info!(%e, image = format_args!("{raw:#x}"), "replay: pass target not read back");
                }
            }
        }
        let _ = writeln!(text, "wrote {wrote} pass target PNGs to {} ({skipped} not readable)", dir.display());
    }
    drop((pipelines, views, images));
    Ok(text)
}
