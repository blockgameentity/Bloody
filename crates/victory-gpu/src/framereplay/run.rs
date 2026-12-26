//! The device half of a replay.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::time::Instant;

use victory_vulkan::capture::build::{self, raw_of};
use victory_vulkan::capture::decode::{RawMap, stream_of};
use victory_vulkan::capture::rebase::{Rebase, key_of};
use victory_vulkan::capture::{CmdRec, validate};
use victory_vulkan::image::{Image, ImageView};

use super::{Options, describe, memory, reloc};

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

pub fn run(opts: &Options) -> Result<String, String> {
    super::memguard::check_start()?;
    super::memguard::watch();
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
    // The captured modules and the views made here must agree on the type of a plain 2D view: not a matter of `--allow-incomplete`.
    let twins = victory_vulkan::image::array_twin::asked(|name| meta.env.get(name).map(String::as_str));
    if twins != victory_vulkan::image::array_twin::on() {
        return Err(format!(
            "{text}refusing to replay: the capture was made with VICTORY_SAMPLED_ARRAYS={}, set the same here",
            u8::from(twins)
        ));
    }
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
    let (mut loaded, mapped) = memory::load(&meta, device, |name, dst| open.blob_into(name, dst).map_err(|e| e.to_string()))?;
    // The guard table must hold this process's imports before anything reads it (only the title's queue flushes it).
    victory_vulkan::sanitize::flush_if_dirty();
    let mut restamped = 0;
    let rebase = Rebase::new(loaded.placed.iter().copied());
    for raw in rebase.replay_buffers() {
        maps.buffers.insert(key_of(raw), raw);
    }
    let mut relocated = 0;
    let moves = if opts.relocate { loaded.moves.clone() } else { Vec::new() };
    if !moves.is_empty() {
        relocated += memory::relocate_mapped(&mapped, &moves);
    }
    if let Some(dl) = loaded.dl.as_ref() {
        let copied = dl.fill(&mapped)?;
        let _ = writeln!(text, "memory: VICTORY_REPLAY_DEVICE_LOCAL: {} MiB in {} device-local heaps (not imported host pages)", copied >> 20, dl.heaps.len());
    }
    let captured: Vec<(u64, u64)> = meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len))).collect();
    for ring in &meta.ring {
        let mut bytes = open.blob(&ring.section).map_err(|e| e.to_string())?;
        let samplers = super::samplers::of(&meta.env, &bytes, &captured, &loaded.moves);
        relocated += reloc::words(&mut bytes, &moves);
        if let Some(s) = samplers {
            s.write(&mut bytes);
            let _ = writeln!(text, "sampler heap: slot 55 names captured memory in {} ring slices", s.kept);
            if s.lost > 0 {
                let _ = writeln!(text, "WARNING: {} ring slices name a sampler heap the capture does not hold; their samplers read as zero", s.lost);
            }
        }
        restamped += super::exec::restamp_guard(&meta.env, meta.pointer_check_table, &mut bytes, victory_vulkan::sanitize::table_address())?;
        let probe = super::exec::restamp_probe(&mut bytes, victory_vulkan::mesh_probe::address());
        if probe > 0 {
            let _ = writeln!(text, "mesh probe: slot 61 set to {:#x} in {probe} ring slices", victory_vulkan::mesh_probe::address().unwrap_or(0));
        }
        if !victory_vulkan::pipeline::restore_parameters(&bytes) {
            return Err("the parameter ring could not be restored".into());
        }
    }
    for b in meta.buffers.iter().filter(|b| b.kind == "ring") {
        maps.buffers.insert(b.handle, raw_of(bound.parameters_buffer()));
    }
    let _ = writeln!(
        text,
        "memory: {} windows in {} regions, {} MiB mapped and imported; {} device ranges moved, {} words relocated{}; guard table header rewritten in {} ring slices",
        loaded.ranges,
        loaded.regions,
        loaded.bytes >> 20,
        loaded.moved_ranges,
        relocated,
        if opts.relocate { "" } else { " (relocation off)" },
        restamped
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
    let wanted = super::pipes::variants(&mut subs);
    let made = super::pipes::make(device, layout, &mut open, wanted, opts)?;
    text.push_str(&made.text);
    maps.pipelines.extend(made.ids.iter().map(|(k, v)| (*k, *v)));
    let pipelines = made.pipelines;

    // Execute, one stream at a time: indirect records checked before, a hard bound after.
    let (first, last_stream) = opts.streams.unwrap_or((0, subs.len().saturating_sub(1)));
    let last_stream = last_stream.min(subs.len().saturating_sub(1));
    let kept = super::exec::snapshots(&meta.host_args);
    // Root-pointer targets as they were at submission (`keep::Mode`, `VICTORY_REPLAY_HOST_DATA`).
    let mode = if meta.host_data_section.is_empty() { None } else { super::keep::Mode::from_env() };
    let host_data = match mode {
        Some(_) => open.blob(&meta.host_data_section).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let mut hosts = super::exec::Hosts(loaded.hosts.clone(), loaded.dl.take());
    let mut restore = mode.map(|m| super::keep::Restore::new(m, &meta.host_data, &mut hosts, moves.clone()));
    let mut fixes = super::exec::Fixes::default();
    let bound = super::exec::stream_bound();
    let mut ms = Vec::new();
    let mut slow: Vec<(u128, String)> = Vec::new();
    let skip = super::skip::Skip::from_env();
    let mut skipped_draws = 0usize;
    let mut after_rows: Vec<(usize, super::after::Stream)> = Vec::new();
    let (mut digests, mut digest_spans) = (Vec::new(), String::new());
    // `VICTORY_REPLAY_DUMP_SPANS=<stream>,...`: each such stream's root-target spans after it ran, as
    // `<out>/spans/<stream>-<title>.bin` (device addresses moved back to the capture's).
    let dump_streams: Vec<usize> = std::env::var("VICTORY_REPLAY_DUMP_SPANS").unwrap_or_default().split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let dump_spans = opts.out.as_ref().map(|d| d.join("spans"));
    let back = reloc::moved(moves.iter().map(|&(old, len, new)| (new, len, old)).collect());
    for _ in 0..opts.frames.max(1) {
        let t = Instant::now();
        for si in first..=last_stream {
            if skip.skips_stream(si) {
                let _ = writeln!(text, "stream {si}: left out (VICTORY_REPLAY_SKIP_STREAMS)");
                continue;
            }
            if let Some(r) = restore.as_mut() {
                r.apply(si, &meta.host_data, &host_data, &mut hosts);
            }
            let mut drop = super::exec::check_args(si, &open.submissions[si], &mut hosts, &kept, &mut fixes);
            hosts.flush();
            if !skip.is_empty() {
                let out = skip.drawn_out(si, &open.submissions[si], &meta);
                skipped_draws += out.len();
                drop.extend(out);
            }
            for (ci, rec) in open.submissions[si].iter().enumerate() {
                if let Some(why) = rebase.audit(rec).filter(|_| !drop.contains(&ci)) {
                    drop.insert(ci);
                    fixes.dropped.push(format!("submission {si} command {ci} {}: {why}; dropped", rec.name()));
                }
            }
            let pieces: Vec<(String, Vec<usize>)> = if opts.split {
                super::split::segments(&subs[si])
                    .into_iter()
                    .map(|(prefix, own)| {
                        let name = super::split::describe(si, &own, &open.submissions[si], &meta);
                        (name, prefix.into_iter().chain(own).filter(|i| !drop.contains(i)).collect())
                    })
                    .collect()
            } else {
                vec![(format!("{si}"), (0..subs[si].len()).filter(|i| !drop.contains(i)).collect())]
            };
            for (piece, idx) in pieces {
            let sub: Vec<CmdRec> = idx.iter().map(|i| subs[si][*i].clone()).collect();
            let stream = if opts.allow_incomplete {
                let (stream, dropped) = victory_vulkan::capture::decode::stream_of_lossy(&sub, &maps).map_err(|e| format!("{text}decode of stream {piece}: {e}"))?;
                for e in dropped {
                    let _ = writeln!(text, "stream {piece}: left out (--allow-incomplete) {e}");
                }
                stream
            } else {
                stream_of(&sub, &maps).map_err(|e| format!("{text}decode of stream {piece}: {e}"))?
            };
            let value = shared.lock().execute_streams_with_waits(std::slice::from_ref(&stream), &[])?;
            let mut completed = || shared.lock().completed();
            let waited = super::exec::wait_bounded(&mut completed, value, bound);
            if let Ok(took) = &waited {
                slow.push((took.as_micros(), piece.clone()));
            }
            if let Err(e) = waited {
                let counts = validate::validate(&meta, std::slice::from_ref(&open.submissions[si]), &|_| true).counts;
                let counts: Vec<String> = counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
                for d in &fixes.dropped {
                    let _ = writeln!(text, "  {d}");
                }
                let _ = writeln!(text, "{}", super::exec::slowest(&slow));
                let stopped = format!(
                    "{text}STOPPED: stream {piece} did not finish within {} ms ({e}); nothing after it was submitted. Its stream's commands: {}",
                    bound.as_millis(),
                    counts.join(",")
                );
                // A SIGTERM from here on leaves at once (no cache flush behind the stream).
                crate::pipeline::vk_cache_term::gpu_hung();
                // Nothing the stream can touch is freed while it runs (rp-w3's Xid 31).
                let grace = super::exec::drain_grace();
                match super::exec::drain(&mut completed, value, grace) {
                    super::exec::Late::Finished(after) => {
                        return Err(format!("{stopped}\n  it finished {} ms after the bound; torn down after that", after.as_millis()));
                    }
                    super::exec::Late::Running => {
                        eprintln!(
                            "{stopped}\n  still running {} ms after the bound: exiting without freeing memory or objects, the driver closes the channel first",
                            grace.as_millis()
                        );
                        // `_exit`: libc `exit` runs the driver's handlers, which wait for the
                        // channel (rp-w6h sat 3 min at 100 % GPU after this line).
                        crate::pipeline::vk_cache_term::exit_now(3);
                    }
                }
            }
            }
            if ms.is_empty() {
                after_rows.push((si, super::after::read(&open.submissions[si], &mut hosts)));
                digests.push(super::after::digest(si, &open.submissions[si], &meta.host_data, &mut hosts, &back, &mut digest_spans, dump_spans.as_deref().filter(|_| dump_streams.contains(&si))));
            }
        }
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let _ = writeln!(
        text,
        "streams {first}..={last_stream}: {} indirect commands checked, {} restored from submission-time bytes, {} dropped",
        fixes.checked,
        fixes.restored,
        fixes.dropped.len()
    );
    for d in &fixes.dropped {
        let _ = writeln!(text, "  {d}");
    }
    match &restore {
        Some(r) => {
            let _ = writeln!(text, "{}", r.summary(meta.host_data.len()));
        }
        None if !meta.host_data.is_empty() => {
            let _ = writeln!(text, "root targets at submission: {} kept, none written back (VICTORY_REPLAY_HOST_DATA=0)", meta.host_data.len());
        }
        None => {}
    }
    super::after::report(&mut text, &after_rows);
    let _ = writeln!(text, "{}", super::exec::slowest(&slow));
    if !skip.is_empty() {
        let _ = writeln!(text, "skipped draws: {skipped_draws} ({skip:?})");
    }
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    let _ = writeln!(
        text,
        "executed {} time(s): first {:.2} ms, min {:.2} ms, median {:.2} ms (host wall, submit to completion, waited per stream)",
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
        let mut drawn = Vec::new();
        let labels: std::collections::HashMap<u64, String> = meta.pipelines.iter().map(|p| (p.handle, p.label.clone())).collect();
        let drew: std::collections::HashMap<u64, Vec<String>> = super::passes::collect(&open.submissions, &labels)
            .into_iter()
            .map(|(raw, p)| (raw, p.shaders.into_keys().collect()))
            .collect();
        for (i, raw) in order.iter().enumerate() {
            let Some(image) = images.get(raw) else { continue };
            match victory_vulkan::readback::read_image_rgba_tracked(device, image) {
                Ok((w, h, rgba)) => {
                    let png = victory_vulkan::png::rgba_png(w, h, &rgba);
                    let name = format!("pass-{i:03}-{raw:x}.png");
                    // RGB, as the live `passes.md` counts (`target::shown`): an alpha-only target
                    // (`wcap-6` G-buffer: RGB 0, alpha up to 0.5) is not drawn.
                    let px = u64::from(w) * u64::from(h);
                    let pct = |n: usize| 100.0 * n as f64 / px.max(1) as f64;
                    let lit = rgba.chunks_exact(4).filter(|p| p[..3].iter().any(|b| *b != 0)).count();
                    let any = rgba.chunks_exact(4).filter(|p| p.iter().any(|b| *b != 0)).count();
                    let fmt = meta.images.iter().find(|r| r.handle == *raw).map_or(0, |r| r.format);
                    let _ = writeln!(text, "  {name}  {w}x{h} fmt {fmt}  non-zero {:.2}% (with alpha {:.2}%)", pct(lit), pct(any));
                    let format = crate::target::shown::format_name(fmt);
                    drawn.push(super::fidelity::Target { name: name.trim_end_matches(".png").to_owned(), w, h, format, pct: pct(lit), shaders: drew.get(raw).cloned().unwrap_or_default() });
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
        let dump_formats = super::dump_format::formats();
        if !dump_formats.is_empty() {
            super::dump_format::dump(device, &images, &meta, dir, &dump_formats, &mut text);
        }
        let _ = std::fs::write(dir.join("digests.txt"), digests.join("\n") + "\n");
        let _ = std::fs::write(dir.join("digest-spans.txt"), &digest_spans);
        if let Ok(other) = std::env::var("VICTORY_REPLAY_DIGEST_VS") {
            match std::fs::read_to_string(&other) {
                Ok(t) => {
                    let _ = writeln!(text, "{}", super::after::compare_digests(&digests, &t));
                }
                Err(e) => {
                    let _ = writeln!(text, "digest: {other}: {e}");
                }
            }
        }
        let _ = writeln!(text, "wrote {wrote} pass target PNGs to {} ({skipped} not readable)", dir.display());
        match super::fidelity::live_file(&opts.capture) {
            Some(f) => match std::fs::read_to_string(&f) {
                Ok(md) => {
                    super::fidelity::compare(&mut text, &super::fidelity::parse(&md), &drawn, &f);
                }
                Err(e) => {
                    let _ = writeln!(text, "fidelity: {}: {e}", f.display());
                }
            },
            None => {
                let _ = writeln!(text, "fidelity: no live passes.md beside the capture (VICTORY_PASS_TARGETS=1 on the capturing soak, or VICTORY_REPLAY_LIVE_PASSES=<file>)");
            }
        }
    }
    drop((pipelines, views, images));
    if victory_vulkan::mesh_probe::enabled() {
        // The GPU is idle here (every stream waited for): the counters are final.
        for p in &meta.pipelines {
            for s in p.stages.iter().filter(|s| s.stage == "mesh" || s.stage == "compute") {
                victory_vulkan::mesh_probe::note(&s.hash, &s.hash);
            }
        }
        let lines = victory_vulkan::mesh_probe::seed_lines();
        let _ = writeln!(text, "mesh probe: {} programs compared seeds", lines.len());
        for l in lines {
            let _ = writeln!(text, "  {l}");
        }
        let refusals = victory_vulkan::mesh_probe::refusal_lines();
        let _ = writeln!(text, "mesh probe: {} programs refused guarded accesses", refusals.len());
        for l in refusals {
            let _ = writeln!(text, "  {l}");
        }
        victory_vulkan::mesh_probe::close();
    }
    Ok(text)
}
