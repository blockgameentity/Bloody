//! Assembles the capture from the frame's encoded submissions and the
//! process's tables, and writes it.
//!
//! What it holds: the commands; each pipeline's stages and SPIR-V; the images
//! and views the commands (and the descriptor slots) name, as descriptions; the
//! whole parameter ring; every imported range of title memory that fits the
//! bound, with its device address; Set 1 / Set 2 slot tables.
//!
//! What it does not, and says so in `not_captured`: image contents, host writes
//! during the frame (memory and ring are read at present), and anything past the bound.

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufWriter;
use std::path::Path;

use victory_vulkan::capture::decode::Refs;
use victory_vulkan::capture::model::*;
use victory_vulkan::capture::{Capture, CmdRec};

use super::Frame;

/// The raw bytes kept back from the memory budget for commands and tables.
const SLACK: u64 = 256 << 20;

fn limit() -> u64 {
    std::env::var("VICTORY_CAPTURE_MAX_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(victory_vulkan::capture::DEFAULT_LIMIT, |mib| mib << 20)
}

/// `len` bytes of this process's memory at `at`, or `None` if any of it is unreadable.
/// Through `process_vm_readv`, which reports a missing page instead of faulting.
pub(crate) fn read_own(at: u64, len: u64) -> Option<Vec<u8>> {
    #[cfg(target_os = "linux")]
    {
        let mut out = vec![0u8; len as usize];
        let local = libc::iovec { iov_base: out.as_mut_ptr().cast(), iov_len: out.len() };
        let remote = libc::iovec { iov_base: at as *mut libc::c_void, iov_len: out.len() };
        // SAFETY: both iovecs describe `len` bytes; the kernel validates the remote one.
        let got = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        (got >= 0 && got as u64 == len).then_some(out)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (at, len);
        None
    }
}

/// Push-descriptor ring buffers named by the commands.
fn ring_buffers(subs: &[Vec<CmdRec>]) -> BTreeSet<u64> {
    subs.iter()
        .flatten()
        .filter_map(|r| match r {
            CmdRec::PushDescriptorBuffer { buffer, .. } => Some(*buffer),
            _ => None,
        })
        .collect()
}

pub(crate) fn write(dir: &Path, n: u64, why: &str, frame: Frame, presented: Option<u64>) -> Result<String, String> {
    let limit = limit();
    let mut cap = Capture::default();
    let mut gaps: Vec<String> = vec![
        "image contents: textures and render targets are NOT read back, so a replay starts every image empty \
         (sampled textures read black) and the picture is not the title's"
            .into(),
        "mid-frame host writes: memory and the parameter ring are read when the frame presents, not as the GPU \
         consumed them; a buffer the title rewrote after the draw that read it holds the later bytes"
            .into(),
        "frame boundary: submissions are grouped by present, so lists of the next frame recorded before this \
         present may be included"
            .into(),
    ];
    let meta = &mut cap.meta;
    meta.frame = n;
    meta.trigger = why.to_owned();
    meta.created_unix =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    meta.env = std::env::vars().filter(|(k, _)| k.starts_with("VICTORY_")).collect();
    meta.unsupported_commands = frame.unsupported;
    meta.presented_image = presented;
    if let Some(shared) = crate::record::shared_if_open()
        && let Some((layout, bound)) = crate::pipeline::vulkan::world(shared.device())
    {
        use victory_vulkan::capture::build::raw_of as raw;
        meta.layout = raw(layout.handle());
        for (i, s) in bound.all().iter().enumerate() {
            meta.sets.push((raw(*s), format!("all:{i}")));
        }
        for (role, s) in [("sampled", bound.sampled_set()), ("storage", bound.storage_set()), ("parameters", bound.parameters())] {
            if let Some(s) = s {
                meta.sets.push((raw(s), role.to_owned()));
            }
        }
    }
    for (kind, compute, recs) in frame.subs {
        meta.submissions.push(SubmissionMeta {
            queue_kind: kind,
            lane: if compute { "compute" } else { "graphics" }.into(),
            commands: recs.len() as u64,
        });
        cap.submissions.push(recs);
    }

    // Handles the commands (and the slot tables) name.
    let refs = Refs::default();
    refs.note(cap.submissions.iter().flatten());
    let sampled = victory_vulkan::capture::shadow::sampled();
    let storage = victory_vulkan::capture::shadow::storage();
    let mut wanted_views = refs.views.borrow().clone();
    wanted_views.extend(sampled.iter().map(|s| s.1));
    wanted_views.extend(storage.iter().map(|s| s.1));
    let (images, views) = crate::target::describe(&refs.images.borrow(), &wanted_views);
    let known_images: BTreeSet<u64> = images.iter().map(|i| i.handle).collect();
    let known_views: BTreeSet<u64> = views.iter().map(|v| v.handle).collect();
    let lost: Vec<u64> = refs.images.borrow().iter().filter(|i| !known_images.contains(i)).copied().collect();
    if !lost.is_empty() {
        gaps.push(format!("{} image(s) the commands name are not title targets (first {:#x})", lost.len(), lost[0]));
    }
    let lost: Vec<u64> = refs.views.borrow().iter().filter(|v| !known_views.contains(v)).copied().collect();
    if !lost.is_empty() {
        gaps.push(format!("{} view(s) the commands name are unknown (first {:#x})", lost.len(), lost[0]));
    }
    cap.meta.sampled_slots = sampled.into_iter().filter(|s| known_views.contains(&s.1)).collect();
    cap.meta.storage_slots = storage.into_iter().filter(|s| known_views.contains(&s.1)).collect();
    cap.meta.images = images;
    cap.meta.views = views;

    // Pipelines.
    let mut spirv_bytes = 0u64;
    for &raw in refs.pipelines.borrow().iter() {
        if raw == 0 {
            continue;
        }
        let rec = super::pipes::with(raw, |p| {
            let stages = p
                .stages
                .iter()
                .map(|(stage, hash, spv)| StageRec { stage: stage.clone(), hash: hash.clone(), spirv: spirv_section(hash) })
                .collect();
            let blobs: Vec<(String, Vec<u8>)> =
                p.stages.iter().map(|(_, hash, spv)| (spirv_section(hash), spv.clone())).collect();
            (
                PipelineRec {
                    handle: raw,
                    compute: p.compute,
                    label: p.label.clone(),
                    topology: p.topology,
                    state: p.state.clone(),
                    stages,
                    ..Default::default()
                },
                blobs,
            )
        });
        match rec {
            Some((rec, blobs)) => {
                for (name, data) in blobs {
                    spirv_bytes += data.len() as u64;
                    cap.blobs.insert(name, data);
                }
                cap.meta.pipelines.push(rec);
            }
            None => gaps.push(format!("pipeline {raw:#x} has no recorded SPIR-V (made before the capture armed?)")),
        }
    }

    // Ring.
    let ring_handles = ring_buffers(&cap.submissions);
    for h in &ring_handles {
        cap.meta.buffers.push(BufferRec {
            handle: *h,
            size: victory_vulkan::pipeline::PARAMETERS_BYTES,
            kind: "ring".into(),
            content: None,
            guest_base: None,
        });
    }
    let mut ring_bytes = 0;
    match victory_vulkan::pipeline::read_parameters(0, victory_vulkan::pipeline::PARAMETERS_BYTES) {
        Some(ring) if !ring_handles.is_empty() => {
            ring_bytes = ring.len() as u64;
            cap.meta.ring.push(RingRec { offset: 0, len: ring_bytes, section: "ring.bin".into() });
            cap.blobs.insert("ring.bin".into(), ring);
        }
        Some(_) => {}
        None => gaps.push("the parameter ring could not be read".into()),
    }

    // Title memory.
    let budget = limit.saturating_sub(spirv_bytes + ring_bytes + SLACK);
    let mut ranges = crate::resource::import_ranges();
    let referenced = refs.buffers.borrow().clone();
    ranges.sort_by_key(|r| (!referenced.contains(&r.buffer), r.base));
    let (mut used, mut skipped, mut skipped_bytes) = (0u64, 0u64, 0u64);
    let mut by_buffer: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for r in ranges {
        let readable = crate::maps::readable_end(r.base).map_or(0, |end| end.saturating_sub(r.base).min(r.len));
        if readable < r.len {
            gaps.push(format!("import {:#x}+{:#x}: only {:#x} bytes readable", r.base, r.len, readable));
        }
        if readable == 0 {
            continue;
        }
        if used + readable > budget {
            skipped += 1;
            skipped_bytes += readable;
            continue;
        }
        let Some(bytes) = read_own(r.base, readable) else {
            gaps.push(format!("import {:#x}+{:#x} could not be read", r.base, readable));
            continue;
        };
        used += readable;
        let section = memory_section(r.base);
        cap.blobs.insert(section.clone(), bytes);
        cap.meta.memory.push(MemRec {
            base: r.base,
            len: readable,
            section,
            device_address: Some(r.device),
            buffer: r.buffer,
            buffer_offset: r.offset,
        });
        let e = by_buffer.entry(r.buffer).or_insert((u64::MAX, 0));
        e.0 = e.0.min(r.base);
        e.1 = e.1.max(r.offset + readable);
    }
    if skipped > 0 {
        gaps.push(format!(
            "{skipped} import range(s), {} MiB, did not fit the {} MiB bound (VICTORY_CAPTURE_MAX_MIB)",
            skipped_bytes >> 20,
            limit >> 20
        ));
    }
    for (handle, (base, size)) in by_buffer {
        cap.meta.buffers.push(BufferRec { handle, size, kind: "import".into(), content: None, guest_base: Some(base) });
    }
    let known: BTreeSet<u64> = cap.meta.buffers.iter().map(|b| b.handle).collect();
    for b in refs.buffers.borrow().iter().filter(|b| !known.contains(b)) {
        gaps.push(format!("buffer {b:#x} is neither the ring nor an imported range"));
    }

    // Always incomplete until image contents are read back: say so, never imply otherwise.
    cap.meta.complete = false;
    cap.meta.not_captured = gaps;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(format!("frame-{n}.vcap"));
    let file = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = cap.write(BufWriter::new(file), limit).map_err(|e| {
        let _ = std::fs::remove_file(&path);
        e.to_string()
    })?;
    Ok(format!(
        "{}: {} MiB on disk, {} MiB raw, {} submissions, {} commands, {} pipelines, {} memory ranges ({} MiB), {} gaps",
        path.display(),
        size >> 20,
        cap.meta.raw_bytes >> 20,
        cap.submissions.len(),
        cap.submissions.iter().map(Vec::len).sum::<usize>(),
        cap.meta.pipelines.len(),
        cap.meta.memory.len(),
        used >> 20,
        cap.meta.not_captured.len()
    ))
}
