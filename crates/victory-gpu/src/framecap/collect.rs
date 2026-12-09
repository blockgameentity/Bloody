//! Builds the capture and writes it, split by who may be slow:
//!
//! - [`prepare`] runs on the title's thread at the frame's present and does
//!   only what must see the live process: decode the commands for handles,
//!   describe the targets, copy the SPIR-V and the 64 MiB ring (a memcpy), and
//!   *enqueue* the texture copies (`snap::begin`). It never waits for the GPU
//!   and never compresses or writes; its times are logged.
//! - [`Job::run`] runs on the capture thread: waits for the staging fences,
//!   reads the title's memory ranges, compresses in parallel on a pool of its
//!   own (niced, 8 threads at most) and writes `<name>.vcap.partial`, renamed to
//!   `.vcap` only when the whole file is on disk.
//!
//! What it holds: the commands; each pipeline's stages and SPIR-V; the images
//! and views the commands (and the descriptor slots) name, with contents; the
//! whole parameter ring; every imported range of title memory that fits the
//! bound, with its device address; Set 1 / Set 2 slot tables.
//!
//! Accepted limits (`meta.accepted_limits`): host writes during the frame (the
//! ring is copied at present, memory ranges moments later by the capture
//! thread), and the frame boundary. Everything else missing is a `not_captured`
//! gap and makes the capture incomplete.

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use victory_vulkan::capture::container::Writer;
use victory_vulkan::capture::decode::Refs;
use victory_vulkan::capture::model::*;
use victory_vulkan::capture::CmdRec;

use super::snap::{self, Reading};
use super::Frame;

/// The raw bytes kept back from the memory budget for commands and tables.
const SLACK: u64 = 256 << 20;
/// Raw bytes compressed at once.
const CHUNK: u64 = 384 << 20;

pub(crate) fn limit() -> u64 {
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

/// Everything the capture thread needs, taken from the live process.
pub(crate) struct Job {
    dir: PathBuf,
    n: u64,
    meta: Meta,
    subs: Vec<Vec<CmdRec>>,
    spirv: Vec<(String, Vec<u8>)>,
    ring: Option<Vec<u8>>,
    initial: Reading,
    finals: Reading,
    ranges: Vec<crate::resource::ImportRange>,
    cleared: BTreeSet<u64>,
    known_images: BTreeSet<u64>,
    referenced_buffers: BTreeSet<u64>,
    gaps: Vec<String>,
}

/// The title-thread half. Logs how long it took, apart from the lock hold.
pub(crate) fn prepare(
    dir: &Path,
    n: u64,
    why: &str,
    frame: Frame,
    initial: Reading,
    presented: Option<u64>,
) -> Job {
    let began = Instant::now();
    let mut meta = Meta::default();
    let mut gaps: Vec<String> = Vec::new();
    meta.frame = n;
    meta.trigger = why.to_owned();
    meta.accepted_limits = vec![
        "mid-frame host writes: the parameter ring is copied when the frame presents and title memory moments later by the capture thread, not as the GPU consumed them; a buffer the title rewrote after the draw that read it holds the later bytes".into(),
        "frame boundary: submissions are grouped by present, so lists of the next frame recorded before this present may be included and the first lists of this frame (recorded before the previous present) are missed".into(),
    ];
    meta.created_unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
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
    let mut subs = Vec::new();
    for (kind, compute, recs) in frame.subs {
        meta.submissions.push(SubmissionMeta {
            queue_kind: kind,
            lane: if compute { "compute" } else { "graphics" }.into(),
            commands: recs.len() as u64,
        });
        subs.push(recs);
    }

    // Handles the commands (and the slot tables) name.
    let refs = Refs::default();
    refs.note(subs.iter().flatten());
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
    meta.sampled_slots = sampled.into_iter().filter(|s| known_views.contains(&s.1)).collect();
    meta.storage_slots = storage.into_iter().filter(|s| known_views.contains(&s.1)).collect();
    meta.images = images;
    meta.views = views;
    let cleared = cleared_first(&subs);

    // Textures the frame samples, read after it (enqueued now, read by the capture thread).
    let recent = snap::recent_frames();
    let in_initial: BTreeSet<u64> = initial.raws().collect();
    let referenced = refs.images.borrow().clone();
    let slot_images: BTreeSet<u64> = meta
        .sampled_slots
        .iter()
        .map(|s| s.1)
        .chain(meta.storage_slots.iter().map(|s| s.1))
        .filter_map(|v| meta.views.iter().find(|x| x.handle == v).map(|x| x.image))
        .collect();
    let finals = snap::begin("final textures", n.saturating_sub(recent), |c| {
        known_images.contains(&c.raw)
            && !in_initial.contains(&c.raw)
            && !c.writable
            && (referenced.contains(&c.raw) || (slot_images.contains(&c.raw) && c.recent))
    });

    // SPIR-V of the used pipelines (small), and the ring (one memcpy).
    let mut spirv = Vec::new();
    for &raw in refs.pipelines.borrow().iter().filter(|r| **r != 0) {
        let made = super::pipes::with(raw, |p| {
            let stages = p
                .stages
                .iter()
                .map(|(stage, hash, spv)| StageRec { stage: stage.clone(), hash: hash.clone(), spirv: spirv_name(stage, hash, spv) })
                .collect();
            let blobs: Vec<(String, Vec<u8>)> =
                p.stages.iter().map(|(stage, hash, spv)| (spirv_name(stage, hash, spv), spv.clone())).collect();
            let rec = PipelineRec {
                handle: raw,
                compute: p.compute,
                label: p.label.clone(),
                topology: p.topology,
                state: p.state.clone(),
                stages,
                ..Default::default()
            };
            (rec, blobs)
        });
        match made {
            Some((rec, blobs)) => {
                spirv.extend(blobs);
                meta.pipelines.push(rec);
            }
            None => gaps.push(format!("pipeline {raw:#x} has no recorded SPIR-V (made before the capture armed?)")),
        }
    }
    let ring_handles = ring_buffers(&subs);
    for h in &ring_handles {
        meta.buffers.push(BufferRec {
            handle: *h,
            size: victory_vulkan::pipeline::PARAMETERS_BYTES,
            kind: "ring".into(),
            content: None,
            guest_base: None,
        });
    }
    let ring_began = Instant::now();
    let ring = if ring_handles.is_empty() {
        None
    } else {
        let r = victory_vulkan::pipeline::read_parameters(0, victory_vulkan::pipeline::PARAMETERS_BYTES);
        if r.is_none() {
            gaps.push("the parameter ring could not be read".into());
        }
        r
    };
    let mut ranges = crate::resource::import_ranges();
    let referenced_buffers = refs.buffers.borrow().clone();
    ranges.sort_by_key(|r| (!referenced_buffers.contains(&r.buffer), r.base));
    tracing::info!(
        total_ms = began.elapsed().as_secs_f64() * 1e3,
        ring_copy_ms = ring_began.elapsed().as_secs_f64() * 1e3,
        commands = subs.iter().map(Vec::len).sum::<usize>(),
        "VICTORY_CAPTURE: title thread prepared the capture (no locks held outside the logged enqueue)"
    );
    Job {
        dir: dir.to_owned(),
        n,
        meta,
        subs,
        spirv,
        ring,
        initial,
        finals,
        ranges,
        cleared,
        known_images,
        referenced_buffers,
        gaps,
    }
}

/// Raw bytes waiting to be compressed together.
#[derive(Default)]
struct Batch {
    items: Vec<(String, Vec<u8>)>,
    bytes: u64,
}

struct Out {
    writer: Writer<BufWriter<std::fs::File>>,
    pool: rayon::ThreadPool,
    batch: Batch,
    limit: u64,
}

impl Out {
    fn new(file: std::fs::File, limit: u64) -> Result<Out, String> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("capture-zstd-{i}"))
            .start_handler(|_| lower_priority())
            .build()
            .map_err(|e| e.to_string())?;
        let writer = Writer::new(BufWriter::with_capacity(1 << 20, file), limit).map_err(|e| e.to_string())?;
        Ok(Out { writer, pool, batch: Batch::default(), limit })
    }

    /// Whether `len` more raw bytes (and the queued ones) fit.
    fn fits(&self, len: u64) -> bool {
        self.writer.fits(self.batch.bytes + len)
    }

    fn add(&mut self, name: String, data: Vec<u8>) -> Result<(), String> {
        self.batch.bytes += data.len() as u64;
        self.batch.items.push((name, data));
        if self.batch.bytes >= CHUNK {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        let items = std::mem::take(&mut self.batch.items);
        self.batch.bytes = 0;
        self.writer.sections_parallel(&items, &self.pool).map_err(|e| e.to_string())
    }
}

/// The capture thread niced to the lowest priority: the title comes first.
fn lower_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: `who` 0 is the calling thread on Linux; this only lowers its priority.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
    }
}

impl Job {
    /// Writes `frame-<n>.vcap.partial`, then renames it. Any failure removes the partial.
    pub(crate) fn run(self) -> Result<String, String> {
        self.run_with_limit(limit())
    }

    fn run_with_limit(self, limit: u64) -> Result<String, String> {
        lower_priority();
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        let path = self.dir.join(format!("frame-{}.vcap", self.n));
        let partial = partial_path(&path);
        let result = self.write_to(&partial, limit);
        match result {
            Ok(report) => {
                std::fs::rename(&partial, &path).map_err(|e| format!("{}: {e}", path.display()))?;
                Ok(format!("{}: {report}", path.display()))
            }
            Err(e) => {
                let _ = std::fs::remove_file(&partial);
                Err(e)
            }
        }
    }

    fn write_to(self, partial: &Path, limit: u64) -> Result<String, String> {
        let began = Instant::now();
        let Job { n: _, mut meta, subs, spirv, ring, initial, finals, ranges, cleared, known_images, referenced_buffers, mut gaps, .. } = self;
        let file = std::fs::File::create(partial).map_err(|e| format!("{}: {e}", partial.display()))?;
        let mut out = Out::new(file, limit)?;

        out.add("commands.json".into(), victory_vulkan::capture::commands_json(&subs).map_err(|e| e.to_string())?)?;
        let mut seen = BTreeSet::new();
        for (name, data) in spirv {
            if seen.insert(name.clone()) {
                out.add(name, data)?;
            }
        }
        if let Some(ring) = ring {
            meta.ring.push(RingRec { offset: 0, len: ring.len() as u64, section: "ring.bin".into() });
            out.add("ring.bin".into(), ring)?;
        }

        // Image contents: initial state of what the frame writes, final state of what it samples.
        let (initial, finals) = (initial.finish(), finals.finish());
        let mut refused: BTreeMap<u64, String> = initial.refused.iter().chain(&finals.refused).cloned().collect();
        let mut image_bytes = 0u64;
        for rec in &mut meta.images {
            let (phase, found) = match (initial.images.get(&rec.handle), finals.images.get(&rec.handle)) {
                (Some(i), _) => ("initial", Some(i)),
                (None, Some(f)) => ("final", Some(f)),
                _ => ("", None),
            };
            let Some((layout, bytes)) = found else { continue };
            if cleared.contains(&rec.handle) {
                continue;
            }
            if !out.fits(bytes.len() as u64) {
                refused.insert(rec.handle, format!("{} MiB did not fit the {} MiB bound (VICTORY_CAPTURE_MAX_MIB)", bytes.len() >> 20, limit >> 20));
                continue;
            }
            let name = format!("img/{:x}.bin", rec.handle);
            rec.layout = *layout;
            rec.phase = phase.to_owned();
            rec.content = Some(name.clone());
            image_bytes += bytes.len() as u64;
            out.add(name, bytes.clone())?;
        }
        let mut unread: BTreeMap<String, (u64, usize)> = BTreeMap::new();
        for (raw, why) in refused {
            if cleared.contains(&raw) || !known_images.contains(&raw) {
                continue;
            }
            let e = unread.entry(why).or_insert((raw, 0));
            e.1 += 1;
        }
        for (why, (first, count)) in unread {
            gaps.push(format!("contents of {count} image(s) not captured: {why} (first {first:#x})"));
        }
        drop((initial, finals));

        // Title memory, read now (moments after the present).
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
            if !out.fits(readable + SLACK.min(limit / 8)) {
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
            out.add(section.clone(), bytes)?;
            meta.memory.push(MemRec {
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
            meta.buffers.push(BufferRec { handle, size, kind: "import".into(), content: None, guest_base: Some(base) });
        }
        let known: BTreeSet<u64> = meta.buffers.iter().map(|b| b.handle).collect();
        for b in referenced_buffers.iter().filter(|b| !known.contains(b)) {
            gaps.push(format!("buffer {b:#x} is neither the ring nor an imported range"));
        }
        out.flush()?;

        meta.complete = gaps.is_empty() && meta.unsupported_commands.is_empty();
        meta.not_captured = gaps;
        meta.format_version = victory_vulkan::capture::container::VERSION;
        meta.raw_bytes = out.writer.raw_total();
        let meta_json = victory_vulkan::capture::meta_json(&meta).map_err(|e| e.to_string())?;
        out.writer.section("meta.json", &meta_json).map_err(|e| e.to_string())?;
        let (size, w) = out.writer.finish().map_err(|e| e.to_string())?;
        w.into_inner().map_err(|e| e.to_string())?.sync_all().map_err(|e| e.to_string())?;
        Ok(format!(
            "{} MiB on disk, {} MiB raw, {} submissions, {} commands, {} pipelines, {} memory ranges ({} MiB), {} image contents ({} MiB), {} gaps, written in {:.1} s off the title thread",
            size >> 20,
            meta.raw_bytes >> 20,
            subs.len(),
            subs.iter().map(Vec::len).sum::<usize>(),
            meta.pipelines.len(),
            meta.memory.len(),
            used >> 20,
            meta.images.iter().filter(|i| i.content.is_some()).count(),
            image_bytes >> 20,
            meta.not_captured.len(),
            began.elapsed().as_secs_f64()
        ))
    }
}

/// `frame-7.vcap` -> `frame-7.vcap.partial`.
pub(crate) fn partial_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".partial");
    PathBuf::from(s)
}

/// A SPIR-V section's name: stage, shader hash and a digest of the bytes (a
/// rectangle stage has no hash, and two of them differ only in their bytes).
fn spirv_name(stage: &str, hash: &str, spv: &[u8]) -> String {
    format!("spirv/{stage}-{hash}-{:016x}.spv", xxhash_rust::xxh3::xxh3_64(spv))
}

/// Images whose first use in the frame is a clear: what they held before is
/// never read, so it is not kept.
fn cleared_first(subs: &[Vec<CmdRec>]) -> BTreeSet<u64> {
    let (mut out, mut used, mut pass) = (BTreeSet::new(), BTreeSet::new(), Vec::<u64>::new());
    for c in subs.iter().flatten() {
        match c {
            CmdRec::BeginTarget { color, depth, .. } => {
                pass = color.iter().map(|a| a.0).chain(depth.iter().map(|a| a.0)).collect();
            }
            CmdRec::EndRendering => pass.clear(),
            CmdRec::ClearTarget { image, .. } if !used.contains(image) => {
                out.insert(*image);
            }
            CmdRec::ClearTarget { .. } => {}
            CmdRec::Draw { .. }
            | CmdRec::DrawIndexed { .. }
            | CmdRec::DrawIndirect { .. }
            | CmdRec::DrawIndirectCount { .. }
            | CmdRec::MultiDraw { .. }
            | CmdRec::MultiDrawIndexed { .. }
            | CmdRec::DrawMeshTasks { .. }
            | CmdRec::DrawMeshTasksIndirect { .. }
            | CmdRec::DrawMeshTasksIndirectCount { .. }
            | CmdRec::Dispatch { .. }
            | CmdRec::DispatchIndirect { .. } => used.extend(pass.iter().copied()),
            CmdRec::CopyImage { from, .. } => {
                used.insert(*from);
            }
            CmdRec::CopyImageRegion { from, .. } => {
                used.insert(*from);
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_cleared_before_its_first_draw_needs_no_history() {
        let begin = |i| CmdRec::BeginTarget { color: vec![(i, i + 100, 37)], depth: None, extent: [4, 4], clear: [0.0; 4] };
        let clear = |i| CmdRec::ClearTarget { image: i, format: 37, value: victory_vulkan::capture::cmd::ClearRec::Color([0.0; 4]) };
        let draw = CmdRec::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        let subs = vec![vec![
            begin(1), clear(1), draw.clone(), CmdRec::EndRendering, // cleared first
            begin(2), draw.clone(), clear(2), CmdRec::EndRendering, // drawn first: loaded
        ]];
        assert_eq!(cleared_first(&subs), BTreeSet::from([1]));
    }

    fn job(dir: &Path) -> Job {
        let cmd = CmdRec::Dispatch { x: 1, y: 1, z: 1 };
        let mut meta = Meta::default();
        meta.frame = 9;
        Job {
            dir: dir.to_owned(),
            n: 9,
            meta,
            subs: vec![vec![cmd; 2000]],
            spirv: vec![("spirv/a.spv".into(), vec![3, 2, 35, 7]), ("spirv/a.spv".into(), vec![3, 2, 35, 7])],
            ring: Some(vec![7u8; 1 << 20]),
            initial: Reading::default(),
            finals: Reading::default(),
            ranges: Vec::new(),
            cleared: BTreeSet::new(),
            known_images: BTreeSet::new(),
            referenced_buffers: BTreeSet::new(),
            gaps: Vec::new(),
        }
    }

    #[test]
    fn the_worker_writes_a_partial_and_renames_it_when_whole() {
        let dir = tempfile::tempdir().unwrap();
        let report = job(dir.path()).run_with_limit(1 << 30).unwrap();
        assert!(report.contains("frame-9.vcap"), "{report}");
        let vcap = dir.path().join("frame-9.vcap");
        assert!(vcap.exists() && !partial_path(&vcap).exists());
        let mut open = victory_vulkan::capture::Opened::open(std::fs::File::open(&vcap).unwrap()).unwrap();
        assert_eq!(open.meta.frame, 9);
        assert!(open.meta.complete, "{:?}", open.meta.not_captured);
        assert_eq!(open.submissions[0].len(), 2000);
        assert_eq!(open.blob("ring.bin").unwrap().len(), 1 << 20);
        assert_eq!(open.blob("spirv/a.spv").unwrap(), [3, 2, 35, 7]);
        assert_eq!(open.meta.ring.len(), 1);
    }

    #[test]
    fn a_failed_write_leaves_no_vcap_and_no_partial() {
        let dir = tempfile::tempdir().unwrap();
        let e = job(dir.path()).run_with_limit(1000).unwrap_err();
        assert!(e.contains("bound") || e.contains("MiB"), "{e}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "nothing is left behind");
    }

    #[test]
    fn a_killed_writer_leaves_only_a_partial_that_does_not_open() {
        let dir = tempfile::tempdir().unwrap();
        let vcap = dir.path().join("frame-1.vcap");
        let partial = partial_path(&vcap);
        assert_eq!(partial.file_name().unwrap(), "frame-1.vcap.partial");
        std::fs::write(&partial, b"VICTCAP\0half a file").unwrap();
        assert!(!vcap.exists(), "no .vcap until the rename");
        assert!(victory_vulkan::capture::Opened::open(std::fs::File::open(&partial).unwrap()).is_err());
    }

    #[test]
    fn spirv_names_tell_equal_hashes_with_different_bytes_apart() {
        assert_ne!(spirv_name("rect", "", &[1]), spirv_name("rect", "", &[2]));
        assert_eq!(spirv_name("vertex", "ab", &[1]), spirv_name("vertex", "ab", &[1]));
    }
}
