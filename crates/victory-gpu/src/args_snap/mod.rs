//! `VICTORY_ARGS_SNAPSHOT=1` (with `VICTORY_FRAME_DUMP`): what the card saw in
//! the tiled-lighting `draw_indirect` argument buffer.
//!
//! The dump's `[INDIRECT AUDIT]` line reads the title's memory when the draw is
//! recorded, which says nothing of what the card computed. Here the stream
//! gets a GPU copy of the arguments the tile draws read, recorded (i) right
//! after the first dispatch that follows `CS_ResetMaterialTilesIndirectArgs`
//! and (ii) right before the first `VS_TiledLighting` indirect draw, into a
//! staging buffer. When the queue has completed the submission the words are
//! logged (`args snapshot`), so the two can be compared: what the reset left,
//! what the classifier made of it.
//!
//! Also `trace`: the buffer descriptors the classifier's tables hold at its
//! dispatch, next to the address the draws read.
//!
//! `VICTORY_ARGS_SNAPSHOT_COMPUTE=hashprefix,...` independently snapshots the
//! three grid words just before each matching indirect dispatch. This inserts
//! GPU copies and barriers, so use a separate run for timing.

mod dispatch;
mod work;
mod plan;
pub(crate) mod tex_trace;
pub(crate) mod trace;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::copy_memory::{MemoryCopy, Staging};
use victory_vulkan::device::Device;
use victory_vulkan::stream::{Command, Stream, handles};

use plan::Range;

/// Set in a copy's `note` so the texture-copy table never mistakes it.
const NOTE: u64 = 1 << 62;

/// Jobs logged at most (every submission with a tile draw makes two).
const MAX_LOGGED: u64 = 400;

/// Snapshot lines logged: 400, or `VICTORY_ARGS_SNAPSHOT_LOG=<n>` (3 lines per frame; 90-draw lines are ~10 KB).
fn max_logged() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_ARGS_SNAPSHOT_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_LOGGED))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Point {
    AfterReset,
    AfterClassifier,
    BeforeDraw,
    BeforeDispatch(u64),
}

struct Job {
    point: Point,
    frame: u64,
    group: u64,
    ranges: Vec<Range>,
    staging: Staging,
}

static TABLE: Mutex<Option<HashMap<u64, Job>>> = Mutex::new(None);
static DUE: Mutex<Vec<(bool, u64, Job)>> = Mutex::new(Vec::new());
static NEXT: AtomicU64 = AtomicU64::new(1);
static LOGGED: AtomicU64 = AtomicU64::new(0);
/// The ranges the last tile draws read: a reset in a submission of its own
/// copies the same place.
static LAST: Mutex<Vec<Range>> = Mutex::new(Vec::new());

/// Whether the snapshots are asked for.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::frame_dump::enabled()
            && std::env::var_os("VICTORY_ARGS_SNAPSHOT").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// Whether [`inject`] may put copies into a stream.
pub(crate) fn rewrites() -> bool {
    enabled() || !dispatch::filters().is_empty()
}

/// `streams` with the copies inserted.
pub(crate) fn inject(device: &Device, streams: Vec<Stream>, frame: u64) -> Vec<Stream> {
    work::record(&streams, frame);
    let filters = dispatch::filters();
    let streams = if filters.is_empty() || LOGGED.load(Relaxed) >= max_logged() {
        streams
    } else {
        let mut inserts = Vec::new();
        for (at, point, range) in dispatch::plan(&streams, filters, crate::frame_dump::pipeline_label) {
            let Ok(staging) = crate::texcopy::take(device, range.2) else { continue };
            let id = NEXT.fetch_add(1, Relaxed);
            let copy = MemoryCopy {
                src: range.0, src_offset: range.1, dst: staging.buffer(), dst_offset: 0,
                size: range.2, note: NOTE | id,
            };
            let job = Job { point, frame, group: id, ranges: vec![range], staging };
            TABLE.lock().get_or_insert_with(HashMap::new).insert(id, job);
            inserts.push((at, vec![Command::CopyMemory(copy)]));
        }
        if inserts.is_empty() { streams } else { apply(streams, inserts) }
    };
    if !enabled() {
        return streams;
    }
    let mut found = plan::plan(&streams, crate::frame_dump::pipeline_label);
    if found.ranges.is_empty() {
        found.ranges = LAST.lock().clone();
    } else {
        *LAST.lock() = found.ranges.clone();
    }
    for &va in trace::watched() {
        if let Some((buffer, offset, room)) = crate::resource::device_span(va) {
            found.ranges.push((handles::buffer(buffer), offset, room.min(64)));
        }
    }
    if found.ranges.is_empty() || (found.after_reset.is_none() && found.after_classifier.is_none() && found.before_draw.is_none()) {
        return streams;
    }
    let group = NEXT.fetch_add(1, Relaxed);
    let mut inserts: Vec<(plan::At, Vec<Command>)> = Vec::new();
    for (point, at) in [
        (Point::AfterReset, found.after_reset),
        (Point::AfterClassifier, found.after_classifier),
        (Point::BeforeDraw, found.before_draw),
    ] {
        let Some(at) = at else { continue };
        let bytes: u64 = found.ranges.iter().map(|r| r.2).sum();
        let Ok(staging) = crate::texcopy::take(device, bytes) else { continue };
        let id = NEXT.fetch_add(1, Relaxed);
        let mut dst = 0;
        let mut copies = Vec::new();
        for &(src, offset, size) in &found.ranges {
            copies.push(MemoryCopy {
                src,
                src_offset: offset,
                dst: staging.buffer(),
                dst_offset: dst,
                size,
                note: 0,
            });
            dst += size;
        }
        if let Some(last) = copies.last_mut() {
            last.note = NOTE | id;
        }
        let job = Job { point, frame, group, ranges: found.ranges.clone(), staging };
        TABLE.lock().get_or_insert_with(HashMap::new).insert(id, job);
        inserts.push((at, copies.into_iter().map(Command::CopyMemory).collect()));
    }
    apply(streams, inserts)
}

/// Inserts each command list before its position.
fn apply(streams: Vec<Stream>, mut inserts: Vec<(plan::At, Vec<Command>)>) -> Vec<Stream> {
    inserts.sort_by_key(|(at, _)| (at.stream, std::cmp::Reverse(at.index)));
    streams
        .into_iter()
        .enumerate()
        .map(|(si, stream)| {
            if !inserts.iter().any(|(at, _)| at.stream == si) {
                return stream;
            }
            let mut commands = stream.into_commands();
            for (at, extra) in inserts.iter().filter(|(at, _)| at.stream == si) {
                let index = at.index.min(commands.len());
                commands.splice(index..index, extra.iter().cloned());
            }
            Stream::from_commands(commands)
        })
        .collect()
}

/// `streams` went out as `value` on a lane: their tagged copies are due once
/// it completes.
pub(crate) fn issued_on(compute: bool, value: u64, streams: &[Stream]) {
    if !enabled() && dispatch::filters().is_empty() {
        return;
    }
    let mut table = TABLE.lock();
    let Some(table) = table.as_mut() else { return };
    let mut due = DUE.lock();
    for stream in streams {
        for command in stream.commands() {
            if let Command::CopyMemory(copy) = command
                && copy.note & NOTE != 0
                && let Some(job) = table.remove(&(copy.note & !NOTE))
            {
                due.push((compute, value, job));
            }
        }
    }
}

/// The lane has completed everything up to `done`: logs what the card copied.
pub(crate) fn completed_on(compute: bool, done: u64) {
    let ready: Vec<Job> = {
        let mut due = DUE.lock();
        if due.is_empty() {
            return;
        }
        let (ready, kept): (Vec<_>, Vec<_>) =
            due.drain(..).partition(|(lane, at, _)| *lane == compute && *at <= done);
        *due = kept;
        ready.into_iter().map(|(_, _, job)| job).collect()
    };
    for job in ready {
        if LOGGED.fetch_add(1, Relaxed) < max_logged() {
            let len = job.ranges.iter().map(|r| r.2).sum::<u64>() as usize;
            // SAFETY: the queue completed the submission that copied into it.
            let bytes = unsafe { job.staging.bytes(len) };
            let addrs: Vec<Option<u64>> = job
                .ranges
                .iter()
                .map(|r| crate::indirect_audit::host_addr_of(r.0, r.1))
                .collect();
            tracing::info!("{}", format_job(job.point, job.frame, job.group, &job.ranges, &addrs, bytes));
        }
        crate::texcopy::give(job.staging);
    }
}

/// The log line for one snapshot: the words of each range, with the title
/// address the draw read them from.
pub(crate) fn format_job(
    point: Point,
    frame: u64,
    group: u64,
    ranges: &[Range],
    addrs: &[Option<u64>],
    bytes: &[u8],
) -> String {
    let dispatch;
    let name = match point {
        Point::AfterReset => "after-reset",
        Point::AfterClassifier => "after-classifier",
        Point::BeforeDraw => "before-draw",
        Point::BeforeDispatch(hash) => {
            dispatch = format!("before-dispatch hash={hash:016x}");
            &dispatch
        }
    };
    let mut out = format!("args snapshot {name} frame={frame} group={group}:");
    let mut at = 0usize;
    for (i, &(buffer, offset, size)) in ranges.iter().enumerate() {
        let end = (at + size as usize).min(bytes.len());
        let words: Vec<u32> = bytes[at.min(end)..end]
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let addr = addrs.get(i).copied().flatten().map_or_else(|| "?".to_owned(), |a| format!("{a:#x}"));
        out.push_str(&format!(
            " [buf={:#x}+{offset:#x} host={addr} words={words:?}]",
            handles::buffer_raw(buffer)
        ));
        at += size as usize;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_line_lists_each_range_with_its_words_and_address() {
        let _serial = crate::test_serial::lock();
        let b = handles::buffer(0x10);
        let mut bytes = Vec::new();
        for w in [720u32, 1, 0, 0, 5, 1, 0, 0, 9, 9] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let line = format_job(
            Point::AfterReset,
            12162,
            3,
            &[(b, 0x20, 16), (b, 0x40, 16)],
            &[Some(0xf34d_ab3f_90), None],
            &bytes,
        );
        assert_eq!(
            line,
            "args snapshot after-reset frame=12162 group=3: [buf=0x10+0x20 host=0xf34dab3f90 words=[720, 1, 0, 0]] [buf=0x10+0x40 host=? words=[5, 1, 0, 0]]"
        );
    }

    #[test]
    fn insertions_land_before_their_commands_and_keep_indices_valid() {
        let _serial = crate::test_serial::lock();
        let mut s = Stream::new();
        for n in 1..=3 {
            s.push(Command::Dispatch { x: n, y: 1, z: 1 });
        }
        let marker = |n: u32| Command::Dispatch { x: 100 + n, y: 1, z: 1 };
        let out = apply(
            vec![s],
            vec![
                (plan::At { stream: 0, index: 1 }, vec![marker(1)]),
                (plan::At { stream: 0, index: 3 }, vec![marker(2)]),
            ],
        );
        let xs: Vec<u32> = out[0]
            .commands()
            .iter()
            .filter_map(|c| if let Command::Dispatch { x, .. } = c { Some(*x) } else { None })
            .collect();
        assert_eq!(xs, vec![1, 101, 2, 3, 102]);
    }
}
