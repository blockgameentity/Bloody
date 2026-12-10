//! Title memory as it was when a submission was made, for what the title writes
//! from the CPU just before it submits and overwrites soon after.
//!
//! - Indirect argument records ([`victory_vulkan::capture::args`]): kept whole
//!   (`Meta::host_args`), a replay restores them. The memory read after the
//!   frame held float data where `wcap-2` submission 68's records were, and the
//!   replay hung the GPU on them.
//! - Vertex and index data: a hash of the first [`SAMPLE`] bytes of each bind,
//!   compared with the same bytes when the capture reads memory. Measured, not
//!   kept: `Meta::transients` says how much of it moved.

use victory_vulkan::capture::CmdRec;
use victory_vulkan::capture::args;
use victory_vulkan::capture::model::HostArgs;

use crate::resource::ImportRange;

/// Bytes of a vertex or index bind that are hashed.
pub(crate) const SAMPLE: u64 = 4096;
/// Most argument bytes one command keeps (a longer run is a GPU-written table, not a host write).
const MAX_ARGS: u64 = 64 << 10;

/// A vertex or index range's hash at submission.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sample {
    pub title: u64,
    pub len: u64,
    pub hash: u64,
}

/// What the frame's submissions held.
#[derive(Default)]
pub(crate) struct Taken {
    pub args: Vec<HostArgs>,
    pub samples: Vec<Sample>,
    /// Indirect commands whose records could not be read (no import, unreadable).
    pub unread: u64,
    /// Root-pointer targets kept at submission ([`super::roots`]).
    pub roots: super::roots::Kept,
}

/// The title address of byte `offset` of imported buffer `buffer`.
pub(crate) fn title_of(ranges: &[ImportRange], buffer: u64, offset: u64) -> Option<u64> {
    ranges
        .iter()
        .find(|r| r.buffer == buffer && offset >= r.offset && offset < r.offset + r.len)
        .map(|r| r.base + (offset - r.offset))
}

/// Whether [`note`] reads anything for this command (the import table is only listed then).
pub(crate) fn wants(rec: &CmdRec) -> bool {
    args::of(rec).is_some() || matches!(rec, CmdRec::BindIndexBuffer { .. } | CmdRec::BindVertexBuffers { .. })
}

/// Notes one encoded command (`submission`, `command` index in it); `read` reads title memory.
pub(crate) fn note(
    taken: &mut Taken,
    submission: u32,
    command: u32,
    rec: &CmdRec,
    ranges: &[ImportRange],
    read: &dyn Fn(u64, u64) -> Option<Vec<u8>>,
) {
    if let Some((kind, buffer, offset, count)) = args::of(rec) {
        let len = (kind.stride() * u64::from(count.max(1))).min(MAX_ARGS);
        match title_of(ranges, buffer, offset).and_then(|t| read(t, len).map(|b| (t, b))) {
            Some((title, bytes)) => taken.args.push(HostArgs { submission, command, title, stride: kind.stride() as u32, bytes }),
            None => taken.unread += 1,
        }
        return;
    }
    let spans: Vec<(u64, u64, u64)> = match rec {
        CmdRec::BindIndexBuffer { buffer, offset, size, .. } => vec![(*buffer, *offset, (*size).clamp(1, SAMPLE))],
        CmdRec::BindVertexBuffers { buffers, .. } => buffers.iter().map(|(b, o)| (*b, *o, SAMPLE)).collect(),
        _ => return,
    };
    for (buffer, offset, len) in spans {
        if let Some(title) = title_of(ranges, buffer, offset)
            && let Some(bytes) = read(title, len)
        {
            taken.samples.push(Sample { title, len, hash: xxhash_rust::xxh3::xxh3_64(&bytes) });
        }
    }
}

/// Lines for `Meta::transients`: how many argument records and data samples read differently now
/// (the capture thread's moment) than at submission, and how many of the later records are absurd.
pub(crate) fn compare(taken: &Taken, read: &dyn Fn(u64, u64) -> Option<Vec<u8>>) -> Vec<String> {
    let (mut moved, mut later_absurd, mut kept_absurd) = (0usize, 0usize, 0usize);
    for a in &taken.args {
        let now = read(a.title, a.bytes.len() as u64);
        if now.as_deref() != Some(a.bytes.as_slice()) {
            moved += 1;
        }
        let Some(kind) = args::Kind::from_stride(a.stride) else { continue };
        if now.as_deref().is_some_and(|b| args::any_absurd(kind, b)) {
            later_absurd += 1;
        }
        if args::any_absurd(kind, &a.bytes) {
            kept_absurd += 1;
        }
    }
    let changed = taken.samples.iter().filter(|s| read(s.title, s.len).is_none_or(|b| xxhash_rust::xxh3::xxh3_64(&b) != s.hash)).count();
    vec![
        format!(
            "indirect arguments: {} commands kept at submission ({} unreadable); {moved} read differently after the frame ({later_absurd} absurd then, {kept_absurd} absurd at submission)",
            taken.args.len(),
            taken.unread
        ),
        format!(
            "vertex/index data: {} binds sampled ({SAMPLE} B each); {changed} read differently after the frame (not kept: a replay draws them from the later bytes)",
            taken.samples.len()
        ),
    ]
}
