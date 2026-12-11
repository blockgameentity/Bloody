//! `VICTORY_TABLE_WATCH=1` (off by default): does the title rewrite the root tables a mesh draw
//! reads while the GPU may still be running the draw?
//!
//! At a graphics submission, the first [`PER_SUB`] distinct regions that the mesh draws' parameter
//! blocks name are hashed: the first 16 slots of each block that point into an import, the first
//! [`REGION`] bytes at each. A watcher thread re-hashes them every millisecond until the
//! submission's timeline value has completed, and for [`AFTER`] more. A region is
//! *before* if it changed while the queue had not reached the value (the GPU may still read it:
//! the title was told the work was done too early, or it reuses memory it never fenced), and
//! *after* if it changed only once the value completed (the normal case).
//!
//! Two hashes per region: the bytes as they are, and the bytes with the device-address word of
//! every view record (`vVIE` tag, +16..+24) zeroed. Our stamper rewrites only that word, so a
//! region whose masked hash is unchanged was changed by us, not by the title (`stamp_only`).
//!
//! The first [`LOGGED`] changes are logged with region, size, the submission's value and the
//! completed value at the moment the change was seen; a summary line comes every 10 s.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{Duration, Instant};
use victory_vulkan::stream::{Command, Stream};

/// Bytes hashed per region.
const REGION: u64 = 4096;
/// Regions per watched submission.
const PER_SUB: usize = 16;
/// Root slots read per parameter block.
const SLOTS: usize = 16;
/// Submissions watched at once (the rest are skipped and counted).
const PENDING_MAX: usize = 2;
/// How long a region is watched after its value completed.
const AFTER: Duration = Duration::from_millis(20);
/// How long a batch is watched at most.
const GIVE_UP: Duration = Duration::from_secs(2);
const LOGGED: u64 = 16;
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

static ON: LazyLock<bool> =
    LazyLock::new(|| std::env::var("VICTORY_TABLE_WATCH").is_ok_and(|v| !v.is_empty() && v != "0"));

/// One region's state.
pub(crate) struct Region {
    title: u64,
    len: u64,
    full: u64,
    masked: u64,
    seen: bool,
}

struct Batch {
    value: u64,
    at: Instant,
    done_at: Option<Instant>,
    regions: Vec<Region>,
}

#[derive(Default)]
struct Counts {
    batches: AtomicU64,
    skipped: AtomicU64,
    regions: AtomicU64,
    before: AtomicU64,
    after: AtomicU64,
    stamp_only: AtomicU64,
    gave_up: AtomicU64,
    logged: AtomicU64,
}

static PENDING: Mutex<Vec<Batch>> = Mutex::new(Vec::new());
static COUNTS: LazyLock<Counts> = LazyLock::new(Counts::default);

/// Hashes `b` twice: as is, and with every view record's address word zeroed.
fn hashes(b: &[u8]) -> (u64, u64) {
    let full = xxhash_rust::xxh3::xxh3_64(b);
    let mut m = b.to_vec();
    for at in (0..m.len().saturating_sub(23)).step_by(16) {
        if u32::from_le_bytes(m[at..at + 4].try_into().unwrap()) == VIEW_TAG {
            m[at + 16..at + 24].fill(0);
        }
    }
    (full, xxhash_rust::xxh3::xxh3_64(&m))
}

/// The parameter-ring offset a graphics command binds, if it binds one.
fn graphics_block(c: &Command) -> Option<u64> {
    let g = victory_vulkan::stream::handles::graphics();
    match c {
        Command::PushDescriptorBuffer { point, offset, .. } if *point == g => Some(*offset),
        Command::SetDescriptorOffsets { point, offsets, .. } if *point == g => offsets.first().copied(),
        Command::BindDescriptorSets { point, dynamic_offsets, .. } if *point == g => {
            dynamic_offsets.first().map(|v| u64::from(*v))
        }
        _ => None,
    }
}

fn is_mesh_draw(c: &Command) -> bool {
    matches!(
        c,
        Command::DrawMeshTasks { .. } | Command::DrawMeshTasksIndirect { .. } | Command::DrawMeshTasksIndirectCount { .. }
    )
}

/// The regions the mesh draws of `streams` name, hashed now; `None` when off or when nothing
/// would be watched.
pub(crate) fn gather(streams: &[Stream]) -> Option<Vec<Region>> {
    if !*ON || PENDING.lock().len() >= PENDING_MAX {
        if *ON {
            COUNTS.skipped.fetch_add(1, Ordering::Relaxed);
        }
        return None;
    }
    let mut ranges = None;
    let mut blocks = std::collections::HashSet::new();
    let mut out: Vec<Region> = Vec::new();
    'streams: for s in streams {
        let mut block = None;
        for c in s.commands() {
            if let Some(off) = graphics_block(c) {
                block = Some(off);
            }
            let Some(off) = block.filter(|_| is_mesh_draw(c)) else { continue };
            if !blocks.insert(off) {
                continue;
            }
            let Some(words) = victory_vulkan::pipeline::read_parameter_span(off, SLOTS as u64 * 8) else { continue };
            let ranges: &Vec<crate::resource::ImportRange> = ranges.get_or_insert_with(crate::resource::import_ranges);
            for w in words.chunks_exact(8) {
                let v = u64::from_le_bytes(w.try_into().unwrap());
                let Some(r) = ranges.iter().find(|r| r.device != 0 && v >= r.device && v < r.device + r.len) else {
                    continue;
                };
                let title = r.base + (v - r.device);
                if out.iter().any(|x| x.title == title) {
                    continue;
                }
                let len = REGION.min(r.base + r.len - title);
                let Some(bytes) = crate::framecap::collect::read_own(title, len) else { continue };
                let (full, masked) = hashes(&bytes);
                out.push(Region { title, len, full, masked, seen: false });
                if out.len() >= PER_SUB {
                    break 'streams;
                }
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

/// `regions` went to the graphics queue as timeline `value`.
pub(crate) fn issued(regions: Vec<Region>, value: u64) {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("table-watch".into()).spawn(watch);
    });
    COUNTS.batches.fetch_add(1, Ordering::Relaxed);
    COUNTS.regions.fetch_add(regions.len() as u64, Ordering::Relaxed);
    PENDING.lock().push(Batch { value, at: Instant::now(), done_at: None, regions });
}

fn completed() -> u64 {
    crate::record::shared()
        .and_then(|s| s.completed_for(crate::record::QueueLane::Graphics))
        .unwrap_or(0)
}

fn watch() {
    let mut last_summary = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(1));
        let mut pending = std::mem::take(&mut *PENDING.lock());
        let done_value = completed();
        pending.retain_mut(|b| {
            let done = done_value >= b.value;
            if done && b.done_at.is_none() {
                b.done_at = Some(Instant::now());
            }
            for r in b.regions.iter_mut().filter(|r| !r.seen) {
                let Some(bytes) = crate::framecap::collect::read_own(r.title, r.len) else { continue };
                let (full, masked) = hashes(&bytes);
                if masked != r.masked {
                    r.seen = true;
                    let class = if done { &COUNTS.after } else { &COUNTS.before };
                    class.fetch_add(1, Ordering::Relaxed);
                    if COUNTS.logged.fetch_add(1, Ordering::Relaxed) < LOGGED {
                        tracing::warn!(
                            region = format_args!("{:#x}", r.title),
                            len = r.len,
                            value = b.value,
                            completed = done_value,
                            since_submit_us = b.at.elapsed().as_micros() as u64,
                            gpu_done = done,
                            "table watch: the title rewrote a mesh draw's root table {}",
                            if done { "after its submission completed" } else { "BEFORE its submission completed" }
                        );
                    }
                } else if full != r.full {
                    r.full = full;
                    COUNTS.stamp_only.fetch_add(1, Ordering::Relaxed);
                }
            }
            let keep = b.done_at.is_none_or(|t| t.elapsed() < AFTER) && b.at.elapsed() < GIVE_UP;
            if !keep && !done {
                COUNTS.gave_up.fetch_add(1, Ordering::Relaxed);
            }
            keep
        });
        PENDING.lock().extend(pending);
        if last_summary.elapsed() >= Duration::from_secs(10) {
            last_summary = Instant::now();
            tracing::info!("{}", summary());
        }
    }
}

/// The counters as one line.
pub(crate) fn summary() -> String {
    let c = &*COUNTS;
    let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
    format!(
        "table watch: {} submissions watched ({} skipped), {} regions; title rewrote {} BEFORE completion, {} after; {} changed by our stamps only; {} gave up",
        g(&c.batches),
        g(&c.skipped),
        g(&c.regions),
        g(&c.before),
        g(&c.after),
        g(&c.stamp_only),
        g(&c.gave_up)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_hash_ignores_view_address_words_only() {
        let _serial = crate::test_serial::lock();
        let mut b = vec![0u8; 64];
        b[0..4].copy_from_slice(b"vVIE");
        b[16..24].copy_from_slice(&0x1234_5678u64.to_le_bytes());
        let (f1, m1) = hashes(&b);
        b[16..24].copy_from_slice(&0x9999_0000u64.to_le_bytes());
        let (f2, m2) = hashes(&b);
        assert_ne!(f1, f2);
        assert_eq!(m1, m2);
        b[8] = 7;
        assert_ne!(hashes(&b).1, m2);
    }
}
