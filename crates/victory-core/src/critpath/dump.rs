//! The writer half of the recorder: the registry of per-thread rings, the family names, and the thread that
//! appends them to the file (`file`) five times a second.

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;

use parking_lot::Mutex;

use super::event::OWN_FAMILIES;
use super::ring::Ring;
use super::{DUMP_EVERY_MS, MAX_FILE_BYTES, SIGNALS, STATE, file, on, origin};

/// `critpath-<suffix>.bin` beside `VICTORY_COUNTERS` (`counters-<suffix>.json`), else `critpath.bin`.
pub fn default_path() -> PathBuf {
    match std::env::var_os("VICTORY_COUNTERS").map(PathBuf::from) {
        Some(counters) => default_path_for(&counters),
        None => PathBuf::from("critpath.bin"),
    }
}

pub(super) struct Registered {
    pub(super) tid: u16,
    pub(super) name: String,
    pub(super) ring: &'static Ring,
    pub(super) cursor: u64,
    pub(super) named: bool,
    /// The OS thread id (`wchan` samples `/proc/self/task/<it>`), 0 when unknown.
    pub(super) os_tid: u32,
}

struct Dumper {
    out: std::io::BufWriter<std::fs::File>,
    written: u64,
    synced_to: u64,
    dropped_to: u64,
    pending_drop: std::collections::VecDeque<(std::time::Instant, u64)>,
    families_written: usize,
    images_written: usize,
}

/// Wait this long after kicking async writeback before calling `POSIX_FADV_DONTNEED`.
const DROP_AFTER: std::time::Duration = std::time::Duration::from_secs(1);

type WriteDropPlan = (Option<(u64, u64)>, Option<(u64, u64)>);

/// Advances the async-writeback/drop pipeline for a write-once trace file.
/// Returns `((sync_off, sync_len), (drop_off, drop_len))` when either range is non-empty.
fn plan_write_drop(
    written: u64,
    synced_to: &mut u64,
    dropped_to: &mut u64,
    pending: &mut std::collections::VecDeque<(std::time::Instant, u64)>,
    now: std::time::Instant,
) -> WriteDropPlan {
    const PAGE: u64 = 4096;
    let aligned = written & !(PAGE - 1);
    let sync = if aligned > *synced_to {
        let range = (*synced_to, aligned - *synced_to);
        *synced_to = aligned;
        pending.push_back((now, aligned));
        Some(range)
    } else {
        None
    };
    let mut ready_end = *dropped_to;
    while let Some(&(at, end)) = pending.front() {
        if now.duration_since(at) >= DROP_AFTER {
            ready_end = ready_end.max(end);
            pending.pop_front();
        } else {
            break;
        }
    }
    let drop = if ready_end > *dropped_to {
        let range = (*dropped_to, ready_end - *dropped_to);
        *dropped_to = ready_end;
        Some(range)
    } else {
        None
    };
    (sync, drop)
}

pub(super) static RINGS: Mutex<Vec<Registered>> = Mutex::new(Vec::new());
static FAMILIES: Mutex<Vec<(u16, &'static str)>> = Mutex::new(Vec::new());
static IMAGE_NAMES: Mutex<Vec<(u64, u64, String)>> = Mutex::new(Vec::new());
static DUMPER: Mutex<Option<Dumper>> = Mutex::new(None);

/// Starts recording into `path`. False when the file cannot be made.
pub(super) fn start(path: PathBuf, signals: bool) -> bool {
    let Ok(file) = std::fs::File::create(&path) else {
        tracing::warn!(path = %path.display(), "VICTORY_CRIT_PATH: cannot create the file; recording is off");
        return false;
    };
    let mut out = std::io::BufWriter::new(file);
    if file::write_header(&mut out, origin().1).is_err() {
        return false;
    }
    FAMILIES.lock().extend(OWN_FAMILIES.iter().copied());
    *DUMPER.lock() = Some(Dumper {
        out,
        written: 16,
        synced_to: 0,
        dropped_to: 0,
        pending_drop: std::collections::VecDeque::new(),
        families_written: 0,
        images_written: 0,
    });
    SIGNALS.store(u8::from(signals), Relaxed);
    STATE.store(2, Relaxed);
    let spawned = std::thread::Builder::new().name("critpath-dump".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(DUMP_EVERY_MS));
            flush();
        }
    });
    if spawned.is_err() {
        return false;
    }
    super::wchan::start();
    tracing::info!(path = %path.display(), signals, "VICTORY_CRIT_PATH: recording a critical-path trace");
    true
}

/// Names a span family id (the embedding crate's stage timers), written to the file's header records.
pub fn register_family(id: u16, name: &'static str) {
    if on() {
        let mut f = FAMILIES.lock();
        if !f.iter().any(|(i, _)| *i == id) {
            f.push((id, name));
        }
    }
}

/// Names a loaded image (`[base, base + size)`) for the trace: call sites of HLE imports are packed as an offset in
/// the registered image that holds them (`event::pack_site`); the first image registered should be the title's.
pub fn register_image(base: u64, size: u64, name: &str) {
    if !on() {
        return;
    }
    let mut images = IMAGE_NAMES.lock();
    if images.iter().any(|(b, _, _)| *b == base) {
        return;
    }
    if super::hle::add_image(base, size).is_some() {
        images.push((base, size, name.to_owned()));
    }
}

/// Appends every ring's new events to the file (the writer thread's tick; also callable at exit).
pub fn flush() {
    let mut dumper = DUMPER.lock();
    let Some(d) = dumper.as_mut() else { return };
    if d.written > MAX_FILE_BYTES {
        return;
    }
    let mut buf: Vec<u8> = Vec::new();
    {
        let families = FAMILIES.lock();
        for (id, name) in families.iter().skip(d.families_written) {
            let _ = file::write_family(&mut buf, *id, name);
        }
        d.families_written = families.len();
    }
    {
        let images = IMAGE_NAMES.lock();
        for (i, (base, size, name)) in images.iter().enumerate().skip(d.images_written) {
            let _ = file::write_image(&mut buf, i as u16, *base, *size, name);
        }
        d.images_written = images.len();
    }
    for reg in RINGS.lock().iter_mut() {
        if !reg.named {
            let _ = file::write_thread(&mut buf, reg.tid, &reg.name);
            reg.named = true;
        }
        let read = reg.ring.read_from(reg.cursor);
        reg.cursor = read.next;
        let _ = file::write_lost(&mut buf, reg.tid, read.lost);
        let _ = file::write_events(&mut buf, reg.tid, &read.events);
    }
    if d.out.write_all(&buf).and_then(|()| d.out.flush()).is_ok() {
        d.written += buf.len() as u64;
        if crate::pagecache::enabled() {
            let (sync, drop) = plan_write_drop(
                d.written,
                &mut d.synced_to,
                &mut d.dropped_to,
                &mut d.pending_drop,
                std::time::Instant::now(),
            );
            if let Some((off, len)) = sync {
                crate::pagecache::start_writeback_range(d.out.get_ref(), off, len);
            }
            if let Some((off, len)) = drop {
                crate::pagecache::drop_range(d.out.get_ref(), off, len);
            }
        }
    }
}

/// The `critpath-<suffix>.bin` that goes with a `VICTORY_COUNTERS` file.
pub fn default_path_for(counters: &std::path::Path) -> PathBuf {
    let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    counters.with_file_name(format!("critpath{}.bin", stem.strip_prefix("counters").unwrap_or("")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_drop_pipeline_aligns_and_waits_for_writeback() {
        let t0 = std::time::Instant::now();
        let (mut synced, mut dropped) = (0u64, 0u64);
        let mut pending = std::collections::VecDeque::new();
        // Sub-page write does nothing.
        assert_eq!(plan_write_drop(16, &mut synced, &mut dropped, &mut pending, t0), (None, None));
        // Crossing 4 KiB initiates writeback only.
        assert_eq!(
            plan_write_drop(10_000, &mut synced, &mut dropped, &mut pending, t0),
            (Some((0, 8192)), None)
        );
        // Before DROP_AFTER nothing is dropped; second range queues behind the first.
        let t1 = t0 + std::time::Duration::from_millis(200);
        assert_eq!(
            plan_write_drop(20_000, &mut synced, &mut dropped, &mut pending, t1),
            (Some((8192, 8192)), None)
        );
        // After DROP_AFTER from t0 only the first range is dropped.
        let t2 = t0 + DROP_AFTER;
        assert_eq!(
            plan_write_drop(20_000, &mut synced, &mut dropped, &mut pending, t2),
            (None, Some((0, 8192)))
        );
        // After DROP_AFTER from t1 the second range drops too.
        let t3 = t1 + DROP_AFTER;
        assert_eq!(
            plan_write_drop(20_000, &mut synced, &mut dropped, &mut pending, t3),
            (None, Some((8192, 8192)))
        );
        assert!(pending.is_empty());
    }
}
