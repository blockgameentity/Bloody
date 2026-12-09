//! Taint of dropped compute producers (`VICTORY_TAINT_SKIP=0` turns it off).
//!
//! A title compute pipeline that is still compiling on the async workers binds
//! as no pipeline, and its dispatches are dropped (`CommandBuffer::dispatch`).
//! What such a dispatch would have written stays what the title's reused
//! memory held: foreign words. When the dispatch was a producer of indirect
//! arguments (`meshlet_culling` init/cull kernels) the draw or dispatch that
//! reads them launches whatever those words say, and a record that slips under
//! the indirect clamp's caps is still far too much work (Xid 109).
//!
//! So a dropped dispatch *taints* the buffers its UAV views name, for the rest
//! of the frame, and an indirect call whose arguments or count word lie in a
//! tainted range is not recorded. A skipped indirect *dispatch* taints what it
//! would have written in turn. Ranges are whole buffers (the resource, not the
//! view); a dropped dispatch whose UAVs cannot be resolved (heap-indexed
//! resources) taints nothing and is counted (`taint.unresolved`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};

use parking_lot::Mutex;

/// Ranges kept per frame (a frame names a few hundred buffers at most).
const MAX_RANGES: usize = 4096;

/// Whether tainting is on (`VICTORY_TAINT_SKIP=0` is off).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(std::env::var_os("VICTORY_TAINT_SKIP").as_deref()))
}

fn switch(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_none_or(|v| v != "0")
}

struct Tainted {
    start: u64,
    end: u64,
    producer: String,
}

/// The pure state: what each list has bound, and what this frame tainted.
#[derive(Default)]
pub(crate) struct Book {
    frame: u64,
    ranges: Vec<Tainted>,
    /// Per list: `Some(label)` when its compute pipeline is not ready.
    pipelines: HashMap<usize, Option<String>>,
}

impl Book {
    fn roll(&mut self, frame: u64) {
        if frame != self.frame {
            self.frame = frame;
            self.ranges.clear();
        }
    }

    /// The compute pipeline `list` bound: `None` when it is ready, else the
    /// label of the dropped producer.
    pub(crate) fn set_pipeline(&mut self, list: usize, dropped: Option<String>) {
        self.pipelines.insert(list, dropped);
    }

    /// The label of the producer `list` would dispatch, if it is dropped.
    pub(crate) fn dropped(&self, list: usize) -> Option<&str> {
        self.pipelines.get(&list)?.as_deref()
    }

    /// Taints `ranges` (`start`, `len`) in `frame`.
    pub(crate) fn add(&mut self, frame: u64, producer: &str, ranges: &[(u64, u64)]) {
        self.roll(frame);
        for &(start, len) in ranges {
            let end = start.saturating_add(len.max(1));
            if self.ranges.len() >= MAX_RANGES
                || self.ranges.iter().any(|t| t.start == start && t.end == end)
            {
                continue;
            }
            self.ranges.push(Tainted { start, end, producer: producer.to_owned() });
        }
    }

    /// The producer that tainted any of `spans` (`start`, `len`) in `frame`.
    pub(crate) fn hit(&mut self, frame: u64, spans: &[(u64, u64)]) -> Option<String> {
        self.roll(frame);
        spans.iter().find_map(|&(start, len)| {
            let end = start.saturating_add(len.max(1));
            self.ranges.iter().find(|t| start < t.end && t.start < end).map(|t| t.producer.clone())
        })
    }
}

static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
fn book() -> &'static Mutex<Book> {
    BOOK.get_or_init(|| Mutex::new(Book::default()))
}

static DROPPED: AtomicU64 = AtomicU64::new(0);
static UNRESOLVED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static CASCADED: AtomicU64 = AtomicU64::new(0);
static RANGES: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("taint.dropped_dispatches", &DROPPED),
        ("taint.unresolved", &UNRESOLVED),
        ("taint.skipped_indirect", &SKIPPED),
        ("taint.cascaded_dispatches", &CASCADED),
        ("taint.ranges", &RANGES),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn say(n: u64) -> bool {
    n <= 8 || n.is_power_of_two()
}

/// The compute pipeline `list` just bound (`ready` = it has a Vulkan pipeline).
pub(crate) fn set_pipeline(list: usize, hash: &str, ready: bool) {
    if !enabled() {
        return;
    }
    register();
    let label = (!ready).then(|| victory_shaders::names::label(hash));
    book().lock().set_pipeline(list, label);
}

/// The buffers the current compute roots' UAVs name, as (host address, bytes).
fn uav_ranges() -> Vec<(u64, u64)> {
    use crate::descriptor::View;
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (_slot, table) in crate::list::roots::parameters(true) {
        if table < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(table) else { continue };
        for i in 0..(end.saturating_sub(table) / 32).min(16) {
            let Some(View::Unordered(res, counter, _)) = crate::descriptor::view(table + i * 32)
            else {
                continue;
            };
            for r in [res, counter] {
                if r != 0
                    && let Some((data, size)) = crate::resource::buffer_bytes(r as _)
                {
                    out.push((data as u64, size));
                }
            }
        }
    }
    out
}

/// A dispatch of `list` was recorded: when its pipeline is not ready it is
/// dropped, and what it writes is tainted.
pub(crate) fn on_dispatch(list: usize) {
    if !enabled() {
        return;
    }
    let Some(label) = book().lock().dropped(list).map(str::to_owned) else { return };
    let ranges = uav_ranges();
    let n = DROPPED.fetch_add(1, Relaxed) + 1;
    if ranges.is_empty() {
        UNRESOLVED.fetch_add(1, Relaxed);
        return;
    }
    RANGES.fetch_add(ranges.len() as u64, Relaxed);
    if say(n) {
        tracing::warn!(
            producer = label,
            ranges = ranges.len(),
            first = format_args!("{:#x}+{:#x}", ranges[0].0, ranges[0].1),
            dropped = n,
            "taint: a compute dispatch was dropped (pipeline not ready), its UAV buffers are tainted for the frame"
        );
    }
    book().lock().add(crate::frame::current(), &label, &ranges);
}

/// An indirect call of `kind` (0 draw, 1 indexed, 2/105 dispatch, 10 mesh)
/// reads `stride * max` bytes at `address` and a count word at `counter`.
/// Returns `true` when it must not be recorded.
pub(crate) fn skip_indirect(
    kind: u32,
    address: u64,
    stride: u32,
    max: u32,
    counter: Option<u64>,
) -> bool {
    if !enabled() {
        return false;
    }
    let frame = crate::frame::current();
    let mut spans = vec![(address, u64::from(stride) * u64::from(max.max(1)))];
    if let Some(c) = counter {
        spans.push((c, 4));
    }
    let Some(producer) = book().lock().hit(frame, &spans) else { return false };
    let n = SKIPPED.fetch_add(1, Relaxed) + 1;
    if say(n) {
        tracing::warn!(
            producer,
            kind,
            address = format_args!("{address:#x}"),
            max,
            skipped = n,
            "taint: an indirect call reads arguments a dropped dispatch should have written; skipped"
        );
    }
    if kind == 2 || kind == 105 {
        let ranges = uav_ranges();
        if !ranges.is_empty() {
            CASCADED.fetch_add(1, Relaxed);
            book().lock().add(frame, &format!("{producer} (via skipped dispatch)"), &ranges);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_dispatch_taints_its_range_for_the_frame() {
        let mut b = Book::default();
        b.set_pipeline(1, Some("cs:Init".into()));
        assert_eq!(b.dropped(1), Some("cs:Init"));
        b.add(10, "cs:Init", &[(0x1000, 0x100)]);
        assert_eq!(b.hit(10, &[(0x1040, 12)]).as_deref(), Some("cs:Init"));
        // Counts: a span straddling the end still overlaps.
        assert!(b.hit(10, &[(0x10fc, 12)]).is_some());
    }

    #[test]
    fn reads_outside_the_range_are_kept() {
        let mut b = Book::default();
        b.add(10, "p", &[(0x1000, 0x100)]);
        assert!(b.hit(10, &[(0x1100, 12)]).is_none());
        assert!(b.hit(10, &[(0xff0, 0x10)]).is_none());
    }

    #[test]
    fn the_switch_is_off_only_for_zero() {
        use std::ffi::OsStr;
        assert!(switch(None));
        assert!(switch(Some(OsStr::new("1"))));
        assert!(!switch(Some(OsStr::new("0"))));
    }

    #[test]
    fn nothing_dropped_nothing_skipped() {
        let mut b = Book::default();
        b.set_pipeline(1, None);
        assert_eq!(b.dropped(1), None);
        assert!(b.hit(10, &[(0x1000, 12)]).is_none());
    }

    #[test]
    fn the_taint_ends_with_the_frame() {
        let mut b = Book::default();
        b.add(10, "p", &[(0x1000, 0x100)]);
        assert!(b.hit(11, &[(0x1000, 12)]).is_none());
    }

    #[test]
    fn a_ready_pipeline_after_a_dropped_one_stops_tainting() {
        let mut b = Book::default();
        b.set_pipeline(1, Some("p".into()));
        b.set_pipeline(1, None);
        assert_eq!(b.dropped(1), None);
    }
}
