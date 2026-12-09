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
    /// This frame: an args-producing kernel was dropped and its writes could not
    /// be resolved, so every indirect mesh/dispatch is suspect.
    wild: Option<String>,
    /// Dropped dispatches per producer label.
    drops: HashMap<String, u64>,
}

impl Book {
    fn roll(&mut self, frame: u64) {
        if frame != self.frame {
            self.frame = frame;
            self.ranges.clear();
            self.wild = None;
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

    /// Marks every indirect mesh/dispatch of `frame` suspect.
    pub(crate) fn add_wild(&mut self, frame: u64, producer: &str) {
        self.roll(frame);
        self.wild.get_or_insert_with(|| producer.to_owned());
    }

    /// The producer behind a frame-wide taint, for an indirect call of `kind`
    /// (mesh 10, dispatch 2/105).
    pub(crate) fn wild_hit(&mut self, frame: u64, kind: u32) -> Option<String> {
        self.roll(frame);
        if matches!(kind, 2 | 10 | 105) { self.wild.clone() } else { None }
    }

    /// Counts a dropped dispatch of `label`.
    pub(crate) fn count_drop(&mut self, label: &str) {
        *self.drops.entry(label.to_owned()).or_default() += 1;
    }

    /// The `n` most dropped producers.
    pub(crate) fn top_drops(&self, n: usize) -> Vec<(String, u64)> {
        let mut all: Vec<(String, u64)> = self.drops.iter().map(|(k, v)| (k.clone(), *v)).collect();
        all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(n);
        all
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
static RAW: AtomicU64 = AtomicU64::new(0);
static WILD: AtomicU64 = AtomicU64::new(0);
static WILD_SKIPPED: AtomicU64 = AtomicU64::new(0);
static TABLES: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("taint.dropped_dispatches", &DROPPED),
        ("taint.unresolved", &UNRESOLVED),
        ("taint.skipped_indirect", &SKIPPED),
        ("taint.cascaded_dispatches", &CASCADED),
        ("taint.ranges", &RANGES),
        ("taint.resolved_raw", &RAW),
        ("taint.resolved_frame_wide", &WILD),
        ("taint.skipped_frame_wide", &WILD_SKIPPED),
        ("taint.resolved_tables", &TABLES),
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

/// What the current compute roots name, as (host address, bytes) ranges.
#[derive(Default)]
struct Roots {
    /// UAV views in descriptor tables (exact).
    uav: Vec<(u64, u64)>,
    /// Root arguments that are no descriptor table but an address inside a
    /// mirrored title buffer: a raw root view (its extent is capped at
    /// [`RAW_SPAN`], the buffer's own size is not known here).
    raw: Vec<(u64, u64)>,
    /// Every buffer any table view names (SRV, UAV, CBV): the conservative set.
    tables: Vec<(u64, u64)>,
}

/// Most bytes tainted behind a raw root address.
const RAW_SPAN: u64 = 16 << 20;

fn buffer_of(r: usize) -> Option<(u64, u64)> {
    (r != 0).then(|| crate::resource::buffer_bytes(r as _)).flatten().map(|(d, s)| (d as u64, s))
}

fn roots() -> Roots {
    use crate::descriptor::View;
    let mut out = Roots::default();
    for (_slot, addr) in crate::list::roots::parameters(true) {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut any_view = false;
        for i in 0..(end.saturating_sub(addr) / 32).min(16) {
            let Some(view) = crate::descriptor::view(addr + i * 32) else { continue };
            any_view = true;
            match view {
                View::Unordered(res, counter, _) => {
                    for r in [res, counter] {
                        if let Some(b) = buffer_of(r) {
                            out.uav.push(b);
                            out.tables.push(b);
                        }
                    }
                }
                View::Shader(res, _) => out.tables.extend(buffer_of(res)),
                View::Constant(buf, size) if buf >= 0x10000 => out.tables.push((buf, u64::from(size))),
                _ => {}
            }
        }
        if !any_view && let Some((_, _, room)) = crate::resource::device_span(addr) {
            out.raw.push((addr, room.min(RAW_SPAN)));
        }
    }
    out
}

/// A dispatch of `list` was recorded: when its pipeline is not ready it is
/// dropped, and what it writes is tainted. How, in order: its table UAVs
/// (exact); raw root addresses; for an args-producing kernel (culling) with
/// neither (heap-indexed UAVs, which the CPU cannot resolve) every indirect
/// mesh/dispatch of the frame; every buffer in its tables; else counted as
/// unresolved.
pub(crate) fn on_dispatch(list: usize) {
    if !enabled() {
        return;
    }
    let Some(label) = book().lock().dropped(list).map(str::to_owned) else { return };
    let r = roots();
    let n = DROPPED.fetch_add(1, Relaxed) + 1;
    let frame = crate::frame::current();
    let (how, ranges): (&str, &[(u64, u64)]) = if !r.uav.is_empty() {
        ("uav", &r.uav)
    } else if !r.raw.is_empty() {
        RAW.fetch_add(1, Relaxed);
        ("raw", &r.raw)
    } else if crate::pipeline::compute::args_producer(Some(&label)) {
        WILD.fetch_add(1, Relaxed);
        ("frame-wide", &[])
    } else if !r.tables.is_empty() {
        TABLES.fetch_add(1, Relaxed);
        ("tables", &r.tables)
    } else {
        UNRESOLVED.fetch_add(1, Relaxed);
        ("unresolved", &[])
    };
    let mut b = book().lock();
    b.count_drop(&label);
    if how == "frame-wide" {
        b.add_wild(frame, &label);
    } else {
        b.add(frame, &label, ranges);
    }
    RANGES.fetch_add(ranges.len() as u64, Relaxed);
    if say(n) {
        tracing::warn!(
            producer = label,
            how,
            ranges = ranges.len(),
            dropped = n,
            "taint: a compute dispatch was dropped (pipeline not ready), its writes are tainted for the frame"
        );
    }
    top_drops(&b);
}

/// Logs the most dropped producers every 30 s: what to compile first.
fn top_drops(b: &Book) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let due = NEXT.load(Relaxed);
    if now < due || NEXT.compare_exchange(due, now + 30, Relaxed, Relaxed).is_err() {
        return;
    }
    let lines: Vec<String> = b.top_drops(20).iter().map(|(k, v)| format!("{v} {k}")).collect();
    tracing::warn!(top = ?lines, "taint: the 20 most dropped compute pipelines (dispatches dropped, not yet compiled)");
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
    let (producer, wild) = {
        let mut b = book().lock();
        match b.hit(frame, &spans) {
            Some(p) => (p, false),
            None => match b.wild_hit(frame, kind) {
                Some(p) => (p, true),
                None => return false,
            },
        }
    };
    let n = SKIPPED.fetch_add(1, Relaxed) + 1;
    if wild {
        WILD_SKIPPED.fetch_add(1, Relaxed);
    }
    if say(n) {
        tracing::warn!(
            producer,
            kind,
            wild,
            address = format_args!("{address:#x}"),
            max,
            skipped = n,
            "taint: an indirect call reads arguments a dropped dispatch should have written; skipped"
        );
    }
    if kind == 2 || kind == 105 {
        let ranges = roots().uav;
        if !ranges.is_empty() {
            CASCADED.fetch_add(1, Relaxed);
            book().lock().add(frame, &format!("{producer} (via skipped dispatch)"), &ranges);
        } else {
            book().lock().add_wild(frame, &format!("{producer} (via skipped dispatch)"));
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
    fn a_frame_wide_taint_skips_mesh_and_dispatch_but_not_draws_and_ends_with_the_frame() {
        let mut b = Book::default();
        b.add_wild(10, "cs:Cull");
        assert_eq!(b.wild_hit(10, 10).as_deref(), Some("cs:Cull"));
        assert!(b.wild_hit(10, 105).is_some());
        assert!(b.wild_hit(10, 0).is_none());
        assert!(b.wild_hit(11, 10).is_none());
    }

    #[test]
    fn the_most_dropped_producers_come_first() {
        let mut b = Book::default();
        for _ in 0..3 { b.count_drop("b"); }
        for _ in 0..5 { b.count_drop("a"); }
        b.count_drop("c");
        assert_eq!(b.top_drops(2), vec![("a".to_owned(), 5), ("b".to_owned(), 3)]);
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
