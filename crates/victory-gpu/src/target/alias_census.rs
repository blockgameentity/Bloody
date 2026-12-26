//! Which of our render-target images share console memory, and which the title has declared dead
//! (`VICTORY_ALIAS_CENSUS=1`, off by default, runtime, no warm; it frees nothing).
//!
//! The title places its targets in pools whose 64 KiB pages it maps at several addresses. Every target is an image
//! of its own here, so memory the console uses twice a frame is held twice. The addresses differ: only the
//! backing pages (`phys::backing_of`) show it.
//!
//! The title also says when a target's contents end: an enhanced texture barrier over all subresources to
//! `LayoutAfter = UNDEFINED` (`off`), and one from `LayoutBefore = UNDEFINED` before the next use (`on`). By D3D12's
//! rules what the texture held is undefined between the two. Barriers are counted when recorded, not when they run.
//!
//! Read `alias_census.*` in the counters, and `alias-census.tsv` beside them (one line an image).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{DESCRIPTIONS, TARGETS};
use crate::object::This;

const PAGE: u64 = 64 << 10;
/// Frames without a use (or since the title's `off`) before an image counts as idle (or dead).
const IDLE_FRAMES: u64 = 600;
const UNDEFINED: u32 = u32::MAX;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ALIAS_CENSUS").is_ok_and(|v| v.trim() == "1"))
}

/// What the title's barriers said of one resource.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Signals {
    /// The texture's console address.
    start: u64,
    ons: u64,
    offs: u64,
    last_on: u64,
    last_off: u64,
    /// The last signal was an `off`.
    dead: bool,
}

impl Signals {
    fn note(&mut self, signal: Signal, frame: u64) {
        match signal {
            Signal::On => (self.ons, self.last_on, self.dead) = (self.ons + 1, frame, false),
            Signal::Off => (self.offs, self.last_off, self.dead) = (self.offs + 1, frame, true),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    On,
    Off,
}

/// The signal of a texture barrier: its layouts, and whether it names every subresource.
fn signal_of(layout_before: u32, layout_after: u32, range: [u32; 6]) -> Option<Signal> {
    // `NumMipLevels == 0`: the first word is a subresource index, all ones for every one.
    if range[0] != u32::MAX || range[1] != 0 {
        return None;
    }
    match (layout_before == UNDEFINED, layout_after == UNDEFINED) {
        (true, false) => Some(Signal::On),
        (false, true) => Some(Signal::Off),
        _ => None,
    }
}

static SIGNALS: Mutex<Option<FxHashMap<usize, Signals>>> = Mutex::new(None);
/// Signals of some subresources only: left out.
static PARTIAL: AtomicU64 = AtomicU64::new(0);

/// One texture barrier of the title: `resource` is live for the call.
pub(crate) fn note_barrier(resource: This, header: [u32; 6], range: [u32; 6]) {
    if header[4] != UNDEFINED && header[5] != UNDEFINED {
        return;
    }
    let Some(signal) = signal_of(header[4], header[5], range) else {
        PARTIAL.fetch_add(1, Relaxed);
        return;
    };
    let Some((at, _)) = crate::resource::texture_memory(resource) else { return };
    let mut all = SIGNALS.lock();
    let s = all.get_or_insert_with(FxHashMap::default).entry(resource as usize).or_default();
    if s.start != at as u64 {
        // Another texture in the memory of a released resource object.
        *s = Signals { start: at as u64, ..Signals::default() };
    }
    s.note(signal, crate::frame::current());
}

/// One writable image.
#[derive(Default, Clone, Debug)]
struct Row {
    key: u64,
    start: u64,
    len: u64,
    /// The 64 KiB backing pages, empty = not known.
    pages: Vec<(u64, u64)>,
    /// What the driver allocated, and what the texels take.
    alloc: u64,
    texels: u64,
    last_use: u64,
    signals: Option<Signals>,
    shape: String,
}

impl Row {
    fn idle(&self, now: u64) -> bool {
        now.saturating_sub(self.last_use) >= IDLE_FRAMES
    }

    /// Declared dead by the title for [`IDLE_FRAMES`], and not used by us since.
    fn dead(&self, now: u64) -> bool {
        self.signals.is_some_and(|s| s.dead && now.saturating_sub(s.last_off) >= IDLE_FRAMES && self.last_use <= s.last_off)
    }
}

#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
struct Tally {
    n: u64,
    bytes: u64,
}

impl Tally {
    fn add(&mut self, bytes: u64) {
        self.n += 1;
        self.bytes += bytes;
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Summary {
    images: Tally,
    texel_bytes: u64,
    /// No console pages known.
    unknown: Tally,
    /// Console memory the images show, each image's own pages added up, and each page once.
    shown_bytes: u64,
    union_bytes: u64,
    /// At least one page is another image's too.
    shared: Tally,
    /// Another image starts at the same address (a texture held under two keys, or an alias of the same place).
    same_start: Tally,
    /// The title's barriers end and begin its contents.
    signalled: Tally,
    idle: Tally,
    /// Idle, and every page is also an image's that is not idle.
    idle_covered: Tally,
    /// [`Row::dead`]: the title itself gave the contents up.
    dead: Tally,
}

/// The totals, and for each row how many of its pages another row shows too.
fn summarize(rows: &[Row], now: u64) -> (Summary, Vec<u64>) {
    let mut owners: FxHashMap<(u64, u64), (u32, bool)> = FxHashMap::default();
    let mut starts: FxHashMap<u64, u32> = FxHashMap::default();
    for r in rows {
        for &p in &r.pages {
            let o = owners.entry(p).or_default();
            o.0 += 1;
            o.1 |= !r.idle(now);
        }
        if r.start != 0 {
            *starts.entry(r.start).or_default() += 1;
        }
    }
    let mut s = Summary { union_bytes: owners.len() as u64 * PAGE, ..Summary::default() };
    let mut shared_pages = Vec::with_capacity(rows.len());
    for r in rows {
        s.images.add(r.alloc);
        s.texel_bytes += r.texels;
        s.shown_bytes += r.pages.len() as u64 * PAGE;
        let shared = r.pages.iter().filter(|p| owners[*p].0 > 1).count() as u64;
        shared_pages.push(shared);
        if r.pages.is_empty() {
            s.unknown.add(r.alloc);
        }
        if shared > 0 {
            s.shared.add(r.alloc);
        }
        if starts.get(&r.start).is_some_and(|&n| n > 1) {
            s.same_start.add(r.alloc);
        }
        if r.signals.is_some_and(|x| x.ons > 0 && x.offs > 0) {
            s.signalled.add(r.alloc);
        }
        if r.idle(now) {
            s.idle.add(r.alloc);
            if !r.pages.is_empty() && r.pages.iter().all(|p| owners[p].1) {
                s.idle_covered.add(r.alloc);
            }
        }
        if r.dead(now) {
            s.dead.add(r.alloc);
        }
    }
    (s, shared_pages)
}

/// The distinct 64 KiB pages behind `[start, start + len)`.
fn pages_of(start: u64, len: u64) -> Vec<(u64, u64)> {
    let mut seen = FxHashSet::default();
    if let Some(backing) = crate::phys::backing_of(start, len) {
        backing.for_each_page(len, |p| {
            seen.insert(p);
        });
    }
    seen.into_iter().collect()
}

fn scan() -> Vec<Row> {
    let mut images = Vec::new();
    TARGETS.for_each(|key, t| images.push((key, std::sync::Arc::clone(&t.image), t.vram_bytes, t.last_used_frame.load(Relaxed))));
    let signals = SIGNALS.lock().clone().unwrap_or_default();
    let by_start: FxHashMap<u64, Signals> = signals.values().map(|s| (s.start, *s)).collect();
    let mut seen = FxHashSet::default();
    let mut rows = Vec::new();
    for (key, image, texels, last_use) in images {
        let Some(desc) = DESCRIPTIONS.get(key).filter(|d| d.gpu_writable()) else { continue };
        if !seen.insert(image.raw()) {
            continue;
        }
        let own = signals.get(&key).copied();
        // A texture of a resource object has a record or a signal with its address; a placed view's key is the address.
        let (start, len) = super::made::span_of_made(key).map_or_else(
            || (own.map_or(key as u64, |s| s.start), super::made::span(&desc, texels)),
            |(start, end)| (start, end - start),
        );
        let pages = pages_of(start, len);
        let (_, dxgi, w, h, mips, flags) = desc.shape_summary();
        let d = image.description();
        rows.push(Row {
            key: key as u64,
            start: if pages.is_empty() { 0 } else { start },
            len,
            pages,
            alloc: image.allocated_bytes(),
            texels,
            last_use,
            signals: own.or_else(|| by_start.get(&start).copied()),
            shape: format!("{w}x{h}\t{}\t{mips}\t{dxgi}\t{:#x}\t{:?}\t{:#x}", d.array_layers(), flags, d.format, d.usage.as_raw()),
        });
    }
    rows.sort_by_key(|r| (r.start, r.key));
    rows
}

fn table(rows: &[Row], shared: &[u64], now: u64) -> String {
    use std::fmt::Write as _;
    let mut out = format!(
        "# frame {now}; pages of 64 KiB\nkey\taddress\tlen\tsize\tlayers\tmips\tdxgi\tflags\tformat\tusage\talloc\ttexels\tpages\tshared_pages\tfirst_backing\tfirst_page\tlast_use\tons\toffs\tlast_on\tlast_off\tdead\n"
    );
    for (r, shared) in rows.iter().zip(shared) {
        let s = r.signals.unwrap_or_default();
        let (backing, page) = r.pages.iter().min().copied().unwrap_or_default();
        let _ = writeln!(
            out,
            "{:#x}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{shared}\t{backing:#x}\t{page:#x}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.key, r.start, r.len, r.shape, r.alloc, r.texels, r.pages.len(), r.last_use, s.ons, s.offs, s.last_on, s.last_off,
            u8::from(r.dead(now)),
        );
    }
    out
}

/// The dump comes once a second; the walk is made again every tenth time.
fn fields(out: &mut Vec<(String, u64)>) {
    static LAST: Mutex<(u64, Vec<(String, u64)>)> = Mutex::new((0, Vec::new()));
    let mut last = LAST.lock();
    if last.0.is_multiple_of(10) {
        last.1 = measure();
    }
    last.0 += 1;
    out.extend(last.1.iter().cloned());
}

fn measure() -> Vec<(String, u64)> {
    let now = crate::frame::current();
    let rows = scan();
    let (s, shared) = summarize(&rows, now);
    if let Some(path) = std::env::var_os("VICTORY_COUNTERS") {
        let path = std::path::Path::new(&path).with_file_name("alias-census.tsv");
        if let Err(error) = std::fs::write(&path, table(&rows, &shared, now)) {
            tracing::warn!(%error, path = %path.display(), "alias census: the table was not written");
        }
    }
    let mut out = Vec::new();
    for (name, t) in [
        ("images", s.images),
        ("unknown", s.unknown),
        ("shared", s.shared),
        ("same_start", s.same_start),
        ("signalled", s.signalled),
        ("idle", s.idle),
        ("idle_covered", s.idle_covered),
        ("dead", s.dead),
    ] {
        out.push((format!("alias_census.{name}_n"), t.n));
        out.push((format!("alias_census.{name}_bytes"), t.bytes));
    }
    for (name, v) in [
        ("frame", now),
        ("texel_bytes", s.texel_bytes),
        ("shown_bytes", s.shown_bytes),
        ("union_bytes", s.union_bytes),
        ("partial_signals", PARTIAL.load(Relaxed)),
    ] {
        out.push((format!("alias_census.{name}"), v));
    }
    out
}

/// Registers the census with the counters dump when it is on.
pub(crate) fn register() {
    if on() {
        crate::counters::register_provider(fields);
    }
}

#[cfg(test)]
#[path = "alias_census_tests.rs"]
mod tests;
