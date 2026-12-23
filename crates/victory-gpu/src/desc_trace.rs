//! Where a descriptor slot's record came from (`VICTORY_DUMP_VIEWS`, `VICTORY_DESC_TRACE=1`): the last
//! few writes of each slot (a `Create*View` call, a `CopyDescriptors*` from another slot, how the
//! stamp answered it) and, at dump time, the raw words, the decoded record and the heap slots that
//! hold the same record. Answers b16's open question: the depth SRV that `CS_GenerateMaterialMasks`
//! reads at table0+0xdc0 resolves to a placed BC4 8x4 texture; was that record written there by the
//! title (a create, a copy from heap slot X), or did our stamp resolve another record's view?
//! Off unless asked for: nothing is recorded and every hook is one relaxed load.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::fmt::Write as _;

use parking_lot::Mutex;

/// Writes kept per slot.
const KEEP: usize = 4;
/// Slots remembered; the map starts over when it fills (b18: 2M slots held 418 MiB of a 20 GiB-capped run; the
/// dumps ask about a handful of slots written recently).
const MAX_SLOTS: usize = 1 << 18;
/// Slots of one copy that are noted (a heap-wide copy would flood the map).
const COPY_NOTE_MAX: u32 = 4096;

#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let set = |k: &str| std::env::var(k).is_ok_and(|v| !v.is_empty() && v != "0");
            let on = set("VICTORY_DUMP_VIEWS") || set("VICTORY_DESC_TRACE");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
pub(crate) static TEST_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum What {
    /// `CreateShaderResourceView` and its kin: the record `[i, generation]` was made in the slot.
    Create(&'static str, [u32; 2]),
    /// `CopyDescriptors*`: the slot received the bytes of slot `src`.
    Copy(u64),
    /// A stamp ran: how it was answered, the stamp's texture word and device address.
    Stamp(&'static str, u32, u64),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ev {
    pub what: What,
    pub frame: u64,
    pub thread: u64,
}

static SLOTS: Mutex<Option<FxHashMap<u64, SmallVec<[Ev; KEEP]>>>> = Mutex::new(None);

fn thread_no() -> u64 {
    // Hashed once per thread (a SipHash and a `Thread` clone per recorded write otherwise).
    thread_local! {
        static NO: u64 = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::thread::current().id().hash(&mut h);
            h.finish() & 0xffff
        };
    }
    NO.with(|n| *n)
}

fn push(slot: u64, what: What) {
    let ev = Ev { what, frame: crate::frame::current(), thread: thread_no() };
    let mut g = SLOTS.lock();
    let map = g.get_or_insert_with(FxHashMap::default);
    if map.len() >= MAX_SLOTS {
        map.clear();
    }
    let v = map.entry(slot).or_default();
    // A stamp does not push out the write it stamped: only the newest stamp is kept.
    if matches!(what, What::Stamp(..)) {
        v.retain(|e| !matches!(e.what, What::Stamp(..)));
    }
    if v.len() >= KEEP {
        v.remove(0);
    }
    v.push(ev);
}

/// A create call wrote the record `words` into `slot`. A new record starts the slot's history.
pub(crate) fn note_create(slot: u64, kind: &'static str, words: [u32; 2]) {
    if enabled() && slot != 0 {
        push(slot, What::Create(kind, words));
    }
}

/// `count` descriptors of `step` bytes were copied from `src` to `dst`.
pub(crate) fn note_copy(dst: u64, src: u64, count: u32, step: u64) {
    if !enabled() || dst == 0 {
        return;
    }
    for i in 0..u64::from(count.min(COPY_NOTE_MAX)) {
        push(dst + i * step, What::Copy(src + i * step));
    }
}

/// The stamp of `slot` answered `route` (`memo`, `full`) and left `word6` / `dev` in it.
pub(crate) fn note_stamp(slot: u64, route: &'static str) {
    if !enabled() {
        return;
    }
    // SAFETY: a descriptor slot the stamp just looked at (32 bytes).
    let (w6, dev) = unsafe { (((slot + 24) as *const u32).read_unaligned(), ((slot + 16) as *const u64).read_unaligned()) };
    push(slot, What::Stamp(route, w6, dev));
}

pub(crate) fn events(slot: u64) -> Vec<Ev> {
    SLOTS.lock().as_ref().and_then(|m| m.get(&slot).map(|v| v.to_vec())).unwrap_or_default()
}

/// The record kind of `words[2]`: `0` table entry, `1` constant view, `2` placed view.
pub(crate) fn kind_name(words: [u32; 3]) -> &'static str {
    match words[2] >> 30 {
        0 => "entry",
        1 => "constant",
        2 => "placed",
        _ => "?",
    }
}

fn event_line(e: &Ev) -> String {
    let what = match e.what {
        What::Create(k, [i, g]) => format!("create {k} i={i:#x} gen={g:#x}"),
        What::Copy(src) => format!("copy from {src:#x}"),
        What::Stamp(route, w6, dev) => format!("stamp {route} word6={w6:#x} dev={dev:#x}"),
    };
    format!("f{} t{:04x} {what}", e.frame, e.thread)
}

/// Heap slot indexes (up to `max`) whose first three words equal `words`.
fn heap_matches(words: [u32; 3], max: usize) -> Vec<u64> {
    // One scan of the 1.2M-slot heap per distinct record per dump (b17: this was a third of the
    // submit thread's samples: shared tables repeat the same records for every dispatch).
    let key = (words, max);
    if let Some(hit) = MEMO.lock().as_ref().and_then(|m| m.get(&key)) {
        return hit.clone();
    }
    let out = heap_scan(words, max);
    MEMO.lock().get_or_insert_with(FxHashMap::default).insert(key, out.clone());
    out
}

type ScanMemo = FxHashMap<([u32; 3], usize), Vec<u64>>;
static MEMO: Mutex<Option<ScanMemo>> = Mutex::new(None);
/// Heap scans made (a test and the counters read it).
pub(crate) static SCANS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A new dump starts: the heap changed since the last one, so forget the answers of [`heap_matches`].
pub(crate) fn begin_dump() {
    *MEMO.lock() = None;
}

fn heap_scan(words: [u32; 3], max: usize) -> Vec<u64> {
    SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let Some((start, count, step)) = crate::list::heap_roots::geometry() else { return Vec::new() };
    let mut out = Vec::new();
    for i in 0..u64::from(count) {
        let at = start + i * step;
        if at < 0x10000 {
            break;
        }
        // SAFETY: the resource heap's own slots (the title's memory, mapped for the heap's life).
        let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
        if w == words {
            out.push(i);
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

/// The multi-line description of `slot` for a `[VIEWS]` line: raw words, the decoded record, the
/// heap position, every remembered write (and the source slot's, one hop), the heap slots that hold
/// the same record, and how the stamp answered it last.
pub(crate) fn describe(slot: u64) -> String {
    // SAFETY: a table slot of the dump (32 readable bytes; the caller read 8 words already).
    let w: [u32; 8] = unsafe { (slot as *const [u32; 8]).read_unaligned() };
    let rec = [w[0], w[1], w[2]];
    let mut out = format!("        raw={}", w.map(|x| format!("{x:08x}")).join(" "));
    let _ = write!(out, "\n        record {} i={:#x} gen={:#x}", kind_name(rec), w[1], w[2] & 0x3fff_ffff);
    if w[2] >> 30 == 0 {
        let _ = write!(out, " entry_frees={}", crate::descriptor::entry_frees(w[1]));
    }
    if let Some((start, count, step)) = crate::list::heap_roots::geometry()
        && slot >= start
        && slot < start + u64::from(count) * step
    {
        let _ = write!(out, " | this slot is heap index {}", (slot - start) / step);
    }
    if !enabled() {
        return out;
    }
    let evs = events(slot);
    if evs.is_empty() {
        out.push_str("\n        history: none (a plain memcpy by the title, or written before tracing)");
    }
    for e in &evs {
        let _ = write!(out, "\n        history: {}", event_line(e));
        if let What::Copy(src) = e.what {
            for s in events(src) {
                let _ = write!(out, "\n          src {src:#x}: {}", event_line(&s));
            }
        }
    }
    let at = heap_matches(rec, 6);
    let _ = write!(out, "\n        same record in heap at indexes {at:?}");
    out
}

#[cfg(test)]
#[path = "desc_trace_tests.rs"]
mod tests;
