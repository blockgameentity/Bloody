//! `VICTORY_DUMP_VIEWS=<name-or-hash,...|all-named>`: the table entries a draw or dispatch's root tables
//! hold, as the stamp left them, for the programs asked for (a substring of the pipeline's label: a
//! hash, `CS_MaterialTiles`, `TL_PS_`; `all-named` = every labelled pipeline). One line per view slot:
//!
//! `table0+0x40 slot 2: len=<stamped> full=<resource/view bytes> room=<bytes left in the import> stride=<> dev=<addr> SHORT|CLAMPED`
//!
//! `len` is what the shader's range check reads (`+12`), `full` what the title's view or resource says
//! (`SHORT`: len < full), `room` what `resource::device_room` leaves in the import holding the address
//! (`CLAMPED`: room < full, so `stamp_room` may have cut the length). Set against the static list of
//! `archdiff` `view_accesses` (`ARCHDIFF_VIEW_ACCESSES=1 ARCHDIFF_HASH=<hash>`: table param, slot offset, the
//! largest offset reached, `need`): a slot whose `len` is under that `need` reads zero (or drops stores).

use rustc_hash::FxHashMap;
use parking_lot::Mutex;
use std::fmt::Write as _;

use crate::descriptor::View;

/// A view slot's tag word (`stamp`).
const VIEW_TAG: u32 = 0x4549_5676;
/// Slots of a root table looked at (`+0x2000`: the title's tables run to about `+0x1700`).
const SLOTS: u64 = 256;

fn spec() -> &'static Option<Vec<String>> {
    static SPEC: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    SPEC.get_or_init(|| {
        let v = std::env::var("VICTORY_DUMP_VIEWS").ok().filter(|v| !v.is_empty() && v != "0")?;
        Some(v.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect())
    })
}

/// `VICTORY_DUMP_VIEWS_RAW=<slot,...|all>`: slots whose raw words, record, write history (create / copy
/// source / stamp route) and heap twins are printed under their `[VIEWS]` line (`desc_trace`).
fn raw_wanted(slot: u64) -> bool {
    static RAW: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = RAW.get_or_init(|| {
        std::env::var("VICTORY_DUMP_VIEWS_RAW").map(|v| v.split(',').map(|s| s.trim().to_owned()).collect()).unwrap_or_default()
    });
    list.iter().any(|s| s == "all" || s.parse::<u64>().is_ok_and(|n| n == slot))
}

/// Whether the pipeline labelled `label` is one `VICTORY_DUMP_VIEWS` asks for.
pub(super) fn wanted(label: &str) -> bool {
    match spec() {
        None => false,
        Some(list) => list.iter().any(|t| t == "all-named" || label.contains(t.as_str())),
    }
}

/// `(title address of the view's first byte, the view's / resource's full bytes)`.
fn host_and_full(view: Option<View>) -> (Option<u64>, Option<u64>) {
    match view {
        Some(View::Constant(buf, size)) => (Some(buf), Some(u64::from(size))),
        Some(View::Placed(_, res, d)) => {
            let buf = u64::from(d[10]) | (u64::from(d[11]) << 32);
            let total = u64::from(crate::resource::ResourceDesc::from_words(res).buffer_byte_size());
            if res[0] == 1 && d[1] == 1 {
                let (off, sz, _) = crate::list::stamp_view::buffer_view_window(false, &d, total);
                (Some(buf.wrapping_add(off)), Some(u64::from(sz)))
            } else {
                (Some(buf), Some(total))
            }
        }
        Some(View::Shader(res, _)) | Some(View::Unordered(res, _, _)) => {
            match crate::resource::buffer_bytes(res as crate::object::This) {
                Some((p, sz)) => (Some(p as u64), Some(sz)),
                None => (None, None),
            }
        }
        _ => (None, None),
    }
}

/// `VICTORY_DUMP_CB_WORDS=<n>`: under each non-image view line of a `VICTORY_DUMP_VIEWS` program, the first
/// `n` words of the buffer (as hex and f32), so a constant buffer's values (a sun illuminance, a
/// pre-exposure scale) are in the frame dump without a second run for `VICTORY_DUMP_BUFFER`.
fn cb_words() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_DUMP_CB_WORDS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0))
}

/// The words line of [`cb_words`] for the buffer at title address `host` (`full` bytes), `n` words at most.
fn cb_line(host: u64, full: Option<u64>, n: usize) -> String {
    let n = n.min(full.map_or(n, |f| (f / 4) as usize)).min(2048);
    let Some(w) = super::preview::read_words(host, n) else { return "        words: unreadable\n".to_owned() };
    let mut out = String::new();
    for (k, chunk) in w.chunks(4).enumerate() {
        let _ = write!(out, "        +{:#05x}:", k * 16);
        for &x in chunk {
            let _ = write!(out, " {x:08x}({:.6e})", f32::from_bits(x));
        }
        out.push('\n');
    }
    out
}

/// The view slots of the root tables `r012` (`[r0, r1, r2]` host addresses), one line each.
pub(super) fn describe(label: &str, r012: [u64; 3]) -> String {
    let mut out = format!("    [VIEWS] {label}\n");
    for (t, &base) in r012.iter().enumerate().take(2) {
        if base < 0x10000 {
            continue;
        }
        for i in 0..SLOTS {
            let at = base + i * 32;
            let Some(w) = super::preview::read_words(at, 8) else { break };
            if w[0] != VIEW_TAG {
                continue;
            }
            // An image view's word 6 is the shader's slot encoding, not a stride.
            if let Some(v) = crate::img_dump::image_view(at) {
                let _ = writeln!(out, "      table{t}+{:#x} slot {i}: {}", i * 32, v.describe());
                if raw_wanted(i) {
                    let _ = writeln!(out, "{}", crate::desc_trace::describe(at));
                }
                continue;
            }
            if raw_wanted(i) {
                let _ = writeln!(out, "      table{t}+{:#x} slot {i} (not an image view):\n{}", i * 32, crate::desc_trace::describe(at));
            }
            let (host, full) = host_and_full(crate::descriptor::view(at));
            let dev = u64::from(w[4]) | (u64::from(w[5]) << 32);
            let room = host.and_then(crate::resource::device_room);
            let mut line = format!("      table{t}+{:#x} slot {i}: len={} stride={} dev={dev:#x}", i * 32, w[3], w[6]);
            if let Some(f) = full {
                let _ = write!(line, " full={f}");
            }
            if let Some(r) = room {
                let _ = write!(line, " room={r}");
            }
            if full.is_some_and(|f| u64::from(w[3]) < f) {
                line.push_str(" SHORT");
            }
            if let (Some(f), Some(r)) = (full, room)
                && r < f
            {
                line.push_str(" CLAMPED");
            }
            out.push_str(&line);
            out.push('\n');
            if let (Some(h), Some(n)) = (host, cb_words()) {
                out.push_str(&cb_line(h, full, n));
            }
        }
    }
    out
}

type Memo = FxHashMap<(String, [u64; 3]), String>;
static MEMO: Mutex<Option<Memo>> = Mutex::new(None);
/// `describe` runs made, and answered from the memo (the cost counters of a dump with views on).
pub(crate) static DESCRIBED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static MEMO_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A new dump starts: tables are read as they are now, so the answers of the last one are stale.
pub(super) fn begin_dump() {
    *MEMO.lock() = None;
    crate::desc_trace::begin_dump();
}

/// [`describe`], once per `(label, tables)` per dump: dispatches that share tables (most of a
/// frame's) read and format the same 256 slots each, which was a third of the submit thread's
/// samples in b17.
fn describe_memo(label: &str, r012: [u64; 3]) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let key = (label.to_owned(), r012);
    if let Some(hit) = MEMO.lock().as_ref().and_then(|m| m.get(&key)) {
        MEMO_HITS.fetch_add(1, Relaxed);
        return hit.clone();
    }
    DESCRIBED.fetch_add(1, Relaxed);
    let text = describe(label, r012);
    MEMO.lock().get_or_insert_with(FxHashMap::default).insert(key, text.clone());
    text
}

/// Views of a draw or dispatch at parameter-ring offset `off`, when its label is asked for.
pub(super) fn for_param(label: &str, off: Option<u64>, tables: &FxHashMap<u64, [u64; 3]>) -> String {
    if !wanted(label) {
        return String::new();
    }
    match off.and_then(|o| tables.get(&o)) {
        Some(&r012) => describe_memo(label, r012),
        None => format!("    [VIEWS] {label}: no root tables recorded for param {off:?}\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untagged_and_unreadable_tables_give_only_the_header() {
        let text = describe("compute:CS_X", [0, 0x8, 0]);
        assert_eq!(text, "    [VIEWS] compute:CS_X\n");
    }
}
