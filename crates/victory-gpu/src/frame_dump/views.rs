//! `VICTORY_DUMP_VIEWS=<name-or-hash,...|all-named|top[:N]>`: the table entries a draw or dispatch's root tables
//! hold, as the stamp left them, for the programs asked for (a substring of the pipeline's label: a
//! hash, `CS_MaterialTiles`, `TL_PS_`; `all-named` = every labelled pipeline). One line per view slot:
//!
//! `table0+0x40 slot 2: len=<stamped> full=<resource/view bytes> room=<bytes left in the import> stride=<> dev=<addr> [SHORT] [CLAMPED] [LIKELY_NEIGHBOR(table_slots=<n>)]`
//!
//! `len` is what the shader's range check reads (`+12`), `full` what the title's view or resource says
//! (`SHORT`: len < full), `room` what `resource::device_room` leaves in the import holding the address
//! (`CLAMPED`: room < full, so `stamp_room` may have cut the length), and `LIKELY_NEIGHBOR(table_slots=<n>)`
//! marks slots at or past a fresh `table_fill::count_at` length without truncating the dump. Set against the static list of
//! `archdiff` `view_accesses` (`ARCHDIFF_VIEW_ACCESSES=1 ARCHDIFF_HASH=<hash>`: table param, slot offset, the
//! largest offset reached, `need`): a slot whose `len` is under that `need` reads zero (or drops stores).

use rustc_hash::FxHashMap;
use parking_lot::Mutex;
use std::fmt::Write as _;

use crate::descriptor::View;

/// A view slot's tag word (`stamp`).
pub(super) const VIEW_TAG: u32 = 0x4549_5676;
/// Slots of a root table looked at (`+0x2000`: the title's tables run to about `+0x1700`).
const SLOTS: u64 = 256;

fn spec() -> &'static Option<Vec<String>> {
    static SPEC: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    SPEC.get_or_init(|| {
        let v = std::env::var("VICTORY_DUMP_VIEWS").ok().filter(|v| !v.is_empty() && v != "0")?;
        let tokens: Vec<String> = v.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect();
        if super::views_top::want(&tokens).is_some() && std::env::var_os("VICTORY_GPU_TIMESTAMPS").is_none_or(|v| v == "0") {
            tracing::warn!("VICTORY_DUMP_VIEWS=top ranks the pipelines of the GPU time windows: set VICTORY_GPU_TIMESTAMPS=1, else no view is dumped");
        }
        Some(tokens)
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

/// The tokens of `VICTORY_DUMP_VIEWS` (`gpu_time` asks for `top`).
pub(super) fn spec_tokens() -> Option<&'static [String]> {
    spec().as_deref()
}

/// Whether the pipeline labelled `label` is one `VICTORY_DUMP_VIEWS` asks for.
pub(super) fn wanted(label: &str) -> bool {
    match spec() {
        None => false,
        Some(list) => list.iter().any(|t| match t.as_str() {
            "all-named" => true,
            _ if super::views_top::parse_token(t).is_some() => super::views_top::contains(label),
            t => label.contains(t),
        }),
    }
}

/// Use the same SRV/UAV union layout and first element as the stamp. Otherwise a
/// dump of a subview shows the resource's first words instead of the shader's.
fn buffer_window(base: u64, total: u64, unordered: bool, d: &[u32]) -> (Option<u64>, Option<u64>) {
    let (off, sz, _) = crate::list::stamp_view::buffer_view_window(unordered, d, total);
    (Some(base.wrapping_add(off)), Some(u64::from(sz)))
}

pub(crate) fn host_and_full(view: Option<View>) -> (Option<u64>, Option<u64>) {
    match view {
        Some(View::Constant(buf, size)) => (Some(buf), Some(u64::from(size))),
        Some(View::Placed(unordered, res, d)) => {
            let buf = u64::from(d[10]) | (u64::from(d[11]) << 32);
            let total = u64::from(crate::resource::ResourceDesc::from_words(res).buffer_byte_size());
            if res[0] == 1 && d[1] == 1 {
                buffer_window(buf, total, unordered, &d)
            } else {
                (Some(buf), Some(total))
            }
        }
        Some(View::Shader(_, d) | View::Unordered(_, _, d)) => {
            match (view.as_ref().and_then(|v| crate::descriptor::live::buffers_of(v)[0]), d) {
                (Some((p, sz)), Some(d)) if d[1] == 1 => {
                    buffer_window(p, sz, matches!(view, Some(View::Unordered(..))), &d)
                }
                (Some((p, sz)), _) => (Some(p), Some(sz)),
                (None, _) => (None, None),
            }
        }
        _ => (None, None),
    }
}

/// Separate the actual format from the stride in a stamped buffer word.
fn stride_and_code(word: u32) -> (u32, u32) {
    use victory_vulkan::pipeline::{TEXBUF_BIT, TYPED_FORMAT_HIGH_SHIFT, TYPED_FORMAT_LOW_SHIFT, TYPED_STRIDE_MASK};
    let kind = (word >> TYPED_FORMAT_HIGH_SHIFT) & 7;
    if kind == 0 || word & TEXBUF_BIT != 0 {
        return (word, 0);
    }
    (word & TYPED_STRIDE_MASK, (kind << 4) | (word >> TYPED_FORMAT_LOW_SHIFT))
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

/// Output caps of one dump (a dump with `VICTORY_DUMP_CB_WORDS=1100` reached 614 MB in b22d: 22k buffers
/// x 275 lines, mostly the same buffers under every table). `VICTORY_DUMP_CB_BUDGET_KIB` (4096) bounds the
/// words text, `VICTORY_DUMP_VIEWS_BUDGET_KIB` (16384) the whole `[VIEWS]` text; past a budget lines are
/// summaries and the counters say how much was left out.
#[derive(Default)]
pub(crate) struct Caps {
    cb_used: usize,
    views_used: usize,
    /// `(host address, words)` -> ordinal of the view block that printed them first.
    seen: FxHashMap<(u64, usize), u32>,
    pub cb_printed: u64,
    pub cb_same: u64,
    pub cb_over: u64,
    pub views_over: u64,
    blocks: u32,
}

/// What to do with one buffer's words.
#[derive(Debug, PartialEq)]
pub(crate) enum CbPlan {
    Print,
    Same(u32),
    Over,
}

fn budget(var: &str, default_kib: usize) -> usize {
    std::env::var(var).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default_kib) * 1024
}

impl Caps {
    /// Decides for `(host, n)` words given the current block ordinal; `Print` charges `cost` bytes.
    pub(crate) fn plan_cb(&mut self, host: u64, n: usize, cost: usize, cap: usize) -> CbPlan {
        if let Some(&k) = self.seen.get(&(host, n)) {
            self.cb_same += 1;
            return CbPlan::Same(k);
        }
        if self.cb_used + cost > cap {
            self.cb_over += 1;
            return CbPlan::Over;
        }
        self.cb_used += cost;
        self.cb_printed += 1;
        self.seen.insert((host, n), self.blocks);
        CbPlan::Print
    }
}

static CAPS: Mutex<Option<Caps>> = Mutex::new(None);

/// The `[VIEWS]` cost line of the dump (appended by `present`): blocks, memo, and what the caps left out.
pub(super) fn cost_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let g = CAPS.lock();
    let c = g.as_ref();
    format!(
        "dump views: described={} memo_hits={} cb_words printed={} same={} over_budget={} views_blocks_over_budget={}
",
        DESCRIBED.load(Relaxed),
        MEMO_HITS.load(Relaxed),
        c.map_or(0, |c| c.cb_printed),
        c.map_or(0, |c| c.cb_same),
        c.map_or(0, |c| c.cb_over),
        c.map_or(0, |c| c.views_over),
    )
}

/// Authoritative slot count for root table `base` when `count` is positive and `base` is aligned.
/// Returns `None` when `count` is absent, zero, or `base` is unaligned/invalid so callers never
/// truncate or label unreliable counts as definite.
fn authoritative_slots(base: u64, count: Option<u64>) -> Option<u64> {
    (base >= 0x10000 && base & 31 == 0).then_some(count).flatten().filter(|&n| n > 0)
}

/// Appends a non-definite neighbor marker when `slot` is at or beyond an authoritative table length.
fn append_neighbor_marker(line: &mut String, slot: u64, table_slots: Option<u64>) {
    if let Some(n) = table_slots
        && slot >= n
    {
        let _ = write!(line, " LIKELY_NEIGHBOR(table_slots={n})");
    }
}

/// The view slots of the root tables `r012` (`[r0, r1, r2]` host addresses), one line each.
pub(super) fn describe(label: &str, r012: [u64; 3]) -> String {
    let mut out = format!("    [VIEWS] {label}\n");
    for (t, &base) in r012.iter().enumerate().take(2) {
        if base < 0x10000 {
            continue;
        }
        let table_slots = authoritative_slots(base, crate::list::count_at(base));
        for i in 0..SLOTS {
            let at = base + i * 32;
            let Some(w) = super::preview::read_words(at, 8) else { break };
            if w[0] != VIEW_TAG {
                continue;
            }
            // An image view's word 6 is the shader's slot encoding, not a stride.
            if let Some(v) = crate::img_dump::image_view(at) {
                let mut line = format!("      table{t}+{:#x} slot {i}: {}", i * 32, v.describe());
                append_neighbor_marker(&mut line, i, table_slots);
                out.push_str(&line);
                out.push('\n');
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
            let (stride, code) = stride_and_code(w[6]);
            // archdiff rebuilds word 6 from "stride=", so keep the raw encoding there.
            let mut line = format!("      table{t}+{:#x} slot {i}: len={} stride={} dev={dev:#x}", i * 32, w[3], w[6]);
            if code != 0 {
                let _ = write!(line, " element_bytes={stride} code={code}");
            }
            if let Some(f) = full {
                let _ = write!(line, " full={f}");
            }
            if let Some(r) = room {
                let _ = write!(line, " room={r}");
            }
            if let Some(h) = host {
                let bytes = full.unwrap_or(u64::from(w[3]));
                // The pool is a reservation: only with tiles off can a chunk of it be VRAM.
                let pool = crate::devmem::pool::contains_range(h, bytes) && !crate::phys::vram_tiles::enabled();
                let tiled = crate::phys::vram_tiles::covers_view(h, dev, bytes);
                let shadow = crate::phys::vram_shadow::serves(h, bytes);
                let _ = write!(line, " host={h:#x} pool={pool} tiled={tiled} shadow={shadow}");
            }
            if full.is_some_and(|f| u64::from(w[3]) < f) {
                line.push_str(" SHORT");
            }
            if let (Some(f), Some(r)) = (full, room)
                && r < f
            {
                line.push_str(" CLAMPED");
            }
            append_neighbor_marker(&mut line, i, table_slots);
            out.push_str(&line);
            out.push('\n');
            if let (Some(h), Some(dir)) = (host, super::views_bin::dir()) {
                out.push_str(&super::views_bin::write(&dir, label, t, i, h, full, &[w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]));
            }
            if let (Some(h), Some(n)) = (host, cb_words()) {
                let n = n.min(full.map_or(n, |f| (f / 4) as usize)).min(2048);
                let plan = CAPS.lock().get_or_insert_with(Caps::default).plan_cb(h, n, n * 30, budget("VICTORY_DUMP_CB_BUDGET_KIB", 4096));
                match plan {
                    CbPlan::Print => out.push_str(&cb_line(h, full, n)),
                    CbPlan::Same(k) => {
                        let _ = writeln!(out, "        words: {n} words at {h:#x}, same as view block #{k}");
                    }
                    CbPlan::Over => {
                        let _ = writeln!(out, "        words: {n} words at {h:#x} left out (VICTORY_DUMP_CB_BUDGET_KIB reached)");
                    }
                }
            }
        }
    }
    out
}

type Memo = FxHashMap<(String, [u64; 3]), (u32, String)>;
static MEMO: Mutex<Option<Memo>> = Mutex::new(None);
/// `describe` runs made, and answered from the memo (the cost counters of a dump with views on).
pub(crate) static DESCRIBED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static MEMO_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A new dump starts: tables are read as they are now, so the answers of the last one are stale.
pub(super) fn begin_dump(frame: u64) {
    *MEMO.lock() = None;
    *CAPS.lock() = None;
    super::views_bin::begin_dump(frame);
    DESCRIBED.store(0, std::sync::atomic::Ordering::Relaxed);
    MEMO_HITS.store(0, std::sync::atomic::Ordering::Relaxed);
    crate::desc_trace::begin_dump();
}

/// [`describe`], once per `(label, tables)` per dump: dispatches that share tables (most of a
/// frame's) read and format the same 256 slots each, which was a third of the submit thread's
/// samples in b17.
fn describe_memo(label: &str, r012: [u64; 3]) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let key = (label.to_owned(), r012);
    if let Some((k, _)) = MEMO.lock().as_ref().and_then(|m| m.get(&key)) {
        MEMO_HITS.fetch_add(1, Relaxed);
        return format!("    [VIEWS] {label}: same views as block #{k}\n");
    }
    DESCRIBED.fetch_add(1, Relaxed);
    let k = {
        let mut g = CAPS.lock();
        let c = g.get_or_insert_with(Caps::default);
        c.blocks += 1;
        c.blocks
    };
    let mut text = describe(label, r012);
    let cap = budget("VICTORY_DUMP_VIEWS_BUDGET_KIB", 16384);
    {
        let mut g = CAPS.lock();
        let c = g.get_or_insert_with(Caps::default);
        if c.views_used + text.len() > cap {
            c.views_over += 1;
            text = format!("    [VIEWS] {label}: left out (VICTORY_DUMP_VIEWS_BUDGET_KIB reached)\n");
        } else {
            c.views_used += text.len();
            if let Some(nl) = text.find('\n') {
                text.insert_str(nl, &format!(" (block #{k})"));
            }
        }
    }
    MEMO.lock().get_or_insert_with(FxHashMap::default).insert(key, (k, text.clone()));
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
    fn typed_subviews_use_their_own_first_element_and_count() {
        let srv = [36, 1, 0, 0, 7, 0, 1025, 0, 0, 0];
        let uav = [36, 1, 7, 0, 1025, 0, 0, 0, 0, 0];
        for (unordered, d) in [(false, srv), (true, uav)] {
            assert_eq!(buffer_window(0x10000, 8192, unordered, &d), (Some(0x1001c), Some(4100)));
        }
        assert_eq!(stride_and_code(0x5300_0004), (4, 53));
        assert_eq!(stride_and_code(64), (64, 0));
        assert_eq!(stride_and_code(0x0c00_0007), (0x0c00_0007, 0));
    }

    #[test]
    fn the_cb_words_are_printed_once_per_buffer_and_stop_at_the_budget() {
        let mut c = Caps::default();
        c.blocks = 1;
        assert_eq!(c.plan_cb(0x1000, 100, 3000, 7000), CbPlan::Print);
        c.blocks = 2;
        assert_eq!(c.plan_cb(0x1000, 100, 3000, 7000), CbPlan::Same(1));
        assert_eq!(c.plan_cb(0x2000, 100, 3000, 7000), CbPlan::Print);
        assert_eq!(c.plan_cb(0x3000, 100, 3000, 7000), CbPlan::Over);
        assert_eq!((c.cb_printed, c.cb_same, c.cb_over), (2, 1, 1));
        // 22k buffers x 275 lines would be 590 MB; the default 4 MiB budget admits 4 MiB / (n*30).
        let mut big = Caps::default();
        let mut text = 0usize;
        for i in 0..22_000u64 {
            if big.plan_cb(0x10000 + i * 0x1000, 1100, 1100 * 30, 4 << 20) == CbPlan::Print {
                text += 1100 * 30;
            }
        }
        assert!(text <= 4 << 20, "{text}");
    }

    #[test]
    fn untagged_and_unreadable_tables_give_only_the_header() {
        let text = describe("compute:CS_X", [0, 0x8, 0]);
        assert_eq!(text, "    [VIEWS] compute:CS_X\n");
    }

    #[test]
    fn authoritative_slots_and_neighbor_marker_respect_reliability() {
        assert_eq!(authoritative_slots(0x10000, Some(3)), Some(3));
        assert_eq!(authoritative_slots(0x10000, Some(0)), None);
        assert_eq!(authoritative_slots(0x10000, None), None);
        assert_eq!(authoritative_slots(0x10004, Some(3)), None);
        assert_eq!(authoritative_slots(0x8000, Some(3)), None);

        let mut buf_in = "      table0+0x20 slot 1: len=64 stride=4 dev=0x1 full=64".to_owned();
        append_neighbor_marker(&mut buf_in, 1, Some(2));
        assert_eq!(buf_in, "      table0+0x20 slot 1: len=64 stride=4 dev=0x1 full=64");

        let mut buf_out = "      table0+0x40 slot 2: len=64 stride=4 dev=0x1 full=64".to_owned();
        append_neighbor_marker(&mut buf_out, 2, Some(2));
        assert_eq!(
            buf_out,
            "      table0+0x40 slot 2: len=64 stride=4 dev=0x1 full=64 LIKELY_NEIGHBOR(table_slots=2)"
        );
        assert!(!buf_out.contains("IMAGE"));

        let mut img_out = "      table0+0x40 slot 2: IMAGE srv key=0x11 dim=3".to_owned();
        append_neighbor_marker(&mut img_out, 2, Some(2));
        assert_eq!(
            img_out,
            "      table0+0x40 slot 2: IMAGE srv key=0x11 dim=3 LIKELY_NEIGHBOR(table_slots=2)"
        );
        let key_at = img_out.find("key=0x").unwrap() + 6;
        assert_eq!(img_out[key_at..].split(' ').next(), Some("11"));

        let mut unreliable = "      table0+0x40 slot 2: len=64 stride=4 dev=0x1 full=64".to_owned();
        append_neighbor_marker(&mut unreliable, 2, None);
        assert!(!unreliable.contains("LIKELY_NEIGHBOR"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn describe_marks_likely_neighbors_without_truncating_and_ignores_unreliable_counts() {
        struct Guard {
            page: u64,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                crate::resource::NO_IMPORT_TEST.with(|n| n.set(false));
                // SAFETY: the mapping covers all slots that describe scans.
                unsafe {
                    libc::munmap(self.page as *mut libc::c_void, (SLOTS * 32) as usize);
                }
            }
        }

        let _serial = crate::test_serial::lock();
        crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
        let addr = 0x7c_0002_0000u64;
        // SAFETY: fresh fixed mapping disjoint from other test pages, unmapped on Drop.
        let p = unsafe {
            libc::mmap(
                addr as *mut libc::c_void,
                (SLOTS * 32) as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(p as u64, addr);
        let _guard = Guard { page: addr };

        for i in 0..5u64 {
            crate::descriptor::test_record(addr + i * 32, View::Constant(0x7c_0000_8000 + i * 0x100, 0x40));
            crate::list::restamp_slot(addr + i * 32, None);
        }

        let layout_two = [0u16, 0, 0, 0, 2];
        crate::list::table_fill_note(0, layout_two.as_ptr() as u64, addr);
        assert_eq!(crate::list::count_at(addr), Some(2));
        assert_eq!(crate::list::count_at(addr + 4), None);

        let marked = describe("compute:CS_X", [addr, 0, 0]);
        let lines: Vec<&str> = marked.lines().skip(1).collect();
        assert_eq!(lines.len(), 5, "{marked}");
        for (i, line) in lines.iter().enumerate() {
            let stride = crate::list::stamp_view::cbv_stride();
            assert!(line.contains(&format!("slot {i}: len=64 stride={stride} ")), "{line}");
            assert!(line.contains("full=64"), "{line}");
            if i < 2 {
                assert!(!line.contains("LIKELY_NEIGHBOR"), "{line}");
            } else {
                assert!(line.ends_with(" LIKELY_NEIGHBOR(table_slots=2)"), "{line}");
            }
        }

        // Unreliable zero count must neither truncate nor mark as neighbor.
        let layout_zero = [0u16, 0, 0, 0, 0];
        crate::list::table_fill_note(0, layout_zero.as_ptr() as u64, addr);
        let zero = describe("compute:CS_X", [addr, 0, 0]);
        let zero_lines: Vec<&str> = zero.lines().skip(1).collect();
        assert_eq!(zero_lines.len(), 5, "{zero}");
        assert!(!zero.contains("LIKELY_NEIGHBOR"), "{zero}");

        // Stale count (> FRESH frames) must neither truncate nor mark as neighbor.
        crate::list::table_fill_note(0, layout_two.as_ptr() as u64, addr);
        for _ in 0..5 {
            crate::frame::test_advance();
        }
        assert_eq!(crate::list::count_at(addr), None);
        let stale = describe("compute:CS_X", [addr, 0, 0]);
        let stale_lines: Vec<&str> = stale.lines().skip(1).collect();
        assert_eq!(stale_lines.len(), 5, "{stale}");
        assert!(!stale.contains("LIKELY_NEIGHBOR"), "{stale}");
    }
}
