//! `vram_shadow.audit.*`: what every view of a *named* kernel was stamped with, against the shadow table and the import table.
//!
//! `placement-kernel|` lines say a view is `shadow` from the shadow table (`serves`); nothing read the table slot the dispatch
//! was stamped with. Twice a kernel stayed at host (PCIe) speed for a whole load while its shadows were `created` and never
//! went home (`fa264909` in w224, the hair solver in w226, 3.3 ms/bind against 0.12 in w227 with the same events). This is the
//! per-dispatch proof of which case a load is in, for every kernel `VICTORY_PLACEMENT_KERNELS` names (hash prefixes or
//! `name:<text>`, e.g. `name:smh_sim`): `list/roots/scratch_audit.rs` reads each root-table slot of the dispatch at flush and
//! calls [`view`]; one line is logged each time a view's class changes (`shadow-audit|...`), counters are per class.
//!
//! | class | meaning |
//! |---|---|
//! | `served` | a live shadow holds the whole view and the slot has its device address |
//! | `tile` | no shadow over the view, stamped inside the sparse tile window (VRAM) |
//! | `host` | no shadow over the view, stamped with anything else (a host import: PCIe) |
//! | `partial` | a shadow holds some of the view's bytes, not all (the view is longer than the range) |
//! | `creating` | the shadow is published but not live yet (creation still running) |
//! | `host_table` | a live shadow holds the view, the slot does not have its address **and the import table no longer answers it** (a host import overwrote the window) |
//! | `outranked` | the import table's window is whole but `device_address_for` answers another address (a tile or mirror ranks before the import table) |
//! | `host_stale` | the table answers the shadow and the slot holds something else (a cache or a copied slot) |
//! | `cut` | the slot has the shadow's address but the window is cut inside the view (served, short) |
//!
//! Only views of 4 KiB and more are audited by default (a constants view is never a shadow).
//!
//! With `VICTORY_SHADOW_AUDIT_ALL=1` (off by default; off costs one relaxed load per hook):
//! - both caps are lifted: `len < 4096` views are audited here, and `list/roots/scratch_audit.rs` also scans
//!   deep table slots (`slot >= 64`) explicitly named by the bound compute program's `UsedResource` table;
//! - each named kernel logs up to 64 distinct `(root, slot, host, len)` views as `shadow-audit-all|...` with `root`, `slot`,
//!   `view`, `class` (`host` / `shadow` / `tile`), `written` (an unordered-access view), `refusal` rule, `addrs_this_frame`, and
//!   `cpu_read` (`steady::READ_BACK` or `CS_BatchReadback`), then counts further views; 8 class changes a view are logged;
//! - later dispatches, draws, and indirect calls in the same frame that read a *written* view (or write it from a CPU readback
//!   kernel) are logged as `shadow-audit-consumer|...`, each consumer once per run and `(kernel, root, slot)`, at most 32;
//! - frame rollovers emit `shadow-audit-frame|...` summaries (the first 16 audited frames, then one in 64).
//!
//! A run writes at most 2,048 view, 2,048 consumer and 1,024 summary lines (`shadow-audit-capped|` says when one kind is spent);
//! after that only the `vram_shadow.audit.all_*` counters go on.
//!
//! `audit/refusal.rs`: why a view has no shadow; `audit/state.rs`: what is remembered; `audit/consumers.rs`: the reader hooks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::resource::window_check::{Window, window_state};

use super::plan::Cover;

mod consumers;
mod refusal;
mod state;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_state;

pub(crate) use consumers::{note_graphics_bind, on_dispatch, on_draw, on_indirect};
use state::{AUDIT_ALL_LOG_LIMIT, LogDecision, Rec, VIEW_LINES};

/// Test hook: 0 = env decides, 1 = on, 2 = off.
#[cfg(test)]
pub(crate) static AUDIT_ALL_FORCE: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_SHADOW_AUDIT_ALL=1` (off by default): single `Relaxed` atomic load on the hot path.
#[inline]
pub(crate) fn all_enabled() -> bool {
    #[cfg(test)]
    match AUDIT_ALL_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_SHADOW_AUDIT_ALL").is_some_and(|v| v == "1");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Whether consumer hooks should inspect dispatches, draws, or indirect calls.
#[inline]
pub(crate) fn consumers_active() -> bool {
    all_enabled() && HAS_WATCHED.load(Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Served,
    Tile,
    Host,
    Partial,
    Creating,
    HostTable,
    Outranked,
    HostStale,
    /// Stamped with the shadow's address, but the import table's window is cut (a neighbour's import over an edge page):
    /// the view's room ends short of its length and the bytes past it read the host or nothing.
    Cut,
}

const CLASSES: [(Class, &str); 9] = [
    (Class::Served, "served"),
    (Class::Tile, "tile"),
    (Class::Host, "host"),
    (Class::Partial, "partial"),
    (Class::Creating, "creating"),
    (Class::HostTable, "host_table"),
    (Class::Outranked, "outranked"),
    (Class::HostStale, "host_stale"),
    (Class::Cut, "cut"),
];

/// Coarse placement class requested by `VICTORY_SHADOW_AUDIT_ALL=1`: `shadow`, `tile`, or `host`.
pub(crate) fn class_kind(class: Class) -> &'static str {
    match class {
        Class::Served | Class::Cut => "shadow",
        Class::Tile => "tile",
        Class::Host | Class::Partial | Class::Creating | Class::HostTable | Class::Outranked | Class::HostStale => "host",
    }
}

/// Whether `hash`/`label` marks a CPU readback kernel (`steady::READ_BACK` or `CS_BatchReadback`).
pub(crate) fn is_cpu_read_kernel(hash: &str, label: &str) -> bool {
    super::steady::reads_back(hash) || label.contains("CS_BatchReadback")
}

/// How a view lies against the shadow table at the moment of the audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Where {
    /// No shadow byte in the view.
    Outside,
    /// A live shadow holds every byte; `expected` is the device address of the view's first byte in it.
    Inside { expected: u64 },
    /// A shadow holds some of the bytes.
    Partial,
    /// The covering shadow is published and not live yet.
    Creating,
}

/// The pure decision. `table`: `device_address_for(host, len)`; `window_cut`: the import table does not map every byte of the
/// view into the shadow buffer at the shadow's own offset; `stamped_in_tiles`: the slot's address is in the tile window.
pub(crate) fn classify(stamped: u64, at: Where, table: u64, window_cut: bool, stamped_in_tiles: bool) -> Class {
    match at {
        Where::Outside if stamped_in_tiles => Class::Tile,
        Where::Outside => Class::Host,
        Where::Partial => Class::Partial,
        Where::Creating => Class::Creating,
        Where::Inside { expected } if stamped == expected && window_cut => Class::Cut,
        Where::Inside { expected } if stamped == expected => Class::Served,
        Where::Inside { expected } if table == expected => Class::HostStale,
        Where::Inside { .. } if !window_cut => Class::Outranked,
        Where::Inside { .. } => Class::HostTable,
    }
}

static C_AUDITED: AtomicU64 = AtomicU64::new(0);
static C_CHANGES: AtomicU64 = AtomicU64::new(0);
static BY_CLASS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static C_ALL_VIEWS: AtomicU64 = AtomicU64::new(0);
static C_ALL_LOGGED: AtomicU64 = AtomicU64::new(0);
static C_ALL_SUPPRESSED: AtomicU64 = AtomicU64::new(0);
/// Watched views a consumer was seen for (each once a frame).
static C_ALL_CONSUMERS: AtomicU64 = AtomicU64::new(0);
static C_ALL_CPU_READ: AtomicU64 = AtomicU64::new(0);
/// Class changes past the per-view cap.
static C_ALL_CHANGES_CAPPED: AtomicU64 = AtomicU64::new(0);
/// Watched views replaced before their frame ended.
static C_ALL_EVICTED: AtomicU64 = AtomicU64::new(0);
/// Calls that came with a frame already left.
static C_ALL_LATE: AtomicU64 = AtomicU64::new(0);
static HAS_WATCHED: AtomicBool = AtomicBool::new(false);

fn slot(c: Class) -> usize {
    CLASSES.iter().position(|&(k, _)| k == c).unwrap_or(0)
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.audit.audited".into(), C_AUDITED.load(Relaxed)));
    out.push(("vram_shadow.audit.changes".into(), C_CHANGES.load(Relaxed)));
    for (i, &(_, name)) in CLASSES.iter().enumerate() {
        out.push((format!("vram_shadow.audit.{name}"), BY_CLASS[i].load(Relaxed)));
    }
    if all_enabled() {
        out.push(("vram_shadow.audit.all_views".into(), C_ALL_VIEWS.load(Relaxed)));
        out.push(("vram_shadow.audit.all_logged".into(), C_ALL_LOGGED.load(Relaxed)));
        out.push(("vram_shadow.audit.all_suppressed".into(), C_ALL_SUPPRESSED.load(Relaxed)));
        out.push(("vram_shadow.audit.all_consumers".into(), C_ALL_CONSUMERS.load(Relaxed)));
        out.push(("vram_shadow.audit.all_cpu_read".into(), C_ALL_CPU_READ.load(Relaxed)));
        out.push(("vram_shadow.audit.all_changes_capped".into(), C_ALL_CHANGES_CAPPED.load(Relaxed)));
        out.push(("vram_shadow.audit.all_evicted".into(), C_ALL_EVICTED.load(Relaxed)));
        out.push(("vram_shadow.audit.all_late".into(), C_ALL_LATE.load(Relaxed)));
        out.push(("vram_shadow.audit.all_view_lines_dropped".into(), VIEW_LINES.dropped()));
        out.push(("vram_shadow.audit.all_consumer_lines_dropped".into(), state::CONSUMER_LINES.dropped()));
        out.push(("vram_shadow.audit.all_summary_lines_dropped".into(), state::SUMMARY_LINES.dropped()));
    }
}

/// `(kernel hash, host, len)` of a view -> its last class and how many times it was seen (`=0` path).
static SAID: LazyLock<Mutex<HashMap<(String, u64, u64), (Class, u64)>>> = LazyLock::new(Default::default);
/// Nested `hash -> (host, len) -> (class, count)` so hits borrow `&str` with zero allocation.
static SAID_FAST: LazyLock<Mutex<(usize, FxHashMap<String, FxHashMap<(u64, u64), (Class, u64)>>)>> =
    LazyLock::new(Default::default);

/// Cached deep table slots (`slot >= 64`) named by each named compute shader hash.
static PROGRAM_DEEP_SLOTS: LazyLock<Mutex<FxHashMap<String, Arc<[(usize, u64)]>>>> = LazyLock::new(Default::default);

/// Pure extractor: sorted, deduplicated `(root, slot)` pairs with `slot >= 64` from a program's `UsedResource` table.
pub(crate) fn deep_slots_from_used(used: &[victory_shader::native::UsedResource]) -> Vec<(usize, u64)> {
    use victory_shader::native::{ResourceType, RootType};
    let mut out: Vec<(usize, u64)> = used
        .iter()
        .filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler)
        .map(|u| (usize::from(u.slot), u64::from(u.table_offset_dwords / 8)))
        .filter(|&(_, s)| s >= 64)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Parses a compute container's native `UsedResource` table for deep descriptor slots (`>= 64`) and heap use.
pub(crate) fn deep_slots_of(container: &[u8]) -> (Vec<(usize, u64)>, bool) {
    use victory_shader::native::{HwStage, RootType, native_programs};
    let Ok(c) = victory_shader::Container::parse(container) else {
        return (Vec::new(), false);
    };
    let Some(part) = c.part(victory_shader::FourCC::DXIL) else {
        return (Vec::new(), false);
    };
    let Ok(programs) = native_programs(part.data) else {
        return (Vec::new(), false);
    };
    let Some(p) = programs.iter().find(|p| p.stage == HwStage::Cs) else {
        return (Vec::new(), false);
    };
    let has_heap = p.used.iter().any(|u| u.root == RootType::ResourceHeap)
        || p.layout.iter().any(|l| l.root == RootType::ResourceHeap);
    (deep_slots_from_used(&p.used), has_heap)
}

/// Records the deep table slots named by a named compute shader when `VICTORY_SHADOW_AUDIT_ALL=1`.
pub(crate) fn note_compute_shader(hash: &str, container: &[u8]) {
    if !all_enabled() {
        return;
    }
    if PROGRAM_DEEP_SLOTS.lock().contains_key(hash) {
        return;
    }
    if !crate::placement_kernels::matches_compute(hash) {
        return;
    }
    let (deep, has_heap) = deep_slots_of(container);
    let label = victory_shaders::names::label(hash);
    let arc: Arc<[(usize, u64)]> = Arc::from(deep.as_slice());
    let inserted = {
        let mut map = PROGRAM_DEEP_SLOTS.lock();
        map.insert(hash.to_owned(), arc).is_none()
    };
    if inserted && (!deep.is_empty() || has_heap) {
        let listed: Vec<String> = deep.iter().map(|(r, s)| format!("{r}:{s}")).collect();
        tracing::info!(
            "shadow-audit-slots|{label}|deep_slots=[{}]|has_heap={has_heap}",
            listed.join(",")
        );
    }
}

/// Returns the sorted, deduplicated deep slots (`>= 64`) named by `hash` for descriptor table `root`.
pub(crate) fn deep_slots_for_root(hash: &str, root: usize) -> Vec<u64> {
    let slots = PROGRAM_DEEP_SLOTS.lock().get(hash).cloned();
    let Some(slots) = slots else { return Vec::new() };
    slots.iter().filter(|&&(r, _)| r == root).map(|&(_, s)| s).collect()
}

#[cfg(test)]
pub(crate) fn test_set_deep_slots(hash: &str, slots: Vec<(usize, u64)>) {
    PROGRAM_DEEP_SLOTS.lock().insert(hash.to_owned(), Arc::from(slots));
}

#[cfg(test)]
pub(crate) fn test_clear_deep_slots(hash: &str) {
    PROGRAM_DEEP_SLOTS.lock().remove(hash);
}

/// Where `[host, host + len)` lies against the shadow table, with the shadow's buffer for the window check.
fn locate(host: u64, len: u64) -> (Where, Option<(u64, u64)>, u128) {
    let (cover, hit) = super::PUBLISHED.load().cover(host, len);
    let Some((plan, id)) = hit else { return (Where::Outside, None, 0) };
    match cover {
        Cover::Outside => (Where::Outside, None, 0),
        Cover::Straddles => (Where::Partial, None, 0),
        Cover::Inside => match super::shadow(id) {
            Some(sh) if sh.life.is_live() => {
                let expected = sh.buf.first() + (host - plan.start);
                (Where::Inside { expected }, Some((sh.buf.buffer, expected)), sh.born.elapsed().as_millis())
            }
            _ => (Where::Creating, None, 0),
        },
    }
}

/// Pure overlap test for two byte ranges `[a, a + al)` and `[b, b + bl)`.
#[inline]
pub(crate) fn ranges_overlap(a: u64, al: u64, b: u64, bl: u64) -> bool {
    al != 0 && bl != 0 && a < b.saturating_add(bl) && b < a.saturating_add(al)
}

#[allow(clippy::too_many_arguments)]
fn view_all(label: &str, list: usize, root: usize, slot_no: u64, host: u64, len: u64, stamped: u64, written: bool) {
    if len == 0 {
        return;
    }
    let (at, window, age_ms) = locate(host, len);
    let table = crate::resource::device_address_for(host, len);
    let state = window.and_then(|(buffer, first)| window_state(host, len, buffer, first));
    let cut = matches!(state, Some(Window::Displaced { .. }));
    let class = classify(stamped, at, table, cut, crate::phys::vram_tiles::is_window_bda(stamped));
    C_AUDITED.fetch_add(1, Relaxed);
    BY_CLASS[slot(class)].fetch_add(1, Relaxed);
    C_ALL_VIEWS.fetch_add(1, Relaxed);
    let hash_str = label.split('(').next().unwrap_or(label);
    let frame = crate::frame::current();
    let cpu_read = is_cpu_read_kernel(hash_str, label)
        || super::steady::status(host, len).is_some_and(|(_, rb)| rb);
    let rec = Rec { root, slot: slot_no, host, len, class, written, cpu_read };
    let (decision, summaries) = state::ALL_STATE.lock().record_view(frame, hash_str, label, rec);
    state::emit_summaries(summaries);
    match decision {
        LogDecision::Repeat | LogDecision::Late => {}
        LogDecision::ChangeCapped => {
            C_CHANGES.fetch_add(1, Relaxed);
            C_ALL_CHANGES_CAPPED.fetch_add(1, Relaxed);
        }
        LogDecision::Suppress { first_bound, suppressed_views, suppressed_hits } => {
            C_ALL_SUPPRESSED.fetch_add(1, Relaxed);
            if first_bound && VIEW_LINES.take() {
                tracing::info!(
                    "shadow-audit-bound|{label}|frame={frame}|cap={AUDIT_ALL_LOG_LIMIT}|suppressed_views={suppressed_views}|suppressed_hits={suppressed_hits}"
                );
            }
        }
        LogDecision::Log { addrs_this_frame, changed } => {
            C_CHANGES.fetch_add(1, Relaxed);
            if !VIEW_LINES.take() {
                return;
            }
            C_ALL_LOGGED.fetch_add(1, Relaxed);
            let expected = match at {
                Where::Inside { expected } => format!("{expected:#x}"),
                _ => "-".into(),
            };
            let kind = class_kind(class);
            let refusal = refusal::refusal_rule(hash_str, host, len, at, class);
            tracing::info!(
                "shadow-audit-all|{label}|frame={frame}|list={list:#x}|root={root}|slot={slot_no}|view={host:#x}+{len}|stamped={stamped:#x}|expected={expected}|table={table:#x}|class={kind}|detail={class:?}|written={written}|changed={changed}|refusal={refusal}|addrs_this_frame={addrs_this_frame}|cpu_read={cpu_read}|window={state:?}|room={:?}|shadow_age_ms={age_ms}",
                crate::resource::device_room(host),
            );
        }
    }
}

/// One view of a dispatch of the named kernel `label` (`hash(name)`): slot `slot` of root `root` of `list` holds `stamped`.
/// `written`: it is an unordered-access view.
#[allow(clippy::too_many_arguments)]
pub(crate) fn view(label: &str, list: usize, root: usize, slot_no: u64, host: u64, len: u64, stamped: u64, written: bool) {
    if all_enabled() {
        view_all(label, list, root, slot_no, host, len, stamped, written);
        return;
    }
    if len < 4096 {
        return;
    }
    let (at, window, age_ms) = locate(host, len);
    let table = crate::resource::device_address_for(host, len);
    let state = window.and_then(|(buffer, first)| window_state(host, len, buffer, first));
    let cut = matches!(state, Some(Window::Displaced { .. }));
    let class = classify(stamped, at, table, cut, crate::phys::vram_tiles::is_window_bda(stamped));
    C_AUDITED.fetch_add(1, Relaxed);
    BY_CLASS[slot(class)].fetch_add(1, Relaxed);
    let hash_str = label.split('(').next().unwrap_or(label);
    if crate::placement_kernels::audit_label_cache_on() {
        let mut said = SAID_FAST.lock();
        let (count, map) = &mut *said;
        if *count > 4096 {
            map.clear();
            *count = 0;
        }
        let inner = match map.get_mut(hash_str) {
            Some(m) => m,
            None => map.entry(hash_str.to_owned()).or_default(),
        };
        let mut inserted = false;
        let e = inner.entry((host, len)).or_insert_with(|| {
            inserted = true;
            (class, 0)
        });
        if inserted {
            *count += 1;
        }
        e.1 += 1;
        if e.1 > 1 && e.0 == class {
            return;
        }
        e.0 = class;
    } else {
        let mut said = SAID.lock();
        if said.len() > 4096 {
            said.clear();
        }
        let e = said.entry((hash_str.to_owned(), host, len)).or_insert((class, 0));
        e.1 += 1;
        if e.1 > 1 && e.0 == class {
            return;
        }
        e.0 = class;
    }
    C_CHANGES.fetch_add(1, Relaxed);
    let expected = match at {
        Where::Inside { expected } => format!("{expected:#x}"),
        _ => "-".into(),
    };
    tracing::info!(
        "shadow-audit|{label}|frame={}|list={list:#x}|root={root}|slot={slot_no}|view={host:#x}+{len}|stamped={stamped:#x}|expected={expected}|table={table:#x}|class={class:?}|window={state:?}|room={:?}|shadow_age_ms={age_ms}",
        crate::frame::current(),
        crate::resource::device_room(host),
    );
}
