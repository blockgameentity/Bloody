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
//! Only views of 4 KiB and more are audited (a constants view is never a shadow).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::LazyLock;

use parking_lot::Mutex;

use crate::resource::window_check::{Window, window_state};

use super::plan::Cover;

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

fn slot(c: Class) -> usize {
    CLASSES.iter().position(|&(k, _)| k == c).unwrap_or(0)
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.audit.audited".into(), C_AUDITED.load(Relaxed)));
    out.push(("vram_shadow.audit.changes".into(), C_CHANGES.load(Relaxed)));
    for (i, &(_, name)) in CLASSES.iter().enumerate() {
        out.push((format!("vram_shadow.audit.{name}"), BY_CLASS[i].load(Relaxed)));
    }
}

/// `(kernel hash, host, len)` of a view -> its last class and how many times it was seen (`=0` path).
static SAID: LazyLock<Mutex<HashMap<(String, u64, u64), (Class, u64)>>> = LazyLock::new(Default::default);
/// Nested `hash -> (host, len) -> (class, count)` so hits borrow `&str` with zero allocation.
static SAID_FAST: LazyLock<Mutex<(usize, rustc_hash::FxHashMap<String, rustc_hash::FxHashMap<(u64, u64), (Class, u64)>>)>> =
    LazyLock::new(Default::default);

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

/// One view of a dispatch of the named kernel `label` (`hash(name)`): slot `slot` of root `root` of `list` holds `stamped`.
pub(crate) fn view(label: &str, list: usize, root: usize, slot_no: u64, host: u64, len: u64, stamped: u64) {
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

#[cfg(test)]
mod tests {
    use super::*;

    const SHADOW: u64 = 0xe100_0000_0100;
    const HOST: u64 = 0xd200_0000_0000;
    const TILE: u64 = 0xf000_0000_0000;

    fn inside() -> Where {
        Where::Inside { expected: SHADOW }
    }

    #[test]
    fn a_slot_with_the_shadow_address_is_served_whatever_else_the_tables_say() {
        assert_eq!(classify(SHADOW, inside(), SHADOW, false, false), Class::Served);
        assert_eq!(classify(SHADOW, inside(), HOST, false, false), Class::Served);
        // ... unless the window is cut inside the view: served, short.
        assert_eq!(classify(SHADOW, inside(), SHADOW, true, false), Class::Cut);
    }

    #[test]
    fn a_host_stamp_over_a_live_shadow_is_told_by_what_the_import_table_answers() {
        // The table answers the shadow: the stamp is old (a cache, a copied slot).
        assert_eq!(classify(HOST, inside(), SHADOW, false, false), Class::HostStale);
        // The window was overwritten by a host import: table and stamp agree on the host.
        assert_eq!(classify(HOST, inside(), HOST, true, false), Class::HostTable);
        // The window is whole yet another address wins (a tile ranks before the import table).
        assert_eq!(classify(TILE, inside(), TILE, false, true), Class::Outranked);
    }

    #[test]
    fn a_view_with_no_shadow_is_a_tile_or_a_host_view_and_a_partial_one_is_neither() {
        assert_eq!(classify(TILE, Where::Outside, TILE, false, true), Class::Tile);
        assert_eq!(classify(HOST, Where::Outside, HOST, false, false), Class::Host);
        assert_eq!(classify(HOST, Where::Partial, HOST, false, false), Class::Partial);
        assert_eq!(classify(HOST, Where::Creating, HOST, false, false), Class::Creating);
    }

    #[test]
    fn every_class_has_one_counter_slot_and_a_name() {
        let mut seen = std::collections::HashSet::new();
        for (i, &(c, name)) in CLASSES.iter().enumerate() {
            assert_eq!(slot(c), i);
            assert!(seen.insert(name));
        }
        assert_eq!(CLASSES.len(), BY_CLASS.len());
    }

    #[test]
    fn said_fast_matches_legacy_said_counts() {
        let _serial = crate::test_serial::lock();
        let before_c = C_CHANGES.load(Relaxed);
        let before_a = C_AUDITED.load(Relaxed);
        crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(2, Relaxed);
        view("deadbeef(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000);
        view("deadbeef(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000);
        let old_changes = C_CHANGES.load(Relaxed) - before_c;
        let old_audited = C_AUDITED.load(Relaxed) - before_a;
        assert_eq!((old_audited, old_changes), (2, 1));

        let before_c2 = C_CHANGES.load(Relaxed);
        let before_a2 = C_AUDITED.load(Relaxed);
        crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(1, Relaxed);
        view("feedface(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000);
        view("feedface(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000);
        let new_changes = C_CHANGES.load(Relaxed) - before_c2;
        let new_audited = C_AUDITED.load(Relaxed) - before_a2;
        assert_eq!((new_audited, new_changes), (2, 1));
        crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(0, Relaxed);
    }

    #[test]
    #[ignore = "bench: cargo nextest run --release -p victory-gpu audit_view_bench --run-ignored all --no-capture"]
    fn audit_view_bench() {
        let _serial = crate::test_serial::lock();
        const ITERS: usize = 200_000;
        let label = "4105abc0ddf4ac32(smh_sim_3:CS_SolvePerVertConstraint)";
        for round in 0..4u32 {
            let order = if round % 2 == 0 { [2u8, 1u8] } else { [1u8, 2u8] };
            for mode in order {
                crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(mode, Relaxed);
                // Warm the single entry so we measure steady-state hits.
                view(label, 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000);
                let t0 = std::time::Instant::now();
                for _ in 0..ITERS {
                    view(label, 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000);
                }
                let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
                println!("audit_view round={round} fast={}: {ns:.1} ns/call", mode == 1);
            }
        }
        crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(0, Relaxed);
    }
}
