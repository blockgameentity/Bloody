//! Models of the w217 shapes (`docs/status/reimports-r2-2026-12-20.md`): before = the old rules, after = the new ones, the planners real.
//! `cargo nextest run -p victory-gpu w217 --no-capture`.

use super::overlay::{self, Keyed, Map};
use super::stamp_fill_window::{Tune, factor_for, grid_for, window_with};
use super::window_restore::{apply, capture_from};
use std::collections::BTreeMap;

const MIB: u64 = 1 << 20;

/// `0xf4700000..4 GiB` (185 MiB), a 512 KiB shadow cut into its instance buffer and sent home by a straddling view, 36 times
/// (w217: 36 `span_grow` imports over `span_grow`, 6.48 GB). Old: the hole makes the next view import the whole union again.
/// New: the window is put back. Returns (imports made, MiB pinned).
fn shadow_cycles(restore: bool, cycles: u64) -> (u64, u64) {
    let (base, len) = (0xf470_0000u64, 185 * MIB);
    let mut all = Map::new();
    all.insert(base..base + len, (7, 0x5_0000_0000, 0));
    let mut held = Keyed::<u64>::new();
    held.insert(base, 1);
    let (mut made, mut pinned) = (0, 0);
    let mut next_buffer = 100;
    for k in 0..cycles {
        // The shadow of a GPU-written range (a different page offset every cycle, 512 KiB).
        let lo = (base + 20 * MIB + (k * 3 * MIB)) & !4095;
        let hi = lo + 512 * 1024;
        let cut = capture_from(&all, lo, hi, 4 * MIB).unwrap();
        overlay::insert(&mut all, Some(&mut held), lo, hi, (9000 + k, 0x9_0000_0000, 0));
        // It goes home.
        overlay::remove(&mut all, lo, hi);
        if restore {
            apply(&mut all, &mut held, &cut);
        }
        // The view over the whole instance buffer: one device range or not (`device_room`)?
        let one_range = all.overlapping(&(base..base + len)).count() == 1
            || all.overlapping(&(base..base + len)).all(|(_, v)| v.0 == 7)
                && all.overlapping(&(base..base + len)).map(|(r, _)| r.end - r.start).sum::<u64>() == len
                && contiguous_device(&all, base, len);
        if !one_range {
            // `import_span_in`: the union of everything it touches is imported again and displaces the pieces.
            next_buffer += 1;
            overlay::insert(&mut all, Some(&mut held), base, base + len, (next_buffer, 0x5_0000_0000 + next_buffer * 0x1000_0000, 0));
            held.insert(base, next_buffer);
            made += 1;
            pinned += len / MIB;
        }
    }
    (made, pinned)
}

/// Whether the ranges over `base..base+len` are one device range (the pieces of one import).
fn contiguous_device(all: &Map, base: u64, len: u64) -> bool {
    let mut expect: Option<u64> = None;
    for (r, &(_, d, _)) in all.overlapping(&(base..base + len)) {
        if expect.is_some_and(|e| e != d) {
            return false;
        }
        expect = Some(d + (r.end - r.start));
    }
    true
}

#[test]
fn w217_shadow_cycles_pin_the_instance_buffer_once() {
    let (old_made, old_pinned) = shadow_cycles(false, 36);
    let (new_made, new_pinned) = shadow_cycles(true, 36);
    println!("w217 shadow cycles: imports {old_made} -> {new_made}, pinned {old_pinned} MiB -> {new_pinned} MiB (w217: 36 imports, 6.48 GB over span_grow)");
    assert_eq!((old_made, old_pinned), (36, 36 * 185));
    assert_eq!((new_made, new_pinned), (0, 0));
}

/// What `stamp_fill`'s step 2 does for a stream of views: `(address, size)`; every view the live imports do not cover imports its
/// window, merged with every import it overlaps (`coalesce_span_plan`). `adapt`: heat grid, growth factor from steps, neighbour clip.
/// Returns (imports made, MiB pinned, MiB pinned over live imports).
fn fills(views: &[(u64, u64)], adapt: Option<(fn(u32) -> u64, u32)>) -> (u64, u64, u64) {
    let mut live: BTreeMap<u64, u64> = BTreeMap::new();
    let (mut steps, mut heat): (BTreeMap<u64, u32>, BTreeMap<u64, u32>) = Default::default();
    let (mut made, mut pinned, mut over) = (0u64, 0u64, 0u64);
    for &(a, s) in views {
        let end = a + s;
        if live.range(..=a).next_back().is_some_and(|(_, &e)| e >= end) {
            continue;
        }
        let existing = live.range(..=(a | 4095)).next_back().map(|(&b, &e)| (b, e)).filter(|&(_, e)| e >= a & !4095);
        let (grid, tune) = if let Some((factor, heat_step)) = adapt {
            let h = heat.get(&(a / (16 * MIB))).copied().unwrap_or(0);
            let st = existing.and_then(|(b, _)| steps.get(&b).copied()).unwrap_or(0);
            let end_page = (end + 4095) & !4095;
            let next = live.range(end_page..).next().map_or(u64::MAX, |(&b, _)| b);
            (grid_for(MIB, h, heat_step), Tune { factor: factor(st), next_start: next })
        } else {
            (MIB, Tune::OLD)
        };
        let (mut lo, mut hi) = window_with(a, s, grid, existing, |_| Some(u64::MAX), tune);
        loop {
            let hit: Vec<(u64, u64)> = live.iter().filter(|(b, e)| **b < hi && **e > lo).map(|(&b, &e)| (b, e)).collect();
            let (nlo, nhi) = hit.iter().fold((lo, hi), |(l, h), &(b, e)| (l.min(b), h.max(e)));
            if (nlo, nhi) == (lo, hi) {
                for &(b, e) in &hit {
                    over += e.min(hi) - b.max(lo);
                    live.remove(&b);
                }
                break;
            }
            (lo, hi) = (nlo, nhi);
        }
        live.insert(lo, hi);
        made += 1;
        pinned += hi - lo;
        // `stamp_fill_window::note`: a base made longer is a growth step, a new base heats its region.
        if existing.is_some() {
            *steps.entry(lo).or_insert(0) += 1;
        } else {
            *heat.entry(lo / (16 * MIB)).or_insert(0) += 1;
        }
    }
    (made, pinned / MIB, over / MIB)
}

/// 24 buffers read 600 KiB further per step up to 24 MiB (the continued-window shape `fill.fill`: 518 imports over earlier fill
/// imports, 3.6 MB each) next to 200 neighbouring 600 KiB views over a 120 MiB arena (`fill.other`: 1,586 imports of 0.56 MB).
fn stream() -> Vec<(u64, u64)> {
    let mut v = Vec::new();
    for step in 1..=40u64 {
        for b in 0..24u64 {
            let base = 0x7000_0000_0000 + b * 0x4000_0000;
            v.push((base, step * 600 * 1024));
        }
    }
    for i in 0..200u64 {
        v.push((0x7800_0000_0000 + i * 600 * 1024, 600 * 1024));
    }
    v
}

#[test]
fn w217_fill_windows_are_made_in_fewer_longer_steps() {
    let s = stream();
    let old = fills(&s, None);
    let new = fills(&s, Some((factor_for, 8)));
    println!(
        "w217 fill windows ({} views): imports {} -> {}, pinned {} -> {} MiB, over live imports {} -> {} MiB",
        s.len(),
        old.0,
        new.0,
        old.1,
        new.1,
        old.2,
        new.2
    );
    assert!(new.0 < old.0, "imports {} -> {}", old.0, new.0);
    assert!(new.2 < old.2, "pinned over live imports {} -> {}", old.2, new.2);
}

#[test]
fn growth_factor_and_grid_follow_what_a_base_and_a_region_went_through() {
    assert_eq!([0, 1, 2, 3, 9].map(factor_for), [2, 4, 8, 16, 16]);
    assert_eq!([0, 7, 8, 16, 40, 400].map(|h| grid_for(MIB, h, 8) / MIB), [1, 1, 2, 4, 16, 16]);
    assert_eq!(grid_for(0, 100, 8), 0, "exact windows stay exact");
}

#[test]
fn growth_never_swallows_the_import_that_starts_where_the_view_ends() {
    let all = |_: u64| Some(u64::MAX);
    let (b, e) = (0x1000_0000, 0x1010_0000);
    let wide = window_with(b + 0xff000, 0x200000, MIB, Some((b, e)), all, Tune { factor: 16, next_start: u64::MAX });
    let (lo, hi) = window_with(b + 0xff000, 0x200000, MIB, Some((b, e)), all, Tune { factor: 16, next_start: b + 0x31_0000 });
    assert!(wide.1 > hi, "{wide:x?} vs {hi:#x}");
    assert_eq!(hi, b + 0x31_0000, "clipped at the neighbour");
    assert!(hi >= b + 0xff000 + 0x200000, "never below what the view needs");
    assert_eq!(lo, b);
}

#[test]
fn w217_fill_variants() {
    let s = stream();
    let two: fn(u32) -> u64 = |_| 2;
    let cost = |r: (u64, u64, u64)| r.1 as f64 * 435.0 / 1000.0 + r.0 as f64 * 1.4;
    for (name, a) in [
        ("old", None),
        ("heat 8 only", Some((two, 8))),
        ("heat 16 only", Some((two, 16))),
        ("factor only", Some((factor_for as fn(u32) -> u64, 1 << 20))),
        ("both 8", Some((factor_for as fn(u32) -> u64, 8))),
        ("x4 from step 2", Some((|s| if s >= 2 { 4 } else { 2 }, 1 << 20))),
        ("x3 from step 1", Some((|s| if s >= 1 { 3 } else { 2 }, 1 << 20))),
        ("x4 from step 4", Some((|s| if s >= 4 { 4 } else { 2 }, 1 << 20))),
    ] {
        let r = fills(&s, a);
        println!("fill variant {name:<14} imports {:>4} pinned {:>5} MiB over {:>5} MiB modeled {:>6.0} ms", r.0, r.1, r.2, cost(r));
    }
}

#[test]
fn a_grow_refused_for_room_names_the_limit_that_left_none() {
    use super::reimport::{Grow, binding_limit};
    let g = |avail_end, next_start, max_span| Grow {
        existing: (0x1000_0000, 0x1100_0000),
        target_end: 0x1100_0000 + 0x1000,
        avail_end,
        next_start,
        max_span,
        max_extra: 64 * MIB,
        live: 0,
        live_cap: u64::MAX,
    };
    // The view already reaches the end of the readable run (the w217 instance buffer at 4 GiB): the run end.
    assert_eq!(binding_limit(&g(0x1100_1000, u64::MAX, 512 * MIB)), 0);
    assert_eq!(binding_limit(&g(u64::MAX, 0x1100_1000, 512 * MIB)), 1);
    assert_eq!(binding_limit(&g(u64::MAX, u64::MAX, 17 * MIB)), 2);
}
