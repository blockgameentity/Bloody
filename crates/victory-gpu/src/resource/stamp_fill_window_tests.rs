use super::*;
use std::collections::BTreeMap;

const MIB: u64 = 1 << 20;

#[test]
fn window_rounds_out_to_the_grid_and_clips_to_the_readable_run() {
    let all = |_: u64| Some(u64::MAX);
    assert_eq!(window(0x10_0123_4567, 0x1000, 4 * MIB, None, all), (0x10_0100_0000, 0x10_0140_0000));
    // exact (grid 0): the old page-rounded range
    assert_eq!(window(0x10_0123_4567, 0x1000, 0, None, all), (0x10_0123_4000, 0x10_0123_6000));
    // readable ends mid-cell: the window ends there
    let upto = |_: u64| Some(0x10_0130_0000u64);
    assert_eq!(window(0x10_0123_4567, 0x1000, 4 * MIB, None, upto).1, 0x10_0130_0000);
    // the cell's start is not readable: window starts at the view
    let no_below = |a: u64| if a < 0x10_0120_0000 { None } else { Some(u64::MAX) };
    assert_eq!(window(0x10_0123_4567, 0x1000, 4 * MIB, None, no_below).0, 0x10_0123_4000);
    // a view across a cell boundary gets both cells
    assert_eq!(window(0x10_003f_f000, 0x2000, 4 * MIB, None, all), (0x10_0000_0000, 0x10_0080_0000));
}

/// Models `import_span_in` over a set of live imports: a request covered by one import is a hit;
/// otherwise the wanted range merges with every overlapping import (`coalesce_span_plan`) and is
/// made. Returns (imports made, bytes made, live bytes at the end, peak live bytes).
fn replay(views: &[(u64, u64)], grid: u64) -> (u64, u64, u64, u64) {
    let mut live: BTreeMap<u64, u64> = BTreeMap::new();
    let (mut made, mut bytes, mut peak) = (0u64, 0u64, 0u64);
    for &(a, s) in views {
        let existing = live
            .range(..=(a | 4095))
            .next_back()
            .map(|(&b, &e)| (b, e))
            .filter(|&(_, e)| e >= a & !4095);
        let (mut lo, mut hi) = window(a, s, grid, existing, |_| Some(u64::MAX));
        let end = a + s;
        if live.range(..=a).next_back().is_some_and(|(_, &e)| e >= end) {
            continue;
        }
        loop {
            let hit: Vec<(u64, u64)> = live.iter().filter(|(b, e)| **b < hi && **e > lo).map(|(&b, &e)| (b, e)).collect();
            let (nlo, nhi) = hit.iter().fold((lo, hi), |(l, h), &(b, e)| (l.min(b), h.max(e)));
            if (nlo, nhi) == (lo, hi) {
                for (b, _) in hit {
                    live.remove(&b);
                }
                break;
            }
            (lo, hi) = (nlo, nhi);
        }
        live.insert(lo, hi);
        made += 1;
        bytes += hi - lo;
        peak = peak.max(live.iter().map(|(b, e)| e - b).sum());
    }
    (made, bytes, live.iter().map(|(b, e)| e - b).sum(), peak)
}

/// b43's request sequence from its log: `base`, `requested` of each span import (the view is
/// modelled as the last `requested` bytes of the span: the log shows the same base again and again
/// with the span a page longer, i.e. views that continue the previous import; the real address is
/// not logged).
fn b43() -> Option<Vec<(u64, u64)>> {
    let path = std::env::var("VICTORY_B43_LOG")
        .unwrap_or("/home/desu/proj/Bloody/target/loop/b43/0-lane_exact_loops-narrow/run-1-1.log".into());
    let text = std::fs::read_to_string(path).ok()?;
    let hex = |s: &str, k: &str| {
        let t = &s[s.find(k)? + k.len()..];
        let t = t.trim_start_matches("0x");
        let n = t.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(t.len());
        u64::from_str_radix(&t[..n], 16).ok()
    };
    let mut v = Vec::new();
    for l in text.lines().filter(|l| l.contains("imported contiguous buffer span across VMAs")) {
        let (b, sp, r) = (hex(l, "base=")?, hex(l, "span=")?, hex(l, "requested=")?);
        let r = r.min(sp).max(1);
        v.push((b + sp - r, r));
    }
    Some(v)
}

#[test]
fn b43_request_sequence_replayed_through_the_coalescer() {
    let Some(v) = b43() else { return };
    assert!(v.len() > 100);
    // 1.5 ms (what a span import costs in a run: create, prefault, bind, register) + 0.2 ms/MiB (G6: 57 us / 254 us / 3.7 ms / 52 ms at 64 KiB / 1 / 16 / 256 MiB)
    let ms = |made: u64, bytes: u64| made as f64 * 1.5 + (bytes as f64 / MIB as f64) * 0.2;
    let old = replay(&v, 0);
    println!("b43 requests {}", v.len());
    for g in [0u64, 1, 2, 4, 8, 16] {
        let (m, b, l, p) = replay(&v, g * MIB);
        println!(
            "grid {g:>2} MiB: imports {m:>6}  made {:>7.0} MiB  live {:>6.0} MiB  peak {:>6.0} MiB  modeled {:>8.0} ms",
            b as f64 / MIB as f64,
            l as f64 / MIB as f64,
            p as f64 / MIB as f64,
            ms(m, b)
        );
    }
    let (m1, _, _, p1) = replay(&v, MIB);
    assert!(m1 * 5 < old.0, "1 MiB windows: {m1} imports vs {} exact", old.0);
    assert!(p1 < 2048 * MIB, "peak live {p1}");
}
