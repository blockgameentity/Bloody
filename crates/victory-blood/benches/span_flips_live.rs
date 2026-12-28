//! Exact replica of live Rust `victory-devmem/src/vram_tiles_light.rs` span flips for the `span_flips` bench.
#![allow(dead_code)] // reference baseline helpers kept alongside Blood bench

const GRANULE: u64 = 64 << 10;
const FEW_FLIPS: usize = 32;

#[inline(never)]
pub(crate) fn live_apply_few_tracked(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> (Vec<(u64, u64)>, bool) {
    let mut out = spans.to_vec();
    let mut changed = false;
    for &(va, on) in flips {
        let i = out.partition_point(|s| s.1 <= va);
        let inside = out.get(i).is_some_and(|s| s.0 <= va);
        if on && !inside {
            changed = true;
            let joins_prev = i > 0 && out[i - 1].1 == va;
            let joins_next = out.get(i).is_some_and(|s| s.0 == va + GRANULE);
            match (joins_prev, joins_next) {
                (true, true) => {
                    out[i - 1].1 = out[i].1;
                    out.remove(i);
                }
                (true, false) => out[i - 1].1 = va + GRANULE,
                (false, true) => out[i].0 = va,
                (false, false) => out.insert(i, (va, va + GRANULE)),
            }
        } else if !on && inside {
            changed = true;
            let (lo, hi) = out[i];
            match (lo == va, hi == va + GRANULE) {
                (true, true) => {
                    out.remove(i);
                }
                (true, false) => out[i].0 = va + GRANULE,
                (false, true) => out[i].1 = va,
                (false, false) => {
                    out[i].1 = va;
                    out.insert(i + 1, (va + GRANULE, hi));
                }
            }
        }
    }
    (out, changed)
}

#[inline(never)]
pub(crate) fn live_apply_flips(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> Vec<(u64, u64)> {
    if flips.is_empty() {
        return spans.to_vec();
    }
    if flips.len() <= FEW_FLIPS {
        return live_apply_few_tracked(spans, flips).0;
    }
    let cleared: Vec<u64> = flips.iter().filter(|&&(_, on)| !on).map(|&(va, _)| va).collect();
    let mut kept: Vec<(u64, u64)> = Vec::with_capacity(spans.len() + cleared.len());
    let mut at = 0;
    for &(lo, hi) in spans {
        at += cleared[at..].partition_point(|&va| va < lo);
        let mut start = lo;
        while let Some(&va) = cleared.get(at).filter(|&&va| va < hi) {
            if va > start {
                kept.push((start, va));
            }
            start = va + GRANULE;
            at += 1;
        }
        if start < hi {
            kept.push((start, hi));
        }
    }
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(kept.len() + flips.len() - cleared.len());
    let mut sets = flips
        .iter()
        .filter(|&&(_, on)| on)
        .map(|&(va, _)| (va, va + GRANULE))
        .peekable();
    let mut kept = kept.into_iter().peekable();
    loop {
        let next = match (kept.peek(), sets.peek()) {
            (Some(&k), Some(&s)) => {
                if k.0 <= s.0 {
                    kept.next()
                } else {
                    sets.next()
                }
            }
            (Some(_), None) => kept.next(),
            (None, Some(_)) => sets.next(),
            (None, None) => break,
        };
        let (lo, hi) = next.expect("peeked");
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

#[inline(never)]
pub(crate) fn live_apply_flips_tracked(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> (Vec<(u64, u64)>, bool) {
    if flips.is_empty() {
        return (spans.to_vec(), false);
    }
    if flips.len() <= FEW_FLIPS {
        return live_apply_few_tracked(spans, flips);
    }
    let out = live_apply_flips(spans, flips);
    let changed = out.as_slice() != spans;
    (out, changed)
}
