use super::*;

const MIB: u64 = 1 << 20;

fn plan(existing: (u64, u64), target_end: u64, avail_end: u64, next_start: u64) -> Grown {
    grow_end(&Grow {
        existing,
        target_end,
        avail_end,
        next_start,
        max_span: 512 * MIB,
        max_extra: 64 * MIB,
        live: 0,
        live_cap: 2048 * MIB,
    })
}

#[test]
fn an_extension_doubles_the_import_it_extends() {
    // 8 MiB import, the view wants 1 MiB more: the import becomes 16 MiB, not 9.
    let got = plan((0x1000_0000, 0x1000_0000 + 8 * MIB), 0x1000_0000 + 9 * MIB, u64::MAX, u64::MAX);
    assert_eq!(got, Grown::To(0x1000_0000 + 16 * MIB));
}

#[test]
fn headroom_stops_at_the_readable_run_the_next_import_and_the_limits() {
    let s = 0x1000_0000;
    let want = s + 9 * MIB;
    assert_eq!(plan((s, s + 8 * MIB), want, s + 12 * MIB, u64::MAX), Grown::To(s + 12 * MIB), "readable end");
    assert_eq!(plan((s, s + 8 * MIB), want, u64::MAX, s + 11 * MIB), Grown::To(s + 11 * MIB), "next import");
    assert_eq!(plan((s, s + 200 * MIB), s + 201 * MIB, u64::MAX, u64::MAX), Grown::To(s + 264 * MIB), "max_extra");
    assert_eq!(plan((s, s + 500 * MIB), s + 501 * MIB, u64::MAX, u64::MAX), Grown::To(s + 512 * MIB), "span limit");
    // Headroom never goes below the view, and never swallows a neighbour the view does not already reach.
    assert_eq!(plan((s, s + 8 * MIB), want, want, u64::MAX), Grown::NoRoom, "no readable tail beyond the view");
    assert_eq!(plan((s, s + 8 * MIB), want, u64::MAX, want), Grown::NoRoom, "an import right behind the view");
    assert_eq!(plan((s, s + 8 * MIB), s + 4 * MIB, u64::MAX, u64::MAX), Grown::NoRoom, "already covered");
}

#[test]
fn grown_imports_are_bounded_by_the_live_cap() {
    let s = 0x1000_0000;
    let mut g = Grow {
        existing: (s, s + 8 * MIB),
        target_end: s + 9 * MIB,
        avail_end: u64::MAX,
        next_start: u64::MAX,
        max_span: 512 * MIB,
        max_extra: 64 * MIB,
        live: 100 * MIB,
        live_cap: 110 * MIB,
    };
    assert_eq!(grow_end(&g), Grown::OverCap);
    g.live = 0;
    assert_eq!(grow_end(&g), Grown::To(s + 16 * MIB));
}

const FIXED: u64 = 1400;
const MIN_GAP: u64 = 256 << 10;

#[test]
fn a_chunk_over_a_few_big_imports_is_cut_to_the_gap_around_the_address() {
    let (base, end) = (0x4000_0000u64, 0x4000_0000 + 64 * MIB);
    // 44 MiB imported on both sides of a 20 MiB gap: 44 MiB of pins (19 ms) against one more import.
    let over = [(base, base + 24 * MIB), (base + 44 * MIB, end)];
    let addr = base + 30 * MIB;
    assert_eq!(clip_chunk(base, end, addr, &over, FIXED, MIN_GAP), Some((base + 24 * MIB, base + 44 * MIB)));
    // Nothing imported: whole chunk.
    assert_eq!(clip_chunk(base, end, addr, &[], FIXED, MIN_GAP), None);
    // One gap: the clip costs no extra import, it only leaves the imported 2 MiB alone.
    assert_eq!(clip_chunk(base, end, base + 5 * MIB, &[(base, base + 2 * MIB)], FIXED, MIN_GAP), Some((base + 2 * MIB, end)));
    // Under a MiB over: not worth a cut.
    assert_eq!(clip_chunk(base, end, base + 5 * MIB, &[(base, base + MIB / 2)], FIXED, MIN_GAP), None);
    // A chunk of many small imports with many gaps stays whole: its gaps would each cost an import of their own.
    let comb: Vec<(u64, u64)> = (0..16).map(|i| (base + i * 4 * MIB, base + i * 4 * MIB + 3 * MIB)).collect();
    assert_eq!(clip_chunk(base, end, base + 3 * MIB + 4096, &comb, FIXED, MIN_GAP), None);
    // The gap is too small to be worth an import of its own: whole chunk.
    let over = [(base, base + 30 * MIB), (base + 30 * MIB + 4096, end)];
    assert_eq!(clip_chunk(base, end, base + 30 * MIB, &over, FIXED, MIN_GAP), None);
    // The address is at the head of the chunk: the gap runs from the chunk start.
    let over = [(base + 8 * MIB, end)];
    assert_eq!(clip_chunk(base, end, base + MIB, &over, FIXED, MIN_GAP), Some((base, base + 8 * MIB)));
}

/// A clipped chunk never overlaps an import it was clipped around, so it re-pins nothing.
#[test]
fn a_clipped_chunk_overlaps_nothing() {
    let (base, end) = (0x4000_0000u64, 0x4000_0000 + 64 * MIB);
    for k in 4..50u64 {
        let over = [(base, base + k * MIB), (base + (k + 3) * MIB, end)];
        let addr = base + (k + 1) * MIB;
        let (lo, hi) = clip_chunk(base, end, addr, &over, FIXED, MIN_GAP).unwrap();
        assert!(over.iter().all(|&(a, b)| b <= lo || a >= hi), "k={k}: {lo:#x}..{hi:#x}");
        assert!(lo <= addr && addr < hi);
    }
}

// ---- the w216 shape ----------------------------------------------------------------------------------------------

/// A model of host-pointer imports over a flat title range: a set of live ranges, every import pins its whole range,
/// displaced ranges are dropped (the real `register_import` keeps the part of an old import outside the new one, which
/// the model keeps too). Returns `(imports, bytes pinned, bytes pinned over ranges already imported)`.
#[derive(Default)]
struct Model {
    live: rangemap::RangeSet<u64>,
    imports: u64,
    bytes: u64,
    reimported: u64,
}

impl Model {
    fn import(&mut self, lo: u64, hi: u64) {
        let over: u64 = self.live.overlapping(&(lo..hi)).map(|r| r.end.min(hi) - r.start.max(lo)).sum();
        self.imports += 1;
        self.bytes += hi - lo;
        self.reimported += over;
        self.live.insert(lo..hi);
    }
    fn covers(&self, lo: u64, hi: u64) -> bool {
        self.live.gaps(&(lo..hi)).next().is_none()
    }
}

/// A buffer the title reads further each step (`step` bytes more of a `total`-byte run): without headroom every step
/// that leaves the imported range pins the whole union again (what `import_span_in` does with `existing` and
/// `coalesce_with_imports`); with it the import doubles.
fn grow_run(step: u64, total: u64, headroom: bool) -> Model {
    let base = 0x2000_0000u64;
    let mut m = Model::default();
    let mut need = step;
    while need <= total {
        if !m.covers(base, base + need) {
            let existing = m.live.overlapping(&(base..base + 1)).next().map(|r| (r.start, r.end));
            let end = match existing {
                Some(ex) if headroom => match plan(ex, base + need, base + total, u64::MAX) {
                    Grown::To(e) => e,
                    _ => base + need,
                },
                _ => base + need,
            };
            m.import(base, end);
        }
        need += step;
    }
    m
}

#[test]
fn w216_shape_a_stepwise_growing_buffer_is_pinned_o_n_not_o_n_squared() {
    // 1.7 MiB steps (the title's cut views) up to 256 MiB, then 4 MiB steps up to 512 MiB (a streamed heap).
    for (step, total) in [(1_800_000u64 & !4095, 256 * MIB), (4 * MIB, 512 * MIB)] {
        let old = grow_run(step, total, false);
        let new = grow_run(step, total, true);
        eprintln!(
            "step {:>5} KiB total {:>3} MiB: imports {:>4} -> {:>2}, pinned {:>6} -> {:>4} MiB, reimported {:>6} -> {:>4} MiB",
            step >> 10,
            total >> 20,
            old.imports,
            new.imports,
            old.bytes >> 20,
            new.bytes >> 20,
            old.reimported >> 20,
            new.reimported >> 20
        );
        assert!(new.imports * 4 < old.imports, "{} vs {}", new.imports, old.imports);
        assert!(new.bytes * 8 < old.bytes, "{} vs {}", new.bytes >> 20, old.bytes >> 20);
        // Doubling pins at most ~4x the final size (the 64 MiB headroom cap makes it a little more), never n^2.
        assert!(new.bytes <= 8 * total, "{} MiB", new.bytes >> 20);
        assert!(new.live.overlapping(&(0..u64::MAX)).map(|r| r.end).max().unwrap() <= 0x2000_0000 + total);
    }
}

/// 64 MiB chunks around addresses that land beside live imports: the old rule pins every live import under the chunk,
/// the clip pins only the gap.
/// 64 MiB chunks around addresses in the gaps between big live imports (a heap, a streamed buffer): the old rule pins every
/// live import under the chunk, the clip pins only the gap.
#[test]
fn w216_shape_chunks_beside_live_imports_pin_only_the_gap() {
    let run = |clip: bool| {
        let mut m = Model::default();
        let base = 0x6000_0000u64;
        // Four 14 MiB imports per 64 MiB chunk with 2 MiB gaps, over three chunks.
        for c in 0..3 {
            for i in 0..4 {
                let lo = base + c * 64 * MIB + i * 16 * MIB;
                m.import(lo, lo + 14 * MIB);
            }
        }
        // Then the title touches an address in each gap: a 64 MiB chunk around it.
        for c in 0..3u64 {
            for i in 0..4u64 {
                let addr = base + c * 64 * MIB + i * 16 * MIB + 14 * MIB + 4096 * 3;
                if m.covers(addr, addr + 1) {
                    continue;
                }
                let k = addr & !(64 * MIB - 1);
                let (mut lo, mut hi) = (k, k + 64 * MIB);
                if clip {
                    let over: Vec<(u64, u64)> =
                        m.live.overlapping(&(lo..hi)).map(|r| (r.start.max(lo), r.end.min(hi))).collect();
                    if let Some((a, b)) = clip_chunk(lo, hi, addr, &over, FIXED, MIN_GAP) {
                        (lo, hi) = (a, b);
                    }
                }
                m.import(lo, hi);
            }
        }
        m
    };
    let (old, new) = (run(false), run(true));
    eprintln!(
        "chunks: imports {} -> {}, pinned {} -> {} MiB, reimported {} -> {} MiB",
        old.imports,
        new.imports,
        old.bytes >> 20,
        new.bytes >> 20,
        old.reimported >> 20,
        new.reimported >> 20
    );
    assert_eq!(new.reimported, 0, "{} MiB", new.reimported >> 20);
    assert!(old.reimported >= 160 * MIB);
    assert!(new.bytes * 3 < old.bytes * 2, "{} vs {} MiB", new.bytes >> 20, old.bytes >> 20);
    // Pin time + fixed cost of every import (1.7 us a page, 1.4 ms each): the clip wins on this shape too.
    let cost = |m: &Model| (m.bytes >> 20) * 435 + m.imports * 1400;
    assert!(cost(&new) < cost(&old), "{} vs {} us", cost(&new), cost(&old));
}

// ---- accounting and the window retire ---------------------------------------------------------------------------------

#[test]
fn an_import_over_tagged_imports_counts_what_it_lay_over() {
    let before = |n, o| OVER_BYTES[n as usize][o as usize].load(Relaxed);
    let b = before(Cause::SpanGrow, Cause::Fill);
    let c = before(Cause::SpanGrow, Cause::Other);
    // Buffer 0x7001 is a fill import; 0x7002 was never tagged (a chunk window or a mirror).
    made(Cause::Fill, 0, MIB, 0x7001, &[]);
    made(Cause::SpanGrow, 0, 4 * MIB, 0x7003, &[(0x7001, MIB), (0x7002, 2 * MIB)]);
    assert_eq!(before(Cause::SpanGrow, Cause::Fill) - b, MIB);
    assert_eq!(before(Cause::SpanGrow, Cause::Other) - c, 2 * MIB);
    // The new import is tagged for the next one.
    let d = before(Cause::Chunk, Cause::SpanGrow);
    made(Cause::Chunk, 0, 8 * MIB, 0x7004, &[(0x7003, 4 * MIB)]);
    assert_eq!(before(Cause::Chunk, Cause::SpanGrow) - d, 4 * MIB);
}

#[test]
fn pages_that_come_back_after_a_retire_are_counted_once() {
    let (s, e) = (0x9100_0000u64, 0x9100_0000 + 4 * MIB);
    retired(s, e, MIB);
    let before = AFTER_RETIRE.load(Relaxed);
    made(Cause::Chunk, s, s + 2 * MIB, 0x7101, &[(0x7100, MIB)]);
    assert_eq!(AFTER_RETIRE.load(Relaxed) - before, 2 * MIB);
    made(Cause::Chunk, s, s + 2 * MIB, 0x7102, &[(0x7101, MIB)]);
    assert_eq!(AFTER_RETIRE.load(Relaxed) - before, 2 * MIB, "the retired range was consumed");
}

mod window {
    use super::super::super::overlay::{Keyed, Map, cut};

    /// `[0x1000, 0x9000)` is one import held by `owner 7` under its start.
    fn one() -> (Map, Keyed<u32>) {
        let mut all = Map::new();
        all.insert(0x1000..0x9000, (1, 0x10_0000, 0));
        let mut held = Keyed::new();
        held.insert(0x1000, 7);
        (all, held)
    }

    #[test]
    fn a_hole_in_the_middle_keeps_both_parts_and_their_memory() {
        let (mut all, mut held) = one();
        let (moved, orphans) = cut(&mut all, &mut held, 0x4000, 0x5000);
        assert_eq!(moved, vec![(0x4000, 0x5000, false)]);
        assert!(orphans.is_empty(), "nothing is freed: both parts still name the memory");
        assert_eq!(held.get(&0x1000), Some(&7), "the head keeps its key");
        assert_eq!(held.get(&0x5000), Some(&7), "the tail is keyed where it starts");
        let (r, &(_, d, into)) = all.get_key_value(&0x6000).unwrap();
        assert_eq!((r.start, d, into), (0x5000, 0x10_4000, 0x4000), "the tail still names its own bytes");
        assert!(all.get_key_value(&0x4800).is_none());
        let (r, &(_, d, _)) = all.get_key_value(&0x2000).unwrap();
        assert_eq!((r.start, r.end, d), (0x1000, 0x4000, 0x10_0000));
    }

    #[test]
    fn a_hole_over_the_head_moves_the_key_and_over_everything_frees_the_memory() {
        let (mut all, mut held) = one();
        let (_, orphans) = cut(&mut all, &mut held, 0x0, 0x3000);
        assert!(orphans.is_empty());
        assert_eq!((held.get(&0x1000), held.get(&0x3000)), (None, Some(&7)));
        let (moved, orphans) = cut(&mut all, &mut held, 0x3000, 0x9000);
        assert_eq!(moved, vec![(0x3000, 0x9000, false)]);
        assert_eq!(orphans, vec![(7, 0x6000)]);
        assert!(held.is_empty() && all.is_empty());
    }

    #[test]
    fn a_hole_over_the_tail_keeps_the_head_alone() {
        let (mut all, mut held) = one();
        let (moved, orphans) = cut(&mut all, &mut held, 0x6000, 0xa000);
        assert_eq!(moved, vec![(0x6000, 0x9000, false)]);
        assert!(orphans.is_empty());
        assert_eq!(held.len(), 1);
        assert_eq!(all.get_key_value(&0x5fff).map(|(r, _)| (r.start, r.end)), Some((0x1000, 0x6000)));
    }

    #[test]
    fn a_hole_in_nothing_changes_nothing() {
        let (mut all, mut held) = one();
        let (moved, orphans) = cut(&mut all, &mut held, 0x20000, 0x30000);
        assert!(moved.is_empty() && orphans.is_empty());
        assert_eq!(held.len(), 1);
    }
}
