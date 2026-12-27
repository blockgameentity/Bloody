//! Where the argument and count words of `ExecuteIndirect` lie, some thousand of them a thread (`VICTORY_SPAN_MEMO`,
//! default on, `=0` = the 8 slots of `span_cache`).
//!
//! w240: `t.ei.spans` 2.09 s for 5.85 M calls. A recording thread names ~660 argument slots a frame, each at an
//! address of its own that comes back the next frame, and any import made or retired and any tile moved emptied the 8 slots: next
//! to every call walked the mirror snapshot, the tile map and the import table, twice (arguments, count).
//!
//! An answer here lasts as long as its own range does: no import or mirror over it retired, moved or replaced
//! (`list::stamp_memo::retired`, told of each by range), and no tile over it (`vram_tiles::owns`, asked again only when the
//! tile map changed). Only answers from outside the tile window are kept. The third value, the room from the address to the end
//! of its buffer, may have shrunk past `size` since; the callers compare it with `size` and nothing else.

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::list::stamp_memo::{gens_now, retired};
use crate::phys::vram_tiles;

/// Pairs of entries (256 KiB a thread): a frame's ~1,300 ranges in as many direct-mapped slots left every second one out.
const SETS: usize = 2048;

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(super) static FORCE: AtomicU8 = AtomicU8::new(0);

/// Test hook for `VICTORY_EI_SPAN_PAIR`: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(crate) static PAIR_FORCE: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_SPAN_MEMO` (default on), under `VICTORY_STAMP_RETIRE_SCOPED`.
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_SPAN_MEMO").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    retired::enabled()
        && match ON.load(Relaxed) {
            1 => false,
            2 => true,
            _ => init(),
        }
}

/// `VICTORY_EI_SPAN_PAIR=1` (off until compiled): resolve indirect args and count in one memo/generation pass.
#[inline]
pub(super) fn pair_enabled() -> bool {
    #[cfg(test)]
    match PAIR_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_EI_SPAN_PAIR").is_some_and(|v| v == "1");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Entry {
    /// 0 = empty.
    address: u64,
    size: u64,
    /// The range held its answer at this generation.
    gens: u64,
    /// No tile over the range at this (even) owns generation; odd = ask.
    tiles: u64,
    value: (u64, u64, u64),
}

thread_local! {
    static MEMO: OnceCell<RefCell<Box<[[Entry; 2]; SETS]>>> = const { OnceCell::new() };
}

#[cold]
fn alloc_memo() -> RefCell<Box<[[Entry; 2]; SETS]>> {
    RefCell::new(vec![[Entry::default(); 2]; SETS].into_boxed_slice().try_into().ok().unwrap())
}

#[inline]
fn set_of(address: u64) -> usize {
    ((address >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SETS.trailing_zeros())) as usize
}

#[inline]
fn lookup_in_pair(pair: &mut [Entry; 2], address: u64, size: u64, gens: u64, tiles: u64) -> Option<(u64, u64, u64)> {
    let e = pair.iter_mut().find(|e| e.address == address && e.size == size)?;
    if e.gens != gens {
        if !retired::unchanged_since(address, size, e.gens) {
            return None;
        }
        e.gens = gens;
    }
    if e.tiles != tiles || tiles & 1 != 0 {
        if vram_tiles::owns(address, size) {
            return None;
        }
        e.tiles = tiles;
    }
    Some(e.value)
}

#[inline]
fn store_in_pair(pair: &mut [Entry; 2], address: u64, size: u64, gens: u64, tiles: u64, value: (u64, u64, u64)) {
    // Over its own old answer, else over the one longest not asked for.
    let own = pair.iter().position(|e| e.address == address && e.size == size);
    let way = own.unwrap_or(usize::from(pair[1].gens < pair[0].gens));
    pair[way] = Entry { address, size, gens, tiles, value };
}

#[inline]
fn can_store(address: u64, size: u64, found: (u64, u64, u64), gens: u64, tiles: u64) -> bool {
    address != 0
        && !vram_tiles::owns(address, size)
        && !vram_tiles::window_buffer(found.0)
        && gens_now() == gens
        && vram_tiles::owns_generation() == tiles
}

/// `lookup(address, size)`, or what it answered before.
#[inline]
pub(super) fn get_or(
    address: u64,
    size: u64,
    lookup: impl FnOnce(u64, u64) -> Option<(u64, u64, u64)>,
) -> Option<(u64, u64, u64)> {
    // Both before anything they vouch for.
    let (gens, tiles) = (gens_now(), vram_tiles::owns_generation());
    let set = set_of(address);
    let hit = MEMO.with(|m| {
        let m = m.get()?;
        let mut m = m.borrow_mut();
        lookup_in_pair(&mut m[set], address, size, gens, tiles)
    });
    if hit.is_some() {
        return hit;
    }
    let found = lookup(address, size)?;
    if can_store(address, size, found, gens, tiles) {
        MEMO.with(|m| {
            let mut m = m.get_or_init(alloc_memo).borrow_mut();
            store_in_pair(&mut m[set], address, size, gens, tiles, found);
        });
    }
    Some(found)
}

/// Resolves `(a_addr, a_size)` and optional `(c_addr, c_size)` with one generation read and one
/// `MEMO` borrow on the hit path. Skips `counter` when `validate_args(args)` is false.
#[inline]
pub(super) fn get_or_pair(
    a_addr: u64,
    a_size: u64,
    counter: Option<(u64, u64)>,
    validate_args: impl Fn((u64, u64, u64)) -> bool,
    lookup: fn(u64, u64) -> Option<(u64, u64, u64)>,
) -> (Option<(u64, u64, u64)>, Option<(u64, u64, u64)>) {
    let (mut gens, mut tiles) = (gens_now(), vram_tiles::owns_generation());
    let set_a = set_of(a_addr);
    let (a_hit, c_hit) = MEMO.with(|m| {
        let Some(cell) = m.get() else {
            return (None, None);
        };
        let mut tbl = cell.borrow_mut();
        let a = lookup_in_pair(&mut tbl[set_a], a_addr, a_size, gens, tiles);
        let c = match (a, counter) {
            (Some(av), Some((c_addr, c_size))) if validate_args(av) => {
                lookup_in_pair(&mut tbl[set_of(c_addr)], c_addr, c_size, gens, tiles)
            }
            _ => None,
        };
        (a, c)
    });
    let (a_val, a_missed) = match a_hit {
        Some(v) => (v, false),
        None => {
            let Some(found) = lookup(a_addr, a_size) else {
                return (None, None);
            };
            if can_store(a_addr, a_size, found, gens, tiles) {
                MEMO.with(|m| {
                    let mut tbl = m.get_or_init(alloc_memo).borrow_mut();
                    store_in_pair(&mut tbl[set_a], a_addr, a_size, gens, tiles, found);
                });
            }
            (found, true)
        }
    };
    let Some((c_addr, c_size)) = counter else {
        return (Some(a_val), None);
    };
    if !validate_args(a_val) {
        return (Some(a_val), None);
    }
    if let Some(cv) = c_hit {
        return (Some(a_val), Some(cv));
    }
    let set_c = set_of(c_addr);
    if a_missed {
        // `lookup(a_addr, a_size)` may have imported or changed generations; refresh before checking `counter`.
        gens = gens_now();
        tiles = vram_tiles::owns_generation();
        let hit = MEMO.with(|m| {
            let cell = m.get()?;
            let mut tbl = cell.borrow_mut();
            lookup_in_pair(&mut tbl[set_c], c_addr, c_size, gens, tiles)
        });
        if hit.is_some() {
            return (Some(a_val), hit);
        }
    }
    let Some(c_found) = lookup(c_addr, c_size) else {
        return (Some(a_val), None);
    };
    if can_store(c_addr, c_size, c_found, gens, tiles) {
        MEMO.with(|m| {
            let mut tbl = m.get_or_init(alloc_memo).borrow_mut();
            store_in_pair(&mut tbl[set_c], c_addr, c_size, gens, tiles, c_found);
        });
    }
    (Some(a_val), Some(c_found))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{device_span_for, hold_import, mirrors_write, retire_imports};

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE.store(0, Relaxed);
            PAIR_FORCE.store(0, Relaxed);
            vram_tiles::test_force_owns_gen(0);
        }
    }

    fn known(address: u64, size: u64) -> bool {
        let mut asked = false;
        get_or(address, size, |_, _| {
            asked = true;
            None
        });
        !asked
    }

    #[test]
    fn a_span_lasts_through_changes_elsewhere_and_not_through_its_own() {
        let _serial = crate::test_serial::lock();
        let _reset = Reset;
        FORCE.store(1, Relaxed);
        let (base, other) = (0x6c30_0000_0000u64, 0x6c38_0000_0000u64);
        hold_import(base, 1 << 20, 91, 0xf400_0000_0000);
        let at = base + 0x340;
        let first = device_span_for(at, 20);
        assert_eq!(first, Some((91, 0x340, (1 << 20) - 0x340)));
        assert!(known(at, 20) && !known(at, 24) && !known(at + 4, 20));

        // An import made, one retired, a tile map published: elsewhere.
        hold_import(other, 1 << 20, 92, 0xf500_0000_0000);
        retire_imports(other, other + (1 << 20));
        vram_tiles::test_begin_publish();
        assert!(known(at, 20), "the published map is asked while another is made");
        vram_tiles::test_end_publish();
        assert!(known(at, 20));
        assert_eq!(device_span_for(at, 20), first);

        // Displaced by another import, covered by a mirror, uncovered, retired.
        hold_import(base, 1 << 20, 93, 0xf600_0000_0000);
        assert!(!known(at, 20));
        assert_eq!(device_span_for(at, 20).map(|s| s.0), Some(93));
        mirrors_write(base, base + 0x1000).insert(base..base + 0x1000, (999, 0xd000_0000_0000));
        assert_eq!(device_span_for(at, 20), Some((999, 0x340, 0xcc0)));
        assert!(known(at, 20));
        mirrors_write(base, base + 0x1000).remove(base..base + 0x1000);
        assert_eq!(device_span_for(at, 20).map(|s| s.0), Some(93));
        retire_imports(base, base + (1 << 20));
        assert!(!known(at, 20));
        assert_eq!(device_span_for(at, 20), None);
    }

    /// Imports come, go, move and shrink at random over 8 ranges: the memo answers the buffer and offset the tables do.
    #[test]
    fn a_random_stream_answers_as_the_tables_do() {
        let _serial = crate::test_serial::lock();
        let _reset = Reset;
        let (base, span) = (0x6c40_0000_0000u64, 0x40_0000u64);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut hits = 0;
        for i in 0..40_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let at = base + (x >> 8) % 8 * span;
            match x % 60 {
                0 => {
                    let _ = retire_imports(at, at + span);
                }
                1 | 2 => hold_import(at, 0x1_0000 << ((x >> 20) % 3), 100 + i, 0xf700_0000_0000 + i * span),
                _ => {
                    let (a, n) = (at + (x >> 24) % 6 * 0x5558, [4, 12, 20, 0x9000][(x >> 40) as usize % 4]);
                    FORCE.store(2, Relaxed);
                    let want = device_span_for(a, n);
                    FORCE.store(1, Relaxed);
                    let fits = |s: Option<(u64, u64, u64)>| s.filter(|s| s.2 >= n).map(|s| (s.0, s.1));
                    hits += u32::from(known(a, n));
                    assert_eq!(fits(device_span_for(a, n)), fits(want), "{a:#x} {n}");
                }
            }
        }
        retire_imports(base, base + 8 * span);
        assert!(hits > 2_000, "{hits}: the stream must be answered from memory often");
    }

    /// 660 argument slots a frame with a retire elsewhere every 20 calls (w240: ~30 a frame over five threads), 1 and 5 threads.
    ///
    /// `cargo nextest run -p victory-gpu --release --run-ignored only bench_span_memo --no-capture`
    #[test]
    #[ignore = "timing"]
    fn bench_span_memo() {
        let _serial = crate::test_serial::lock();
        let _reset = Reset;
        let (base, other, len) = (0x6c50_0000_0000u64, 0x6c58_0000_0000u64, 0x40_0000u64);
        (0..64).for_each(|k| hold_import(base + k * len * 2, len, 91 + k, 0xf400_0000_0000 + k * len * 4));
        for threads in [1u64, 5] {
            let ns = |force: u8| -> f64 {
                FORCE.store(force, Relaxed);
                std::thread::scope(|s| {
                    let all: Vec<_> = (0..threads)
                        .map(|t| {
                            s.spawn(move || {
                                let at = |i: u64| base + (i * 7 + t) % 64 * len * 2 + (i * 0x1340 + t * 0x200) % (len - 64) / 4 * 4;
                                let mut spent = std::time::Duration::ZERO;
                                for frame in 0..60u64 {
                                    for chunk in 0..33u64 {
                                        if t == 0 {
                                            retired::note_ranges(&[(other, other + 0x1_0000)]);
                                        }
                                        let from = std::time::Instant::now();
                                        for i in chunk * 20..chunk * 20 + 20 {
                                            std::hint::black_box((device_span_for(at(i), 20), device_span_for(at(i) + 32, 4)));
                                        }
                                        if frame >= 10 {
                                            spent += from.elapsed();
                                        }
                                    }
                                }
                                spent.as_nanos() as f64 / (50 * 660) as f64
                            })
                        })
                        .collect();
                    all.into_iter().map(|h| h.join().unwrap()).sum::<f64>() / threads as f64
                })
            };
            let mut runs: Vec<(f64, f64)> = (0..9).map(|_| (ns(2), ns(1))).collect();
            runs.sort_by(|a, b| (a.0 / a.1).total_cmp(&(b.0 / b.1)));
            let (old, new) = runs[4];
            println!("{threads} thr  argument + count span: old {old:6.0} ns, memo {new:6.0} ns  x{:.2}", old / new);
        }
        (0..64).for_each(|k| {
            let _ = retire_imports(base + k * len * 2, base + k * len * 2 + len);
        });
    }

    #[test]
    fn pair_lookup_matches_separate_calls_and_invalidates_per_range() {
        use crate::resource::device_span_for_pair;
        let _serial = crate::test_serial::lock();
        let _reset = Reset;
        FORCE.store(1, Relaxed);
        vram_tiles::test_force_owns_gen(1);
        let (base, span) = (0x6c60_0000_0000u64, 0x40_0000u64);
        let mut x = 0x517c_c1b7_2722_0a95u64;
        for i in 0..20_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let at = base + (x >> 8) % 8 * span;
            match x % 60 {
                0 => {
                    let _ = retire_imports(at, at + span);
                }
                1 | 2 => hold_import(at, 0x1_0000 << ((x >> 20) % 3), 200 + i, 0xf800_0000_0000 + i * span),
                _ => {
                    let a = at + (x >> 24) % 6 * 0x5558;
                    let n = [4, 12, 20, 0x9000][(x >> 40) as usize % 4];
                    let c = ((x >> 44) % 3 != 0).then(|| (base + (x >> 12) % 8 * span + (x >> 28) % 6 * 0x100, 4));
                    let validate = |s: (u64, u64, u64)| s.1 % 4 == 0 && s.2 >= n;
                    let fits = |s: Option<(u64, u64, u64)>, sz: u64| s.filter(|s| s.2 >= sz).map(|s| (s.0, s.1));
                    PAIR_FORCE.store(2, Relaxed);
                    let want = device_span_for_pair(a, n, c, validate);
                    PAIR_FORCE.store(1, Relaxed);
                    let got = device_span_for_pair(a, n, c, validate);
                    assert_eq!(fits(got.0, n), fits(want.0, n), "args {a:#x} {n}");
                    if let Some((_, cs)) = c {
                        assert_eq!(fits(got.1, cs), fits(want.1, cs), "count {c:?}");
                    } else {
                        assert_eq!(got.1, None);
                    }
                }
            }
        }
        retire_imports(base, base + 8 * span);
    }

    #[test]
    fn owns_gen_ignores_prot_only_publishes_and_invalidates_on_span_changes() {
        let _serial = crate::test_serial::lock();
        let _reset = Reset;
        FORCE.store(1, Relaxed);
        vram_tiles::test_force_owns_gen(1);
        let base = 0x6c70_0000_0000u64;
        hold_import(base, 1 << 20, 301, 0xf900_0000_0000);
        let at = base + 0x200;
        let _ = device_span_for(at, 16);
        assert!(known(at, 16));

        let g_before = vram_tiles::generation();
        let og_before = vram_tiles::owns_generation();
        vram_tiles::test_store_map_prot_flip();
        assert!(vram_tiles::generation() > g_before, "TILES_GEN must advance on prot flip");
        assert_eq!(vram_tiles::owns_generation(), og_before, "OWNS_GEN must stay flat on prot flip");
        assert!(known(at, 16));

        // A span change (test_protect) must advance OWNS_GEN and drop covered entries.
        vram_tiles::test_protect(&[base]);
        assert!(vram_tiles::owns_generation() > og_before, "OWNS_GEN must advance on span change");
        assert!(!known(at, 16), "covered range must not hit after span change");

        // In-flight publish makes owns_generation odd.
        vram_tiles::test_begin_publish();
        assert_eq!(vram_tiles::owns_generation() & 1, 1);
        vram_tiles::test_end_publish();
        assert_eq!(vram_tiles::owns_generation() & 1, 0);

        vram_tiles::test_protect(&[]);
        retire_imports(base, base + (1 << 20));
    }

    /// Alternating warm and cold microbench of `device_span_for_pair` and `VICTORY_TILES_OWNS_GEN`
    /// with periodic `PROT_NONE`/`PROT_READ`-only light publishes.
    ///
    /// `cargo nextest run -p victory-gpu --release --run-ignored only bench_ei_span_pair_and_owns_gen --no-capture`
    #[test]
    #[ignore = "timing"]
    fn bench_ei_span_pair_and_owns_gen() {
        use crate::resource::device_span_for_pair;
        let _serial = crate::test_serial::lock();
        let _reset = Reset;
        FORCE.store(1, Relaxed);
        let (base, len) = (0x6c80_0000_0000u64, 0x40_0000u64);
        (0..64).for_each(|k| hold_import(base + k * len * 2, len, 400 + k, 0xfa00_0000_0000 + k * len * 4));
        vram_tiles::test_protect(&(0..256u64).map(|i| 0x7000_0000_0000 + i * 0x1_0000).collect::<Vec<_>>());
        let trash = vec![1u8; 4 << 20];
        let at = |i: u64| base + (i * 7) % 64 * len * 2 + (i * 0x1340) % (len - 64) / 4 * 4;

        for cold in [false, true] {
            let run_one = |pair: u8, owns_gen: u8| -> f64 {
                PAIR_FORCE.store(pair, Relaxed);
                vram_tiles::test_force_owns_gen(owns_gen);
                let n = if cold { 600usize } else { 20_000usize };
                let mut sum = 0u64;
                let mut spent = std::time::Duration::ZERO;
                for i in 0..n {
                    if i % 100 == 0 {
                        vram_tiles::test_store_map_prot_flip();
                    }
                    if cold {
                        for j in (0..trash.len()).step_by(64) {
                            sum = sum.wrapping_add(u64::from(trash[j]));
                        }
                    }
                    let a = at(i as u64 % 660);
                    let t = std::time::Instant::now();
                    std::hint::black_box(device_span_for_pair(a, 12, Some((a + 32, 4)), |s| s.1 % 4 == 0 && s.2 >= 12));
                    spent += t.elapsed();
                }
                std::hint::black_box(sum);
                spent.as_nanos() as f64 / n as f64
            };
            let mut runs: Vec<(f64, f64, f64, f64)> = (0..7)
                .map(|k| {
                    if k % 2 == 0 {
                        (run_one(2, 2), run_one(1, 2), run_one(2, 1), run_one(1, 1))
                    } else {
                        let d = run_one(1, 1);
                        let c = run_one(2, 1);
                        let b = run_one(1, 2);
                        let a = run_one(2, 2);
                        (a, b, c, d)
                    }
                })
                .collect();
            runs.sort_by(|a, b| (a.0 / a.3).total_cmp(&(b.0 / b.3)));
            let (old, pair_only, owns_only, both) = runs[3];
            println!(
                "span_pair+owns_gen {}: old {old:6.1} ns | pair {pair_only:6.1} ns | owns {owns_only:6.1} ns | both {both:6.1} ns  x{:.2}",
                if cold { "cold" } else { "warm" },
                old / both.max(0.1),
            );
        }

        vram_tiles::test_protect(&[]);
        (0..64).for_each(|k| {
            let _ = retire_imports(base + k * len * 2, base + k * len * 2 + len);
        });
    }
}
