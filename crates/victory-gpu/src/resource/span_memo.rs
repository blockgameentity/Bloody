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
//! The tile map changes many times between two uses of a range, so "no tile here" is also kept by page (`span_memo_pages.rs`).

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::list::stamp_memo::{gens_now, retired};
use crate::phys::vram_tiles;

#[path = "span_memo_pages.rs"]
mod pages;

/// Pairs of entries (256 KiB a thread): a frame's ~1,300 ranges in as many direct-mapped slots left every second one out.
const SETS: usize = 2048;

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(super) static FORCE: AtomicU8 = AtomicU8::new(0);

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

#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Entry {
    /// 0 = empty.
    address: u64,
    size: u64,
    /// The range held its answer at this generation.
    gens: u64,
    /// No tile over the range at this (even) tile generation; odd = ask.
    tiles: u64,
    value: (u64, u64, u64),
}

struct Memo {
    sets: Vec<[Entry; 2]>,
    /// Pages without a tile, shared by every range on them.
    clear: pages::ClearPages,
}

thread_local! {
    static MEMO: RefCell<Memo> = const { RefCell::new(Memo { sets: Vec::new(), clear: pages::ClearPages::new() }) };
}

#[inline]
fn set_of(address: u64) -> usize {
    ((address >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SETS.trailing_zeros())) as usize
}

/// `lookup(address, size)`, or what it answered before.
#[inline]
pub(super) fn get_or(
    address: u64,
    size: u64,
    lookup: impl FnOnce(u64, u64) -> Option<(u64, u64, u64)>,
) -> Option<(u64, u64, u64)> {
    // Both before anything they vouch for.
    let (gens, tiles) = (gens_now(), vram_tiles::generation());
    let set = set_of(address);
    let (hit, known_owned) = MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let Memo { sets, clear } = &mut *m;
        let Some(e) = sets.get_mut(set).and_then(|p| p.iter_mut().find(|e| e.address == address && e.size == size)) else {
            return (None, false);
        };
        if e.gens != gens {
            if !retired::unchanged_since(address, size, e.gens) {
                return (None, false);
            }
            e.gens = gens;
        }
        if e.tiles != tiles || tiles & 1 != 0 {
            let owned = if pages::enabled() {
                clear.owns(address, size, tiles, vram_tiles::owns)
            } else {
                vram_tiles::owns(address, size)
            };
            if owned {
                return (None, true);
            }
            e.tiles = tiles;
        }
        (Some(e.value), false)
    });
    if hit.is_some() {
        return hit;
    }
    let found = lookup(address, size)?;
    let can_cache = if crate::list::dispatch_lean::enabled() {
        address != 0
            && !known_owned
            && !vram_tiles::window_buffer(found.0)
            && !vram_tiles::owns(address, size)
            && gens_now() == gens
            && vram_tiles::generation() == tiles
    } else {
        address != 0
            && !vram_tiles::owns(address, size)
            && !vram_tiles::window_buffer(found.0)
            && gens_now() == gens
            && vram_tiles::generation() == tiles
    };
    if can_cache {
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            let sets = &mut m.sets;
            if sets.is_empty() {
                sets.resize(SETS, Default::default());
            }
            // Over its own old answer, else over the one longest not asked for.
            let pair = &mut sets[set];
            let own = pair.iter().position(|e| e.address == address && e.size == size);
            let way = own.unwrap_or(usize::from(pair[1].gens < pair[0].gens));
            pair[way] = Entry { address, size, gens, tiles, value: found };
        });
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{device_span_for, hold_import, mirrors_write, retire_imports};

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE.store(0, Relaxed);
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
}
