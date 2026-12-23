//! `address::revalidate_host`: a fixed record whose generation moved keeps its address when its import did not.

use super::address::TEST_HOST;
use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::resource::{hold_import, retire_imports};

fn since(a: &[u64; N], c: C) -> u64 {
    totals()[c as usize] - a[c as usize]
}

/// The stamped address and length of slot `s`.
fn stamped(s: u64) -> (u64, u32) {
    // SAFETY: a 32-byte slot of the test's own.
    unsafe { (((s + 16) as *const u64).read(), ((s + 12) as *const u32).read()) }
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        TEST_HOST.with(|t| t.set(None));
        TEST_ON.with(|t| t.set(None));
        retired::TEST_ON.with(|t| t.set(None));
    }
}

#[test]
fn an_unrelated_retire_keeps_the_address_without_a_resolve_and_a_move_is_followed() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset;
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_HOST.with(|t| t.set(Some(true)));
    // The look in the tables itself: `retired` would answer before it.
    retired::TEST_ON.with(|t| t.set(Some(false)));
    clear();
    let (base, other) = (0x6e00_0000_0000u64, 0x6e80_0000_0000u64);
    hold_import(base, 1 << 20, 3, 0xe000_0000_0000);
    let mut buf = [[0u64; 4]; 5];
    let sa = (buf.as_mut_ptr() as u64 + 31) & !31;
    let slots = [sa, sa + 32, sa + 64, sa + 96];
    for s in slots {
        crate::descriptor::test_record(s, View::Constant(base + 0x100, 0x40));
    }
    assert_eq!(stamp_slot(slots[0]), Stamp::Done);

    // Another import goes: every generation moves, this record's address does not.
    hold_import(other, 1 << 20, 4, 0xe100_0000_0000);
    retire_imports(other, other + (1 << 20));
    let t = totals();
    assert_eq!(stamp_slot(slots[1]), Stamp::Done);
    assert_eq!((since(&t, C::HostRevalidated), since(&t, C::Readdress)), (1, 0));
    assert_eq!(stamped(slots[1]), (0xe000_0000_0100, 0x40));
    // ... and is good at the new generation: no second look.
    assert_eq!(stamp_slot(slots[2]), Stamp::Done);
    assert_eq!((since(&t, C::HostRevalidated), since(&t, C::Hit)), (1, 2));

    // Its own import moves: the resolve follows it.
    retire_imports(base, base + (1 << 20));
    hold_import(base, 1 << 20, 5, 0xe200_0000_0000);
    let t = totals();
    assert_eq!(stamp_slot(slots[3]), Stamp::Done);
    assert_eq!((since(&t, C::HostRevalidated), since(&t, C::Readdress)), (0, 1));
    assert_eq!(stamped(slots[3]), (0xe200_0000_0100, 0x40));

    // The import shrinks to less than the view: the resolve's again (it cuts the length).
    retire_imports(base, base + (1 << 20));
    hold_import(base, 0x120, 6, 0xe200_0000_0000);
    let t = totals();
    let _ = stamp_slot(slots[1]);
    assert_eq!((since(&t, C::HostRevalidated), since(&t, C::Readdress)), (0, 1));
    retire_imports(base, base + (1 << 20));
    clear();
}

/// With the scoped retire no table is asked for a record whose own areas are quiet; a retire, a move and a write of the
/// mirror table over its range are seen.
#[test]
fn a_retire_elsewhere_costs_no_look_and_one_over_the_view_does() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset;
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_HOST.with(|t| t.set(Some(true)));
    retired::TEST_ON.with(|t| t.set(Some(true)));
    for blood in [true, false] {
        super::blood::TEST_ON.with(|t| t.set(Some(blood)));
        clear();
        let (base, other) = (0x6d00_0000_0000u64, 0x6d80_0000_0000u64);
        hold_import(base, 1 << 20, 3, 0xe000_0000_0000);
        let mut buf = [[0u64; 4]; 3];
        let sa = (buf.as_mut_ptr() as u64 + 31) & !31;
        let stamp = |s: u64| {
            crate::descriptor::test_record(s, View::Constant(base + 0x100, 0x40));
            assert_eq!(stamp_slot(s), Stamp::Done);
            stamped(s)
        };
        assert_eq!(stamp(sa), (0xe000_0000_0100, 0x40));

        hold_import(other, 1 << 20, 4, 0xe100_0000_0000);
        retire_imports(other, other + (1 << 20));
        let t = totals();
        assert_eq!(stamp(sa + 32), (0xe000_0000_0100, 0x40));
        assert_eq!((since(&t, C::RetireScoped), since(&t, C::HostRevalidated), since(&t, C::Readdress)), (1, 0, 0), "blood {blood}");
        // Renewed: the next one is a plain hit.
        stamp(sa + 32);
        assert_eq!((since(&t, C::RetireScoped), since(&t, C::Hit)), (1, 2));

        // A retire in the view's own area that leaves its import alone: looked up once, kept.
        retired::note_ranges(&[(base + 0x8_0000, base + 0x9_0000)]);
        let t = totals();
        assert_eq!(stamp(sa + 32), (0xe000_0000_0100, 0x40));
        assert_eq!((since(&t, C::RetireScoped), since(&t, C::HostRevalidated)), (0, 1));

        // The import moves, and many retires elsewhere follow before the record is met again.
        retire_imports(base, base + (1 << 20));
        hold_import(base, 1 << 20, 5, 0xe200_0000_0000);
        (0..50).for_each(|_| retired::note_ranges(&[(other, other + 1)]));
        let t = totals();
        assert_eq!(stamp(sa + 32), (0xe200_0000_0100, 0x40));
        assert_eq!((since(&t, C::RetireScoped), since(&t, C::Readdress)), (0, 1));
        retire_imports(base, base + (1 << 20));
    }
    super::blood::TEST_ON.with(|t| t.set(None));
    clear();
}

/// Views over imports that are made, moved, cut and retired at random: every slot holds the same words with the
/// shortcut as without it, in both memo backends.
#[test]
fn a_random_import_stream_leaves_the_bytes_of_the_resolve() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset;
    TEST_ON.with(|t| t.set(Some(true)));
    const IMPORTS: u64 = 8;
    // An import each 4 MiB, so that neighbouring imports are not taken for one.
    let (base, span, whole) = (0x6f00_0000_0000u64, 0x40_0000u64, 0x1_0000u64);
    let run = |host: bool, blood: bool, scoped: bool| -> (Vec<(u64, u32)>, u64, u64) {
        TEST_HOST.with(|t| t.set(Some(host)));
        retired::TEST_ON.with(|t| t.set(Some(scoped)));
        super::blood::TEST_ON.with(|t| t.set(Some(blood)));
        clear();
        (0..IMPORTS).for_each(|k| hold_import(base + k * span, whole, 3 + k, 0xe300_0000_0000 + k * (span * 16)));
        let t0 = totals();
        let mut buf = vec![[0u64; 4]; 65];
        let first = (buf.as_mut_ptr() as u64 + 31) & !31;
        let (mut rng, mut out) = (0x1234_5678_9abc_def1u64, Vec::new());
        for i in 0..12_000u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            // Scattered views, then runs of 16 over one import.
            let k = if i < 6_000 { (rng >> 8) % IMPORTS } else { (i / 16 * 5) % IMPORTS };
            let at = base + k * span;
            match rng % 50 {
                0 => drop(retire_imports(at, at + span)),
                // Whole or cut short, at one of four addresses (one of them the first).
                1 | 2 => {
                    retire_imports(at, at + span);
                    let len = if rng & (1 << 30) != 0 { whole } else { whole / 2 };
                    hold_import(at, len, 3 + k, 0xe300_0000_0000 + k * (span * 16) + ((rng >> 32) % 4) * span * 2);
                }
                _ => {
                    let slot = first + ((rng >> 40) % 64) * 32;
                    let view = (rng >> 20) % 12;
                    crate::descriptor::test_record(slot, View::Constant(at + view * 0x1500, 0x40 << (view % 4)));
                    let _ = stamp_slot(slot);
                    out.push(stamped(slot));
                }
            }
        }
        retire_imports(base, base + IMPORTS * span);
        (out, since(&t0, C::HostRevalidated), since(&t0, C::RetireScoped))
    };
    for blood in [true, false] {
        let (old, none, _) = run(false, blood, false);
        let (new, kept, zero) = run(true, blood, false);
        assert_eq!((none, zero), (0, 0));
        assert!(kept > 100, "{kept} kept: the stream must take the shortcut");
        assert_eq!(new, old, "blood {blood}");
        let (new, looked, scoped) = run(true, blood, true);
        assert!(scoped > 100 && looked < kept / 4, "{scoped} without a look, {looked} of {kept} with one");
        assert_eq!(new, old, "scoped, blood {blood}");
    }
    super::blood::TEST_ON.with(|t| t.set(None));
    clear();
}

/// Five threads over fixed views of 600 imports while an unrelated import comes and goes, as a streaming frame does:
/// `cargo nextest run -p victory-gpu --run-ignored only bench_readdress --no-capture`
#[test]
#[ignore = "timing: ns per memo hit after a retire elsewhere, resolve against revalidation, 1 and 5 threads"]
fn bench_readdress() {
    let _serial = crate::test_serial::lock();
    const IMPORTS: u64 = 600;
    const VIEWS: u64 = 4_096;
    let (base, span) = (0x6f80_0000_0000u64, 0x40_0000u64);
    (0..IMPORTS).for_each(|k| hold_import(base + k * span, span, 3 + k, 0xe400_0000_0000 + k * span * 2));
    let other = 0x6e80_0000_0000u64;
    for (name, imports_near) in [("views of all imports in turn", IMPORTS), ("runs of 8 views an import", IMPORTS / 8)] {
        for threads in [1u64, 5] {
            let ns = |(host, scoped): (bool, bool)| -> f64 {
                let gate = &std::sync::Barrier::new(threads as usize);
                std::thread::scope(|s| {
                    let all: Vec<_> = (0..threads)
                        .map(|t| {
                            s.spawn(move || {
                                TEST_ON.with(|t| t.set(Some(true)));
                                TEST_HOST.with(|t| t.set(Some(host)));
                                retired::TEST_ON.with(|t| t.set(Some(scoped)));
                                let mut buf = vec![[0u64; 4]; VIEWS as usize + 1];
                                let first = (buf.as_mut_ptr() as u64 + 31) & !31;
                                for i in 0..VIEWS {
                                    let k = if imports_near == IMPORTS { (i * 37) % IMPORTS } else { (i / 8 * 37) % IMPORTS };
                                    let at = base + k * span + ((i * 0x1100 + t * 0x100) & (span - 1) & !0xff);
                                    crate::descriptor::test_record(first + i * 32, View::Constant(at, 0x100));
                                    let _ = stamp_slot(first + i * 32);
                                }
                                let mut spent = std::time::Duration::ZERO;
                                for _ in 0..12 {
                                    // One retire a round, on one thread: every record of every thread expires.
                                    gate.wait();
                                    if t == 0 {
                                        hold_import(other, 1 << 16, 2, 0xe100_0000_0000);
                                        retire_imports(other, other + (1 << 16));
                                    }
                                    gate.wait();
                                    let at = std::time::Instant::now();
                                    (0..VIEWS).for_each(|i| {
                                        std::hint::black_box(stamp_slot(first + i * 32));
                                    });
                                    spent += at.elapsed();
                                }
                                spent.as_nanos() as f64 / (12 * VIEWS) as f64
                            })
                        })
                        .collect();
                    all.into_iter().map(|h| h.join().unwrap()).sum::<f64>() / threads as f64
                })
            };
            let mut runs: Vec<[f64; 3]> =
                (0..5).map(|_| [(false, false), (true, false), (true, true)].map(&ns)).collect();
            runs.sort_by(|a, b| (a[1] / a[2]).total_cmp(&(b[1] / b[2])));
            let [old, new, scoped] = runs[2];
            println!(
                "{name}, {threads} threads: resolve {old:>6.0} ns, revalidate {new:>6.0} ns, scoped {scoped:>6.0} ns (x{:.2})",
                new / scoped
            );
        }
    }
    retire_imports(base, base + IMPORTS * span);
}
