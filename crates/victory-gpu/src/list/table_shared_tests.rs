use super::*;
use crate::descriptor::View;

#[test]
fn rejected_table_depends_only_on_the_readable_probe() {
    let _serial = crate::test_serial::lock();
    let slots = [[0u32; 8]; 256];
    let addr = slots.as_ptr() as u64;
    for max in [1, 3, 4, 256] {
        let scan = super::super::table_cache::stamp_table(addr, max);
        assert!(scan.settled);
        assert_eq!(scan.len, max.min(4));
    }
}

/// `n` tables of `slots` constant views each, 32-byte aligned, in one block
/// (one spare slot of zeros after each table, then a stop word).
struct Tables {
    mem: Vec<[u32; 8]>,
    slots: usize,
}

impl Tables {
    fn new(n: usize, slots: usize) -> Self {
        let stride = slots + 2;
        // Pad with 256 trailing slots (8 KiB) so `max_slots_at` always caps at 256
        // even if subsequent Windows heap allocations commit adjacent pages.
        let mem = vec![[0u32; 8]; n * stride + 258];
        let t = Tables { mem, slots };
        for k in 0..n {
            for i in 0..slots {
                // Below 0x10000: no import is asked for, so the stamp writes
                // the size and a zero address (a conservative cost: a run's
                // stamps also look the import table up).
                crate::descriptor::test_record(t.slot(k, i), View::Constant(0x100 * (i as u64 + 1), 0x40 + i as u32));
            }
            // A stop word after the zero slot: the scan ends there.
            t.word(k, slots + 1)[0] = 0x3f80_0000;
        }
        t
    }

    fn base(&self) -> u64 {
        let p = self.mem.as_ptr() as u64;
        (p + 31) & !31
    }

    fn table(&self, k: usize) -> u64 {
        self.base() + (k * (self.slots + 2) * 32) as u64
    }

    fn slot(&self, k: usize, i: usize) -> u64 {
        self.table(k) + i as u64 * 32
    }

    #[allow(clippy::mut_from_ref)]
    fn word(&self, k: usize, i: usize) -> &mut [u32; 8] {
        // SAFETY: inside `mem` (one spare slot at the end covers the alignment).
        unsafe { &mut *(self.slot(k, i) as *mut [u32; 8]) }
    }
}

fn counts() -> [u64; 4] {
    [HITS.get(), MISS_NEW.get(), MISS_CONTENT.get(), MISS_MEANING.get()]
}

fn delta(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]]
}

#[test]
fn a_table_is_stamped_once_then_hit_until_its_bytes_or_meaning_change() {
    let _serial = crate::test_serial::lock();
    let t = Tables::new(2, 8);
    let table = t.table(0);
    let c0 = counts();
    ensure(table);
    assert_eq!(t.word(0, 3)[3], 0x43, "slot 3 stamped with its size");
    ensure(table);
    ensure(table);
    assert_eq!(delta(c0, counts()), [2, 1, 0, 0], "stamped once, then two hits");

    // A descriptor write elsewhere (or even over it) that leaves the bytes
    // alone is no reason to stamp again: the bytes are what is checked.
    super::super::table_cache::bump_range(table, table + 256);
    let c1 = counts();
    ensure(table);
    assert_eq!(delta(c1, counts()), [1, 0, 0, 0]);

    // The title rewrites a slot: its stamp words are gone, so it is stamped again.
    t.word(0, 5)[3] = 0;
    let c2 = counts();
    ensure(table);
    assert_eq!(delta(c2, counts()), [0, 0, 1, 0]);
    assert_eq!(t.word(0, 5)[3], 0x45, "stamped again");

    // An import retired under one of its slots: stale, though no byte changed.
    super::super::table_cache::bump_meaning_range(t.slot(0, 2), t.slot(0, 2) + 32);
    let c3 = counts();
    ensure(table);
    assert_eq!(delta(c3, counts()), [0, 0, 0, 1]);
    // ... and one under another table is not.
    super::super::table_cache::bump_meaning_range(t.slot(1, 2), t.slot(1, 2) + 32);
    let c4 = counts();
    ensure(table);
    assert_eq!(delta(c4, counts()), [1, 0, 0, 0]);
    // A whole-space bump (an import made) reaches every table.
    super::super::table_cache::bump_generation();
    let c5 = counts();
    ensure(table);
    assert_eq!(delta(c5, counts()), [0, 0, 0, 1]);
}

/// A content miss asks for its old entry's slot digests: a table the fill hook does not tell of (its address is above
/// 2^40) leaves none, so the miss counts "no digests" and stamps whole, as before. Counted apart from a miss whose
/// digests were found but whose entry failed `validate` (`table_shared.slot_{no_digests,invalid}`).
#[test]
fn a_content_miss_says_why_its_slots_could_not_be_skipped() {
    let _serial = crate::test_serial::lock();
    let t = Tables::new(1, 8);
    let table = t.table(0);
    ensure(table);
    let (none, invalid) = (SLOT_NO_DIGESTS.get(), SLOT_INVALID.get());
    t.word(0, 5)[3] = 0;
    let c = counts();
    ensure(table);
    assert_eq!(delta(c, counts()), [0, 0, 1, 0]);
    assert_eq!(t.word(0, 5)[3], 0x45, "stamped whole, as before");
    assert_eq!(SLOT_NO_DIGESTS.get(), none + u64::from(super::super::table_slots::enabled()));
    assert_eq!(SLOT_INVALID.get(), invalid, "no digests: nothing to validate");
}

#[test]
fn a_new_descriptor_past_the_stop_is_seen() {
    let _serial = crate::test_serial::lock();
    let t = Tables::new(1, 4);
    let table = t.table(0);
    ensure(table);
    // The zero slot after the table becomes a view: the table grew.
    crate::descriptor::test_record(t.slot(0, 4), View::Constant(0x900, 0x77));
    let c = counts();
    ensure(table);
    assert_eq!(delta(c, counts()), [0, 0, 1, 0]);
    assert_eq!(t.word(0, 4)[3], 0x77);
}

#[test]
fn a_retired_texture_key_makes_its_tables_stale_and_no_other() {
    let _serial = crate::test_serial::lock();
    let t = Tables::new(1, 4);
    let table = t.table(0);
    let max = super::super::table_cache::max_slots_at(table).unwrap();
    let frame = crate::frame::current();
    let mk = |key: usize| Entry {
        hash: content_hash(table, 6),
        len: 6,
        max: max as u16,
        meaning_gen: super::super::table_cache::meaning_generation(),
        frame,
        tex: [Tex::new(key, KEY_EPOCH[bucket(key)].load(Ordering::Acquire), false)].into_iter().collect(),
    };
    let (mine, other) = (0x7700_0000_0000usize, 0x7700_0001_0000usize);
    assert_ne!(bucket(mine), bucket(other));
    let mut e = mk(mine);
    assert!(check(&mut e, table, max, frame).is_ok());
    bump_key(other);
    assert!(check(&mut e, table, max, frame).is_ok(), "another texture");
    bump_key(mine);
    assert_eq!(check(&mut e, table, max, frame), Err(MissKind::Texture));
    // A volatile texture is stamped again once a frame.
    let mut v = mk(mine);
    v.tex[0].volatile = true;
    assert!(check(&mut v, table, max, frame).is_ok(), "same frame");
    v.frame = frame.wrapping_sub(1);
    assert_eq!(check(&mut v, table, max, frame), Err(MissKind::Frame));
}

#[test]
fn a_texture_noted_while_recording_is_kept_with_its_epoch() {
    let _serial = crate::test_serial::lock();
    note_texture(0x1234_0000, false);
    assert!(USED.with(|u| u.borrow().items.is_empty()), "not recording: nothing kept");
    RECORDING.with(|r| r.set(true));
    note_texture(0x1234_0000, false);
    note_texture(0x1234_0000, false);
    note_texture(0, false);
    RECORDING.with(|r| r.set(false));
    let used: Vec<usize> = USED.with(|u| u.borrow_mut().items.drain(..).map(|t| t.key).collect());
    assert_eq!(used, vec![0x1234_0000], "once, and never key 0");
}

/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_table_binds --no-capture`
#[test]
#[ignore = "timing: prints ns per root-table bind, old path vs shared cache"]
fn bench_table_binds() {
    let _serial = crate::test_serial::lock();
    const N: usize = 256;
    const SLOTS: usize = 48;
    const ROUNDS: usize = 40;
    let t = Tables::new(N, SLOTS);
    // What a list does today on a miss (a fresh list, or after a barrier): the
    // whole table is stamped. `guest-32` in `rr1` missed 676k times.
    let start = std::time::Instant::now();
    for _ in 0..ROUNDS {
        for k in 0..N {
            assert!(super::super::table_cache::stamp_table_slots(t.table(k)));
        }
    }
    let old = start.elapsed().as_nanos() as f64 / (ROUNDS * N) as f64;
    for k in 0..N {
        ensure(t.table(k));
    }
    let c = counts();
    let start = std::time::Instant::now();
    for _ in 0..ROUNDS {
        for k in 0..N {
            ensure(t.table(k));
        }
    }
    let new = start.elapsed().as_nanos() as f64 / (ROUNDS * N) as f64;
    assert_eq!(delta(c, counts())[0], (ROUNDS * N) as u64, "every bind a hit");
    // Four threads binding the same tables at once (the title records on several).
    let start = std::time::Instant::now();
    let base = t.table(0);
    let stride = (SLOTS as u64 + 2) * 32;
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..ROUNDS {
                    for k in 0..N as u64 {
                        ensure(base + k * stride);
                    }
                }
            });
        }
    });
    let threads = start.elapsed().as_nanos() as f64 / (ROUNDS * N) as f64;
    println!(
        "table bind ({SLOTS} constant views): stamp {old:.0} ns ({:.0} ns/slot) | shared hit {new:.0} ns | 4 threads {threads:.0} ns wall per round-bind | {:.1}x",
        old / SLOTS as f64,
        old / new
    );
}

/// `VICTORY_TABLE_SHARED`: a table slot stamped while its buffer had no import
/// holds the title's pointer; the content hash covers those stamped bytes, so
/// only the stamp index can say it went stale. A window over the buffer
/// (`hold_chunk`) reopens it (meaning log), and the next `ensure` stamps the
/// window's device address; a second window elsewhere leaves the table cached.
#[test]
fn a_table_slot_stamped_with_a_title_pointer_is_stamped_again_once_imported() {
    let _serial = crate::test_serial::lock();
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    use crate::resource::{hold_chunk, retire_imports};
    let t = Tables::new(1, 4);
    let table = t.table(0);
    let buf = vec![0u8; 3 * 4096];
    let a = (buf.as_ptr() as u64 + 4095) & !4095;
    crate::descriptor::test_record(t.slot(0, 1), View::Constant(a + 0x40, 0x100));
    let addr = |w: &[u32; 8]| u64::from(w[4]) | u64::from(w[5]) << 32;
    ensure(table);
    assert_eq!(addr(t.word(0, 1)), a + 0x40, "no import: the title's pointer");
    let c0 = counts();
    ensure(table);
    assert_eq!(delta(c0, counts()), [1, 0, 0, 0], "cached");
    hold_chunk(&crate::phys::Place { va_lo: a + 4096, va_hi: a + 8192, buffer: 0xD0, device: 0x9100_0000, into: 0 });
    let c1 = counts();
    ensure(table);
    assert_eq!(delta(c1, counts()), [1, 0, 0, 0], "a window over other bytes changes nothing");
    hold_chunk(&crate::phys::Place { va_lo: a, va_hi: a + 4096, buffer: 0xD1, device: 0x9000_0000, into: 0 });
    let c2 = counts();
    ensure(table);
    assert_eq!(delta(c2, counts()), [0, 0, 0, 1], "stale by meaning, not by bytes");
    assert_eq!(addr(t.word(0, 1)), 0x9000_0040, "the window's device address");
    retire_imports(a, a + 8192);
}

#[test]
fn twelve_texture_entry_stays_inline_and_spilled_buffer_is_reused_on_miss() {
    let _serial = crate::test_serial::lock();
    let tex_of = |n: usize| -> SmallVec<[Tex; 16]> {
        (0..n).map(|i| Tex::new(0x2000 + i * 0x40, key_epoch(0x2000 + i * 0x40), false)).collect()
    };

    // 12 textures stay completely inline (no heap spill).
    USED.with(|u| {
        let mut u = u.borrow_mut();
        u.clear();
        u.items.extend_from_slice(&tex_of(12));
    });
    let tex12 = used_textures(None, None);
    assert_eq!(tex12.len(), 12);
    assert!(!tex12.spilled(), "12 textures must fit inline in SmallVec<[Tex; 16]>");

    let entry = Entry { hash: 0xdead_beef, len: 12, max: 16, meaning_gen: 0, frame: 1, tex: tex12 };
    super::super::table_store::put_with_fill(0x7c00_1000, entry, 0);
    let (loaded, _, _) = super::super::table_store::get_with_fill(0x7c00_1000).expect("stored 12-tex entry");
    assert_eq!(loaded.tex.len(), 12);
    assert!(!loaded.tex.spilled(), "loaded 12-tex entry must remain inline");

    // Simulate a content-miss update: clearing and refilling stays inline with zero spill.
    let mut reused = loaded.tex;
    USED.with(|u| {
        let mut u = u.borrow_mut();
        u.clear();
        u.items.extend_from_slice(&tex_of(12));
    });
    let updated = used_textures(None, Some(reused));
    assert_eq!(updated.len(), 12);
    assert!(!updated.spilled(), "updated 12-tex entry must stay inline");

    // A >16-texture spilled buffer passed back through `reuse` keeps its exact allocation pointer.
    let spilled = tex_of(20);
    assert!(spilled.spilled(), "20 textures spill past inline capacity 16");
    let old_ptr = spilled.as_ptr();
    USED.with(|u| {
        let mut u = u.borrow_mut();
        u.clear();
        u.items.extend_from_slice(&tex_of(18));
    });
    reused = used_textures(None, Some(spilled));
    assert_eq!(reused.len(), 18);
    assert_eq!(reused.as_ptr(), old_ptr, "spilled buffer must be reused in place without reallocating");
}

#[test]
fn sharded_counters_remain_exact_across_threads() {
    let _serial = crate::test_serial::lock();
    let t = Tables::new(4, 4);
    for k in 0..4 {
        ensure(t.table(k));
    }
    let addrs: [u64; 4] = std::array::from_fn(|k| t.table(k));
    let before = counts();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..25 {
                    for &addr in &addrs {
                        ensure(addr);
                    }
                }
            });
        }
    });
    let d = delta(before, counts());
    assert_eq!(d[0], 4 * 25 * 4, "all concurrent lookups hit and summed exactly");
    assert_eq!((d[1], d[2], d[3]), (0, 0, 0));
}

#[test]
fn validate_fuses_epochs_and_volatile_across_frames() {
    let _serial = crate::test_serial::lock();
    let t = Tables::new(1, 4);
    let table = t.table(0);
    let max = super::super::table_cache::max_slots_at(table).unwrap();
    let frame = crate::frame::current();
    let keys = [0x7800_0001_0000usize, 0x7800_0002_0000, 0x7800_0003_0000, 0x7800_0004_0000, 0x7800_0005_0000];
    let mk = |vol_idx: Option<usize>| Entry {
        hash: content_hash(table, 6),
        len: 6,
        max: max as u16,
        meaning_gen: super::super::table_cache::meaning_generation(),
        frame,
        tex: keys
            .iter()
            .enumerate()
            .map(|(i, &k)| Tex::new(k, key_epoch(k), vol_idx == Some(i)))
            .collect(),
    };
    let mut clean = mk(None);
    assert!(validate(&mut clean, table, frame).is_ok());
    assert!(validate(&mut clean, table, frame.wrapping_add(1)).is_ok());
    let mut vol_tail = mk(Some(4));
    assert!(validate(&mut vol_tail, table, frame).is_ok());
    assert_eq!(validate(&mut vol_tail, table, frame.wrapping_add(1)), Err(MissKind::Frame));
    bump_key(keys[4]);
    assert_eq!(validate(&mut clean, table, frame.wrapping_add(1)), Err(MissKind::Texture));
}
