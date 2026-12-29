//! `VICTORY_LOW_STAMP`: the words, the answers and the table cache's keys of a table stamped with the low pass are those
//! of the same table stamped without it (no key missing), over random tables and random changes of the import table.

use super::*;
use crate::descriptor::View;
use crate::list::stamp_cbv::placed_tests::{buffer_res, buffer_view};
use crate::list::stamp_cbv::tests::Rng;
use crate::list::{table_cache, table_shared};
use crate::resource::{self, ResourceDesc, devmem_publish, devmem_retract, hold_import, hold_import_at, retire_imports};
use crate::target::Plane;

/// The arena of the title: 185 MiB up to 4 GiB.
const LO: u64 = 0xf470_0000;
const HI: u64 = 1 << 32;
const PAGE: u64 = 0x1_0000;
/// A placed heap elsewhere (the old way's).
const HIGH: u64 = 0x00c0_0000_0000;
const SLOTS: usize = 16;

/// `(unordered, buffer bytes, first element, count, stride, raw)`: the first has no bytes.
const SPECS: [(bool, u64, u64, u32, u32, bool); 7] = [
    (false, 1 << 16, 1 << 14, 0, 4, false),
    (false, 1 << 18, 0, 64, 16, false),
    (false, 1 << 16, 4, 0, 32, false),
    (false, 1 << 16, 0, 0, 0, true),
    (true, 1 << 18, 0, 128, 8, false),
    (true, 1 << 27, 2, 4_000_000, 16, false),
    (true, 1 << 16, 1, 99_999, 4, false),
];

fn placed_view(spec: usize, addr: u64) -> View {
    let (unordered, width, first, count, stride, raw) = SPECS[spec];
    View::Placed(unordered, buffer_res(width), buffer_view(unordered, addr, first, count, stride, raw))
}

fn lay_out(round: u64) {
    retire_imports(LO - (1 << 20), HI + (1 << 20));
    retire_imports(HIGH, HIGH + (8 << 20));
    hold_import(LO, HI - LO, 61, 0x7b40_0000 + round * 0x1_0000_0000);
    hold_import(HIGH, 4 << 20, 62, 0xd100_0000_0000);
}

fn mutate(rng: &mut Rng, round: u64, shadow: &mut Option<(u64, u64)>) {
    // Near the addresses the tables draw from.
    let at = LO + rng.below(0x40) * PAGE;
    let len = (1 + rng.below(4)) * PAGE;
    let dev = 0xd900_0000_0000 + round * 0x10_0000_0000 + rng.below(1 << 20) * PAGE;
    match rng.below(7) {
        0 => drop(retire_imports(at, at + len)),
        1 => {
            retire_imports(at, at + len);
            hold_import(at, len, 71, dev);
        }
        2 => hold_import_at(at, len, 72, dev, PAGE),
        // A shadow of a few bytes comes, or goes and leaves its hole.
        3 | 4 => match shadow.take() {
            Some((a, l)) => devmem_retract(a, l, true),
            None => {
                let (a, l) = (at + rng.below(0x100) * 16, 16 + rng.below(0x200) * 16);
                devmem_publish(a, l, 73, dev, 0);
                *shadow = Some((a, l));
            }
        },
        // The arena imported again elsewhere, whole.
        5 => {
            hold_import(LO, HI - LO, 74 + rng.below(4), 0x1_0000_0000 * (3 + rng.below(9)) + 0x40_0000);
            *shadow = None;
        }
        // An import nothing low names: a generation moves, no answer does.
        _ => hold_import(HIGH + (5 << 20) + rng.below(16) * PAGE, PAGE, 75, dev),
    }
}

fn low_address(rng: &mut Rng) -> u64 {
    match rng.below(24) {
        0 => LO - 0x2000 + rng.below(0x4000),
        1 => HI - 0x2_0000 + rng.below(0x4_0000),
        2 => 0,
        _ => LO + rng.below(0x40 * PAGE) / 16 * 16,
    }
}

type Row = (bool, u64, Vec<[u8; 32]>, Vec<usize>);

fn disable_dxr_host() {
    // SAFETY: called before `dxr_host::enabled()` initializes its `OnceLock` (each nextest test runs in its own process).
    unsafe { std::env::set_var("VICTORY_HOST_RT", "0") };
}

/// One run of the sequence: per bind its answers, its bytes and the texture keys it told the table cache.
fn transcript(low: bool, record: bool, seed: u64, round: u64, objects: &[usize]) -> Vec<Row> {
    disable_dxr_host();
    TEST_ON.with(|t| t.set(Some(low)));
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    TEST_PLACED.with(|m| m.set(Some(Mode::Front)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
    stamp_memo::clear();
    clear();
    clear_low();
    placed::clear();
    lay_out(round);
    let mem = vec![[0u64; 4]; SLOTS + 1];
    let table = (mem.as_ptr() as u64 + 31) & !31;
    let mut rng = Rng(seed);
    let mut shadow = None;
    let mut out = Vec::new();
    for step in 0..1200 {
        if step % 5 == 0 {
            mutate(&mut rng, round, &mut shadow);
        }
        let n = 1 + rng.below(SLOTS as u64) as usize;
        for i in 0..SLOTS {
            let slot = table + i as u64 * 32;
            if i >= n {
                // SAFETY: a slot of `mem`.
                unsafe { (slot as *mut [u64; 4]).write([0; 4]) };
                continue;
            }
            if rng.below(3) == 0 {
                continue;
            }
            let view = match rng.below(20) {
                0..8 => View::Constant(low_address(&mut rng), [0u32, 16, 256, 4096, 0x2_0000][rng.below(5) as usize]),
                8..14 => placed_view(rng.below(SPECS.len() as u64) as usize, low_address(&mut rng)),
                14 => View::Constant(HIGH + rng.below(1 << 20) / 256 * 256, 256),
                15 => placed_view(1, HIGH + rng.below(1 << 20) / 256 * 256),
                16 | 17 => View::Shader(objects[rng.below(objects.len() as u64) as usize], None),
                18 => {
                    // SAFETY: a slot of `mem`.
                    unsafe { (slot as *mut [u64; 4]).write([0; 4]) };
                    continue;
                }
                _ => {
                    // The title's own data: ends the table.
                    // SAFETY: a slot of `mem`.
                    unsafe { (slot as *mut [u64; 4]).write([0x3f80_0000_3f80_0000; 4]) };
                    continue;
                }
            };
            crate::descriptor::test_record(slot, view);
        }
        table_shared::set_recording_for_test(record);
        let s = table_cache::stamp_table_with_fill(table, SLOTS as u64, true, None);
        let mut keys = table_shared::used_for_test();
        keys.sort_unstable();
        table_shared::set_recording_for_test(false);
        // SAFETY: the slots of `mem`.
        let bytes = (0..SLOTS).map(|i| unsafe { ((table + i as u64 * 32) as *const [u8; 32]).read() }).collect();
        out.push((s.settled, s.len, bytes, keys));
    }
    if let Some((a, l)) = shadow {
        devmem_retract(a, l, true);
    }
    retire_imports(LO - (1 << 20), HI + (1 << 20));
    retire_imports(HIGH, HIGH + (8 << 20));
    stamp_memo::clear();
    clear();
    clear_low();
    placed::clear();
    switches_off();
    out
}

pub(super) fn switches_off() {
    TEST_ON.with(|t| t.set(None));
    TEST_MODE.with(|m| m.set(None));
    TEST_PLACED.with(|m| m.set(None));
    stamp_memo::TEST_ON.with(|t| t.set(None));
    stamp_memo::blood::TEST_ON.with(|t| t.set(None));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
}

#[test]
fn a_table_stamped_with_the_low_pass_is_the_table_stamped_without_it() {
    let _serial = crate::test_serial::lock();
    let mut objects: Vec<usize> = (0..6).map(|_| resource::test_buffer(4096) as usize).collect();
    let textures: Vec<usize> = (0..6)
        .map(|k| {
            let t = resource::test_committed(ResourceDesc::sampled(28, 64, 64));
            let mem = resource::texture_memory(t).map(|(p, d)| (p as usize, d));
            crate::pipeline::vulkan::test_seed_sampled_slot_with(t as usize, Plane::Default, 0, 1 + k as u32, mem);
            t as usize
        })
        .collect();
    objects.extend(&textures);
    let before = low_totals();
    for (round, seed) in [0x9e37_79b9_7f4a_7c15u64, 0x1234_5678_9abc_def1, 0xdead_beef_cafe_f00d, 77, 4242].into_iter().enumerate() {
        for record in [false, true] {
            let old = transcript(false, record, seed, round as u64, &objects);
            let new = transcript(true, record, seed, round as u64, &objects);
            for (i, (o, n)) in old.iter().zip(&new).enumerate() {
                assert_eq!((o.0, o.1), (n.0, n.1), "bind {i} of seed {seed:#x} (recording {record}): the answers differ");
                for s in 0..SLOTS {
                    assert_eq!(o.2[s], n.2[s], "bind {i} slot {s} of seed {seed:#x} (recording {record}): the bytes differ");
                }
                // A memo hit of a buffer SRV tells no key and a run hit tells its address: the low pass always tells it, so
                // it may tell more than the old way did, never less.
                assert!(o.3.iter().all(|k| n.3.contains(k)), "bind {i} of seed {seed:#x}: a key is missing: {:x?} {:x?}", o.3, n.3);
            }
        }
    }
    for &t in &textures {
        crate::pipeline::vulkan::forget_texture_slots(t);
    }
    let d: Vec<u64> = low_totals().iter().zip(before).map(|(a, b)| a - b).collect();
    println!("{:?}", NAMES.iter().zip(&d).collect::<Vec<_>>());
    assert!(d[STAMPED] > 10_000 && d[LEFT] > 5_000 && d[WHOLE_TABLES] > 200, "the sequences must reach both ways: {d:?}");
}

fn on() {
    disable_dxr_host();
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    TEST_PLACED.with(|m| m.set(Some(Mode::Front)));
    clear();
    clear_low();
}

fn device(slot: u64) -> u64 {
    // SAFETY: a slot of the test's table.
    unsafe { ((slot + 16) as *const u64).read() }
}

/// A shadow that lands between the walk's stamps and its last check, and one that lands after it.
#[test]
fn a_range_taken_out_during_the_walk_goes_the_old_way_and_one_taken_out_later_makes_tables_stale() {
    let _serial = crate::test_serial::lock();
    lay_out(1);
    on();
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
    stamp_memo::clear();
    let mem = vec![[0u64; 4]; 5];
    let table = (mem.as_ptr() as u64 + 31) & !31;
    const AT: u64 = LO + 0x3_0000;
    crate::descriptor::test_record(table, View::Constant(AT, 256));
    crate::descriptor::test_record(table + 32, View::Constant(AT + 0x1_0000, 256));
    TEST_RACE.with(|r| r.set(Some(|| devmem_publish(AT, 256, 73, 0xe100_0000_0000, 0))));
    let s = table_cache::stamp_table_with_fill(table, 4, true, None);
    assert!(s.settled);
    assert_eq!(device(table), 0xe100_0000_0000, "the shadow's address, not the arena's");
    assert_eq!(device(table + 32), AT + 0x1_0000 - LO + 0x1_7b40_0000);

    // Stamped by the walk now; then a shadow over it: every cached table is stale and the next bind has its address.
    let before = table_cache::generation();
    devmem_publish(AT + 0x1_0000, 256, 73, 0xe200_0000_0000, 0);
    assert_ne!(before, table_cache::generation(), "the mark of the low stamp was found");
    table_cache::stamp_table_with_fill(table, 4, true, None);
    assert_eq!(device(table + 32), 0xe200_0000_0000);

    devmem_retract(AT, 256, true);
    devmem_retract(AT + 0x1_0000, 256, true);
    retire_imports(LO, HI);
    retire_imports(HIGH, HIGH + (8 << 20));
    stamp_memo::clear();
    switches_off();
}

#[test]
fn the_fast_keys_are_the_keys_and_the_bytes_of_the_plain_ones() {
    let _serial = crate::test_serial::lock();
    let objects: Vec<usize> = (0..6).map(|_| resource::test_buffer(4096) as usize).collect();
    for (round, seed) in [0x9e37_79b9_7f4a_7c15u64, 77, 4242].into_iter().enumerate() {
        TEST_KEYS_FAST.with(|t| t.set(Some(false)));
        let plain = transcript(true, true, seed, round as u64, &objects);
        TEST_KEYS_FAST.with(|t| t.set(Some(true)));
        let fast = transcript(true, true, seed, round as u64, &objects);
        assert!(plain == fast, "seed {seed:#x}");
    }
    TEST_KEYS_FAST.with(|t| t.set(None));
}

/// A buffer SRV over an address the GPU wrote: both ways tell the writer's key beside the address.
#[test]
fn the_fast_keys_tell_the_key_of_a_written_alias() {
    let _serial = crate::test_serial::lock();
    lay_out(1);
    on();
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
    stamp_memo::clear();
    let stamped = low_totals()[STAMPED];
    const AT: u64 = LO + 0x5_0000;
    const KEY: usize = 0x0bad_5eed_0000;
    let mem = vec![[0u64; 4]; 3];
    let table = (mem.as_ptr() as u64 + 31) & !31;
    let view = View::Placed(false, buffer_res(1 << 16), buffer_view(false, AT, 0, 64, 16, false));
    crate::descriptor::test_record(table, view);
    // SAFETY: the record just written.
    let words = unsafe { (table as *const [u32; 3]).read_unaligned() };
    let id = crate::descriptor::placed_record(words).expect("a placed record").0;
    let desc = placed::shape(id).expect("a buffer shape").desc;
    crate::hazard::note_bind(crate::hazard::Side::Storage, KEY, AT, &desc, "test");
    assert_eq!(crate::hazard::placed_owner(AT, &desc), KEY);
    for fast in [false, true] {
        TEST_KEYS_FAST.with(|t| t.set(Some(fast)));
        let view = View::Placed(false, buffer_res(1 << 16), buffer_view(false, AT, 0, 64, 16, false));
        crate::descriptor::test_record(table, view);
        table_shared::set_recording_for_test(true);
        table_cache::stamp_table_with_fill(table, 1, true, None);
        let mut keys = table_shared::used_for_test();
        keys.sort_unstable();
        table_shared::set_recording_for_test(false);
        let mut want = vec![AT as usize, KEY];
        want.sort_unstable();
        assert_eq!(keys, want, "fast {fast}");
    }
    assert!(low_totals()[STAMPED] >= stamped + 2, "the low pass stamped both");
    TEST_KEYS_FAST.with(|t| t.set(None));
    crate::hazard::forget(KEY);
    retire_imports(LO - (1 << 20), HI + (1 << 20));
    retire_imports(HIGH, HIGH + (8 << 20));
    clear();
    clear_low();
    placed::clear();
    switches_off();
}

#[test]
fn stamp_fast_matches_off_on_mixed_tables() {
    let _serial = crate::test_serial::lock();
    let objects: Vec<usize> = (0..8).map(|_| resource::test_buffer(4096) as usize).collect();
    TEST_KEYS_FAST.with(|t| t.set(Some(true)));
    crate::counters::memory::STAMP_BATCH_TEST.with(|t| t.set(Some(true)));
    for (round, seed) in [0x1234_5678_9abc_def0u64, 99, 7777].into_iter().enumerate() {
        TEST_STAMP_FAST.with(|t| t.set(Some(false)));
        let plain = transcript(true, true, seed, round as u64, &objects);
        TEST_STAMP_FAST.with(|t| t.set(Some(true)));
        let fast = transcript(true, true, seed, round as u64, &objects);
        assert!(plain == fast, "seed {seed:#x}");
    }
    TEST_STAMP_FAST.with(|t| t.set(None));
    TEST_KEYS_FAST.with(|t| t.set(None));
    crate::counters::memory::STAMP_BATCH_TEST.with(|t| t.set(None));
}

#[test]
fn write_low_slot_handles_held_unsealed_changed_and_unaligned() {
    let _serial = crate::test_serial::lock();
    for align_off in [0u64, 8u64, 4u64] {
        let mem = vec![[0u64; 4]; 3];
        let slot = ((mem.as_ptr() as u64 + 31) & !31) + align_off;
        let view = View::Constant(LO, 256);
        crate::descriptor::test_record(slot, view);
        // SAFETY: record just written.
        let words = unsafe { (slot as *const [u32; 3]).read_unaligned() };
        assert_eq!(
            stamp_cas::write_low_slot(slot, words, 0x7b40_0000, 256, 16),
            stamp_cas::LowWrite::Written(16),
            "off {align_off}"
        );
        // SAFETY: reading stamped words.
        assert_eq!(unsafe { ((slot + 12) as *const u32).read_unaligned() }, 256);
        assert_eq!(unsafe { ((slot + 16) as *const u64).read_unaligned() }, 0x7b40_0000);
        assert_eq!(unsafe { ((slot + 24) as *const u32).read_unaligned() }, 16);
        // Second call finds the exact stamped words on aligned slots; unaligned fallback writes again (matching `holds`).
        let second = if align_off.is_multiple_of(8) {
            stamp_cas::LowWrite::Held
        } else {
            stamp_cas::LowWrite::Written(16)
        };
        assert_eq!(
            stamp_cas::write_low_slot(slot, words, 0x7b40_0000, 256, 16),
            second,
            "off {align_off}"
        );
        // Broken seal refuses write without modifying +16/+24.
        unsafe { ((slot + 28) as *mut u32).write_unaligned(0xdead_beef) };
        assert_eq!(
            stamp_cas::write_low_slot(slot, words, 0x7b50_0000, 512, 32),
            stamp_cas::LowWrite::Unsealed,
            "off {align_off}"
        );
        assert_eq!(unsafe { ((slot + 16) as *const u64).read_unaligned() }, 0x7b40_0000);
        // Changed header reports Changed.
        let mut stale = words;
        stale[1] ^= 1;
        assert_eq!(
            stamp_cas::write_low_slot(slot, stale, 0x7b50_0000, 512, 32),
            stamp_cas::LowWrite::Changed,
            "off {align_off}"
        );
    }
}
