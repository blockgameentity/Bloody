//! `VICTORY_STAMP_FRAME_KEEP`: the bytes the whole stamp leaves, whatever retires, moves or is rewritten in between.

use super::*;
use crate::descriptor::View;
use crate::list::stamp::{owned, stamp_slot};
use crate::list::{stamp_memo, stamp_witness, table_cache, table_shared};
use crate::phys::vram_tiles;
use crate::pipeline::vulkan as slots;
use crate::resource::{ResourceDesc, hold_import, retire_imports};
use crate::target::Plane;

const EMPTY_SLOT: Slot = Slot([0; 8]);
const MOST: usize = 16;
const CB: u64 = 0x6500_0000_0000;
const CB_SIZE: u64 = 16 << 20;
const CB_DEV: [u64; 2] = [0xc500_0000_0000, 0xc600_0000_0000];
const TEX: u64 = 0x7500_0000_0000;
const TEX_DEV: [u64; 2] = [0xc700_0000_0000, 0xc780_0000_0000];
const PLACED: u64 = 16;
const OBJECTS: usize = 12;
const DXGI: u32 = 28;

#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C, align(32))]
struct Slot([u32; 8]);

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// How a run stamps.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Path {
    /// No memo at all: every stamp goes the whole way.
    Whole,
    Off,
    On,
}

fn record(view: View) -> Slot {
    let mut slot = EMPTY_SLOT;
    crate::descriptor::test_record(std::ptr::from_mut(&mut slot) as u64, view);
    // SAFETY: `slot` is alive; the record was written through its address.
    unsafe { std::ptr::read_volatile(&slot) }
}

fn desc() -> ResourceDesc {
    ResourceDesc::sampled(DXGI, 64, 64)
}

/// A texture of a resource object: odd ones are stored to, even ones sampled.
struct Object {
    res: usize,
    storage: bool,
    record: Slot,
}

impl Object {
    fn view(res: usize, storage: bool) -> Slot {
        let mut view = [0u32; 10];
        (view[0], view[1]) = (DXGI, 4);
        record(if storage { View::Unordered(res, 0, Some(view)) } else { View::Shader(res, None) })
    }
    fn new(storage: bool, slot: u32) -> Self {
        let res = crate::resource::test_committed(desc()) as usize;
        let o = Object { res, storage, record: Self::view(res, storage) };
        o.seed(slot);
        o
    }
    fn memory(&self) -> u64 {
        crate::resource::texture_memory(self.res as crate::object::This).unwrap().0 as u64
    }
    fn seed(&self, slot: u32) {
        if self.storage {
            slots::test_seed_storage_slot(self.res, DXGI, slot, Some(desc()));
        } else {
            slots::test_seed_sampled_slot_with(self.res, Plane::Default, 0, slot, Some((self.memory() as usize, desc())));
        }
    }
    /// What `target::made::retire` does to the slots of an image.
    fn retire(&self) {
        slots::forget_texture_slots(self.res);
        table_shared::bump_key(self.res);
    }
}

struct Reset;
impl Reset {
    fn new(path: Path) -> Self {
        stamp_memo::TEST_ON.with(|t| t.set(Some(path != Path::Whole)));
        stamp_witness::TEST_ON.with(|t| t.set(Some(false)));
        TEST_ON.with(|t| t.set(Some(path == Path::On)));
        TEST_TOUCH.with(|t| t.set(Some(slots::test_has_slots)));
        TEST_HITS.with(|t| t.set(0));
        stamp_memo::clear();
        clear();
        Reset
    }
}
impl Drop for Reset {
    fn drop(&mut self) {
        stamp_memo::TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
        stamp_witness::TEST_ON.with(|t| t.set(None));
        TEST_ON.with(|t| t.set(None));
        TEST_TOUCH.with(|t| t.set(None));
        stamp_memo::clear();
        clear();
    }
}

/// The part of a slot that is a stamp: its record differs between runs (table entries are handed out anew).
fn stamped(s: &Slot, at: u64) -> ([u32; 4], bool) {
    ([s.0[3], s.0[4], s.0[5], s.0[6]], owned(at))
}

type Step = (Vec<([u32; 4], bool)>, u64, bool);

/// Random tables under random changes; what each step's table held after its stamp, and the hits of the new path.
fn run(seed: u64, path: Path, blood: bool, dirty: bool) -> (Vec<Step>, u64) {
    let _reset = Reset::new(path);
    stamp_memo::blood::TEST_ON.with(|t| t.set(Some(blood)));
    stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(blood)));
    let mut rng = Rng(seed);
    let (mut cb_dev, mut tex_dev) = (0, 0);
    hold_import(CB, CB_SIZE, 41, CB_DEV[0]);
    hold_import(TEX, PLACED << 16, 42, TEX_DEV[0]);
    let constants: Vec<Slot> = (0..128).map(|k| record(View::Constant(CB + k * 512, 256))).collect();
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let words: [u32; 14] = unsafe { std::mem::transmute(desc()) };
    let placed: Vec<Slot> = (0..PLACED)
        .map(|k| {
            let at = TEX + (k << 16);
            slots::test_seed_placed_slot(at, &desc(), 0, DXGI, victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 100 + k as u32);
            let mut view = [0u32; 16];
            (view[0], view[1]) = (DXGI, 4);
            (view[10], view[11]) = (at as u32, (at >> 32) as u32);
            record(View::Placed(false, words, view))
        })
        .collect();
    // Never the same slot number twice in a run, so a kept old one shows.
    let mut next = 100u32;
    let mut slot_no = || {
        next += 1;
        next
    };
    let mut objects: Vec<Object> = (0..OBJECTS).map(|i| Object::new(i % 2 == 1, slot_no())).collect();
    // Records whose resource was released: the title may still hold copies of them.
    let mut dead: Vec<Slot> = Vec::new();
    let mut table = vec![EMPTY_SLOT; MOST];
    let mut out = Vec::new();
    for step in 0..700 {
        let which = rng.below(OBJECTS as u64) as usize;
        match rng.below(16) {
            0..=4 => crate::frame::test_advance(),
            // The image is retired and bound again elsewhere, or not yet.
            5 | 6 => {
                objects[which].retire();
                let slot = slot_no();
                if rng.below(3) != 0 {
                    objects[which].seed(slot);
                }
            }
            // Bound at last, or a remake in a new slot.
            7 => {
                objects[which].retire();
                objects[which].seed(slot_no());
            }
            // The resource is released, and another one is made at its address.
            8 => {
                let o = &mut objects[which];
                dead.push(o.record);
                crate::descriptor::forget(o.res);
                o.retire();
                o.record = Object::view(o.res, o.storage);
                o.seed(slot_no());
            }
            // Imports move, of buffers and of placed textures.
            9 => {
                cb_dev ^= 1;
                retire_imports(CB, CB + CB_SIZE);
                hold_import(CB, CB_SIZE, 41, CB_DEV[cb_dev]);
                stamp_memo::note_import_retired();
            }
            10 => {
                tex_dev ^= 1;
                retire_imports(TEX, TEX + (PLACED << 16));
                hold_import(TEX, PLACED << 16, 42, TEX_DEV[tex_dev]);
                stamp_memo::note_import_retired();
            }
            // Tiles promoted and sent home: a publish, over none, some or all pages of the textures and of buffers.
            11 | 12 => {
                let mut pages: Vec<u64> = (0..PLACED).map(|k| TEX + (k << 16)).chain((0..8).map(|k| CB + (k << 16))).collect();
                pages.retain(|_| rng.below(3) == 0);
                pages.sort_unstable();
                vram_tiles::test_protect(&pages);
                stamp_memo::note_import_retired();
            }
            13 => table_cache::bump_texture((TEX + (rng.below(PLACED) << 16)) as usize),
            // The CPU rewrites a sampled texture's memory: the next whole stamp takes the mark and drops the slot.
            14 if dirty && rng.below(4) == 0 => {
                let o = &objects[which & !1];
                let at = o.memory();
                crate::target::test_mark_uploaded(o.res, at, 64 * 64 * 4, &desc());
                // SAFETY: the resource's own memory.
                unsafe { std::ptr::write_bytes(at as *mut u8, step as u8 | 1, 4096) };
                crate::target::memory_changed(at, at + 4096);
                // Past the quiet time, so both runs take the mark at their next whole stamp.
                std::thread::sleep(std::time::Duration::from_millis(60));
            }
            // The title maps one: its CPU writes are looked for at every bind from now on.
            15 if rng.below(20) == 0 => {
                crate::target::note_mapped(objects[which].res);
            }
            _ => {}
        }
        if step == 0 || rng.below(4) != 0 {
            for slot in &mut table {
                let mut pick = |from: &[Slot]| from[rng.below(from.len() as u64) as usize];
                let kind = pick(&[Slot([0; 8]), Slot([1; 8]), Slot([2; 8]), Slot([3; 8]), Slot([3; 8]), Slot([3; 8])]).0[0];
                *slot = match kind {
                    0 if !dead.is_empty() => pick(&dead),
                    0 | 1 => pick(&constants),
                    2 => pick(&placed),
                    _ => objects[rng.below(OBJECTS as u64) as usize].record,
                };
            }
        }
        let n = 1 + rng.below(MOST as u64);
        let scanned = table_cache::stamp_table(table.as_mut_ptr() as u64, n);
        let bytes = (0..MOST)
            .map(|i| {
                // SAFETY: `table` is alive; the stamps went through its address.
                let at = unsafe { table.as_ptr().add(i) };
                stamped(&unsafe { std::ptr::read_volatile(at) }, at as u64)
            })
            .collect();
        out.push((bytes, scanned.len, scanned.settled));
        // A stamp that took a mark retired the image: the tests have none, so its retire count is stepped here.
        for o in &objects {
            if dirty && !slots::test_has_slots(o.res) {
                table_shared::bump_key(o.res);
            }
        }
    }
    vram_tiles::test_protect(&[]);
    for o in &objects {
        crate::target::retire_resource(o.res);
        o.retire();
        crate::descriptor::forget(o.res);
    }
    for k in 0..PLACED {
        slots::forget_texture_slots((TEX + (k << 16)) as usize);
    }
    retire_imports(CB, CB + CB_SIZE);
    retire_imports(TEX, TEX + (PLACED << 16));
    (out, TEST_HITS.with(Cell::get))
}

fn same(a: &[Step], b: &[Step], what: &str) {
    assert_eq!(a.len(), b.len());
    for (step, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a, b, "{what}: step {step}");
    }
}

/// Retires, remakes, releases, moved imports, tiles published over the tables' memory, mapped textures and frames: the
/// stamps are those of a run without the switch and of one where every stamp goes the whole way.
#[test]
fn random_tables_hold_the_bytes_of_whole_stamps() {
    let _serial = crate::test_serial::lock();
    let mut hits = 0;
    for seed in 1..=24u64 {
        let seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let (whole, _) = run(seed, Path::Whole, false, false);
        for blood in [false, true] {
            let (off, none) = run(seed, Path::Off, blood, false);
            assert_eq!(none, 0, "off keeps nothing");
            let (on, n) = run(seed, Path::On, blood, false);
            hits += n;
            same(&off, &whole, &format!("seed {seed:#x} blood {blood}: off against whole stamps"));
            same(&on, &whole, &format!("seed {seed:#x} blood {blood}: on against whole stamps"));
        }
    }
    assert!(hits > 10_000, "the new path hardly ran: {hits}");
}

/// The same with memory the CPU rewrites under a texture.
#[test]
fn random_tables_with_rewritten_textures_hold_the_bytes_of_the_old_path() {
    let _serial = crate::test_serial::lock();
    let mut hits = 0;
    for seed in [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344, 0xa409_3822_299f_31d0] {
        let (off, _) = run(seed, Path::Off, true, true);
        let (on, n) = run(seed, Path::On, true, true);
        hits += n;
        same(&on, &off, &format!("seed {seed:#x}"));
    }
    assert!(hits > 500, "{hits}");
}

/// Threads stamp while another retires the image and binds it again: a stamp begun after a retire was done never
/// writes the slot from before it. The stamp memo is off, so every answer is the new path's or a whole stamp's.
#[test]
fn a_stamp_after_a_retire_never_writes_the_old_slot() {
    let (hits, old) = race(true, false);
    assert!(hits > 100, "the new path hardly ran: {hits}");
    assert_eq!(old, 0, "old slots written");
}

/// The same race against the stamp memo alone, the switch off: `Fill::keep` read the retire counts after it had
/// compared the retire generation, so a retire between the two was remembered as already seen (until 2026-12-26).
#[test]
fn the_stamp_memo_alone_keeps_an_old_slot() {
    let (hits, old) = race(false, true);
    assert_eq!(hits, 0);
    assert_eq!(old, 0, "old slots written");
}

/// Hits of the new path, and stamps that wrote a slot from before a finished retire.
fn race(on: bool, memo: bool) -> (u64, u64) {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new(if on { Path::On } else { Path::Off });
    let objects: Vec<Object> = (0..2).map(|i| Object::new(i == 1, 1000)).collect();
    let (oldest, done) = ([const { AtomicU32::new(1000) }; 2], AtomicBool::new(false));
    let (hits, old) = std::thread::scope(|t| {
        let stampers: Vec<_> = (0..4)
            .map(|_| {
                let (objects, oldest, done) = (&objects, &oldest, &done);
                t.spawn(move || {
                    let _reset = Reset::new(if on { Path::On } else { Path::Off });
                    stamp_memo::TEST_ON.with(|t| t.set(Some(memo)));
                    let mut old = 0u64;
                    while !done.load(SeqCst) {
                        for (o, oldest) in objects.iter().zip(oldest) {
                            let at = oldest.load(SeqCst);
                            let mut slot = o.record;
                            stamp_slot(std::ptr::from_mut(&mut slot) as u64);
                            // SAFETY: `slot` is alive; the stamp went through its address.
                            let got = unsafe { std::ptr::read_volatile(&slot) }.0[6] & 0xffff;
                            old += u64::from(got != 0 && got < at);
                        }
                    }
                    (TEST_HITS.with(Cell::get), old)
                })
            })
            .collect();
        for slot in 1001..9000 {
            let o = (slot & 1) as usize;
            objects[o].retire();
            objects[o].seed(slot);
            oldest[o].store(slot, SeqCst);
            if slot % 3 == 0 {
                crate::frame::test_advance();
            }
            if slot % 16 == 0 {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
        done.store(true, SeqCst);
        stampers.into_iter().map(|s| s.join().unwrap()).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    });
    for o in &objects {
        o.retire();
        crate::descriptor::forget(o.res);
    }
    (hits, old)
}
