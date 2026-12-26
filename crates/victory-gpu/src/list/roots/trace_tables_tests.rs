//! A verdict marks exactly the slots the plain look at every slot would keep, whatever happened to the table, the records and the watch.
use super::super::trace_bench::placed;
use super::*;
use crate::descriptor::View;
use crate::phys::vram_shadow::counters;

const SLOTS: u64 = 24;
const MOST: u64 = counters::LONGEST;
const AT: u64 = 0x7e70_0000_0000;

#[repr(C, align(64))]
struct Table([[u32; 8]; SLOTS as usize]);

/// The old rule, a lookup a slot.
fn plain(base: u64, watch: &Watch) -> Vec<u64> {
    (0..SLOTS)
        .filter(|slot| {
            // SAFETY: the test's own table.
            let w = unsafe { ((base + slot * 32) as *const [u32; 4]).read() };
            w[3] != 0
                && u64::from(w[3]) <= MOST
                && trace_memo::look_up([w[0], w[1], w[2]]).is_some_and(|(host, len)| watch.holds(host, len))
        })
        .collect()
}

fn put(base: u64, slot: u64, view: View, size: u32, stamp: u32) {
    crate::descriptor::test_record(base + slot * 32, view);
    // SAFETY: the test's own table.
    unsafe { ((base + slot * 32 + 12) as *mut [u32; 2]).write_unaligned([size, stamp]) };
}

#[test]
fn a_verdict_marks_what_a_look_at_every_slot_finds() {
    let _serial = crate::test_serial::lock();
    let mut tables: Vec<Table> = (0..6).map(|_| Table([[0; 8]; SLOTS as usize])).collect();
    let bases: Vec<u64> = tables.iter_mut().map(|t| t.0.as_mut_ptr() as u64).collect();
    let mut buffers: Vec<_> = (0..8).map(|_| crate::resource::test_buffer(512)).collect();
    let host = |b: crate::object::This| {
        let mut one = Table([[0; 8]; SLOTS as usize]);
        let at = one.0.as_mut_ptr() as u64;
        crate::descriptor::test_record(at, View::Shader(b as usize, None));
        // SAFETY: just written.
        trace_memo::look_up(unsafe { (at as *const [u32; 3]).read() }).unwrap()
    };
    let mut seed = 0x355u64;
    let mut rnd = |n: u64| {
        seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (seed >> 33) % n
    };
    let (mut marked, mut watched) = (0, 0u64);
    for step in 0..20_000u32 {
        let base = bases[rnd(6) as usize];
        match rnd(400) {
            0 => {
                let (start, len) = if rnd(2) == 0 { (AT + rnd(64) * 0x1000, 256) } else { host(buffers[rnd(8) as usize]) };
                counters::sighted(start, len, 0);
                watched += 1;
            }
            1 => {
                let i = rnd(8) as usize;
                crate::descriptor::forget(buffers[i] as usize);
                buffers[i] = crate::resource::test_buffer(512);
            }
            2..=80 => {
                let view = match rnd(3) {
                    0 => View::Constant(AT + rnd(64) * 0x1000, 256),
                    1 => placed(rnd(2) == 0, AT + rnd(64) * 0x1000, 16),
                    _ => View::Shader(buffers[rnd(8) as usize] as usize, None),
                };
                put(base, rnd(SLOTS), view, [0, 256, 512, 1 << 20][rnd(4) as usize], step);
            }
            _ => {}
        }
        let watch = counters::watching();
        let got: Vec<u64> = slots(marks(base, SLOTS, MOST, &watch)).collect();
        let want = plain(base, &watch);
        // A mark may outlive its record's entry: the slot goes the old way then. None may be missing.
        assert!(want.iter().all(|s| got.contains(s)), "step {step}: {got:?} misses some of {want:?}");
        for s in got.iter().filter(|s| !want.contains(s)) {
            // SAFETY: the test's own table.
            let w = unsafe { ((base + s * 32) as *const [u32; 3]).read() };
            assert_eq!(trace_memo::look_up(w), None, "step {step}: slot {s} of a live record is marked for nothing");
        }
        marked += want.len();
    }
    assert!(marked > 1_000 && watched > 10, "{marked} {watched}");
    KEEP.with_borrow(|k| assert!(HIT.load(Relaxed) + k.hit > 1_000 && MISS.load(Relaxed) + k.miss > 1_000));
    for b in buffers {
        crate::descriptor::forget(b as usize);
    }
}

#[test]
fn every_slot_has_a_bit_of_its_own() {
    let all: Vec<u64> = slots([u64::MAX; 4]).collect();
    assert_eq!(all, (0..256).collect::<Vec<_>>());
    assert_eq!(slots([1 << 63, 1, 0, 1 << 63]).collect::<Vec<_>>(), [63, 64, 255]);
    assert_eq!(slots([0; 4]).count(), 0);
}
