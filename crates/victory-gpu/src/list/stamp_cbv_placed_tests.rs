//! The lean stamp of a placed buffer view writes the words of the whole stamp: the same random mix of buffer SRVs,
//! buffer UAVs (several shapes: windows, strides, raw) and constant views, ring wraps, addresses no import holds,
//! imports moved, retired and remapped between stamps, is stamped with the switches off and on (lean after the memo,
//! and lean before it), and every slot and every answer is compared.

use super::tests::{Rng, SPAN, lay_out_at, mutate_at};
use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::resource::retire_imports;

/// Below 2^40: the title's placed memory, which a placed record names whole.
pub(super) const PBASE: u64 = 0x00c0_0000_0000;

/// The resource description words of a buffer of `width` bytes.
pub(super) fn buffer_res(width: u64) -> [u32; 14] {
    let mut r = [0u32; 14];
    r[0] = 1;
    r[4] = width as u32;
    r[5] = (width >> 32) as u32;
    r[6] = 1;
    r[7] = 1 | (1 << 16);
    r[9] = 1;
    r
}

/// A buffer view's words: elements `first..first + count` of `stride` bytes (`raw`: a byte-address view of dwords).
pub(super) fn buffer_view(unordered: bool, addr: u64, first: u64, count: u32, stride: u32, raw: bool) -> [u32; 16] {
    let mut v = [0u32; 16];
    v[1] = 1;
    let (at, n, st) = if unordered { (2, 4, 5) } else { (4, 6, 7) };
    v[at] = first as u32;
    v[at + 1] = (first >> 32) as u32;
    v[n] = count;
    v[st] = stride;
    v[8] = u32::from(raw);
    v[10] = addr as u32;
    v[11] = (addr >> 32) as u32;
    v
}

/// The shapes the sequence draws from: `(unordered, buffer bytes, first element, count, stride, raw)`.
const SPECS: [(bool, u64, u64, u32, u32, bool); 7] = [
    (false, 1 << 18, 0, 64, 16, false),
    (false, 1 << 16, 4, 0, 32, false),
    (false, 1 << 20, 3, 1000, 4, false),
    (false, 1 << 16, 0, 0, 0, true),
    (true, 1 << 18, 0, 128, 8, false),
    (true, 1 << 17, 2, 4000, 16, false),
    (true, 1 << 16, 1, 99999, 4, false),
];

fn place_view(spec: usize, addr: u64) -> View {
    let (unordered, width, first, count, stride, raw) = SPECS[spec];
    View::Placed(unordered, buffer_res(width), buffer_view(unordered, addr, first, count, stride, raw))
}

fn disable_dxr_host() {
    // SAFETY: called before `dxr_host::enabled()` initializes its `OnceLock` (each nextest test runs in its own process).
    unsafe { std::env::set_var("VICTORY_HOST_RT", "0") };
}

/// What one run of the sequence left behind: per stamp, its answer and the 32 bytes of its slot.
fn transcript(mode: Mode, seed: u64, memo_on: bool, steps: usize, round: u64) -> Vec<(Stamp, [u8; 32])> {
    disable_dxr_host();
    TEST_MODE.with(|m| m.set(Some(mode)));
    TEST_PLACED.with(|m| m.set(Some(mode)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(memo_on)));
    stamp_memo::clear();
    clear();
    placed::clear();
    lay_out_at(PBASE, round);
    let mut rng = Rng(seed);
    let slots = vec![[0u64; 4]; steps + 1];
    let at = |i: usize| ((slots.as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let mut ring = PBASE + 0x40;
    let mut seen: Vec<(u64, usize)> = Vec::new();
    let mut out = Vec::new();
    for i in 0..steps {
        if rng.below(10) == 0 {
            mutate_at(&mut rng, PBASE, round);
        }
        let spec = rng.below(SPECS.len() as u64 + 2) as usize;
        // A ring of buffers: the next address in order, a jump now and then, a wrap at the end of the span.
        let addr = match rng.below(10) {
            0 if !seen.is_empty() => seen[rng.below(seen.len() as u64) as usize].0,
            1 => PBASE - 0x2000 + rng.below(SPAN + 0x4000),
            2 => 0,
            _ => {
                ring += 0x400 * (1 + rng.below(16));
                if ring + 0x6_0000 >= PBASE + SPAN {
                    ring = PBASE + 0x40;
                }
                ring
            }
        };
        seen.push((addr, spec));
        if spec < SPECS.len() {
            crate::descriptor::test_record(at(i), place_view(spec, addr));
        } else {
            crate::descriptor::test_record(at(i), View::Constant(addr, [64, 256, 0x1000][spec - SPECS.len()]));
        }
        let stamp = stamp_slot(at(i));
        // SAFETY: the slot is 32 bytes of this test's own vector.
        out.push((stamp, unsafe { (at(i) as *const [u8; 32]).read() }));
    }
    retire_imports(PBASE - (1 << 20), PBASE + SPAN + (1 << 22));
    stamp_memo::clear();
    clear();
    placed::clear();
    stamp_memo::TEST_ON.with(|t| t.set(None));
    TEST_MODE.with(|m| m.set(None));
    TEST_PLACED.with(|m| m.set(None));
    out
}

#[test]
fn the_lean_stamp_writes_the_words_of_the_whole_stamp_for_placed_buffer_views() {
    let _serial = crate::test_serial::lock();
    let (mut lean_hits, mut front_hits) = (0, 0);
    for (round, seed) in [0x9e37_79b9_7f4a_7c15u64, 0x1234_5678_9abc_def1, 0xdead_beef_cafe_f00d, 77, 4242].into_iter().enumerate() {
        for memo_on in [true, false] {
            let whole = transcript(Mode::Off, seed, memo_on, 1500, round as u64);
            let before = totals();
            let lean = transcript(Mode::Memo, seed, memo_on, 1500, round as u64);
            lean_hits += totals()[PLACED + RUN_HIT] - before[PLACED + RUN_HIT];
            let before = totals();
            let front = transcript(Mode::Front, seed, memo_on, 1500, round as u64);
            front_hits += totals()[PLACED + RUN_HIT] - before[PLACED + RUN_HIT];
            for (i, ((w, l), f)) in whole.iter().zip(&lean).zip(&front).enumerate() {
                assert_eq!(w, l, "step {i} of seed {seed:#x} (memo {memo_on}): the lean stamp differs from the whole stamp");
                assert_eq!(w, f, "step {i} of seed {seed:#x} (memo {memo_on}): asking the run before the memo differs from the whole stamp");
            }
        }
    }
    assert!(lean_hits > 1000, "the sequences must reach the lean path ({lean_hits} placed run hits)");
    assert!(front_hits > 1000, "the sequences must reach the front path ({front_hits} placed run hits)");
}

#[test]
fn a_texture_shape_is_left_to_the_whole_stamp_and_a_buffer_shape_is_read_once() {
    let _serial = crate::test_serial::lock();
    placed::clear();
    let slots = vec![[0u64; 4]; 4];
    let at = |i: usize| ((slots.as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let tex = crate::resource::ResourceDesc::sampled(28, 64, 64);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res: [u32; 14] = unsafe { std::mem::transmute(tex) };
    let mut v = [0u32; 16];
    v[0] = 28;
    v[1] = 4;
    v[10] = PBASE as u32;
    v[11] = (PBASE >> 32) as u32;
    crate::descriptor::test_record(at(0), View::Placed(false, res, v));
    crate::descriptor::test_record(at(1), place_view(0, PBASE + 0x100));
    crate::descriptor::test_record(at(2), place_view(0, PBASE + 0x900));
    let id = |i: usize| crate::descriptor::placed_record(crate::descriptor::record_at(at(i)).unwrap()).unwrap().0;
    assert!(placed::shape(id(0)).is_none(), "a texture is not a buffer view");
    let s = placed::shape(id(1)).expect("a buffer view");
    assert_eq!(id(1), id(2), "one shape for two addresses");
    assert_eq!((s.off, s.size, s.word6, s.unordered), (0, 64 * 16, 16, false));
    let s = placed::shape(id(2)).unwrap();
    assert_eq!(s.size, 1024);
    placed::clear();
}

#[test]
fn only_a_heap_slot_is_remembered_as_an_owner() {
    use crate::list::heap_roots::tests::TestRangeGuard;
    let _serial = crate::test_serial::lock();
    disable_dxr_host();
    const CB: u64 = PBASE + 0x4000_0000;
    crate::resource::hold_import(CB, 1 << 20, 11, 0xd800_0000_0000);
    let mem = vec![[0u64; 4]; 9];
    let first = (mem.as_ptr() as u64 + 31) & !31;
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    TEST_PLACED.with(|m| m.set(Some(Mode::Front)));
    let stamp = |i: u64, addr: u64| {
        let slot = first + i * 32;
        let view = buffer_view(false, addr, 0, 64, 16, false);
        crate::descriptor::test_record(slot, View::Placed(false, buffer_res(1 << 16), view));
        assert_eq!(stamp_slot(slot), Stamp::Done);
        slot
    };
    // Slots 0..4 are the heap; 4.. are a table outside it.
    let _range = TestRangeGuard::new(first, first + 4 * 32);
    let inside = stamp(0, CB);
    assert_eq!(crate::list::heap_owners::take(CB), [inside]);
    stamp(5, CB + 0x1_0000);
    assert!(crate::list::heap_owners::take(CB + 0x1_0000).is_empty());
    TEST_MODE.with(|m| m.set(None));
    TEST_PLACED.with(|m| m.set(None));
    retire_imports(CB, CB + (1 << 20));
}
