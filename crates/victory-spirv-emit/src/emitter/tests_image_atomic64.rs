//! `VICTORY_IMAGE_ATOMIC64`: the 64-bit `image_atomic_umax` of a pixel program is a read, a 64-bit compare
//! and a write of one texel inside the fragment interlock (`image_atomic64.rs`).

use std::collections::BTreeMap;

use victory_shader::interlock::with_supported;
use victory_shader::native::HwStage;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::memory_guard::VIEW_TAG;
use super::sim::{self, mem::Hooks};
use super::tests::count;
use super::tests_image_sample::{mimg_dim, translate_stage};
use super::{ImageDim, UINT_IMAGE_BIT};

const TABLE: u64 = 0x7100_0000;
const UMAX: u8 = 0x17;
const UMIN: u8 = 0x15;
const STORE: u8 = 0x08;

/// `image_atomic_<op> v[4:5], v[0:1], s[8:15] dmask:0x3 unorm dim:2D`: value (hi 5, lo 4) at texel (0, 1).
fn atomic(op: u8, glc: bool) -> [u32; 2] {
    let [w0, w1] = mimg_dim(1, op, 4, 0, 0x3, false, false);
    [w0 | 1 << 12 | u32::from(glc) << 13, w1]
}

fn module(stage: HwStage, op: u8, glc: bool, device: bool, switch: bool) -> Vec<u8> {
    // SAFETY: nextest runs one test per process; the switch is read once, at the first translation.
    unsafe { std::env::set_var("VICTORY_IMAGE_ATOMIC64", if switch { "1" } else { "0" }) };
    // `translate_stage` runs `spirv-val`.
    with_supported(device, || super::tests_ptr::with_ptr_check(false, || translate_stage(stage, &atomic(op, glc)).0))
}

fn raw_ops(m: &[u8], op: u32) -> usize {
    parse(m).expect("parses").iter().filter(|i| u32::from(i.op) == op).count()
}

struct Host {
    slot_word: u32,
    texel: [u32; 4],
    written: Vec<([u32; 2], [u32; 4])>,
}

impl Hooks for Host {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        let words = BTreeMap::from([(TABLE, VIEW_TAG), (TABLE + 24, self.slot_word)]);
        let at = |a: u64| u64::from(words.get(&a).copied().unwrap_or(0));
        if bytes == 8 { at(address) | at(address + 4) << 32 } else { at(address) }
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {
        panic!("no memory store");
    }
    fn lane(&self) -> u32 {
        0
    }
    fn image_write(&mut self, coord: [u32; 2], texel: [u32; 4]) {
        self.written.push((coord, texel));
    }
    fn image_read(&mut self, _: [u32; 2]) -> Option<[u32; 4]> {
        Some(self.texel)
    }
}

fn run(m: &[u8], slot_word: u32, old: [u32; 2]) -> Vec<([u32; 2], [u32; 4])> {
    let mut host = Host { slot_word, texel: [old[0], old[1], 0, 0], written: vec![] };
    sim::run_hooked(m, &[], &mut host);
    host.written
}

#[test]
fn the_larger_64_bit_value_stays() {
    let m = module(HwStage::Ps, UMAX, false, true, true);
    assert_eq!((raw_ops(&m, 5364), raw_ops(&m, 5365)), (1, 1), "one critical section");
    assert_eq!((count(&m, Op::ImageRead), count(&m, Op::ImageWrite)), (2, 2), "a uint and a float arm");
    let two_d = ImageDim::TwoD.encoded_bits();
    for slot in [7 | two_d | UINT_IMAGE_BIT, 7 | two_d] {
        // (old lo, old hi) -> written. New is lo 4, hi 5.
        for (old, writes) in [
            ([0, 0], true),
            ([u32::MAX, 4], true), // the high dword decides
            ([3, 5], true),        // a tie goes to the low one
            ([4, 5], false),
            ([5, 5], false),
            ([0, 6], false),
            ([0, 0x8000_0000], false), // unsigned
        ] {
            let want = if writes { vec![([0, 1], [4, 5, 0, 0])] } else { vec![] };
            assert_eq!(run(&m, slot, old), want, "slot {slot:#x} old {old:?}");
        }
    }
    let array = ImageDim::TwoDArray.encoded_bits();
    assert!(run(&m, 0, [0, 0]).is_empty(), "an unbound slot is not written");
    assert!(run(&m, 7 | array | UINT_IMAGE_BIT, [0, 0]).is_empty(), "nor a view of another dimension");
}

/// One texel that keeps what is written to it, and whether an access came outside the section.
struct Texel([u32; 2]);

impl Hooks for Texel {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        let slot = 7 | ImageDim::TwoD.encoded_bits() | UINT_IMAGE_BIT;
        Host { slot_word: slot, texel: [0; 4], written: vec![] }.load(address, bytes)
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {
        panic!("no memory store");
    }
    fn lane(&self) -> u32 {
        0
    }
    fn image_write(&mut self, coord: [u32; 2], texel: [u32; 4]) {
        assert_eq!(coord, [0, 1]);
        self.0 = [texel[0], texel[1]];
    }
    fn image_read(&mut self, coord: [u32; 2]) -> Option<[u32; 4]> {
        assert_eq!(coord, [0, 1]);
        Some([self.0[0], self.0[1], 0, 0])
    }
}

/// Fragments of one pixel, one section after another, in every order: the texel ends as the 64-bit maximum.
#[test]
fn two_fragments_of_one_pixel_leave_the_nearest() {
    let _ = module(HwStage::Ps, UMAX, false, true, true);
    // `v_mov_b32 v4, lo; v_mov_b32 v5, hi` (literals), then the atomic.
    let fragment = |[lo, hi]: [u32; 2]| {
        let mut body = vec![0x7E08_02FF, lo, 0x7E0A_02FF, hi];
        body.extend(atomic(UMAX, false));
        let m = with_supported(true, || super::tests_ptr::with_ptr_check(false, || translate_stage(HwStage::Ps, &body).0));
        // Every access of the texel lies between Begin and End.
        let at = |op: u32| parse(&m).expect("parses").iter().enumerate().filter(|(_, i)| u32::from(i.op) == op).map(|(n, _)| n).collect::<Vec<_>>();
        let (begin, end) = (at(5364), at(5365));
        assert_eq!((begin.len(), end.len()), (1, 1));
        for access in at(Op::ImageRead as u32).into_iter().chain(at(Op::ImageWrite as u32)) {
            assert!(begin[0] < access && access < end[0], "an access outside the section");
        }
        m
    };
    let depth = |d: f32| d.to_bits();
    for (a, b) in [
        ([0x1111_1111, depth(0.25)], [0x2222_2222, depth(0.5)]),
        ([0xFFFF_FFFF, depth(0.25)], [0x0000_0001, depth(0.250_000_03)]),
        ([0x8000_0000, depth(0.5)], [0x7FFF_FFFF, depth(0.5)]),
    ] {
        let want = [a, b].into_iter().max_by_key(|v| u64::from(v[1]) << 32 | u64::from(v[0])).expect("two");
        let (ma, mb) = (fragment(a), fragment(b));
        for order in [[&ma, &mb], [&mb, &ma]] {
            let mut texel = Texel([0, 0]);
            for m in order {
                sim::run_hooked(m, &[], &mut texel);
            }
            assert_eq!(texel.0, want, "{a:x?} {b:x?}");
        }
    }
}

#[test]
fn glc_returns_the_old_value() {
    // The atomic, then `image_store v[4:5]` of what it returned to the same texel.
    unsafe { std::env::set_var("VICTORY_IMAGE_ATOMIC64", "1") };
    let body = [atomic(UMAX, true), mimg_dim(1, STORE, 4, 0, 0x3, false, false)].concat();
    let m = with_supported(true, || super::tests_ptr::with_ptr_check(false, || translate_stage(HwStage::Ps, &body).0));
    let slot = 7 | ImageDim::TwoD.encoded_bits() | UINT_IMAGE_BIT;
    assert_eq!(run(&m, slot, [0x1234_5678, 0x9ABC]), [([0, 1], [0x1234_5678, 0x9ABC, 0, 0])], "larger: only the store");
    let new_then_old = [([0, 1], [4, 5, 0, 0]), ([0, 1], [0x1234_5678, 1, 0, 0])];
    assert_eq!(run(&m, slot, [0x1234_5678, 1]), new_then_old, "smaller: the new value, then the old one stored");
    assert_eq!(run(&m, 0, [7, 7]), [], "an unbound slot");
}

#[test]
fn everything_else_is_skipped_as_before() {
    for (stage, op, device) in [(HwStage::Ps, UMAX, false), (HwStage::Cs, UMAX, true), (HwStage::Ps, UMIN, true)] {
        let m = module(stage, op, false, device, true);
        assert_eq!((count(&m, Op::ImageRead), count(&m, Op::ImageWrite), raw_ops(&m, 5364)), (0, 0, 0), "{stage:?} {op:#x}");
    }
}

#[test]
fn off_is_the_module_without_a_section() {
    let m = module(HwStage::Ps, UMAX, false, true, false);
    assert_eq!((count(&m, Op::ImageRead), raw_ops(&m, 5364)), (0, 0));
    assert_eq!(m, module(HwStage::Ps, UMAX, false, false, false), "the device bit changes nothing");
}
