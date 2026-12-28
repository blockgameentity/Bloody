//! `VICTORY_SAMPLED_ARRAYS` (`sampled_array`): one image access per 2D instruction, the old decisions.
//! Every module is `spirv-val`-clean (`translate_stage` validates).

use std::collections::{BTreeMap, HashSet};

use victory_shader::ir::Reg;
use victory_shader::native::HwStage;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::memory_guard::VIEW_TAG;
use super::sim::{self, Val, mem::Hooks};
use super::tests_image_sample::{mimg_dim, translate_stage};
use super::{ImageDim, UINT_IMAGE_BIT};

const LOAD: u8 = 0x00;
const LOAD_MIP: u8 = 0x01;
const STORE: u8 = 0x08;
const RESINFO: u8 = 0x0e;
const SAMPLE: u8 = 0x20;
const SAMPLE_L: u8 = 0x24;
const SAMPLE_LZ: u8 = 0x27;
const SAMPLE_C_LZ: u8 = 0x2f;
const GATHER4_LZ: u8 = 0x47;
const GET_LOD: u8 = 0x60;

const TWO_D: u8 = 1;
const CUBE: u8 = 3;
const TWO_D_ARRAY: u8 = 5;

fn set(var: &str, value: &str) {
    // SAFETY: the emitter only reads it; nextest runs one test per process.
    unsafe { std::env::set_var(var, value) };
}

fn module(on: bool, stage: HwStage, dim: u8, op: u8) -> (Vec<u8>, Vec<(Reg, u32)>) {
    set("VICTORY_ARRAY_AS_2D", "1");
    set("VICTORY_SAMPLED_ARRAYS", if on { "1" } else { "0" });
    super::switch::off_in_this_test("VICTORY_MESH_OPT_V2");
    let dmask = if op == GATHER4_LZ || op == SAMPLE_C_LZ { 1 } else { 0xF };
    let body = mimg_dim(dim, op, 10, 0, dmask, false, false);
    super::tests_ptr::with_ptr_check(false, || translate_stage(stage, &body))
}

/// Samples, gathers and LOD queries of a module.
fn accesses(module: &[u8]) -> usize {
    parse(module).unwrap().iter().filter(|i| matches!(i.op, 87..=94 | 96 | 97 | 105)).count()
}

/// Whether the module loads a combined image of a 2D type that is not arrayed.
fn reads_a_plain_2d_view(module: &[u8]) -> bool {
    let list = parse(module).unwrap();
    let plain: HashSet<u32> = list
        .iter()
        .filter(|i| i.op == Op::TypeImage as u32 && i.operands[2] == 1 && i.operands[4] == 0)
        .map(|i| i.operands[0])
        .collect();
    // 27 = `OpTypeSampledImage`, 61 = `OpLoad`.
    let combined: HashSet<u32> =
        list.iter().filter(|i| i.op == 27 && plain.contains(&i.operands[1])).map(|i| i.operands[0]).collect();
    list.iter().any(|i| i.op == 61 && combined.contains(&i.operands[0]))
}

#[test]
fn a_2d_sample_is_one_access_instead_of_two() {
    for op in [SAMPLE, SAMPLE_L, SAMPLE_LZ, GATHER4_LZ, GET_LOD] {
        let count = |on| accesses(&module(on, HwStage::Ps, TWO_D, op).0);
        assert_eq!((count(false), count(true)), (2, 1), "op {op:#x}");
    }
}

/// Set 1 holds no plain 2D view under the switch, so no shader may read one through a plain 2D type
/// (`VUID-vkCmdDraw-viewType-07752`), the stand-in arms of the other dimensions included.
#[test]
fn no_sampled_access_uses_a_plain_2d_type() {
    for dim in [TWO_D, CUBE, 4, TWO_D_ARRAY] {
        for op in [LOAD, LOAD_MIP, RESINFO, SAMPLE, SAMPLE_L, SAMPLE_LZ, SAMPLE_C_LZ, GATHER4_LZ, GET_LOD] {
            if op == GATHER4_LZ && dim == 4 {
                continue; // no gather of a 1D array
            }
            assert!(!reads_a_plain_2d_view(&module(true, HwStage::Ps, dim, op).0), "dim {dim} op {op:#x}");
        }
    }
    // The check sees the old form.
    assert!(reads_a_plain_2d_view(&module(false, HwStage::Ps, TWO_D, SAMPLE).0));
}

#[test]
fn the_descriptor_heap_switch_wins() {
    set("VICTORY_SAMPLED_ARRAYS", "1");
    assert!(super::sampled_array::on());
    set("VICTORY_DESC_HEAP", "1");
    assert!(!super::sampled_array::on());
}

#[test]
fn a_store_is_unchanged() {
    assert_eq!(module(true, HwStage::Cs, TWO_D, STORE).0, module(false, HwStage::Cs, TWO_D, STORE).0);
}

const TABLE: u64 = 0x7100_0000;

/// Texels that depend on the slot and the coordinate; layer 0 is the plain view.
struct Images {
    bytes: BTreeMap<u64, u8>,
    slot: u32,
    slots: Vec<u32>,
    coords: Vec<Vec<u32>>,
}

impl Images {
    fn new(tag: u32, slot_word: u32) -> Self {
        let words = [tag, 3, 0x55, 0x777, 0x5201_9000, 0x5, slot_word, 0x1234];
        let bytes = words
            .iter()
            .enumerate()
            .flat_map(|(k, w)| w.to_le_bytes().into_iter().enumerate().map(move |(b, v)| (TABLE + (4 * k + b) as u64, v)))
            .collect();
        Self { bytes, slot: 0, slots: Vec::new(), coords: Vec::new() }
    }
}

impl Hooks for Images {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes))
            .fold(0, |v, k| v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
    fn image_slot(&mut self, slot: u32) {
        self.slot = slot;
        self.slots.push(slot);
    }
    fn texel_at(&mut self, _op: u32, channel: u32, coord: &[u32]) -> Option<f32> {
        let coord = if let [_, _, 0] = coord { &coord[..2] } else { coord };
        if channel == 0 {
            self.coords.push(coord.to_vec());
        }
        let at = coord.iter().fold(self.slot, |h, w| h.wrapping_mul(31).wrapping_add(*w));
        Some(f32::from_bits(0x3f80_0000 | (at.wrapping_mul(8) + channel) & 0x7f_ffff))
    }
    fn image_query(&mut self, op: u32) -> Option<[u32; 3]> {
        Some(if op == 106 { [7; 3] } else { [320 + self.slot, 4, 6] })
    }
}

type Seen = (Vec<Option<u32>>, Vec<u32>, Vec<Vec<u32>>);

fn run(on: bool, dim: u8, op: u8, tag: u32, slot_word: u32) -> Seen {
    let (module, regs) = module(on, HwStage::Cs, dim, op);
    let mut hooks = Images::new(tag, slot_word);
    let out = sim::run_hooked(&module, &[], &mut hooks);
    let words = (10..=13)
        .map(|k| {
            let (_, id) = regs.iter().find(|(reg, _)| *reg == Reg::V(k))?;
            match out.vars.get(id) {
                Some(Val::Int(v)) => Some(*v),
                _ => None,
            }
        })
        .collect();
    (words, hooks.slots, hooks.coords)
}

/// Same registers, same slots, same coordinates, for every tag a descriptor can carry.
fn same_on_both_sides() {
    let tags = [
        (VIEW_TAG, 4 | ImageDim::TwoD.encoded_bits()),
        (VIEW_TAG, 4 | ImageDim::TwoDArray.encoded_bits()),
        (VIEW_TAG, 4 | ImageDim::OneD.encoded_bits()),
        (VIEW_TAG, 4 | ImageDim::ThreeD.encoded_bits()),
        (VIEW_TAG, 4 | UINT_IMAGE_BIT | ImageDim::TwoD.encoded_bits()),
        (VIEW_TAG, ImageDim::TwoD.encoded_bits()),
        (VIEW_TAG, ImageDim::TwoDArray.encoded_bits()),
        (0x1234_5678, 4 | ImageDim::TwoD.encoded_bits()),
    ];
    for dim in [TWO_D, CUBE, 4, TWO_D_ARRAY] {
        for op in [LOAD, LOAD_MIP, RESINFO, SAMPLE_L, SAMPLE_LZ, SAMPLE_C_LZ, GATHER4_LZ] {
            if op == GATHER4_LZ && dim == 4 {
                continue;
            }
            for (tag, word) in tags {
                let old = run(false, dim, op, tag, word);
                let new = run(true, dim, op, tag, word);
                assert_eq!(old, new, "dim {dim} op {op:#x} tag {tag:#x} word {word:#x}");
            }
        }
    }
}

#[test]
fn results_and_slots_are_the_old_ones() {
    set("VICTORY_SAMPLER_STATE", "1");
    same_on_both_sides();
}

#[test]
fn results_and_slots_are_the_old_ones_without_sampler_state() {
    set("VICTORY_SAMPLER_STATE", "0");
    same_on_both_sides();
}

/// The comparison above is not vacuous: a 2D sample reads slot 4 for both tags and the stand-in otherwise.
#[test]
fn the_one_access_reads_both_kinds_and_the_stand_in() {
    set("VICTORY_SAMPLER_STATE", "0");
    let slots = |dim: ImageDim| run(true, TWO_D, SAMPLE_LZ, VIEW_TAG, 4 | dim.encoded_bits()).1;
    assert_eq!(slots(ImageDim::TwoD).first(), Some(&4));
    assert_eq!(slots(ImageDim::TwoDArray).first(), Some(&4));
    assert_eq!(slots(ImageDim::OneD).first(), Some(&0));
}
