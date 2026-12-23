//! `VICTORY_COMPARE_MASK` (`compare_mask.rs`): the S# depth-compare function as three flags gives, for every
//! function and every `(reference, texel)` pair, the answer of the old select chain (`sampler_pick::compare_by_func`,
//! kept here as the model: `OpFOrd*` per function, `never` false, anything else true). Run through the simulator on a
//! translated `image_gather4_c_lz`, whose four lanes are the four comparisons of one PCF tap.

use victory_shader::ir::Reg;
use victory_shader::native::HwStage;

use super::memory_guard::VIEW_TAG;
use super::sim::{self, Val, mem::Hooks};
use super::tests_image_sample::{mimg_dim, translate_stage_fold};

const GATHER4_C_LZ: u8 = 0x4f;
const TABLE: u64 = 0x7100_0000;

/// The old chain, on plain floats: `dref <func> texel`.
fn model(func: u32, dref: f32, texel: f32) -> bool {
    match func {
        0 => false,
        1 => dref < texel,
        2 => dref == texel,
        3 => dref <= texel,
        4 => dref > texel,
        5 => dref != texel && !dref.is_nan() && !texel.is_nan(), // OpFOrdNotEqual
        6 => dref >= texel,
        _ => true,
    }
}

struct Taps {
    bytes: std::collections::BTreeMap<u64, u8>,
    texel: f32,
}

impl Hooks for Taps {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
    fn texel_at(&mut self, _op: u32, _channel: u32, _coord: &[u32]) -> Option<f32> {
        Some(self.texel)
    }
    fn image_query(&mut self, _op: u32) -> Option<[u32; 3]> {
        Some([64, 64, 0])
    }
}

/// `s_mov_b32 s16..s19` (the S#: word 0 holds `func << 12`) then `v_mov_b32 v1, dref` (the `z_compare` dword), then
/// the compare gather.
fn tap(func: u32, dref: f32) -> Vec<u32> {
    let mut body = vec![0xBE90_03FF, func << 12, 0xBE91_03FF, 0, 0xBE92_03FF, 0, 0xBE93_03FF, 0, 0x7E02_02FF, dref.to_bits()];
    body.extend_from_slice(&mimg_dim(1, GATHER4_C_LZ, 10, 1, 0x1, false, false));
    body
}

/// `fold = false`: the function is read from the S# at run time (the flag form); `true`: the literal S# is a constant
/// the builder knows, so the one `OpFOrd*` of that function is emitted.
fn check(fold: bool) {
    let values = [0.0f32, -0.0, 0.25, 0.5, 1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let words = [VIEW_TAG, 3, 0x55, 0x777, 0x5201_9000, 0x5, 4, 0x1234];
    let mut bytes = std::collections::BTreeMap::new();
    for (k, v) in words.iter().enumerate() {
        for b in 0..4 {
            bytes.insert(TABLE + 4 * k as u64 + b, (v >> (8 * b)) as u8);
        }
    }
    let mut checked = 0;
    for func in 0..8u32 {
        for dref in values {
            let (module, regs) = super::tests_ptr::with_ptr_check(false, || translate_stage_fold(HwStage::Cs, &tap(func, dref), fold));
            for texel in values {
                let mut hooks = Taps { bytes: bytes.clone(), texel };
                let out = sim::run_hooked(&module, &[], &mut hooks);
                for (reg, id) in &regs {
                    if let (Reg::V(k @ 10..=13), Some(bits)) = (reg, out.vars.get(id).and_then(Val::bits)) {
                        let want = if model(func, dref, texel) { 1.0f32 } else { 0.0 };
                        assert_eq!(f32::from_bits(bits), want, "v{k}: func {func}, dref {dref:?}, texel {texel:?}");
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked >= 8 * 8 * 8 * 4, "every lane of every tap was read: {checked}");
}

#[test]
fn the_compare_flags_answer_as_the_select_chain_for_every_function_and_value() {
    check(false);
}

#[test]
fn a_constant_function_is_one_compare_per_texel_and_answers_the_same() {
    check(true);
}
