//! An integer render target receives the console's export dword bit for bit.
//!
//! The tiled-lighting pixel programs (`TL_PS_*`, e.g. 70b2acafa6820847
//! `TL_PS_PBR_MATERIAL_STANDARD`) write `SV_Target0` (float, the lit HDR
//! target) and `SV_Target1` (uint, an `R32_UINT` attachment). On the console the
//! export patch for a 32-bit format (`32_R`, `32_GR`, `32_ABGR`; the translator
//! applies the `32_ABGR` slot, `NativeProgram::patched_code`) exports the VGPR
//! unconverted and the CB stores that dword. The program alone does not say
//! whether the dword is a float or an integer (all ten format slots of the
//! patch exist for every target, the integer target's `FP16` slot included); the
//! container's `PSV0` part does (`psv_rows::color_kind`), and Vulkan needs it:
//! a float output into a `*_UINT` attachment is undefined.
//!
//! Each case runs the tiled-lighting program's own patched export words (`exp
//! mrt0 v14, v11, v16, v9` and `exp mrt1 v6`, slot 9 of its two patches) after
//! seeding those VGPRs, once on the reference semantics (`victory-isa-ref`, what
//! `exp` exports) and once as the translated module on the CPU simulator, and
//! compares every exported channel's bits, NaN payloads and denormals included.

use std::collections::HashMap;
use std::sync::Arc;

use victory_isa_ref::Wave;
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::psv::{Psv, PsvComponent, PsvElement, PsvInterp};
use victory_spirv::Op;
use victory_spirv::enums::Decoration;
use victory_spirv::parse::{Instruction, parse};

use super::fake::{Mem, Side};
use super::native::{Flow, Native};
use crate::emitter::sim::{self, Val};

/// `exp mrt0 v14, v11, v16, v9` and `exp mrt1 v6` (done, vm): slot 9 (`32_ABGR`) of
/// 70b2acafa6820847's export patches for MRT 0 and 1, after their `s_nop` padding.
const MRT0: [u32; 2] = [0xF800_000F, 0x0910_0B0E];
const MRT1: [u32; 2] = [0xF800_1811, 0x0000_0006];
const S_ENDPGM: u32 = 0xBF81_0000;
const TL_HASH: &str = "70b2acafa6820847";

/// `v_mov_b32 v<dst>, <literal>`.
fn mov(dst: u32, value: u32) -> [u32; 2] {
    [0x7E00_02FF | dst << 17, value]
}

fn target(index: u32, component: PsvComponent) -> PsvElement {
    PsvElement {
        name: String::new(),
        semantic_index: index,
        rows: 1,
        start_row: index as u8,
        cols: if index == 0 { 4 } else { 1 },
        start_col: 0,
        allocated: true,
        semantic_kind: 16,
        component,
        interp: PsvInterp::Undefined,
        dynamic_mask: 0,
        stream: 0,
    }
}

/// The tiled-lighting program's outputs as its `PSV0` part declares them.
fn tl_psv() -> Psv {
    Psv { stage: 0, outputs: vec![target(0, PsvComponent::F32), target(1, PsvComponent::U32)], ..Psv::default() }
}

/// The export tail with `mrt0` = `colour` and `mrt1` = `bits`.
fn program(colour: [u32; 4], bits: u32, mrt0: [u32; 2], mrt1: [u32; 2]) -> NativeProgram {
    let mut words = Vec::new();
    for (v, value) in [14u32, 11, 16, 9].into_iter().zip(colour) {
        words.extend(mov(v, value));
    }
    words.extend(mov(6, bits));
    words.extend(mrt0);
    words.extend(mrt1);
    words.push(S_ENDPGM);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 24,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0xff, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// What the reference exports: `(target, channels)` of lane 0, in order.
fn native_exports(p: &NativeProgram) -> Vec<(u8, [Option<u32>; 4])> {
    let list = victory_shader::gfx10::decode(&p.code).expect("decodes");
    let at: HashMap<usize, usize> = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut mem = Mem::new(7, Side::Native, vec![]);
    let mut wave = Wave::new();
    wave.exec = 1;
    let mut n = Native::new(wave, false, 0, &mut mem, Default::default());
    let mut pc = 0;
    for _ in 0..64 {
        match n.step(&list, &at, pc).expect("the reference runs it") {
            Flow::Next(next) | Flow::Barrier(next) => pc = next,
            Flow::End => return n.exports.iter().map(|e| (e.1, e.2)).collect(),
        }
    }
    panic!("the reference did not reach s_endpgm");
}

/// The `Output` variable at `location`, and whether its scalar is an integer.
fn output_at(ins: &[Instruction], location: u32) -> (u32, bool) {
    let var = ins
        .iter()
        .filter(|i| {
            i.op == Op::Decorate as u32
                && i.operands.get(1) == Some(&(Decoration::Location as u32))
                && i.operands.get(2) == Some(&location)
        })
        .map(|i| i.operands[0])
        .find(|&id| ins.iter().any(|v| v.op == Op::Variable as u32 && v.operands[1] == id && v.operands[2] == 3))
        .unwrap_or_else(|| panic!("no output at Location {location}"));
    let find = |op: Op, id: u32| ins.iter().find(|i| i.op == op as u32 && i.operands[0] == id);
    let ptr = ins.iter().find(|v| v.op == Op::Variable as u32 && v.operands[1] == var).expect("variable").operands[0];
    let mut ty = find(Op::TypePointer, ptr).expect("pointer type").operands[2];
    if let Some(vec) = find(Op::TypeVector, ty) {
        ty = vec.operands[1];
    }
    (var, find(Op::TypeInt, ty).is_some())
}

fn bits(v: &Val) -> Option<u32> {
    match v {
        Val::Int(u) => Some(*u),
        Val::Float(f) => Some(f.to_bits()),
        _ => None,
    }
}

/// The translated module (`PSV0` as a run passes it), validated, and its colour outputs
/// after one invocation: `(integer?, channels)` at Locations 0 and 1.
fn translated(p: &NativeProgram, psv: Option<Psv>) -> [(bool, Vec<Option<u32>>); 2] {
    let t = crate::driver::translate_full(p, false, psv.map(Arc::new)).expect("translates");
    if let Some(error) = crate::emitter::tests::validate(&t.spirv) {
        panic!("module failed spirv-val:\n{error}");
    }
    let ins = parse(&t.spirv).expect("parses");
    let out = sim::run(&t.spirv);
    [0, 1].map(|location| {
        let (var, int) = output_at(&ins, location);
        let channels = match out.vars.get(&var) {
            Some(Val::Comp(items)) => items.iter().map(bits).collect(),
            Some(v) => vec![bits(v)],
            None => panic!("Location {location} was never written"),
        };
        (int, channels)
    })
}

/// Every exported channel of `exports` equals the translated output's bits.
fn assert_same(exports: &[(u8, [Option<u32>; 4])], outputs: &[(bool, Vec<Option<u32>>); 2], case: &str) {
    assert_eq!(exports.iter().map(|e| e.0).collect::<Vec<_>>(), [0, 1], "{case}: the reference exports mrt0 and mrt1");
    for (target, channels) in exports {
        let (_, got) = &outputs[usize::from(*target)];
        for (k, want) in channels.iter().enumerate() {
            let Some(want) = want else { continue };
            assert_eq!(got.get(k).copied().flatten(), Some(*want), "{case}: mrt{target} channel {k}: console {want:#010x}");
        }
    }
}

#[test]
fn uint_target_receives_the_exported_dword() {
    let colour = [1.0f32.to_bits(), (-2.5f32).to_bits(), 0x7FC0_0123, 0x0000_0001];
    for raw in [0x7FC0_0001u32, 0x7F80_0001, 0xFFFF_FFFF, 0x8000_0000, 0x0000_0001, 0x0000_0000, 0x1234_5678] {
        let p = program(colour, raw, MRT0, MRT1);
        let exports = native_exports(&p);
        let case = format!("mrt1 = {raw:#010x}");
        assert_eq!(exports[1].1[0], Some(raw), "{case}: the reference exports v6 as is");
        let outputs = translated(&p, Some(tl_psv()));
        assert!(!outputs[0].0, "{case}: SV_Target0 (float) stays a float output");
        assert!(outputs[1].0, "{case}: SV_Target1 (uint) is an integer output");
        assert_same(&exports, &outputs, &case);
    }
}

/// The words above are the real program's: slot 9 of its two export patches, and its
/// `PSV0` types the targets as the tests do. Skipped without the archive.
#[test]
fn tiled_lighting_export_patches_are_the_tested_words() {
    let Some(data) = super::archive::open() else { return };
    let mut seen = false;
    for record in victory_game::sgd5::records(&data).filter_map(|r| r.unpack()) {
        let Ok(c) = victory_shader::Container::parse(&record) else { continue };
        if super::archive::hash16(&record) != TL_HASH {
            continue;
        }
        let dxil = c.part(victory_shader::FourCC::DXIL).expect("DXIL part");
        let ps = victory_shader::native_programs(dxil.data).expect("programs").into_iter().find(|p| p.stage == HwStage::Ps);
        let ps = ps.expect("a pixel program");
        let StageIo::Ps { patches, cb_shader_mask, .. } = &ps.io else { panic!("pixel io") };
        assert_eq!(*cb_shader_mask, 0xff);
        let tail = |mrt: u8| patches.iter().find(|p| p.mrt == mrt).map(|p| p.code[p.code.len() - 2..].to_vec());
        assert_eq!(tail(0).as_deref(), Some(&MRT0[..]), "mrt0 patch");
        assert_eq!(tail(1).as_deref(), Some(&MRT1[..]), "mrt1 patch");
        let psv = c.part(victory_shader::FourCC::PSV0).and_then(|p| Psv::parse(p.data).ok()).expect("PSV0");
        let kinds: Vec<(u32, PsvComponent)> =
            psv.outputs.iter().filter(|e| e.semantic_kind == 16).map(|e| (e.semantic_index, e.component)).collect();
        assert_eq!(kinds, [(0, PsvComponent::F32), (1, PsvComponent::U32)]);
        // The run's path (`driver::translate`, the container with its `PSV0`): valid, and
        // Location 1 is the `uvec4` an `R32_UINT` attachment needs.
        let t = crate::driver::translate(&record).expect("translates");
        if let Some(error) = crate::emitter::tests::validate(&t.spirv) {
            panic!("module failed spirv-val:\n{error}");
        }
        let ins = parse(&t.spirv).expect("parses");
        assert!(!output_at(&ins, 0).1, "Location 0 is a float vec4");
        assert!(output_at(&ins, 1).1, "Location 1 is a uvec4");
        seen = true;
    }
    assert!(seen, "{TL_HASH} is in the archive");
}
