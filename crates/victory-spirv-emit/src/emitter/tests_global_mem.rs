//! `global_*` loads, stores and atomics at an address computed in registers,
//! run on the one-lane interpreter over a byte memory and compared with the
//! ISA's definition: 64-bit address = `{v[a+1], v[a]} + sext(offset)`, sub-dword
//! accesses touching only their own bytes, `global_atomic_fmin/fmax`.

use std::collections::BTreeMap;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val, mem::Hooks};
use super::tests_ptr::with_ptr_check;
use super::tests_register::with_register_address;
use super::tests_valu::{Mods, mov, vop2, vop3m};

/// The high dword the lane addresses carry (`v2 = 0x40`).
const H: u64 = 0x40 << 32;

/// Byte memory: unwritten bytes read as `fill`.
struct Bytes {
    mem: BTreeMap<u64, u8>,
    stores: Vec<(u64, u32, u64)>,
    fill: u8,
}

impl Bytes {
    fn new(fill: u8) -> Bytes {
        Bytes { mem: BTreeMap::new(), stores: vec![], fill }
    }
    fn byte(&self, a: u64) -> u8 {
        self.mem.get(&a).copied().unwrap_or(self.fill)
    }
    fn dword(&self, a: u64) -> u32 {
        (0..4).fold(0, |v, k| v | u32::from(self.byte(a + k)) << (8 * k))
    }
    fn set(&mut self, a: u64, v: u32) {
        for k in 0..4 {
            self.mem.insert(a + k, (v >> (8 * k)) as u8);
        }
    }
}

impl Hooks for Bytes {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        None
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.byte(address + k)) << (8 * k))
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.stores.push((address, bytes, value));
        for k in 0..u64::from(bytes) {
            self.mem.insert(address + k, (value >> (8 * k)) as u8);
        }
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// `global_<op> v[1:2], v3 ... offset:off` (vaddr v1, data v3, vdst v4, no saddr).
fn global(op: u32, off: i32, glc: bool) -> Vec<u32> {
    global_with(op, off, 3, glc)
}

fn global_data(op: u32, off: i32, data: u32) -> Vec<u32> {
    global_with(op, off, data, false)
}

fn global_with(op: u32, off: i32, data: u32, glc: bool) -> Vec<u32> {
    vec![
        0xDC00_0000 | 2 << 14 | op << 18 | u32::from(glc) << 16 | (off as u32 & 0xfff),
        1 | data << 8 | 0x7d << 16 | 4 << 24,
    ]
}

/// Runs `parts` with `v0 = lane0` over `mem`; returns the register reader.
fn run(parts: &[Vec<u32>], lane0: u32, mem: &mut Bytes) -> impl Fn(u8) -> u32 + use<> {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) = with_ptr_check(false, || {
        with_register_address(true, || crate::driver::translate_with_registers(&program))
    })
    .expect("it translates");
    if let Ok(d) = std::env::var("GM_DUMP") { std::fs::write(d, &module).unwrap(); }
    let vec3 = |x: u32| Val::Comp(vec![Val::Int(x), Val::Int(0), Val::Int(0)]);
    let outcome = sim::run_hooked(&module, &[(41, Val::Int(lane0)), (29, Val::Int(lane0)), (26, vec3(0)), (27, vec3(lane0))], mem);
    move |r: u8| match registers.iter().find(|(q, _)| *q == Reg::V(r)).map(|(_, id)| *id) {
        Some(id) => match outcome.vars.get(&id) {
            Some(Val::Int(v)) => *v,
            _ => 0,
        },
        None => 0,
    }
}

/// `v1 = (v0 << 2) + base` (low half), `v2 = 0`.
fn lane_address(base: u32) -> Vec<Vec<u32>> {
    // v1 = (v0 << 2) + base; the tracker wants a computed low half, not an input VGPR.
    vec![mov(2, 0x40), vec![0x3402_0082], {
        let mut w = vop2(0x25, 1, 255, super::tests_valu::V1);
        w.push(base);
        w
    }]
}

#[test]
fn a_negative_instruction_offset_is_subtracted() {
    let mut p = lane_address(0x1_0000);
    p.push(mov(3, 0xdead_beef));
    p.push(global(0x1c, -8, false)); // global_store_dword v[1:2], v3, off offset:-8
    let mut m = Bytes::new(0);
    let _ = run(&p, 4, &mut m);
    assert_eq!(m.stores, vec![(H + 0x1_0000 + 16 - 8, 4, 0xdead_beef)], "{:x?}", m.stores);
}

#[test]
fn a_carry_from_the_low_dword_lands_in_the_high_dword_once() {
    // v1 = v0 + 0xffff_fff0 (carry out to vcc), v2 = 0 + carry.
    let p = vec![
        mov(2, 0),
        vec![0x3402_0080], // v_lshlrev_b32 v1, 0, v0
        vop3m(0x30f, 1, [0xD0, super::tests_valu::V1, 0], Mods { abs: 106, ..Mods::default() }),
        vec![0x5004_0480], // v_add_co_ci_u32 v2, vcc, 0, v2, vcc
        mov(3, 0x1234_5678),
        global(0x1c, 0, false),
    ];
    let mut m = Bytes::new(0);
    let _ = run(&p, 0x20, &mut m);
    assert_eq!(m.stores, vec![(0x1_0000_0010, 4, 0x1234_5678)], "{:x?}", m.stores);
}

#[test]
fn the_same_carry_with_a_positive_offset() {
    let p = vec![
        mov(2, 0),
        vec![0x3402_0080], // v_lshlrev_b32 v1, 0, v0
        vop3m(0x30f, 1, [0xD0, super::tests_valu::V1, 0], Mods { abs: 106, ..Mods::default() }),
        vec![0x5004_0480],
        mov(3, 0x1234_5678),
        global(0x1c, 12, false),
    ];
    let mut m = Bytes::new(0);
    let _ = run(&p, 0x20, &mut m);
    assert_eq!(m.stores, vec![(0x1_0000_001c, 4, 0x1234_5678)], "{:x?}", m.stores);
}

#[test]
fn sub_dword_stores_touch_only_their_bytes() {
    // (opcode, byte offset, data, dword at 0x1_0000, dword at 0xfffc), memory filled with 0xAABBCCDD
    let cases: [(u32, i32, u32, u32, u32); 8] = [
        (0x18, 0, 0x1234_56ef, 0xAABB_CCEF, 0xAABB_CCDD),
        (0x18, 1, 0x1234_56ef, 0xAABB_EFDD, 0xAABB_CCDD),
        (0x18, 2, 0x1234_56ef, 0xAAEF_CCDD, 0xAABB_CCDD),
        (0x18, 3, 0x1234_56ef, 0xEFBB_CCDD, 0xAABB_CCDD),
        (0x1a, 0, 0x1234_5678, 0xAABB_5678, 0xAABB_CCDD),
        (0x1a, 2, 0x1234_5678, 0x5678_CCDD, 0xAABB_CCDD),
        (0x18, -1, 0x1234_56ef, 0xAABB_CCDD, 0xEFBB_CCDD),
        (0x1a, -2, 0x1234_5678, 0xAABB_CCDD, 0x5678_CCDD),
    ];
    for (op, off, data, want, prev) in cases {
        let mut p = lane_address(0x1_0000);
        p.push(mov(3, data));
        p.push(global(op, off, false));
        let mut m = Bytes::new(0);
        for a in [H + 0xfffc, H + 0x1_0000, H + 0x1_0004] {
            m.set(a, 0xAABB_CCDD);
        }
        let _ = run(&p, 0, &mut m);
        assert_eq!((m.dword(H + 0x1_0000), m.dword(H + 0xfffc)), (want, prev), "op {op:#x} off {off} -> {:x?}", m.stores);
    }
}

#[test]
fn sub_dword_loads_extend_correctly() {
    let cases: [(u32, i32, u32); 8] = [
        (0x8, 0, 0xDD),
        (0x8, 3, 0xAA),
        (0x9, 2, 0xFFFF_FFBB),
        (0xa, 0, 0xCCDD),
        (0xa, 2, 0xAABB),
        (0xb, 2, 0xFFFF_AABB),
        (0xb, 0, 0xFFFF_CCDD),
        (0x8, -1, 0x11),
    ];
    for (op, off, want) in cases {
        let p = {
            let mut p = lane_address(0x1_0000);
            p.push(global(op, off, false));
            p
        };
        let mut m = Bytes::new(0);
        m.set(H + 0xfffc, 0x1122_3344);
        m.set(H + 0x1_0000, 0xAABB_CCDD);
        let reg = run(&p, 0, &mut m);
        assert_eq!(reg(4), want, "load op {op:#x} off {off}");
    }
}

/// `global_atomic_fmin/fmax` as the translator means them: the ISA's compare
/// (`DATA < MEM ? DATA : MEM`), with a NaN in either operand ignored (the
/// min/max of the vector unit, `v_min_f32`; the BVH builder's `0x7fffffff`
/// "empty" bound relies on it) and the sign of a zero free.
fn model(mem: u32, data: u32, min: bool) -> Vec<u32> {
    let (m, d) = (f32::from_bits(mem), f32::from_bits(data));
    if m.is_nan() || d.is_nan() {
        return vec![if m.is_nan() { data } else { mem }];
    }
    if m == d {
        return vec![mem, data];
    }
    vec![if (d < m) == min { data } else { mem }]
}

#[test]
fn float_atomics_follow_the_isa_comparison() {
    let vals: [u32; 12] = [
        0, 0x8000_0000, 1.0f32.to_bits(), (-1.0f32).to_bits(), 0x7f7f_ffff, 0xff7f_ffff,
        0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7fff_ffff, 0x0000_0001, 0x8000_0001,
    ];
    let mut bad = vec![];
    for (name, op, min) in [("fmin", 0x3fu32, true), ("fmax", 0x40, false)] {
        for &mem in &vals {
            for &data in &vals {
                let mut p = lane_address(0x2_0000);
                p.push(mov(3, data));
                p.push(global(op, 0, true));
                p.push(global_data(0x1c, 64, 4)); // keep the returned v4 observable
                let mut m = Bytes::new(0);
                m.set(H + 0x2_0000, mem);
                let reg = run(&p, 0, &mut m);
                let _ = &reg;
                let old = m.dword(H + 0x2_0040);
                let got = m.dword(H + 0x2_0000);
                if old != mem {
                    bad.push(format!("{name} mem {mem:#x} data {data:#x}: returned {old:#x}"));
                }
                if !model(mem, data, min).contains(&got) {
                    bad.push(format!("{name} mem {mem:#x} data {data:#x}: stored {got:#x}, model {:x?}", model(mem, data, min)));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} differences, first: {:#?}", bad.len(), &bad[..bad.len().min(400)]);
}

#[test]
fn a_load_with_a_negative_offset_after_a_carry_reads_the_right_dword() {
    // The BVH builder's `global_load_dwordx4 ... offset:-32` on a pointer it
    // advanced with `v_add_co_u32` / `v_add_co_ci_u32`.
    let p = vec![
        mov(2, 0),
        vec![0x3402_0080], // v_lshlrev_b32 v1, 0, v0
        vop3m(0x30f, 1, [0xD0, super::tests_valu::V1, 0], Mods { abs: 106, ..Mods::default() }),
        vec![0x5004_0480], // v_add_co_ci_u32 v2, vcc, 0, v2, vcc
        global_with(0xc, -32, 4, false), // global_load_dword v4, v[1:2], off offset:-32
        global_data(0x1c, 64, 4),
    ];
    let mut m = Bytes::new(0);
    // v0 = 0x100: lo = 0x100 - 16 = 0xf0 and a carry, so the pointer is 0x1_0000_00f0.
    m.set(0x1_0000_00f0 - 32, 0xCAFE_F00D);
    m.set(0x2_0000_00f0 - 32, 0xBAD0_BAD0);
    let _ = run(&p, 0x100, &mut m);
    assert_eq!(m.dword(0x1_0000_00f0 + 64), 0xCAFE_F00D, "{:x?}", m.stores);
}
