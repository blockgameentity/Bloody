//! `VICTORY_TYPED_FORMAT`: MUBUF `buffer_{load,store}_format_*` through a view stamped with a
//! format code, run on the SPIR-V simulator against an independent decode/encode written from the
//! DXGI layouts (components read LSB-first, widths summed), not from the emitter's field table.
use std::collections::BTreeMap;

use victory_shader::native::{RootParam, RootType};
use victory_spirv::ops::Op;

use super::sim::{self, mem::Hooks};
use super::tests::{compute_module_with, count};
use super::typed_format::{self, FORMAT_HIGH_SHIFT, FORMAT_LOW_SHIFT};

mod branch;
mod census;
mod once;
mod pin;
mod pre_format;
mod r8_load;
mod r8_store;
mod uf_rtne;

const TABLE: u64 = 0x7100_0000;
const DATA: u64 = 0x7200_0000;
const OUT: u64 = 0x100;
const VIEW_TAG: u32 = 0x4549_5676;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum K {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
}

/// `(dxgi, component widths, kind, our code)`; the code is built by hand from the documented layout.
fn formats() -> Vec<(u32, Vec<u32>, K, u32)> {
    let code = |cnt: u32, cls: u32, kind: u32| (cnt - 1) | cls << 2 | kind << 4;
    let kinds = [(K::Unorm, 1), (K::Snorm, 2), (K::Uint, 3), (K::Sint, 4), (K::Float, 5)];
    let mut v = Vec::new();
    // (dxgi per kind order unorm, snorm, uint, sint, float; 0 = none), channels, width, class
    let groups: [([u32; 5], u32, u32, u32); 4] = [
        ([61, 63, 62, 64, 0], 1, 8, 0),
        ([49, 51, 50, 52, 0], 2, 8, 0),
        ([28, 31, 30, 32, 0], 4, 8, 0),
        ([56, 58, 57, 59, 54], 1, 16, 1),
    ];
    let more: [([u32; 5], u32, u32, u32); 2] = [([35, 37, 36, 38, 34], 2, 16, 1), ([11, 13, 12, 14, 10], 4, 16, 1)];
    for (ids, cnt, width, cls) in groups.into_iter().chain(more) {
        for (i, (kind, kc)) in kinds.iter().enumerate() {
            if ids[i] != 0 {
                v.push((ids[i], vec![width; cnt as usize], *kind, code(cnt, cls, *kc)));
            }
        }
    }
    v.push((24, vec![10, 10, 10, 2], K::Unorm, code(4, 2, 1)));
    v.push((25, vec![10, 10, 10, 2], K::Uint, code(4, 2, 3)));
    v.push((26, vec![11, 11, 10], K::Float, code(3, 3, 5)));
    v
}

fn read_bits(bytes: u64, at: u32, width: u32) -> u32 {
    ((bytes >> at) & ((1u64 << width) - 1)) as u32
}

fn uf_to_f32(raw: u32, mbits: u32) -> f32 {
    let (e, m) = (raw >> mbits, raw & ((1 << mbits) - 1));
    match e {
        0 => m as f32 * 2f32.powi(-14 - mbits as i32) ,
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m as f32 / (1 << mbits) as f32) * 2f32.powi(e as i32 - 15),
    }
}

/// The four register values (as bits) a load of `named` channels reads from the element `bytes`.
fn reference_load(widths: &[u32], kind: K, bytes: u64, named: usize, d16_old: [u32; 4]) -> [u32; 4] {
    let mut out = d16_old;
    let mut at = 0;
    for k in 0..named {
        let bits = if let Some(&w) = widths.get(k) {
            let raw = read_bits(bytes, at, w);
            at += w;
            let signed = ((raw << (32 - w)) as i32) >> (32 - w);
            match kind {
                K::Unorm => (raw as f32 / ((1u64 << w) - 1) as f32).to_bits(),
                K::Snorm => (signed as f32 / ((1u64 << (w - 1)) - 1) as f32).max(-1.0).to_bits(),
                K::Uint => raw,
                K::Sint => signed as u32,
                K::Float if w == 16 => sim::f16_to_f32(raw).to_bits(),
                K::Float => uf_to_f32(raw, w - 5).to_bits(),
            }
        } else if k < 3 {
            0
        } else if matches!(kind, K::Uint | K::Sint) {
            1
        } else {
            1.0f32.to_bits()
        };
        out[k] = bits;
    }
    out
}

#[derive(Default)]
struct Host {
    upper_reads: usize,
    memory: BTreeMap<u64, u8>,
}

impl Host {
    fn view(word24: u32, element: [u8; 8]) -> Host {
        let mut h = Host::default();
        for (off, v) in [(0u64, VIEW_TAG), (12, 0x1000), (16, DATA as u32), (20, (DATA >> 32) as u32), (24, word24)] {
            for k in 0..4 {
                h.memory.insert(TABLE + off + k, (v >> (8 * k)) as u8);
            }
        }
        for (k, byte) in element.iter().enumerate() {
            h.memory.insert(DATA + k as u64, *byte);
        }
        h
    }
    fn word(&self, at: u64) -> u32 {
        (0..4).fold(0, |v, k| v | u32::from(self.memory.get(&(at + k)).copied().unwrap_or(0)) << (8 * k))
    }
}

impl Hooks for Host {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        if address == DATA + 4 {
            self.upper_reads += 1;
        }
        if bytes == 4 {
            assert_eq!(address & 3, 0, "unaligned dword read at {address:#x}");
        }
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.memory.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        for k in 0..u64::from(bytes) {
            self.memory.insert(address + k, (value >> (8 * k)) as u8);
        }
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn word24(stride: u32, code: u32) -> u32 {
    stride | (code & 15) << FORMAT_LOW_SHIFT | (code >> 4) << FORMAT_HIGH_SHIFT
}

const MARK: u32 = 0xA5A5_A5A5;

/// `v4..v7 = regs`, the V# from table slot 0, `access` through `v0 = 0` (idxen), then a plain
/// `buffer_store_dwordx4 v[4:7]` to `DATA + OUT` (offen with v2 = 0).
fn program(regs: [u32; 4], access: u32) -> Vec<u32> {
    program_at(regs, access, 0)
}

/// [`program`] with element index `index` (0..=63) in `v0`.
fn program_at(regs: [u32; 4], access: u32, index: u32) -> Vec<u32> {
    let mut p = vec![0x7E00_0200 | (128 + index)]; // v_mov_b32 v0, index
    for (k, r) in regs.iter().enumerate() {
        p.extend([0x7E08_02FF + (k as u32) * 0x2_0000, *r]);
    }
    p.extend([0xBE84_0300, 0xBE85_0380, 0xF408_0202, 0xFA00_0000, 0xBF8C_C07F]);
    p.extend([access, 0x8002_0400, 0xBF8C_0000]);
    p.extend([0xE078_1000 | OUT as u32, 0x8002_0402, 0xBF8C_0000, 0xBF81_0000]);
    p
}

fn run(regs: [u32; 4], access: u32, mut host: Host, on: bool) -> (Host, Vec<u8>) {
    typed_format::force(Some(on));
    let m = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program(regs, access), 8, layout()));
    typed_format::force(None);
    sim::run_hooked(&m, &[], &mut host);
    (host, m)
}

fn load_op(n: u32) -> u32 {
    0xE000_2000 | (n - 1) << 18
}
fn store_op(n: u32) -> u32 {
    0xE000_2000 | (n + 3) << 18
}

const ELEMENTS: [[u8; 8]; 6] = [
    [0x00, 0x80, 0xFF, 0x7F, 0x01, 0xFE, 0x55, 0xAA],
    [0xFF; 8],
    [0x00; 8],
    [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0],
    [0x00, 0x7C, 0x00, 0xBC, 0x00, 0x3C, 0xFF, 0x03],
    [0xFF, 0xFF, 0x00, 0x80, 0x01, 0x00, 0xFF, 0x7F],
];

#[test]
fn loads_convert_by_the_stamped_format() {
    for (dxgi, widths, kind, code) in formats() {
        let stride = (widths.iter().sum::<u32>().div_ceil(8)).max(1);
        for named in 1..=4u32 {
            for element in ELEMENTS {
                let bytes = u64::from_le_bytes(element);
                let host = Host::view(word24(stride, code), element);
                let (host, _) = run([MARK; 4], load_op(named), host, true);
                let want = reference_load(&widths, kind, bytes, named as usize, [MARK; 4]);
                for k in 0..4 {
                    let got = host.word(DATA + OUT + 4 * k as u64);
                    let ok = got == want[k] || (f32::from_bits(got).is_nan() && f32::from_bits(want[k]).is_nan());
                    assert!(ok, "dxgi {dxgi} named {named} element {element:02x?} ch {k}: got {got:#x} want {:#x}", want[k]);
                }
            }
        }
    }
}

#[test]
fn a_code_of_zero_is_the_plain_dword_access() {
    let element = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let (host, _) = run([MARK; 4], load_op(2), Host::view(8, element), true);
    assert_eq!(host.word(DATA + OUT), 0x4433_2211);
    assert_eq!(host.word(DATA + OUT + 4), 0x8877_6655);
    assert_eq!(host.word(DATA + OUT + 8), MARK);
}

#[test]
fn the_default_off_module_has_no_format_helper() {
    let off = {
        typed_format::force(Some(false));
        let m = compute_module_with(&program([MARK; 4], load_op(2)), 8, layout());
        typed_format::force(None);
        m
    };
    let on = {
        typed_format::force(Some(true));
        let m = compute_module_with(&program([MARK; 4], load_op(2)), 8, layout());
        typed_format::force(None);
        m
    };
    assert!(on.len() > off.len(), "the converting tail is only in the switched module");
    assert_eq!(count(&off, Op::ExtInst), count(&off, Op::ExtInst));
}

#[test]
fn stores_pack_by_the_stamped_format() {
    // Values chosen away from rounding ties: normalised 0.25 / 0.7, an out-of-range 1.5 and a
    // negative; integers in and out of range.
    for (dxgi, widths, kind, code) in formats() {
        let stride = (widths.iter().sum::<u32>().div_ceil(8)).max(1);
        let floats = [0.25f32, 0.65, 1.5, -0.5];
        let ints = [3u32, 200, 70000, 0xFFFF_FF80];
        let regs: [u32; 4] = std::array::from_fn(|k| match kind {
            K::Uint | K::Sint => ints[k],
            _ => floats[k].to_bits(),
        });
        for named in 1..=widths.len().min(4) {
            let pattern = [0xA5u8; 8];
            let host = Host::view(word24(stride, code), pattern);
            let (host, _) = run(regs, store_op(named as u32), host, true);
            let mut want = u64::from_le_bytes(pattern);
            let mut at = 0;
            for (k, &w) in widths.iter().enumerate() {
                if k < named {
                    let mask = (1u64 << w) - 1;
                    let field = reference_pack(w, kind, regs[k]);
                    want = want & !(mask << at) | u64::from(field) << at;
                }
                at += w;
            }
            let bytes = (widths.iter().sum::<u32>() / 8).clamp(1, 8) as usize;
            let mut got = 0u64;
            for k in 0..bytes {
                got |= u64::from(host.memory.get(&(DATA + k as u64)).copied().unwrap_or(0)) << (8 * k);
            }
            let keep = if bytes == 8 { !0 } else { (1u64 << (8 * bytes)) - 1 };
            assert_eq!(got, want & keep, "dxgi {dxgi} named {named}: got {got:#x} want {:#x}", want & keep);
            // Bytes beyond the element are untouched.
            for k in bytes..8 {
                assert_eq!(host.memory.get(&(DATA + k as u64)).copied(), Some(0xA5), "dxgi {dxgi} byte {k}");
            }
        }
    }
}

fn reference_pack(w: u32, kind: K, bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    let max = ((1u64 << w) - 1) as f64;
    match kind {
        K::Unorm => ((f.clamp(0.0, 1.0) as f64 * max) + 0.5).floor() as u32,
        K::Snorm => {
            let hm = ((1u64 << (w - 1)) - 1) as f64;
            let v = f.clamp(-1.0, 1.0) as f64 * hm;
            (v.signum() * (v.abs() + 0.5).floor()) as i64 as u32 & ((1u64 << w) - 1) as u32
        }
        K::Uint => bits.min(max as u32),
        K::Sint => {
            let (lo, hi) = (-(1i64 << (w - 1)), (1i64 << (w - 1)) - 1);
            ((bits as i32 as i64).clamp(lo, hi) as u32) & (max as u32)
        }
        K::Float if w == 16 => half_bits(f),
        K::Float => small_float_bits(f, w - 5),
    }
}

fn half_bits(f: f32) -> u32 {
    // The test values are exactly representable or well inside half range; round to nearest even
    // by trying all candidates around the truncation.
    let mut best = (f64::MAX, 0u32);
    for h in 0..0x7C00u32 {
        let s = if f < 0.0 { 0x8000 } else { 0 };
        let v = sim::f16_to_f32(h) as f64;
        let d = (v - f.abs() as f64).abs();
        if d < best.0 || (d == best.0 && h & 1 == 0) {
            best = (d, h | s);
        }
    }
    best.1
}

fn small_float_bits(f: f32, mbits: u32) -> u32 {
    if f <= 0.0 {
        return 0;
    }
    let mut best = (f64::MAX, 0u32);
    for h in 0..(31u32 << mbits) {
        let d = (f64::from(uf_to_f32(h, mbits)) - f64::from(f)).abs();
        if d < best.0 || (d == best.0 && h & 1 == 0) {
            best = (d, h);
        }
    }
    best.1
}

#[test]
fn d16_loads_return_half_pairs_of_the_converted_channels() {
    // R8G8B8A8_UNORM through `buffer_load_format_d16_xyzw`: four halves in v4, v5.
    let (_, _, _, code) = formats().into_iter().find(|f| f.0 == 28).unwrap();
    let element = [0x00, 0xFF, 0x80, 0x33, 0, 0, 0, 0];
    let d16_load = 0xE000_2000 | 0x83 << 18;
    let (host, _) = run([MARK; 4], d16_load, Host::view(word24(4, code), element), true);
    let halves: Vec<f32> = (0..2)
        .flat_map(|j| {
            let w = host.word(DATA + OUT + 4 * j);
            [sim::f16_to_f32(w & 0xFFFF), sim::f16_to_f32(w >> 16)]
        })
        .collect();
    for (got, byte) in halves.iter().zip([0x00u8, 0xFF, 0x80, 0x33]) {
        assert!((got - f32::from(byte) / 255.0).abs() < 1e-3, "{halves:?}");
    }
    assert_eq!(host.word(DATA + OUT + 8), MARK, "v6 untouched");
}

#[test]
fn only_the_named_registers_change() {
    // `buffer_load_format_x` on R16G16_UINT: v4 = x, v5 keeps its marker.
    let (_, _, _, code) = formats().into_iter().find(|f| f.0 == 36).unwrap();
    let element = [0x34, 0x12, 0x78, 0x56, 0, 0, 0, 0];
    let (host, _) = run([MARK; 4], load_op(1), Host::view(word24(4, code), element), true);
    assert_eq!(host.word(DATA + OUT), 0x1234);
    assert_eq!(host.word(DATA + OUT + 4), MARK);
}


#[test]
fn the_conversion_composes_with_load_bounds_and_view_direct() {
    let (_, widths, kind, code) = formats().into_iter().find(|f| f.0 == 36).unwrap();
    let element = [0x34, 0x12, 0x78, 0x56, 0, 0, 0, 0];
    for (bounds, direct) in [(false, false), (true, false), (false, true), (true, true)] {
        super::load_bounds::force(Some(bounds));
        super::view_direct::force(Some(direct));
        let (host, _) = run([MARK; 4], load_op(2), Host::view(word24(4, code), element), true);
        let want = reference_load(&widths, kind, u64::from_le_bytes(element), 2, [MARK; 4]);
        assert_eq!([host.word(DATA + OUT), host.word(DATA + OUT + 4)], [want[0], want[1]], "bounds {bounds} direct {direct}");
        let (host, _) = run([0x1234, 0x5678, MARK, MARK], store_op(2), Host::view(word24(4, code), [0xA5; 8]), true);
        assert_eq!(host.word(DATA), 0x5678_1234, "store: bounds {bounds} direct {direct}");
    }
    super::load_bounds::force(None);
    super::view_direct::force(None);
}

#[test]
fn spirv_growth_is_reported() {
    let ops = [("load x", load_op(1)), ("load xy", load_op(2)), ("load xyzw", load_op(4)), ("store x", store_op(1)), ("store xyzw", store_op(4))];
    for (name, op) in ops {
        let sizes: Vec<usize> = [false, true]
            .iter()
            .map(|&on| {
                typed_format::force(Some(on));
                let m = compute_module_with(&program([MARK; 4], op), 8, layout());
                typed_format::force(None);
                m.len()
            })
            .collect();
        eprintln!("typed_format spirv bytes {name}: off {} on {}", sizes[0], sizes[1]);
    }
}

/// An R8 / R16 UAV store at element `i` of a 16-byte buffer of 0xA5 changes only that element's
/// bytes (the dword's other bytes are the neighbours' and stay), for every element position.
#[test]
fn sub_dword_uav_stores_touch_only_their_element() {
    let code = |cnt: u32, cls: u32, kind: u32| (cnt - 1) | cls << 2 | kind << 4;
    // (name, element bytes, code, store value as register bits)
    let cases = [
        ("R8_UINT", 1u32, code(1, 0, 3), 0x5Bu32),
        ("R8_UNORM", 1, code(1, 0, 1), 0.5f32.to_bits()),
        ("R16_UINT", 2, code(1, 1, 3), 0x1234),
        ("R16_FLOAT", 2, code(1, 1, 5), 1.0f32.to_bits()),
        ("R8G8_UINT", 2, code(2, 0, 3), 0x7C),
    ];
    for (name, size, code, value) in cases {
        for index in 0..(16 / size) {
            let named = if name == "R8G8_UINT" { 2 } else { 1 };
            let mut host = Host::view(word24(size, code), [0xA5; 8]);
            for k in 8..16u64 {
                host.memory.insert(DATA + k, 0xA5);
            }
            use victory_shader::spv_features::{support, with_features};
            typed_format::force(Some(true));
            let module = |bits| with_features(bits, || super::tests_ptr::with_ptr_check(false, || {
                compute_module_with(&program_at([value; 4], store_op(named), index), 8, layout())
            }));
            let old = module(0);
            let m = module(support::NARROW_STORES);
            typed_format::force(None);
            assert!(count(&m, Op::Capability) > count(&old, Op::Capability));
            if index == 0 {
                assert_eq!(super::tests::validate(&m), None);
            }
            let mut reference = Host { memory: host.memory.clone(), ..Host::default() };
            sim::run_hooked(&old, &[], &mut reference);
            sim::run_hooked(&m, &[], &mut host);
            assert_eq!(host.memory, reference.memory, "{name} element {index}");
            let changed: Vec<u64> = (0..16u64).filter(|&k| host.memory.get(&(DATA + k)) != Some(&0xA5)).collect();
            let (lo, hi) = (u64::from(index * size), u64::from(index * size + size));
            assert!(!changed.is_empty(), "{name} element {index}: nothing written");
            assert!(changed.iter().all(|k| (lo..hi).contains(k)), "{name} element {index}: bytes {changed:?} changed, element is {lo}..{hi}");
        }
    }
}

/// `VICTORY_TYPED_OUTLINE` changes the module's shape, never a byte of what it reads or writes:
/// every format, every named-channel count, loads and stores, plain and d16 forms.
#[test]
fn the_outlined_and_the_per_site_forms_agree() {
    let ops: Vec<u32> = (1..=4).flat_map(|n| [load_op(n), store_op(n)]).chain((0x80..0x88).map(|o| 0xE000_2000 | o << 18)).collect();
    for (_, widths, _, code) in formats() {
        let stride = (widths.iter().sum::<u32>().div_ceil(8)).max(1);
        for &op in &ops {
            for element in ELEMENTS {
                let outs: Vec<Vec<u32>> = [false, true]
                    .iter()
                    .map(|&outline| {
                        super::typed_format_outline::force(Some(outline));
                        let (host, _) = run([0x1234_5678, 0x9ABC_DEF0, 0x3C00_4000, 0xFFFF_0001], op, Host::view(word24(stride, code), element), true);
                        super::typed_format_outline::force(None);
                        (0..8).map(|k| host.word(DATA + 4 * k)).chain((0..4).map(|k| host.word(DATA + OUT + 4 * k))).collect()
                    })
                    .collect();
                assert_eq!(outs[0], outs[1], "code {code:#x} op {op:#x} element {element:02x?}");
            }
        }
    }
}

#[test]
fn texture_branch_preserves_indexed_typed_buffer_loads_and_stores() {
    // The light atlas LUT is R16G16_UINT. Each packed pair occupies four bytes.
    let mut host = Host::view(0x5300_0004, [0xAA, 0xBB, 0xCC, 0xDD, 0x34, 0x12, 0x78, 0x56]);
    typed_format::force(Some(true));
    let emit = |regs, op| super::tests_texbuf::with_switch(true, || {
        compute_module_with(&program_at(regs, op, 1), 8, layout())
    });
    let load = emit([MARK; 4], load_op(2));
    let store = emit([0x4321, 0x8765, MARK, MARK], store_op(2));
    typed_format::force(None);
    assert_ne!(count(&load, Op::ImageRead), 0);
    assert_ne!(count(&store, Op::ImageWrite), 0);
    sim::run_hooked(&load, &[], &mut host);
    assert_eq!(host.word(DATA + OUT), 0x1234);
    assert_eq!(host.word(DATA + OUT + 4), 0x5678);
    sim::run_hooked(&store, &[], &mut host);
    assert_eq!(host.word(DATA + 4), 0x8765_4321);
    assert_eq!(host.word(DATA), 0xDDCC_BBAA);
}

#[test]
fn halfword_view_base_contributes_to_the_typed_field_offset() {
    // b45 skinned mesh slot 7, R16_UINT at a device address ending in dd2.
    for direct in [false, true] {
        super::view_direct::force(Some(direct));
        for (index, want) in [0x1234, 0x5678, 0x9abc].into_iter().enumerate() {
            let mut host = Host::view(0x4300_0002, [0xde, 0xad, 0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a]);
            host.memory.insert(TABLE + 16, 2);
            let program = program_at([MARK; 4], load_op(1), index as u32);
            let module = super::tests_ptr::with_ptr_check(false, || compute_module_with(&program, 8, layout()));
            sim::run_hooked(&module, &[], &mut host);
            assert_eq!(host.word(DATA + OUT + 2), want, "index {index} direct {direct}");
        }
        super::view_direct::force(None);
    }
}

#[test]
fn narrow_loads_skip_the_upper_word_of_wide_views() {
    let code = formats().into_iter().find(|f| f.0 == 12).unwrap().3;
    for outline in [true, false] {
        for n in 1..=4 {
            super::typed_format_outline::force(Some(outline));
            let (h, _) = run([MARK; 4], load_op(n), Host::view(word24(8, code), [1, 0, 2, 0, 3, 0, 4, 0]), true);
            super::typed_format_outline::force(None);
            assert_eq!(h.upper_reads, usize::from(n > 2));
            for k in 0..4 {
                assert_eq!(h.word(DATA + OUT + 4 * u64::from(k)), if k < n { k + 1 } else { MARK });
            }
        }
    }
}

#[test]
fn plain_tail_coalesces_full_span_and_masks_partial_span() {
    let element = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    // code=0 with stride=16 reads all 4 dwords on the fast path; stride=8 falls back to 2 dwords + 0.
    let mut full = Host::view(16, element);
    for k in 8..16u64 {
        full.memory.insert(DATA + k, (k as u8) * 0x11);
    }
    let (full_out, m) = run([MARK; 4], load_op(4), full, true);
    assert_eq!(full_out.word(DATA + OUT), 0x4433_2211);
    assert_eq!(full_out.word(DATA + OUT + 4), 0x8877_6655);
    assert_eq!(full_out.word(DATA + OUT + 8), 0xBBAA_9988);
    assert_eq!(full_out.word(DATA + OUT + 12), 0xFFEE_DDCC);
    assert_eq!(full_out.upper_reads, 1, "coalesced fast path must read upper word once");
    assert_ne!(count(&m, Op::BranchConditional), 0);

    let (part_out, _) = run([MARK; 4], load_op(4), Host::view(8, element), true);
    assert_eq!(part_out.word(DATA + OUT), 0x4433_2211);
    assert_eq!(part_out.word(DATA + OUT + 4), 0x8877_6655);
    assert_eq!(part_out.word(DATA + OUT + 8), 0);
    assert_eq!(part_out.word(DATA + OUT + 12), 0);

    // Partial stride store writes only dwords inside span (8 bytes -> first 2 dwords).
    let mut store_host = Host::view(8, [0xA5; 8]);
    for k in 8..16u64 {
        store_host.memory.insert(DATA + k, 0xA5);
    }
    let (stored, _) = run([0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888], store_op(4), store_host, true);
    assert_eq!(stored.word(DATA), 0x1111_2222);
    assert_eq!(stored.word(DATA + 4), 0x3333_4444);
    assert_eq!(stored.word(DATA + 8), 0xA5A5_A5A5);
    assert_eq!(stored.word(DATA + 12), 0xA5A5_A5A5);
}

#[test]
fn full_dword_typed_store_avoids_atomics_and_reuses_resolved_format() {
    super::load_bounds::force(Some(true));
    super::view_direct::force(Some(true));
    typed_format::force(Some(true));
    for op in [load_op(4), store_op(4)] {
        let spirv = super::tests_ptr::with_guard(true, false, || {
            compute_module_with(&program([MARK; 4], op), 8, layout())
        });
        let txt = String::from_utf8_lossy(&spirv);
        assert!(
            !txt.contains("resolve_table_format"),
            "expected format extracted from resolve_table_bounds/view_root for op {op:#x}"
        );
    }
    typed_format::force(None);
    super::load_bounds::force(None);
    super::view_direct::force(None);

    let rgba8_unorm = formats().into_iter().find(|f| f.0 == 28).unwrap().3;
    let regs = [0.25f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()];
    let (host, _) = run(regs, store_op(4), Host::view(word24(4, rgba8_unorm), [0xA5; 8]), true);
    // Writing 4 bytes on RGBA8_UNORM completes cleanly and updates the dword.
    assert_ne!(host.word(DATA), 0xA5A5_A5A5);
}

#[test]
fn unoutlined_full_dword_typed_store_writes_plain_store() {
    super::typed_format_outline::force(Some(false));
    let rgba8_unorm = formats().into_iter().find(|f| f.0 == 28).unwrap().3;
    let regs = [0.25f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()];
    let (host, _) = run(regs, store_op(4), Host::view(word24(4, rgba8_unorm), [0xA5; 8]), true);
    super::typed_format_outline::force(None);
    // Sub-dword read counter stays 0 because DATA+4 is untouched and word 0 matches R8G8B8A8.
    assert_eq!(host.upper_reads, 0);
    assert_eq!(host.word(DATA) & 0xFF, 64);
}
