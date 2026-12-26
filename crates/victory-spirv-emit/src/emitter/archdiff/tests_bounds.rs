//! Out-of-range buffer loads (`VICTORY_LOAD_BOUNDS`), translated and run on
//! the simulator against the reference (`victory_isa_ref::buffer`): raw
//! `dword{,x2,x3,x4}` loads per dword, sub-dword and format loads all or
//! nothing, structured (`idxen`) loads by index, `soffset` outside the check,
//! and `s_buffer_load_*` against the view's byte length. Descriptor 0 of the
//! table is the bounded view ([`super::fake::VIEW0`]): the native side reads
//! the V# D3D12 builds for it, the translated side the host's stamp.

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::fake::{PATTERN, VIEW0, View0};
use crate::emitter::smem_bounds::SmemMode;
use super::run::{self, Verdict};

/// Non-zero data, so a zero in a register can only come from the range check.
pub(super) const DATA: [u32; 8] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444, 0x5555_5555, 0x6666_6666, 0x7777_7777, 0x8888_8888];

pub(super) fn program(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0   (the bounded view)
        0xFA00_0000,
        0xF408_0302, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (where results go)
        0xFA00_0020,
        0x3406_0084, // v_lshlrev_b32 v3, 4, v0
        0x7E08_0280, // v_mov_b32 v4..v7, 0
        0x7E0A_0280,
        0x7E0C_0280,
        0x7E0E_0280,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1000, // buffer_store_dwordx4 v[4:7], v3, s[12:15], 0 offen
        0x8003_0403,
        0xBF81_0000, // s_endpgm
    ]);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7 | 2 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `v2 = tid << shift`, then the MUBUF `op` into `v[4:]` at `v2` (offen, or
/// idxen when `idx`), constant `offset`, `soffset` an inline constant (0x80 = 0).
pub(super) fn mubuf(op: u32, shift: u32, idx: bool, offset: u32, soffset: u32) -> NativeProgram {
    let mode = if idx { 1 << 13 } else { 1 << 12 };
    program(&[
        0x3404_0080 | shift, // v_lshlrev_b32 v2, shift, v0
        0xE000_0000 | op << 18 | mode | offset,
        soffset << 24 | 2 << 16 | 4 << 8 | 2,
    ])
}

/// `s_buffer_load_<op>` into `s[16:]` at `imm` (+ `s6 = soff` when given),
/// copied to `v[4:7]`.
fn sbuf(op: u32, imm: u32, soff: Option<u32>) -> NativeProgram {
    let mut body = Vec::new();
    let soffset = match soff {
        Some(v) => {
            body.extend_from_slice(&[0xBE86_03FF, v]); // s_mov_b32 s6, v
            6
        }
        None => 125,
    };
    body.extend_from_slice(&[
        0xF400_0404 | op << 18, // s_buffer_load s[16:..], s[8:11]
        soffset << 25 | imm,
        0xBF8C_C07F,
        0x7E08_0210, // v_mov_b32 v4..v7, s16..s19
        0x7E0A_0211,
        0x7E0C_0212,
        0x7E0E_0213,
    ]);
    program(&body)
}

/// Every lane given, one view: `(cases agreed, failures)`.
fn check(name: &str, p: &NativeProgram, view: View0, lanes: &[usize], failures: &mut Vec<String>) -> usize {
    VIEW0.with(|v| v.set(Some(view)));
    // What a scalar load brought. `v[4:7]` are what the program stores: one that only ever gets the 0 it starts with
    // keeps no store to compare, which differs between builds of the same answer.
    let live = (16..32).map(Reg::S).collect();
    let mut agreed = 0;
    for &lane in lanes {
        match run::compare_live(p, 7, lane, Some(&live)) {
            Verdict::Match { stores, .. } if stores > 0 => agreed += 1,
            other => failures.push(format!("{name} {view:?} lane {lane}: {other:?}")),
        }
    }
    VIEW0.with(|v| v.set(None));
    agreed
}

fn raw(byte_len: u32) -> View0 {
    View0 { stride: 4, byte_len, raw: true }
}

/// All the cases, with `VICTORY_LOAD_BOUNDS` as given and `VICTORY_SMEM_BOUNDS` as `smem`:
/// `(agreed, failures)`.
fn sweep_with(on: bool, smem: SmemMode) -> (usize, Vec<String>) {
    crate::emitter::load_bounds::force(Some(on));
    crate::emitter::smem_bounds::force(Some(smem));
    PATTERN.with(|p| p.set(Some(&DATA)));
    let lanes = [0usize, 3, 7, 8, 9, 15, 24, 25, 26, 40, 63];
    let mut failures = Vec::new();
    let mut agreed = 0;
    // Raw loads: dword (12), x2 (13), x3 (15), x4 (14), ubyte (8), ushort (10).
    // Dword offsets stay dword aligned and a short stays inside its dword: the
    // translation reads aligned dwords, which is not what is compared here.
    let dword_offsets = [(2, 0, 0x80), (2, 8, 0x80), (3, 0, 0x84), (4, 4, 0xc0)];
    let byte_offsets = [(0, 0, 0x80), (0, 1, 0x84), (1, 3, 0xc0)];
    let short_offsets = [(1, 0, 0x80), (1, 2, 0x84), (2, 2, 0xc0)];
    for (op, what) in [(12, "dword"), (13, "x2"), (15, "x3"), (14, "x4"), (8, "ubyte"), (10, "ushort")] {
        let offsets: &[(u32, u32, u32)] = match op {
            8 => &byte_offsets,
            10 => &short_offsets,
            _ => &dword_offsets,
        };
        for len in [37, 100, 104, 0x7fff_ffff] {
            for &(shift, offset, soffset) in offsets {
                let p = mubuf(op, shift, false, offset, soffset);
                agreed += check(&format!("raw {what} shift {shift} offset {offset} soffset {soffset:#x}"), &p, raw(len), &lanes, &mut failures);
            }
        }
    }
    // Structured loads by index: 10 elements of 16 bytes (x4 within, x4 at +8 crossing the element).
    for (op, offset) in [(12, 0), (14, 0), (14, 8), (3, 0)] {
        let view = View0 { stride: 16, byte_len: 160, raw: false };
        let p = mubuf(op, 0, true, offset, 0x80);
        agreed += check(&format!("structured op {op} offset {offset}"), &p, view, &lanes, &mut failures);
    }
    // Scalar buffer loads: dword (8), x2 (9), x4 (10), x8 (11), x16 (12).
    for op in 8..=12 {
        for (imm, soff) in [(0, None), (36, None), (60, None), (64, None), (0, Some(52)), (8, Some(0x7fff_fff0))] {
            let p = sbuf(op, imm, soff);
            agreed += check(&format!("s_buffer op {op} imm {imm} soff {soff:?}"), &p, raw(64), &[0], &mut failures);
        }
    }
    PATTERN.with(|p| p.set(None));
    crate::emitter::load_bounds::force(None);
    crate::emitter::smem_bounds::force(None);
    (agreed, failures)
}

fn sweep(on: bool) -> (usize, Vec<String>) {
    sweep_with(on, if on { SmemMode::Exact } else { SmemMode::Off })
}

/// The scalar cases of [`sweep_with`] whose load straddles the 64-byte view's end: some
/// dwords in, some out.
fn straddling() -> Vec<String> {
    let mut out = Vec::new();
    for (op, n) in (8..=12).zip([1u32, 2, 4, 8, 16]) {
        for (imm, soff) in [(0u32, None), (36, None), (60, None), (64, None), (0, Some(52u32)), (8, Some(0x7fff_fff0))] {
            let o = imm.wrapping_add(soff.unwrap_or(0));
            if o < 64 && o + 4 * n > 64 {
                out.push(format!("s_buffer op {op} imm {imm} soff {soff:?} "));
            }
        }
    }
    out
}

/// `VICTORY_SMEM_BOUNDS` alone: `exact` agrees with the reference on every scalar case;
/// `whole` (the default) on every one but the loads that straddle the view's end, whose
/// in-range dwords it reads as 0 too; vector loads past the view still read data.
#[test]
fn the_smem_check_alone_bounds_every_scalar_buffer_load() {
    let (_, unchecked) = sweep_with(false, SmemMode::Off);
    let teeth = unchecked.iter().filter(|f| f.starts_with("s_buffer")).count();
    assert!(teeth > 0, "the scalar cases have teeth");
    let (agreed, failures) = sweep_with(false, SmemMode::Exact);
    let scalar: Vec<&String> = failures.iter().filter(|f| f.starts_with("s_buffer")).collect();
    println!("exact: {agreed} agreed, {} differ, {} of them scalar (unchecked: {teeth})", failures.len(), scalar.len());
    assert!(scalar.is_empty(), "{scalar:#?}");
    assert!(failures.len() > 100, "vector loads are not checked by the SMEM switch");
    let (agreed, failures) = sweep_with(false, SmemMode::Whole);
    let scalar: Vec<&String> = failures.iter().filter(|f| f.starts_with("s_buffer")).collect();
    let straddle = straddling();
    println!("whole: {agreed} agreed, {} scalar differ, {} straddle", scalar.len(), straddle.len());
    let other: Vec<&&String> = scalar.iter().filter(|f| !straddle.iter().any(|s| f.starts_with(s.as_str()))).collect();
    assert!(other.is_empty(), "only straddling loads may differ: {other:#?}");
    assert!(!scalar.is_empty() && scalar.len() <= straddle.len(), "{scalar:#?}");
}

/// `VICTORY_VIEW_DIRECT` keeps every answer of the default (`VICTORY_SMEM_BOUNDS=whole`, loads
/// unbounded by length) and of `VICTORY_LOAD_BOUNDS=1`: the same cases differ from the
/// reference, scalar and vector, with no guarded load left in the scalar path.
#[test]
fn view_direct_keeps_every_bounded_answer() {
    for (on, smem) in [(false, SmemMode::Whole), (true, SmemMode::Exact), (false, SmemMode::Off)] {
        crate::emitter::view_direct::force(Some(false));
        let (agreed_off, failures_off) = sweep_with(on, smem);
        crate::emitter::view_direct::force(Some(true));
        let (agreed_on, failures_on) = sweep_with(on, smem);
        crate::emitter::view_direct::force(None);
        println!("load bounds {on} smem {smem:?}: off {agreed_off} agreed, on {agreed_on}");
        assert_eq!(failures_off, failures_on, "load bounds {on} smem {smem:?}");
        assert_eq!(agreed_off, agreed_on);
    }
    // The scalar path takes the bound: no guarded call left (loads unbounded by length).
    crate::emitter::load_bounds::force(Some(false));
    let cases = [
        ("s_buffer_load_dwordx4", false, true),
        ("s_buffer_load_dwordx4", true, false),
        ("s_buffer_load_dwordx16", true, false),
        ("buffer_load_dwordx4", true, false),
    ];
    for (op, side, want) in cases {
        crate::emitter::view_direct::force(Some(side));
        let p = match op {
            "s_buffer_load_dwordx4" => sbuf(10, 36, Some(5)),
            "s_buffer_load_dwordx16" => sbuf(12, 36, Some(5)),
            _ => mubuf(14, 2, false, 0, 0x80),
        };
        let t = victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&p)).expect("translates");
        crate::emitter::view_direct::force(None);
        let c = super::tests_view_census::cost(&t.spirv).expect("parses");
        assert_eq!(c.guarded > 0, want, "op {op} view direct {side}: {c:?}");
    }
    crate::emitter::load_bounds::force(None);
}

/// `VICTORY_GUARD_COALESCE` keeps every answer of `view_direct` and of the default,
/// including multi-load `s_buffer_load_dword` chains where the view ends halfway between
/// two coalesced offsets (partial out-of-bounds).
#[test]
fn guard_coalesce_keeps_every_bounded_answer() {
    for (on, smem) in [(false, SmemMode::Whole), (true, SmemMode::Exact), (false, SmemMode::Off)] {
        crate::emitter::guard_coalesce::force(Some(false));
        let (agreed_off, failures_off) = sweep_with(on, smem);
        crate::emitter::guard_coalesce::force(Some(true));
        let (agreed_on, failures_on) = sweep_with(on, smem);
        crate::emitter::guard_coalesce::force(None);
        println!("guard_coalesce load bounds {on} smem {smem:?}: off {agreed_off} agreed, on {agreed_on}");
        assert_eq!(failures_off, failures_on, "load bounds {on} smem {smem:?}");
        assert_eq!(agreed_off, agreed_on);
    }
}

/// 4-load `s_buffer_load_dword` chain at byte offsets 0, 8, 16, 24 where the view
/// ends halfway between two coalesced offsets (partial out-of-bounds).
#[test]
fn s_buffer_chain_coalesces_exact_partial_oob_boundaries() {
    let mut body = Vec::new();
    for (i, imm) in [0u32, 8, 16, 24].into_iter().enumerate() {
        let sdst = 16 + i as u32;
        body.push(0xF400_0004 | (8 << 18) | (sdst << 6));
        body.push((125 << 25) | imm);
    }
    body.extend_from_slice(&[
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E08_0210, // v_mov_b32 v4..v7, s16..s19
        0x7E0A_0211,
        0x7E0C_0212,
        0x7E0E_0213,
    ]);
    let p = program(&body);
    PATTERN.with(|pat| pat.set(Some(&DATA)));
    for smem in [SmemMode::Whole, SmemMode::Exact] {
        crate::emitter::load_bounds::force(Some(false));
        crate::emitter::smem_bounds::force(Some(smem));
        let mut fail_off = Vec::new();
        let mut fail_on = Vec::new();
        crate::emitter::guard_coalesce::force(Some(false));
        let mut agreed_off = 0;
        for len in [0u32, 3, 4, 7, 8, 11, 12, 16, 19, 20, 24, 27, 28, 64] {
            agreed_off += check(&format!("s_buffer chain smem {smem:?} len {len}"), &p, raw(len), &[0], &mut fail_off);
        }
        crate::emitter::guard_coalesce::force(Some(true));
        let mut agreed_on = 0;
        for len in [0u32, 3, 4, 7, 8, 11, 12, 16, 19, 20, 24, 27, 28, 64] {
            agreed_on += check(&format!("s_buffer chain smem {smem:?} len {len}"), &p, raw(len), &[0], &mut fail_on);
        }
        crate::emitter::guard_coalesce::force(None);
        crate::emitter::smem_bounds::force(None);
        crate::emitter::load_bounds::force(None);
        assert_eq!(fail_off, fail_on, "s_buffer chain smem {smem:?}: off {agreed_off} on {agreed_on}");
        assert_eq!(agreed_off, agreed_on);
        let unexpected: Vec<_> = fail_on.iter().filter(|f| !f.contains(" len 0 ")).collect();
        assert!(unexpected.is_empty(), "s_buffer chain smem {smem:?} ({agreed_on} agreed): {unexpected:#?}");
    }
    PATTERN.with(|pat| pat.set(None));
}

#[test]
fn out_of_range_loads_agree_with_the_reference() {
    let listing = victory_shader::gfx10::decode(&mubuf(14, 2, false, 6, 0x84).code).unwrap();
    let text: Vec<String> = listing.iter().map(|i| i.text(true)).collect();
    assert!(text.iter().any(|t| t.starts_with("buffer_load_dwordx4") && t.contains("offen")), "{text:#?}");
    let listing = victory_shader::gfx10::decode(&sbuf(11, 36, Some(5)).code).unwrap();
    let text: Vec<String> = listing.iter().map(|i| i.text(true)).collect();
    assert!(text.iter().any(|t| t.starts_with("s_buffer_load_dwordx8")), "{text:#?}");
    let (agreed, failures) = sweep(true);
    for f in failures.iter().take(40) {
        println!("{f}");
    }
    println!("{agreed} agreed, {} differ", failures.len());
    assert!(failures.is_empty(), "{agreed} agreed, {} differ:\n{}", failures.len(), failures.join("\n"));
}

/// The sweep has teeth: without the check, loads past the view read data.
#[test]
fn without_the_check_out_of_range_loads_read_data() {
    let (agreed, failures) = sweep(false);
    println!("{agreed} agreed, {} differ (switch off)", failures.len());
    assert!(failures.len() > 100, "only {} cases differ with the check off", failures.len());
}

/// `(words, instructions)` of a SPIR-V module.
fn size_of(spirv: &[u8]) -> (usize, usize) {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut insts) = (5, 0);
    while at < words.len() {
        at += (words[at] >> 16).max(1) as usize;
        insts += 1;
    }
    (words.len(), insts)
}

/// Instruction count by opcode.
fn opcodes(spirv: &[u8], into: &mut std::collections::BTreeMap<u32, usize>) {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut at = 5;
    while at < words.len() {
        *into.entry(words[at] & 0xffff).or_default() += 1;
        at += (words[at] >> 16).max(1) as usize;
    }
}

/// The cost of the check: `ARCHDIFF_COST=<name filter>` (`:` = every named
/// compute program) translates the `ARCHDIFF_COST_TOP` (15) largest programs and
/// a sample of `ARCHDIFF_COST_SAMPLE` (200) others with the switch on and off
/// and prints their SPIR-V instruction counts.
#[test]
fn load_bounds_cost() {
    let (Some(data), Ok(filter)) = (super::archive::open(), std::env::var("ARCHDIFF_COST")) else { return };
    let top: usize = std::env::var("ARCHDIFF_COST_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
    let sample: usize = std::env::var("ARCHDIFF_COST_SAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let mut entries = super::archive::compute(&data, &filter, usize::MAX);
    entries.sort_by_key(|e| std::cmp::Reverse(e.program.code.len()));
    let step = (entries.len().saturating_sub(top) / sample.max(1)).max(1);
    let picked: Vec<_> = entries.iter().take(top).chain(entries.iter().skip(top).step_by(step).take(sample)).collect();
    let mut totals = [[0usize; 2]; 2];
    for (k, e) in picked.iter().enumerate() {
        let mut sizes = [(0, 0); 2];
        let mut hist = [std::collections::BTreeMap::new(), std::collections::BTreeMap::new()];
        for (side, on) in [(0, false), (1, true)] {
            crate::emitter::load_bounds::force(Some(on));
            let t = victory_shader::emit::with_program(&e.hash, || crate::driver::translate_with_registers(&e.program));
            if let Ok((m, _)) = &t {
                opcodes(m, &mut hist[side]);
            }
            sizes[side] = t.map(|(m, _)| size_of(&m)).unwrap_or((0, 0));
        }
        if k < top && std::env::var("ARCHDIFF_COST_HIST").is_ok() {
            let mut delta: Vec<(i64, u32)> =
                hist[1].iter().map(|(op, n)| (*n as i64 - hist[0].get(op).copied().unwrap_or(0) as i64, *op)).filter(|d| d.0 != 0).collect();
            delta.sort();
            println!("  opcode deltas (op: n): {:?}", delta.iter().rev().take(14).map(|(d, op)| format!("{op}:{d:+}")).collect::<Vec<_>>());
        }
        crate::emitter::load_bounds::force(None);
        let (off, on) = (sizes[0].1, sizes[1].1);
        if off == 0 || on == 0 {
            continue;
        }
        let group = usize::from(k >= top);
        totals[group][0] += off;
        totals[group][1] += on;
        if k < top {
            let pct = 100.0 * (on as f64 - off as f64) / off as f64;
            println!("{} {:<60} code {:>6} B  insts off {off:>7} on {on:>7}  {pct:+.2}%", e.hash, e.name, e.program.code.len());
        }
    }
    for (group, name) in [(0, "largest"), (1, "sample")] {
        let [off, on] = totals[group];
        let pct = if off == 0 { 0.0 } else { 100.0 * (on as f64 - off as f64) / off as f64 };
        println!("{name}: instructions off {off} on {on} ({pct:+.2}%)");
    }
}
