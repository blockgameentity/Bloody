//! Census of the console's float mode over the archive: each program record's
//! `FLOAT_MODE` (`victory_shader::float_mode`) by stage, and every instruction
//! that changes the `MODE` register at run time (`s_setreg*` of `HW_REG_MODE`,
//! `s_denorm_mode`, `s_round_mode`), by the `MODE` field it writes.
//!
//! `cargo nextest run -p victory-spirv-emit float_mode_census --run-ignored all
//! --no-capture` (one thread, ~30 s; reads `shaders.rpf`).
//!
//! 2026-12-12, 26,698 program records (Cs 2,689, Es 195, Gs 195, Ms 9,282,
//! Ps 12,101, Vs 2,236): `FLOAT_MODE` is `0xc0` in every one (`f32` denormals
//! flushed in and out, `f16`/`f64` kept, nearest even). No program writes a
//! denormal field at run time (no `s_denorm_mode`, no `s_setreg` of
//! `MODE[7:4]`). The only `MODE` writes are `s_setreg_imm32_b32 hwreg(MODE, 2,
//! 2)`, the `f16`/`f64` rounding mode: 3 (toward zero) in 390 pixel programs,
//! back to 0 in 571 compute, 127 mesh, 456 pixel and 18 vertex programs.

use std::collections::{BTreeMap, BTreeSet};

use victory_game::sgd5;
use victory_shader::gfx10::{Fields, Instruction};
use victory_shader::{Container, FourCC};

/// `HW_REG_MODE`'s id in a `hwreg` operand.
const HW_REG_MODE: u32 = 1;

/// The `MODE` fields bits `offset..offset + size` cover.
fn fields(offset: u32, size: u32) -> Vec<&'static str> {
    let names = [(0, 2, "round32"), (2, 2, "round16_64"), (4, 2, "denorm32"), (6, 2, "denorm16_64"), (8, 24, "other")];
    names
        .iter()
        .filter(|&&(at, len, _)| offset < at + len && at < offset + size)
        .map(|&(_, _, n)| n)
        .collect()
}

/// What `inst` writes to `MODE`, as `field=value` (`?` for a register source), or nothing.
fn mode_write(inst: &Instruction, wave64: bool) -> Vec<String> {
    let name = inst.name().unwrap_or("?");
    match name {
        "s_denorm_mode" | "s_round_mode" => vec![format!("{name}={:#x}", inst.words[0] & 0xffff)],
        "s_setreg_b32" | "s_setreg_imm32_b32" => {
            let Fields::Sop { imm: Some(imm), .. } = inst.fields(wave64) else { return Vec::new() };
            let imm = u32::from(imm);
            let (id, offset, size) = (imm & 0x3f, imm >> 6 & 0x1f, (imm >> 11 & 0x1f) + 1);
            if id != HW_REG_MODE {
                return Vec::new();
            }
            let value = match (name, inst.words.get(1)) {
                ("s_setreg_imm32_b32", Some(v)) => format!("{v:#x}"),
                _ => "?".to_owned(),
            };
            fields(offset, size).into_iter().map(|f| format!("{f}={value}")).collect()
        }
        _ => Vec::new(),
    }
}

#[test]
fn mode_fields_name_the_bits_they_cover() {
    assert_eq!(fields(2, 2), ["round16_64"]);
    assert_eq!(fields(4, 4), ["denorm32", "denorm16_64"]);
    assert_eq!(fields(0, 32), ["round32", "round16_64", "denorm32", "denorm16_64", "other"]);
}

#[test]
#[ignore = "reads every program of shaders.rpf"]
fn float_mode_census() {
    let Some(data) = super::archive::open() else { return };
    let mut modes: BTreeMap<(String, u8), usize> = BTreeMap::new();
    let mut writes: BTreeMap<(String, String), BTreeSet<String>> = BTreeMap::new();
    let mut programs = 0usize;
    for record in sgd5::records(&data) {
        let Some(name) = record.name else { continue };
        let Some(bytes) = record.unpack() else { continue };
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(found) = victory_shader::native::native_programs(dxil.data) else { continue };
        for p in found {
            programs += 1;
            let stage = format!("{:?}", p.stage);
            *modes.entry((stage.clone(), p.float_mode.map_or(0, |m| m.0))).or_default() += 1;
            let Ok(list) = victory_shader::gfx10::decode(&p.code) else { continue };
            for w in list.iter().flat_map(|i| mode_write(i, p.wave64)) {
                writes.entry((stage.clone(), w)).or_default().insert(name.to_owned());
            }
        }
    }
    println!("{programs} program records");
    for ((stage, mode), n) in &modes {
        let m = victory_shader::float_mode::FloatMode(*mode);
        println!(
            "FLOAT_MODE {stage:>2} {mode:#04x} x{n}: denorm32 {:?}, denorm16_64 {:?}, round32 {}, round16_64 {}",
            m.denorm32(),
            m.denorm16_64(),
            m.round32(),
            m.round16_64()
        );
    }
    for ((stage, w), names) in &writes {
        println!("MODE write {stage:>2} {w}: {} programs (e.g. {})", names.len(), names.iter().next().map_or("", |s| s));
    }
}

/// Instructions in a SPIR-V module (header left out) and how many are `FAbs`.
fn count(spirv: &[u8]) -> (usize, usize) {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    let (mut all, mut fabs, mut at) = (0, 0, 5);
    while at < words.len() {
        let n = ((words[at] >> 16) as usize).max(1);
        all += 1;
        // `OpExtInst` (12) of GLSL.std.450 `FAbs` (4).
        fabs += usize::from(words[at] & 0xffff == 12 && words.get(at + 4) == Some(&4));
        at += n;
    }
    (all, fabs)
}

/// What the denormal mode saves where a device takes it: every distinct program
/// holding a legacy multiply, translated for a device without float controls
/// (the RTX 4090) and for a RADV-like one (`DenormFlushToZero 32`).
/// `cargo nextest run -p victory-spirv-emit float_mode_instruction_delta --run-ignored all
/// --no-capture` (all cores, a few minutes: `scripts/heavy`).
#[test]
#[ignore = "translates every program of shaders.rpf that holds a legacy multiply, twice"]
fn float_mode_instruction_delta() {
    use rayon::prelude::*;
    use victory_shader::float_mode::{self, support};
    let Some(data) = super::archive::open() else { return };
    let legacy = ["v_mul_legacy_f32", "v_mad_legacy_f32", "v_mac_legacy_f32", "v_fma_legacy_f32"];
    let mut seen = std::collections::HashSet::new();
    let mut programs = Vec::new();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(found) = victory_shader::native::native_programs(dxil.data) else { continue };
        for p in found {
            let Ok(list) = victory_shader::gfx10::decode(&p.code) else { continue };
            let n = list.iter().filter(|i| i.name().is_some_and(|n| legacy.contains(&n))).count();
            if n > 0 && p.code.len() <= 256 << 10 && seen.insert(victory_core::hash::hash(&p.code).to_hex()) {
                programs.push((p, n));
            }
        }
    }
    let nvidia = support::STATED | support::PRESERVE16 | support::INDEPENDENT_ALL;
    let rows: Vec<_> = programs
        .par_iter()
        .filter_map(|(p, n)| {
            let one = |bits| {
                float_mode::with_float_controls(bits, || {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::driver::translate_program(p)))
                        .ok()?
                        .ok()
                        .map(|t| count(&t.spirv))
                })
            };
            Some((format!("{:?}", p.stage), *n, one(nvidia)?, one(support::RADV_LIKE)?))
        })
        .collect();
    let mut by_stage: BTreeMap<String, [usize; 6]> = BTreeMap::new();
    for (stage, n, (all_nv, fabs_nv), (all_radv, fabs_radv)) in &rows {
        let s = by_stage.entry(stage.clone()).or_default();
        for (slot, v) in s.iter_mut().zip([1, *n, *all_nv, *all_radv, *fabs_nv, *fabs_radv]) {
            *slot += v;
        }
    }
    println!("{} programs with a legacy multiply, {} translated both ways", programs.len(), rows.len());
    for (stage, [p, n, a, b, fa, fb]) in &by_stage {
        println!(
            "{stage:>2} {p} programs, {n} legacy ops: instructions {a} -> {b} ({:+}, {:+.2}%), FAbs {fa} -> {fb}",
            *b as i64 - *a as i64,
            (*b as f64 - *a as f64) * 100.0 / *a as f64
        );
    }
}
