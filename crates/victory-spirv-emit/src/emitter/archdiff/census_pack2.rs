//! Where a packed FP16 (`pack2`) output's second row goes, over the whole `shaders.rpf`.
//!
//! `pack2_row_rule` runs `victory_shader::pack2::second_rows` over every vertex and mesh
//! program and checks it three ways: against `row + 1`, against the `row2` of the pixel
//! programs linked to them, and against the export masks (a dword holds two channels of the
//! first row, then the second row from the next whole dword). `PACK2_BOOKS=<hot-pipelines.txt>
//! [:...]` names the pipeline books the pairs come from.
//! Results: `docs/status/pack2-row2-2026-12-22.md`.

use std::collections::{BTreeMap, BTreeSet};

use victory_game::sgd5;
use victory_shader::gfx10::Fields;
use victory_shader::native::{HwStage, NativeProgram, StageIo, VsOutput, native_programs};
use victory_shader::pack2::second_rows;
use victory_shader::psv::{Psv, PsvComponent};
use victory_shader::{Container, FourCC};

use super::archive::{hash16, open};

pub(super) struct Program {
    pub name: String,
    pub hash: String,
    pub program: NativeProgram,
    psv: Option<Psv>,
}

pub(super) fn all_programs(data: &[u8]) -> Vec<Program> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for record in sgd5::records(data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = hash16(&bytes);
        if !seen.insert(hash.clone()) {
            continue;
        }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        let psv = container.part(FourCC::PSV0).and_then(|p| Psv::parse(p.data).ok());
        for program in programs {
            out.push(Program {
                name: record.name.unwrap_or("?").to_owned(),
                hash: hash.clone(),
                program,
                psv: psv.clone(),
            });
        }
    }
    out
}

pub(super) fn outputs(p: &NativeProgram) -> &[VsOutput] {
    match &p.io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => &[],
    }
}

/// `(vertex or mesh hash, pixel hash)` of every graphics pipeline in the books.
pub(super) fn pairs() -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    for path in std::env::var("PACK2_BOOKS").unwrap_or_default().split(':') {
        let Ok(text) = std::fs::read_to_string(path) else { continue };
        for line in text.lines().filter(|l| l.starts_with("hot-pipeline|g|")) {
            let stages = line.rsplit('|').next().unwrap_or("");
            let of = |kind: &str| {
                stages
                    .split(',')
                    .find_map(|s| s.strip_prefix(kind).and_then(|s| s.strip_prefix(':')))
            };
            if let (Some(v), Some(p)) = (of("mesh").or_else(|| of("vertex")), of("pixel")) {
                out.insert((v.to_owned(), p.to_owned()));
            }
        }
    }
    out
}

fn bump<K: Ord>(map: &mut BTreeMap<K, usize>, key: K) {
    *map.entry(key).or_default() += 1;
}

/// Channels of 16-bit output row `row`.
fn channels(psv: &Psv, row: u8) -> u8 {
    psv.outputs_at(u32::from(row))
        .filter(|e| matches!(e.component, PsvComponent::F16 | PsvComponent::U16 | PsvComponent::I16))
        .map(|e| e.start_col + e.cols)
        .max()
        .unwrap_or(0)
}

/// Dwords the exports of `param` enable, as one past the highest.
fn exported_dwords(p: &NativeProgram, param: u8) -> u8 {
    let mut mask = 0u8;
    for i in &victory_shader::gfx10::decode(&p.code).expect("decodes") {
        if let Fields::Exp { target, src, .. } = i.fields(p.wave64)
            && target == 32 + param
        {
            mask |= (0..4).filter(|&k| src[k].is_some()).fold(0, |m, k| m | 1 << k);
        }
    }
    (8 - mask.leading_zeros()) as u8
}

/// Attributes of which `p` reads a high half.
fn high_reads(p: &NativeProgram) -> BTreeSet<u8> {
    let mut out = BTreeSet::new();
    for i in &victory_shader::gfx10::decode(&p.code).expect("decodes") {
        let text = i.text(p.wave64);
        if text.starts_with("v_interp")
            && text.ends_with(" high")
            && let Some(at) = text.find("attr")
        {
            out.extend(text[at + 4..].split('.').next().and_then(|n| n.parse::<u8>().ok()));
        }
    }
    out
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn pack2_row_rule() {
    let data = open().expect("shaders.rpf");
    let programs = all_programs(&data);
    let by_hash: BTreeMap<(&str, bool), &Program> = programs
        .iter()
        .map(|p| ((p.hash.as_str(), p.program.stage == HwStage::Ps), p))
        .collect();

    let (mut rule, mut masks, mut stages) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let (mut primitive, mut primitive_pack2) = (0usize, 0usize);
    let mut changed = 0usize;
    for p in &programs {
        let outs = outputs(&p.program);
        primitive += outs.iter().filter(|o| o.param & 0x80 != 0).count();
        primitive_pack2 += outs.iter().filter(|o| o.param & 0x80 != 0 && o.pack2).count();
        if !outs.iter().any(|o| o.pack2) {
            continue;
        }
        let Some(psv) = &p.psv else {
            bump(&mut stages, format!("{:?} without PSV0", p.program.stage));
            continue;
        };
        bump(&mut stages, format!("{:?} PSV stage {}", p.program.stage, psv.stage));
        let mut apart = false;
        for (row, second) in second_rows(psv, outs) {
            bump(&mut rule, second.map_or("no row".to_owned(), |r| format!("row+{}", r - row)));
            apart |= second != row.checked_add(1);
            let param = outs.iter().find(|o| o.pack2 && o.row == row).map_or(0, |o| o.param);
            let need = channels(psv, row).div_ceil(2) + second.map_or(0, |r| channels(psv, r).div_ceil(2));
            let got = exported_dwords(&p.program, param);
            bump(&mut masks, match got.cmp(&need) {
                std::cmp::Ordering::Equal => "exports the dwords the two rows fill",
                std::cmp::Ordering::Greater => "exports more",
                std::cmp::Ordering::Less => "exports fewer",
            });
        }
        changed += usize::from(apart);
    }
    println!("rule over pack2 outputs {rule:?}");
    println!("programs where the rule differs from row+1: {changed}");
    println!("per-primitive outputs {primitive}, of them pack2 {primitive_pack2}");
    println!("pack2 programs by PSV stage {stages:?}");
    println!("export masks {masks:?}");

    let mut pixel = BTreeMap::new();
    for p in &programs {
        let StageIo::Ps { inputs, .. } = &p.program.io else { continue };
        if !inputs.iter().any(|i| i.pack2) {
            continue;
        }
        let high = high_reads(&p.program);
        for i in inputs.iter().filter(|i| i.pack2) {
            bump(&mut pixel, (if i.row2 == i.row { "row2 == row" } else { "row2 != row" }, high.contains(&i.attr)));
        }
    }
    println!("pixel pack2 inputs (row2, reads a high half) {pixel:?}");

    let mut verdict = BTreeMap::new();
    let mut broken = BTreeSet::new();
    for (v, f) in &pairs() {
        let (Some(v), Some(f)) = (by_hash.get(&(v.as_str(), false)), by_hash.get(&(f.as_str(), true))) else {
            continue;
        };
        let StageIo::Ps { inputs, .. } = &f.program.io else { continue };
        let outs = outputs(&v.program);
        let found = v.psv.as_ref().map(|psv| second_rows(psv, outs)).unwrap_or_default();
        for i in inputs.iter().filter(|i| i.pack2) {
            let second = found.iter().find(|&&(row, _)| row == i.row).map(|&(_, second)| second);
            let Some(second) = second else {
                bump(&mut verdict, "input pack2 without a pack2 output of its row".to_owned());
                continue;
            };
            if i.row2 == i.row {
                bump(&mut verdict, format!("PS row2 == row, rule {}", if second.is_none() { "no row" } else { "a row" }));
                continue;
            }
            let next = i.row.checked_add(1);
            bump(
                &mut verdict,
                format!(
                    "rule {} PS row2, row+1 {} PS row2",
                    if second == Some(i.row2) { "==" } else { "!=" },
                    if next == Some(i.row2) { "==" } else { "!=" },
                ),
            );
            if next != Some(i.row2) {
                broken.insert((v.hash.clone(), f.hash.clone(), v.name.clone(), f.name.clone()));
            }
        }
    }
    println!("consumer check {verdict:?}");
    println!("linked pairs where row+1 != PS row2: {}", broken.len());
    for (v, f, vn, fn_) in &broken {
        println!("broken {v} {vn} + {f} {fn_}");
    }
}
