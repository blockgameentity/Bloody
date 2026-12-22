//! Where a packed FP16 (`pack2`) output's second row goes, over the whole `shaders.rpf`.
//!
//! `pack2_row_rule` tries "the next 16-bit row of the PSV output signature that no
//! output entry names" against `row + 1`, and checks both against the `row2` of the
//! pixel programs linked to them. `PACK2_BOOKS=<hot-pipelines.txt>[:...]` names the
//! pipeline books the vertex/mesh + pixel pairs come from.
//! Results: `docs/status/pack2-row2-2026-12-22.md`.

use std::collections::{BTreeMap, BTreeSet};

use victory_game::sgd5;
use victory_shader::psv::{Psv, PsvComponent};
use victory_shader::native::{HwStage, NativeProgram, StageIo, VsOutput, native_programs};
use victory_shader::{Container, FourCC};

use super::archive::{hash16, open};

struct Program {
    name: String,
    hash: String,
    program: NativeProgram,
}

fn all_programs(data: &[u8]) -> Vec<Program> {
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
        for program in programs {
            out.push(Program {
                name: record.name.unwrap_or("?").to_owned(),
                hash: hash.clone(),
                program,
            });
        }
    }
    out
}

fn outputs(p: &NativeProgram) -> &[VsOutput] {
    match &p.io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => &[],
    }
}

/// `(vertex or mesh hash, pixel hash)` of every graphics pipeline in the books.
fn pairs() -> BTreeSet<(String, String)> {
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

/// The candidate rule: the first 16-bit row of the output signature after `row`
/// that no output entry names.
fn next_unnamed_half_row(psv: &Psv, outs: &[VsOutput], row: u8) -> Option<u8> {
    (u32::from(row) + 1..=255)
        .map(|r| r as u8)
        .find(|&r| {
            psv.outputs_at(u32::from(r)).any(|e| matches!(e.component, PsvComponent::F16 | PsvComponent::U16 | PsvComponent::I16))
                && !outs.iter().any(|o| o.param & 0x80 == 0 && o.row == r)
        })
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
    let want: BTreeSet<&str> = programs
        .iter()
        .filter(|p| outputs(&p.program).iter().any(|o| o.pack2))
        .map(|p| p.hash.as_str())
        .collect();
    let mut psvs = BTreeMap::new();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = hash16(&bytes);
        if !want.contains(hash.as_str()) || psvs.contains_key(&hash) {
            continue;
        }
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(part) = c.part(FourCC::PSV0) else { continue };
        if let Ok(psv) = Psv::parse(part.data) {
            psvs.insert(hash, psv);
        }
    }

    let mut rule = BTreeMap::new();
    let mut changed = Vec::new();
    for p in &programs {
        let outs = outputs(&p.program);
        let mut apart = false;
        for o in outs.iter().filter(|o| o.pack2) {
            let Some(psv) = psvs.get(&p.hash) else {
                bump(&mut rule, "no PSV".to_owned());
                continue;
            };
            let found = next_unnamed_half_row(psv, outs, o.row);
            let kind = match found {
                None => "no such row".to_owned(),
                Some(r) => format!("row+{}", r - o.row),
            };
            apart |= found.is_some_and(|r| r != o.row + 1);
            bump(&mut rule, kind);
        }
        if apart {
            changed.push(p);
        }
    }
    println!("rule over pack2 outputs {rule:?}");
    println!("programs where the rule differs from row+1: {}", changed.len());
    for p in &changed {
        println!("differs {} {:?} {}", p.hash, p.program.stage, p.name);
    }

    let mut verdict = BTreeMap::new();
    let mut broken = BTreeSet::new();
    for (v, f) in &pairs() {
        let (Some(v), Some(f)) = (by_hash.get(&(v.as_str(), false)), by_hash.get(&(f.as_str(), true))) else {
            continue;
        };
        let StageIo::Ps { inputs, .. } = &f.program.io else { continue };
        let outs = outputs(&v.program);
        for i in inputs.iter().filter(|i| i.pack2) {
            let Some(o) = outs.iter().find(|o| o.pack2 && o.row == i.row && o.param & 0x80 == 0) else {
                bump(&mut verdict, "input pack2 without a pack2 output of its row".to_owned());
                continue;
            };
            if i.row2 == i.row {
                bump(&mut verdict, "input row2 == row".to_owned());
                continue;
            }
            let found = psvs.get(&v.hash).and_then(|psv| next_unnamed_half_row(psv, outs, o.row));
            let next = u16::from(i.row) + 1;
            bump(
                &mut verdict,
                format!(
                    "rule {} PS row2, row+1 {} PS row2",
                    if found == Some(i.row2) { "==" } else { "!=" },
                    if next == u16::from(i.row2) { "==" } else { "!=" },
                ),
            );
            if found != Some(i.row2) {
                bump(&mut verdict, format!("  rule miss: row {} PS row2 {} rule {found:?}", i.row, i.row2));
            }
            if next != u16::from(i.row2) {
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
