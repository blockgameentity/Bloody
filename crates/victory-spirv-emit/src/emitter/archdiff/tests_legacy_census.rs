//! `ARCHDIFF_LEGACY_CENSUS=1` (with `ARCHDIFF_HASH` / `ARCHDIFF_FILTER`): every
//! `v_mul_legacy_f32` / `v_mad_legacy_f32` the finite-facts analysis leaves to the exact
//! expansion, tallied by what produced each operand (the instruction's name, `phi`, `const`,
//! `input` for a value no instruction of the program wrote) and the facts it carries. Says
//! which transfer functions would lift the most products.

use std::collections::{BTreeMap, HashMap};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Value;

use super::archive;
use crate::emitter::finite::{self, Facts, Lift};
use crate::emitter::operands::register_of;

#[test]
fn legacy_census() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_LEGACY_CENSUS")) else { return };
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_default();
    let mut by_producer: BTreeMap<String, usize> = BTreeMap::new();
    let (mut seen, mut unlifted) = (0usize, 0usize);
    for e in archive::compute(&data, &filter, usize::MAX) {
        let Ok(p) = victory_shader::spill::build(&e.program) else { continue };
        let facts = Facts::analyze(&p);
        let mut producer: HashMap<Value, &'static str> = HashMap::new();
        for block in &p.blocks {
            for phi in &block.phis {
                producer.insert(phi.value, "phi");
            }
            for inst in &block.insts {
                for (_, v) in &inst.writes {
                    producer.insert(*v, inst.name());
                }
            }
        }
        let (mut here, mut left) = (0, 0);
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if !matches!(inst.name(), "v_mul_legacy_f32" | "v_mad_legacy_f32") {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            here += 1;
            let (a, c) = (facts.operand(inst, v, 0), facts.operand(inst, v, 1));
            if finite::lift_of(a, c) != Lift::No {
                continue;
            }
            left += 1;
            let name = |at: usize, f: u8| {
                let what = match v.src.get(at) {
                    Some(Operand::Literal(_) | Operand::Const(_)) => "const".to_owned(),
                    Some(&o @ (Operand::Vector { .. } | Operand::Scalar { .. })) => inst
                        .read(register_of(o))
                        .map_or("?".to_owned(), |val| producer.get(&val).copied().unwrap_or("input").to_owned()),
                    _ => "other".to_owned(),
                };
                format!("{what}[{f:x}]")
            };
            let mut pair = [name(0, a), name(1, c)];
            pair.sort();
            *by_producer.entry(format!("{} x {}", pair[0], pair[1])).or_default() += 1;
        }
        seen += here;
        unlifted += left;
        println!("{} {}: legacy {here}, left to the expansion {left}", e.hash, e.name);
    }
    let mut rows: Vec<_> = by_producer.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    println!("legacy census: {seen} products, {unlifted} expanded; by operand producers [facts: 1 FIN 2 NZN 4 NONNEG 8 BND]:");
    for (k, n) in rows.iter().take(40) {
        println!("  {n:6}  {k}");
    }
}
