//! `mask_data_census <shaders.rpf> [-l names.txt] [hash-prefix...]`
//!
//! Where a program reads a lane mask as *data*. The emitter keeps a mask as the lane's own 0/1, so an
//! instruction that wants the wave's 64 bits (`s_ff1` of a saved mask, a population count, SCC of a mask
//! operation used by `s_cselect`, a mask dword in plain scalar arithmetic) needs a ballot of its own.
//! Prints one line per program and a tally by instruction; `-l` takes a file of `hash name` lines.
use std::collections::{BTreeMap, HashSet};

use rayon::prelude::*;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Reg, VCC, Value};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

/// Instructions that combine, move or save masks: per-lane bits stay right.
fn mask_op(n: &str) -> bool {
    let b = ["s_mov_", "s_not_", "s_and_", "s_or_", "s_xor_", "s_andn2_", "s_orn2_", "s_nand_", "s_nor_", "s_xnor_", "s_andn1_", "s_orn1_", "s_cselect_", "s_wqm_", "s_cmov_"];
    b.iter().any(|p| n.starts_with(p)) && (n.ends_with("_b64") || n.ends_with("_b32"))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(args.remove(0)).expect("read");
    if args.first().is_some_and(|a| a == "-l") {
        let list = std::fs::read_to_string(&args[1]).expect("list");
        args = list.lines().filter_map(|l| l.split_whitespace().next()).map(|h| h.chars().take(16).collect()).collect();
    }
    let srcs = sources(&data);
    let rows: Vec<(String, String, BTreeMap<String, Vec<usize>>)> = srcs
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let hash = victory_core::hash::hash(&bytes).to_hex().to_string();
            if !args.is_empty() && !args.iter().any(|w| hash.starts_with(w.as_str())) {
                return None;
            }
            let c = Container::parse(&bytes).ok()?;
            let mut uses: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for p in native_programs(c.part(FourCC::DXIL)?.data).ok()? {
                let Ok(ir) = victory_shader::spill::build(&p) else { continue };
                let Ok(st) = victory_shader::structure::structure(&ir) else { continue };
                let w = if ir.wave64 { 64 } else { 32 };
                let mut scc: HashSet<Value> = HashSet::new();
                for i in ir.blocks.iter().flat_map(|b| &b.insts) {
                    let Fields::Sop { src, .. } = &i.fields else { continue };
                    let masks = src.iter().any(|o| matches!(*o, Operand::Scalar { code, .. } if i.read(Reg::S(code)).is_some_and(|v| st.masks.contains_key(&v))));
                    if masks && let Some(v) = i.write(Reg::Scc) {
                        scc.insert(v);
                    }
                    if !masks || mask_op(i.name()) || i.name().contains("saveexec") || i.name().starts_with("s_cmp_") && i.name().ends_with("u64") {
                        continue;
                    }
                    let exec = matches!(src.first(), Some(Operand::Scalar { code: EXEC, .. }));
                    let vcc = matches!(src.first(), Some(Operand::Scalar { code: VCC, .. }));
                    let of = if exec { "exec" } else if vcc { "vcc" } else { "sgpr" };
                    uses.entry(format!("w{w} {} {of}", i.name())).or_default().push(i.machine.offset);
                }
                for i in ir.blocks.iter().flat_map(|b| &b.insts) {
                    if i.name().starts_with("s_cbranch") {
                        continue;
                    }
                    if i.read(Reg::Scc).is_some_and(|v| scc.contains(&v)) {
                        uses.entry(format!("w{w} scc-of-mask {}", i.name())).or_default().push(i.machine.offset);
                    }
                }
            }
            (!uses.is_empty()).then(|| (hash, s.label(), uses))
        })
        .collect();
    let mut tally: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (hash, name, uses) in &rows {
        if !args.is_empty() {
            println!("{hash:.16} {name}");
            for (k, at) in uses {
                println!("    {k} x{} {:x?}", at.len(), &at[..at.len().min(6)]);
            }
        }
        for (k, at) in uses {
            let t = tally.entry(k.clone()).or_default();
            t.0 += 1;
            t.1 += at.len();
        }
    }
    println!("{} of {} containers", rows.len(), srcs.len());
    for (k, (p, n)) in tally {
        println!("  {k:<48} {p:>6} programs {n:>7} sites");
    }
}
