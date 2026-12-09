//! `mesh_check <shaders.rpf> [machine]`: for every mesh program's SPIR-V, the
//! structural contract of `OpSetMeshOutputsEXT`: exactly one, on every path to
//! the end of the entry function, before every store to an `Output` variable.
use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;
use victory_spirv_emit::driver::translate_with;

const OUTPUT: u32 = 3;

fn check(spv: &[u8]) -> Vec<String> {
    let ins = parse(spv).expect("module");
    let mut class: HashMap<u32, u32> = HashMap::new();
    let (mut blocks, mut cur): (Vec<(u32, Vec<usize>)>, Option<usize>) = (Vec::new(), None);
    let mut succ: Vec<Vec<u32>> = Vec::new();
    let mut idx: HashMap<u32, usize> = HashMap::new();
    let mut sets: Vec<usize> = Vec::new();
    let mut stores: Vec<usize> = Vec::new();
    let mut ends: Vec<usize> = Vec::new();
    let mut in_main = false;
    let mut seen_main = false;
    for i in &ins {
        let o = i.operands;
        match i.op {
            x if x == Op::Variable as u32 => {
                class.insert(o[1], o[2]);
            }
            x if x == Op::AccessChain as u32 || x == Op::InBoundsAccessChain as u32 => {
                if let Some(c) = class.get(&o[2]).copied() {
                    class.insert(o[1], c);
                }
            }
            x if x == Op::Function as u32 => {
                in_main = !seen_main;
                seen_main = true;
            }
            x if x == Op::Label as u32 && in_main => {
                idx.insert(o[0], blocks.len());
                blocks.push((o[0], vec![]));
                succ.push(vec![]);
                cur = Some(blocks.len() - 1);
            }
            _ if !in_main => {}
            x if x == Op::SetMeshOutputsEXT as u32 => sets.push(cur.unwrap()),
            x if x == Op::Store as u32 && class.get(&o[0]) == Some(&OUTPUT) => {
                stores.push(cur.unwrap())
            }
            x if x == Op::Branch as u32 => succ[cur.unwrap()].push(o[0]),
            x if x == Op::BranchConditional as u32 => {
                succ[cur.unwrap()].extend([o[1], o[2]]);
            }
            x if x == Op::Switch as u32 => {
                succ[cur.unwrap()].push(o[1]);
                succ[cur.unwrap()].extend(o[2..].chunks(2).map(|c| c[1]));
            }
            x if x == Op::Return as u32 || x == Op::Kill as u32 => ends.push(cur.unwrap()),
            x if x == Op::FunctionEnd as u32 => in_main = false,
            _ => {}
        }
    }
    let mut why = Vec::new();
    if sets.len() != 1 {
        why.push(format!("{} OpSetMeshOutputsEXT", sets.len()));
        return why;
    }
    let d = sets[0];
    let adj: Vec<Vec<usize>> = succ
        .iter()
        .map(|s| s.iter().filter_map(|l| idx.get(l).copied()).collect())
        .collect();
    // Reachable from entry without passing through `d`.
    let mut seen = HashSet::new();
    let mut q = vec![0usize];
    while let Some(x) = q.pop() {
        if x == d || !seen.insert(x) {
            continue;
        }
        q.extend(&adj[x]);
    }
    if ends.iter().any(|e| seen.contains(e)) {
        why.push("a path to the end skips the alloc".into());
    }
    if stores.iter().any(|s| *s != d && seen.contains(s)) {
        why.push("an Output store reachable without the alloc".into());
    }
    why
}

fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let machine = args.next().is_some_and(|a| a == "machine");
    let rows: Vec<(String, Vec<String>)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            let ms = progs.into_iter().find(|p| p.stage == HwStage::Ms)?;
            let t = translate_with(&ms, machine).ok()?;
            let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
            Some((hash, check(&t.spirv)))
        })
        .collect();
    let mut by: HashMap<String, Vec<String>> = HashMap::new();
    for (h, why) in &rows {
        for w in why {
            by.entry(w.clone()).or_default().push(h.clone());
        }
    }
    println!("programs {}, violating {}", rows.len(), rows.iter().filter(|r| !r.1.is_empty()).count());
    for (w, hs) in by {
        println!("{w}: {} e.g. {}", hs.len(), hs[..hs.len().min(3)].join(" "));
    }
}
