//! Translates every container with and without its `PSV0` part and compares
//! (`psv_translate <shaders.rpf>`): refusals, `Flat` decorations, integer
//! colour outputs.
use std::collections::BTreeMap;
use std::sync::Arc;

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::psv::Psv;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv::Op;
use victory_spirv::enums::Decoration;
use victory_spirv::parse::parse;

type Tally = BTreeMap<String, usize>;

fn bump(t: &mut Tally, k: impl Into<String>) {
    *t.entry(k.into()).or_default() += 1;
}

/// `(Flat decorations, uint/int vector outputs at colour locations)`.
fn shape(spirv: &[u8]) -> (usize, usize) {
    let Some(ins) = parse(spirv) else { return (0, 0) };
    let flat = ins
        .iter()
        .filter(|i| i.op == Op::Decorate as u32 && i.operands.get(1) == Some(&(Decoration::Flat as u32)))
        .count();
    let int_vec = ins
        .iter()
        .filter(|i| i.op == Op::TypeVector as u32)
        .filter(|v| ins.iter().any(|t| t.op == Op::TypeInt as u32 && t.operands[0] == v.operands[1] && t.operands[1] == 32))
        .filter(|v| {
            // A vec4 of ints that an Output variable points to.
            ins.iter().any(|p| {
                p.op == Op::TypePointer as u32 && p.operands[1] == 3 && p.operands[2] == v.operands[0]
                    && ins.iter().any(|x| x.op == Op::Variable as u32 && x.operands[0] == p.operands[0] && x.operands[2] == 3)
            })
        })
        .count();
    (flat, int_vec)
}

fn one(bytes: &[u8]) -> Tally {
    let mut t = Tally::new();
    let Ok(c) = Container::parse(bytes) else { return t };
    let Some(dxil) = c.part(FourCC::DXIL) else { return t };
    let Ok(progs) = native_programs(dxil.data) else { return t };
    let Some(prog) = progs.into_iter().find(|p| {
        matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs)
    }) else {
        return t;
    };
    let psv = c
        .part(FourCC::PSV0)
        .and_then(|p| Psv::parse(p.data).ok())
        .filter(|p| p.is_stage(prog.stage))
        .map(Arc::new);
    bump(&mut t, format!("{:?} programs", prog.stage));
    let old = victory_spirv_emit::driver::translate_full(&prog, false, None);
    let new = victory_spirv_emit::driver::translate_full(&prog, false, psv);
    match (&old, &new) {
        (Ok(o), Ok(n)) => {
            let (of, oi) = shape(&o.spirv);
            let (nf, ni) = shape(&n.spirv);
            if o.spirv == n.spirv {
                bump(&mut t, "translated, identical");
            } else {
                bump(&mut t, format!("translated, changed ({:?})", prog.stage));
                bump(&mut t, format!("Flat decorations added {}", nf - of));
                bump(&mut t, format!("integer colour outputs added {}", ni - oi));
            }
            bump(&mut t, "old ok");
            bump(&mut t, "new ok");
        }
        (Err(_), Err(_)) => {
            bump(&mut t, "refused both");
            bump(&mut t, "old refused");
            bump(&mut t, "new refused");
        }
        (Ok(_), Err(e)) => {
            bump(&mut t, "REGRESSION: new refused");
            bump(&mut t, format!("regression reason: {e}").chars().take(100).collect::<String>());
            bump(&mut t, "old ok");
            bump(&mut t, "new refused");
        }
        (Err(_), Ok(_)) => {
            bump(&mut t, "new translates what old refused");
            bump(&mut t, "old refused");
            bump(&mut t, "new ok");
        }
    }
    t
}

fn main() {
    let path = std::env::args().nth(1).expect("archive path");
    let data = std::fs::read(path).expect("read");
    let stride: usize = std::env::args().nth(2).map_or(1, |s| s.parse().expect("stride"));
    let jobs = sources(&data);
    let t = jobs
        .par_iter()
        .enumerate()
        .filter(|(i, _)| i % stride == 0)
        .map(|(_, s)| s)
        .map(|s| s.bytes().map(|b| one(&b)).unwrap_or_default())
        .reduce(Tally::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_default() += v;
            }
            a
        });
    for (k, v) in t {
        println!("CENSUS {v:>8}  {k}");
    }
}
