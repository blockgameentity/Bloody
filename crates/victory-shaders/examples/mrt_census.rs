//! Pixel programs whose `exp mrt<n>` targets differ from the `SV_Target`
//! indices their PSV0 declares (`mrt_census <shaders.rpf> [name-filter]`):
//! the console numbers exports among the targets a program writes, so a
//! program writing `SV_Target0` and `SV_Target2` exports `mrt0` and `mrt1`.
//!
//! Tallies every shape (declared targets, `CB_SHADER_MASK` targets, exported
//! slots), then lists every program where the two numbering rules of
//! `victory_shader::io::targets` disagree (`by_mask`, the default, against
//! `by_psv`, the rule before), with its hash and name.
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use victory_shader::gfx10::Fields;
use victory_shader::io::targets::{by_mask, by_psv};
use victory_shader::native::{HwStage, StageIo};
use victory_shader::psv::Psv;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::{Source, sources};

type Tally = BTreeMap<String, (usize, String)>;

#[derive(Default)]
struct Out {
    tally: Tally,
    disagree: Vec<String>,
}

fn route_text(map: Option<[u8; 8]>, slots: u16) -> String {
    let parts: Vec<String> = (0..8)
        .filter(|k| slots >> k & 1 != 0)
        .map(|k| format!("{k}->{}", map.map_or(k, |m| m[k as usize])))
        .collect();
    parts.join(",")
}

fn one(bytes: &[u8], label: &str, filter: Option<&str>) -> Out {
    let mut out = Out::default();
    if filter.is_some_and(|f| !label.contains(f)) {
        return out;
    }
    let Ok(c) = Container::parse(bytes) else { return out };
    let Some(Ok(psv)) = c.part(FourCC::PSV0).map(|p| Psv::parse(p.data)) else { return out };
    let Some(dxil) = c.part(FourCC::DXIL) else { return out };
    let Ok(progs) = native_programs(dxil.data) else { return out };
    for prog in progs.iter().filter(|p| p.stage == HwStage::Ps) {
        let StageIo::Ps { cb_shader_mask, .. } = prog.io else { continue };
        let declared: BTreeSet<u32> = psv.outputs.iter().filter(|e| e.semantic_kind == 16).map(|e| e.semantic_index).collect();
        let declared: Vec<u32> = declared.into_iter().collect();
        let Ok(ir) = victory_shader::ir::build(&prog.patched_code(), prog.wave64, prog.vgprs) else { continue };
        let mut slots = 0u16;
        for blk in &ir.blocks {
            for ins in &blk.insts {
                if let Fields::Exp { target, .. } = ins.fields
                    && target < 8
                {
                    slots |= 1 << target;
                }
            }
        }
        let enabled: Vec<u32> = (0..8).filter(|r| cb_shader_mask >> (4 * r) & 0xF != 0).collect();
        let exported: Vec<u32> = (0..8).filter(|k| slots >> k & 1 != 0).collect();
        let key = format!("declared {declared:?} mask {enabled:?} exported {exported:?}");
        let e = out.tally.entry(key).or_insert((0, String::new()));
        e.0 += 1;
        if e.1.is_empty() {
            e.1 = label.to_owned();
        }
        let mask = by_mask(cb_shader_mask, &declared, slots);
        let psv = by_psv(&declared, slots);
        let routes = |m: Option<[u8; 8]>| route_text(m, slots);
        if routes(mask) != routes(psv) {
            out.disagree.push(format!(
                "{label}  mask {cb_shader_mask:#010x} declared {declared:?}  by_mask [{}]  by_psv [{}]",
                routes(mask),
                routes(psv)
            ));
        }
    }
    out
}

fn main() {
    let path = std::env::args().nth(1).expect("archive path");
    let filter = std::env::args().nth(2);
    let data = std::fs::read(path).expect("read");
    let jobs = sources(&data);
    let out = jobs
        .par_iter()
        .map(|s| {
            let Some(b) = s.bytes() else { return Out::default() };
            let name = match s {
                Source::Packed(r) => r.name.unwrap_or("?"),
                _ => "?",
            };
            let label = format!("{}({name})", victory_shaders::names::hash16(&b));
            one(&b, &label, filter.as_deref())
        })
        .reduce(Out::default, |mut a, b| {
            for (k, (n, ex)) in b.tally {
                let e = a.tally.entry(k).or_insert((0, ex.clone()));
                e.0 += n;
                if e.1.is_empty() {
                    e.1 = ex;
                }
            }
            a.disagree.extend(b.disagree);
            a
        });
    for (k, (v, ex)) in &out.tally {
        println!("{v:>8}  {k}  e.g. {ex}");
    }
    let mut disagree = out.disagree;
    disagree.sort();
    disagree.dedup();
    println!("\n{} programs where by_mask and by_psv disagree:", disagree.len());
    for d in disagree {
        println!("  {d}");
    }
}
