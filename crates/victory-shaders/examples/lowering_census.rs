//! Static census for the vodka lowering audit (`lowering_census <shaders.rpf>`): per container
//! count (programs) of
//! * `tbuffer_*` / MUBUF `*_format_*` accesses by mnemonic and (for MTBUF) the format number;
//! * `exp` by target class, `compr`, and which stage;
//! * the transcendental ops (`v_rcp/rsq/sqrt/log/exp`, f32 and f16) with `abs`/`neg`/`clamp`/`omod`;
//! * image ops with `a16` / `d16` split by op name.
//!
//! Decode and SSA form only, no translation.
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use victory_shader::gfx10::Fields;
use victory_shader::ir;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::{names, sources::sources};

type Tally = BTreeMap<String, (u64, BTreeSet<String>)>;

fn bump(t: &mut Tally, k: impl Into<String>, hash: &str) {
    let e = t.entry(k.into()).or_default();
    e.0 += 1;
    e.1.insert(hash.to_owned());
}

fn container(bytes: &[u8]) -> Tally {
    let mut t = Tally::new();
    let hash = names::hash16(bytes);
    let Ok(c) = Container::parse(bytes) else { return t };
    let Some(dxil) = c.part(FourCC::DXIL) else { return t };
    let Ok(progs) = native_programs(dxil.data) else { return t };
    for p in progs {
        let Ok(prog) = ir::build(&p.patched_code(), p.wave64, p.vgprs) else { continue };
        for blk in &prog.blocks {
            for i in &blk.insts {
                let name = i.name();
                match &i.fields {
                    Fields::Buffer { format, .. } if name.contains("format") => match format {
                        Some(f) => bump(&mut t, format!("mtbuf {name} format {f}"), &hash),
                        None => bump(&mut t, format!("mubuf {name} stage {:?}", p.stage), &hash),
                    },
                    Fields::Exp { target, compr, src, .. } => {
                        let class = match target {
                            0..=7 => "mrt",
                            8 => "mrtz",
                            9 => "null",
                            12..=15 => "pos",
                            32..=63 => "param",
                            _ => "other",
                        };
                        bump(&mut t, format!("exp {class} compr={compr} stage {:?}", p.stage), &hash);
                        if *target == 8 {
                            let m: String = src.iter().map(|s| if s.is_some() { "1" } else { "0" }).collect();
                            bump(&mut t, format!("exp mrtz channels {m}"), &hash);
                            bump(&mut t, format!("exp mrtz target {target} compr={compr}"), &hash);
                        }
                    }
                    Fields::Valu(v) => {
                        let trans = ["v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_log_f32", "v_exp_f32", "v_rcp_f16", "v_rsq_f16", "v_sqrt_f16", "v_log_f16", "v_exp_f16", "v_rcp_iflag_f32", "v_rcp_f64", "v_rsq_f64", "v_sqrt_f64"];
                        if trans.contains(&name) {
                            bump(&mut t, format!("trans {name}"), &hash);
                            if v.clamp {
                                bump(&mut t, format!("trans {name} clamp"), &hash);
                            }
                            if v.omod != 0 {
                                bump(&mut t, format!("trans {name} omod"), &hash);
                            }
                        }
                    }
                    Fields::Image { a16, d16, .. } => {
                        if *a16 {
                            bump(&mut t, format!("img a16 {name}"), &hash);
                        }
                        if *d16 {
                            bump(&mut t, format!("img d16 {name}"), &hash);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    t
}

fn main() {
    let path = std::env::args().nth(1).expect("archive path");
    let data = std::fs::read(path).expect("read");
    let jobs = sources(&data);
    let t = jobs
        .par_iter()
        .map(|s| s.bytes().map(|b| container(&b)).unwrap_or_default())
        .reduce(Tally::new, |mut a, b| {
            for (k, (n, hs)) in b {
                let e = a.entry(k).or_default();
                e.0 += n;
                e.1.extend(hs);
            }
            a
        });
    for (k, (n, hs)) in &t {
        println!("{n:>8} insts {:>6} containers  {k}", hs.len());
    }
}
