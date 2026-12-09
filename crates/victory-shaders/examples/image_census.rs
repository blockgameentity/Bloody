//! How many programs gain arrayed / cube / multisampled image types
//! (`image_census <shaders.rpf> [stride]`), and how many are refused.
//! PSV-declared texture kinds are the cross-check.
use std::collections::BTreeMap;
use std::sync::Arc;

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::psv::{Psv, ResKind};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv::Op;
use victory_spirv::parse::parse;

type Tally = BTreeMap<String, usize>;

fn bump(t: &mut Tally, k: impl Into<String>) {
    *t.entry(k.into()).or_default() += 1;
}

/// `(arrayed 1D, arrayed 2D, ms 2D, ms arrayed 2D)` image types in a module.
fn ext_types(spirv: &[u8]) -> [bool; 4] {
    let mut out = [false; 4];
    let Some(ins) = parse(spirv) else { return out };
    for i in ins.iter().filter(|i| i.op == Op::TypeImage as u32) {
        let o = &i.operands;
        let (dim, arrayed, ms) = (o[2], o[4], o[5]);
        match (dim, arrayed, ms) {
            (0, 1, 0) => out[0] = true,
            (1, 1, 0) => out[1] = true,
            (1, 0, 1) => out[2] = true,
            (1, 1, 1) => out[3] = true,
            _ => {}
        }
    }
    out
}

fn one(bytes: &[u8]) -> Tally {
    let mut t = Tally::new();
    let Ok(c) = Container::parse(bytes) else { return t };
    let Some(dxil) = c.part(FourCC::DXIL) else { return t };
    let Ok(progs) = native_programs(dxil.data) else { return t };
    let Some(prog) = progs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs))
    else {
        return t;
    };
    let psv = c
        .part(FourCC::PSV0)
        .and_then(|p| Psv::parse(p.data).ok())
        .filter(|p| p.is_stage(prog.stage))
        .map(Arc::new);
    let declared = psv.as_ref().map_or([false; 3], |p| {
        let mut d = [false; 3]; // layered (array/cube), ms, 1D array
        for r in &p.resources {
            match r.kind {
                ResKind::Texture2DArray | ResKind::TextureCube | ResKind::TextureCubeArray => d[0] = true,
                ResKind::Texture2DMS | ResKind::Texture2DMSArray => d[1] = true,
                ResKind::Texture1DArray => d[2] = true,
                _ => {}
            }
        }
        d
    });
    bump(&mut t, "programs");
    match victory_spirv_emit::driver::translate_full(&prog, false, psv) {
        Err(e) => {
            bump(&mut t, "REFUSED");
            bump(&mut t, format!("refused: {e}").chars().take(90).collect::<String>());
        }
        Ok(m) => {
            let e = ext_types(&m.spirv);
            let any = e.iter().any(|&b| b);
            if any {
                bump(&mut t, "programs with an arrayed/ms image type");
            }
            for (k, name) in ["1D array", "2D array (arrays + cubes)", "2D MS", "2D MS array"].iter().enumerate() {
                if e[k] {
                    bump(&mut t, format!("  declares {name}"));
                }
            }
            let psv_any = declared.iter().any(|&b| b);
            if psv_any {
                bump(&mut t, "PSV declares layered/ms/1Darray texture");
                bump(&mut t, if any { "  ... and emitted an extended alias" } else { "  ... but emitted none (bindless/unused)" });
            } else if any {
                bump(&mut t, "no PSV texture of that kind, extended alias from the native instruction (bindless)");
            }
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
