//! Census of the container metadata (PSV0, ISG1, OSG1) against what the
//! translator infers (`psv_census <shaders.rpf>`).
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::gfx10::Fields;
use victory_shader::native::{HwStage, ResourceType, StageIo};
use victory_shader::psv::{Psv, PsvComponent, PsvInterp, PsvResourceType, ResKind};
use victory_shader::signature::{SigType, Signature};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

type Tally = BTreeMap<String, usize>;

fn bump(t: &mut Tally, k: impl Into<String>) {
    *t.entry(k.into()).or_default() += 1;
}

fn merge(mut a: Tally, b: Tally) -> Tally {
    for (k, v) in b {
        *a.entry(k).or_default() += v;
    }
    a
}

fn dim_kind(dim: u8) -> &'static str {
    ["1D", "2D", "3D", "CUBE", "1DA", "2DA", "2DMS", "2DMSA"][usize::from(dim & 7)]
}

fn kind_family(k: ResKind) -> Option<&'static str> {
    use ResKind::*;
    Some(match k {
        Texture1D => "1D",
        Texture2D => "2D",
        Texture3D => "3D",
        TextureCube | TextureCubeArray => "CUBE",
        Texture1DArray => "1DA",
        Texture2DArray => "2DA",
        Texture2DMS => "2DMS",
        Texture2DMSArray => "2DMSA",
        _ => return None,
    })
}

fn one(bytes: &[u8]) -> Tally {
    let mut t = Tally::new();
    let Ok(c) = Container::parse(bytes) else { return t };
    bump(&mut t, "containers");
    let sig = |f, stream| c.part(f).map(|p| Signature::parse(p.data, stream));
    let psv = c.part(FourCC::PSV0).map(|p| Psv::parse(p.data));
    let (Some(Ok(psv)), isg, osg) = (psv, sig(FourCC::ISG1, true), sig(FourCC::OSG1, true)) else {
        bump(&mut t, "parse: PSV0 missing or refused");
        return t;
    };
    bump(&mut t, format!("psv runtime info size {}", psv.version_size));
    let isg = isg.and_then(Result::ok).unwrap_or_default();
    let osg = osg.and_then(Result::ok).unwrap_or_default();
    // PSV rows against the signature parts.
    if psv.inputs.len() != isg.elements.len() {
        bump(&mut t, "psv/ISG1 input count differs");
    }
    if psv.outputs.len() != osg.elements.len() {
        bump(&mut t, "psv/OSG1 output count differs");
    }
    for p in &psv.inputs {
        let s = isg.elements.iter().find(|s| s.register == u32::from(p.start_row) && s.mask >> p.start_col & 1 != 0);
        let Some(s) = s else {
            bump(&mut t, "psv input has no ISG1 row");
            continue;
        };
        let ok = matches!(
            (p.component, s.ty),
            (PsvComponent::U32, SigType::Uint) | (PsvComponent::I32, SigType::Sint) | (PsvComponent::F32, SigType::Float)
        );
        if !ok {
            bump(&mut t, format!("psv input {:?} vs ISG1 {:?} minprec {}", p.component, s.ty, s.min_precision));
        }
    }
    for r in &psv.resources {
        bump(&mut t, format!("psv resource {:?} {:?}", r.ty, r.kind));
    }
    for e in isg.elements.iter().chain(&osg.elements) {
        if e.min_precision != 0 {
            bump(&mut t, format!("signature min precision {}", e.min_precision));
        }
    }
    let Some(dxil) = c.part(FourCC::DXIL) else { return t };
    let Ok(progs) = native_programs(dxil.data) else { return t };
    for prog in &progs {
        if !matches!(prog.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms) {
            continue;
        }
        let st = format!("{:?}", prog.stage);
        bump(&mut t, format!("{st} programs"));
        match &prog.io {
            StageIo::Vs { inputs, outputs, .. } => {
                for i in inputs {
                    match psv.input_at(u32::from(i.row)) {
                        Some(e) => bump(&mut t, format!("VS input row type {:?}", e.component)),
                        None => bump(&mut t, "VS input row not in ISG1"),
                    }
                }
                for o in outputs {
                    match psv.output_at(u32::from(o.row)) {
                        Some(e) => {
                            bump(&mut t, format!("VS output row type {:?} interp {:?}", e.component, e.interp));
                            if e.component.is_integer() {
                                bump(&mut t, "VS output integer row declared vec4 float, interpolated");
                            }
                        }
                        None => bump(&mut t, "VS output row not in OSG1"),
                    }
                }
            }
            StageIo::Ps { inputs, .. } => {
                for i in inputs {
                    let Some(p) = psv.input_at(u32::from(i.row)) else {
                        bump(&mut t, "PS input row not in PSV");
                        continue;
                    };
                    let nointerp = p.interp == PsvInterp::Constant;
                    bump(&mut t, format!("PS input type {:?} native flat={} psv interp {:?}", p.component, i.flat, p.interp));
                    if p.component.is_integer() && !i.flat {
                        bump(&mut t, "PS input integer, native flat bit clear");
                    }
                    if nointerp && !i.flat {
                        bump(&mut t, "PS input nointerpolation, native flat bit clear");
                    }
                    if i.flat && !nointerp && !p.component.is_integer() {
                        bump(&mut t, "PS input native flat, psv not constant");
                    }
                }
                for e in psv.outputs.iter().filter(|e| e.semantic_kind == 16) {
                    bump(&mut t, format!("PS SV_Target type {:?}", e.component));
                }
            }
            _ => {}
        }
        // Image dimensions the code uses against the PSV's texture kinds.
        if let Ok(p) = victory_shader::ir::build(&prog.patched_code(), prog.wave64, prog.vgprs) {
            let mut dims = std::collections::BTreeSet::new();
            for blk in &p.blocks {
                for ins in &blk.insts {
                    if let Fields::Image { dim, .. } = &ins.fields {
                        dims.insert(dim_kind(*dim));
                    }
                }
            }
            let have: std::collections::BTreeSet<_> =
                psv.resources.iter().filter_map(|r| kind_family(r.kind)).collect();
            for d in &dims {
                if have.contains(d) {
                    bump(&mut t, "image dim used, psv has that kind");
                } else {
                    bump(&mut t, format!("image dim {d} used, psv has {have:?}"));
                }
            }
        }
        for u in &prog.used {
            let class = match u.kind {
                ResourceType::Srv => 1,
                ResourceType::Sampler => 2,
                ResourceType::Cbv => 3,
                ResourceType::Uav => 4,
                ResourceType::Other(_) => 0,
            };
            let hit = psv.resources.iter().find(|r| {
                let rc = match r.ty {
                    PsvResourceType::Sampler => 2,
                    PsvResourceType::Cbv => 3,
                    PsvResourceType::SrvTyped | PsvResourceType::SrvRaw | PsvResourceType::SrvStructured => 1,
                    ty if ty.is_uav() => 4,
                    _ => 0,
                };
                rc == class && r.lower <= u.lower_bound && u.lower_bound <= r.upper
            });
            match hit {
                Some(r) => bump(&mut t, format!("used {:?} matches psv {:?} {:?}", u.kind, r.ty, r.kind)),
                None => bump(&mut t, format!("used {:?} has no psv range", u.kind)),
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
        .map(|s| s.bytes().map(|b| one(&b)).unwrap_or_default())
        .reduce(Tally::new, merge);
    for (k, v) in t {
        println!("{v:>8}  {k}");
    }
}
