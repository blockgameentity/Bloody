//! `descheap_census <shaders.rpf> [hash-prefix...]`
//!
//! Static census for the descriptor-heap design (`docs/design/descheap.md`):
//! how every image/buffer/sampler descriptor operand of every program is
//! sourced, i.e. which accesses a `VK_EXT_descriptor_heap` path can express
//! (a descriptor loaded from a root table at a constant offset, or at a
//! computed index) and which it cannot (built in VGPRs, per-lane, phi/select
//! joins, code constants). With no hash prefix: the whole archive, in a
//! rayon pool, one container at a time (memory stays small).
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::native::RootType;
use victory_shader::resource::{Role, Source, track};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

type Tally = BTreeMap<String, u64>;

fn kind(inst: &str) -> &'static str {
    if inst.starts_with("image_sample") || inst.starts_with("image_gather") {
        "img_sample"
    } else if inst.starts_with("image_load") || inst.starts_with("image_get_resinfo") {
        "img_load"
    } else if inst.starts_with("image_store") || inst.starts_with("image_atomic") {
        "img_store"
    } else if inst.starts_with("image_") {
        "img_other"
    } else if inst.starts_with("s_buffer") {
        "s_buffer"
    } else if inst.starts_with("buffer_") || inst.starts_with("tbuffer_") {
        "buf_vec"
    } else {
        "other"
    }
}

fn classify(
    s: &Source,
    scalar: &[((usize, usize), victory_shader::resource::Address)],
    layout: &[victory_shader::native::RootParam],
) -> String {
    match s {
        Source::Loaded { load, .. } => {
            let Some((_, a)) = scalar.iter().find(|(at, _)| at == load) else {
                return "loaded:unknown".into();
            };
            let root = layout.get(a.param).map(|l| l.root);
            let r = match root {
                Some(RootType::Table) => "table",
                Some(RootType::ResourceHeap) => "heap",
                Some(RootType::Descriptor) => "rootdesc",
                _ if a.param == victory_shader::resource::CODE => "code",
                _ if a.param == victory_shader::resource::REGISTER => "register",
                _ => "other",
            };
            let d = if a.dynamic.is_some() { "dyn" } else { "const" };
            format!("loaded:{r}:{d}")
        }
        Source::Built { .. } => "built".into(),
        Source::Constant(_) => "constant".into(),
        Source::Phi { .. } => "phi".into(),
        Source::Select { .. } => "select".into(),
        Source::Fetched { .. } => "fetched(per-lane)".into(),
        Source::Lanes { .. } => "lanes(per-lane)".into(),
        Source::LanePhi { .. } => "lanephi(per-lane)".into(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rpf = args[0].clone();
    let want: Vec<String> = args[1..].to_vec();
    let data = std::fs::read(&rpf).expect("read");
    let srcs = sources(&data);
    let parts: Vec<(Tally, bool)> = srcs
        .par_iter()
        .map(|s| {
            let mut t = Tally::new();
            let Some(bytes) = s.bytes() else { return (t, false) };
            if !want.is_empty() {
                let h = victory_core::hash::hash(&bytes).to_hex();
                if !want.iter().any(|w| h.starts_with(w.as_str())) {
                    return (t, false);
                }
            }
            let Ok(c) = Container::parse(&bytes) else { return (t, false) };
            let Some(dxil) = c.part(FourCC::DXIL) else { return (t, false) };
            let Ok(progs) = native_programs(dxil.data) else { return (t, false) };
            for p in progs {
                let Ok(ir) = victory_shader::spill::build(&p) else { continue };
                let st = victory_shader::structure::structure(&ir);
                *t.entry("programs".into()).or_default() += 1;
                let res = match track(&ir, &p.layout, p.stage, st.as_ref().ok()) {
                    Ok(r) => r,
                    Err(e) => {
                        *t.entry(format!("refused:{e}").chars().take(70).collect::<String>()).or_default() += 1;
                        continue;
                    }
                };
                *t.entry("tracked".into()).or_default() += 1;
                for d in &res.descriptors {
                    let inst = &ir.blocks[d.site.0].insts[d.site.1];
                    let k = kind(inst.name());
                    let role = if d.role == Role::Sampler { "sampler" } else { "resource" };
                    for leaf in d.source.leaves() {
                        let c = classify(leaf, &res.scalar, &p.layout);
                        *t.entry(format!("{role}/{k}/{c}")).or_default() += 1;
                    }
                    *t.entry(format!("total/{role}/{k}")).or_default() += 1;
                }
                for (site, _) in &res.scalar {
                    let n = ir.blocks[site.0].insts[site.1].name();
                    if n.starts_with("s_load_dwordx8") || n.starts_with("s_load_dwordx4") {
                        *t.entry(format!("scalar_load/{}", &n[2..])).or_default() += 1;
                    }
                }
            }
            (t, true)
        })
        .collect();
    let mut all = Tally::new();
    for (t, _) in parts {
        for (k, v) in t {
            *all.entry(k).or_default() += v;
        }
    }
    for (k, v) in all {
        println!("{v:>9}  {k}");
    }
}
