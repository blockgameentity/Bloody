//! Static census of every MIMG instruction in the archive, for the image-op
//! audit: `mimg_census <shaders.rpf> [stride]`.
//!
//! Per opcode: instructions and containers. Per opcode class: the encoding bits
//! (`a16`, `d16`, `tfe`, `lwe`, `unorm`, `r128`, `glc`/`slc`/`dlc`, NSA), the
//! `dim`, the hardware stage, and the operands the emitter approximates: a `_o`
//! offset dword that is a constant (`v_mov_b32` of an inline constant or literal)
//! or computed, and the mip operand of `*_mip` loads/stores (constant 0, other
//! constant, computed). No translation: the decode and the SSA form only.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{self, Inst, Reg, Value};
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::{names, sources::sources};

/// `key -> (instructions, containers)`.
type Tally = BTreeMap<String, (u64, BTreeSet<String>)>;

fn bump(t: &mut Tally, k: impl Into<String>, hash: &str) {
    let e = t.entry(k.into()).or_default();
    e.0 += 1;
    e.1.insert(hash.to_owned());
}

/// What a value is: `Some(c)` when its definition is a move of a constant.
fn constant(defs: &HashMap<Value, &Inst>, v: Value) -> Option<u32> {
    let i = defs.get(&v)?;
    if i.name() != "v_mov_b32" && i.name() != "s_mov_b32" {
        return None;
    }
    let src = match &i.fields {
        Fields::Valu(valu) => valu.src.first().copied(),
        Fields::Sop { src, .. } => src.first().copied(),
        _ => None,
    }?;
    match src {
        Operand::Literal(l) => Some(l),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c) - 192)) as u32),
        Operand::Scalar { .. } => {
            let reg = i.reads.iter().find(|(r, _)| matches!(r, Reg::S(_)))?;
            constant(defs, reg.1)
        }
        _ => None,
    }
}

/// The VGPR holding address dword `k` of an image instruction.
fn addr_reg(addr: &[Operand], k: usize) -> Option<Reg> {
    if addr.len() > 1 {
        match addr.get(k)? {
            Operand::Vector { reg, .. } => Some(Reg::V(*reg)),
            _ => None,
        }
    } else {
        match addr.first()? {
            Operand::Vector { reg, dwords } if k < usize::from(*dwords) => {
                Some(Reg::V(reg.wrapping_add(k as u8)))
            }
            _ => None,
        }
    }
}

fn class(name: &str) -> &'static str {
    if name.starts_with("image_sample") {
        "sample"
    } else if name.starts_with("image_gather4") {
        "gather"
    } else if name.starts_with("image_load") {
        "load"
    } else if name.starts_with("image_store") {
        "store"
    } else if name.starts_with("image_atomic") {
        "atomic"
    } else if name.starts_with("image_bvh") {
        "bvh"
    } else {
        "other"
    }
}

const DIMS: [&str; 8] = ["1D", "2D", "3D", "CUBE", "1D_ARRAY", "2D_ARRAY", "2D_MSAA", "2D_MSAA_ARRAY"];

/// Address dwords before the coordinates of a sample/gather (offset, bias, compare, derivatives).
fn mip_index(dim: u8) -> usize {
    [1, 2, 3, 3, 2, 3, 3, 4][usize::from(dim & 7)]
}

fn one(t: &mut Tally, hash: &str, stage: HwStage, inst: &Inst, defs: &HashMap<Value, &Inst>) {
    let Fields::Image { addr, dmask, dim, unorm, r128, a16, d16, tfe, lwe, cache, .. } = &inst.fields else {
        return;
    };
    let name = inst.name();
    let c = class(name);
    bump(t, format!("op {name}"), hash);
    bump(t, format!("op {name} stage {stage:?}"), hash);
    bump(t, format!("{c} total"), hash);
    bump(t, format!("{c} stage {stage:?}"), hash);
    bump(t, format!("{c} dim {}", DIMS[usize::from(dim & 7)]), hash);
    for (on, flag) in [(*a16, "a16"), (*d16, "d16"), (*tfe, "tfe"), (*lwe, "lwe"), (*unorm, "unorm"), (*r128, "r128"), (cache.glc, "glc"), (cache.slc, "slc"), (cache.dlc, "dlc"), (addr.len() > 1, "nsa")] {
        if on {
            bump(t, format!("{c} flag {flag}"), hash);
        }
    }
    if matches!(c, "store" | "load" | "atomic") && *dmask != 0xF {
        bump(t, format!("{c} dmask 0x{dmask:x}"), hash);
        if c == "atomic" {
            bump(t, format!("atomic {name} dmask 0x{dmask:x} dim {} glc {}", DIMS[usize::from(dim & 7)], cache.glc), hash);
        }
    }
    let value_of = |k: usize| addr_reg(addr, k).and_then(|r| inst.read(r));
    if (c == "sample" || c == "gather") && (name.ends_with("_o") || name.contains("_o_")) {
        match value_of(0).and_then(|v| constant(defs, v)) {
            Some(w) => bump(t, format!("{c} _o constant (0x{:x})", w & 0x3f3f3f), hash),
            None => bump(t, format!("{c} _o computed"), hash),
        }
    }
    let implicit = !["_l", "_lz", "_d", "_cd"].iter().any(|m| name.contains(&format!("{m}_")) || name.ends_with(m));
    if (c == "sample" || c == "gather") && implicit && stage != HwStage::Ps {
        bump(t, format!("{c} implicit LOD outside PS ({name}, {stage:?})"), hash);
    }
    if name.contains("_mip") {
        let k = mip_index(*dim);
        let elem = if *a16 { k / 2 } else { k };
        let what = match value_of(elem).and_then(|v| constant(defs, v)) {
            Some(0) if !*a16 => "constant 0".to_owned(),
            Some(w) if !*a16 => format!("constant {w}"),
            Some(w) => format!("a16 word 0x{w:x}"),
            None => "computed".to_owned(),
        };
        bump(t, format!("{c} {name} mip {what}"), hash);
    }
}

fn container(bytes: &[u8]) -> Tally {
    let mut t = Tally::new();
    let hash = names::hash16(bytes);
    let Ok(c) = Container::parse(bytes) else { return t };
    let Some(dxil) = c.part(FourCC::DXIL) else { return t };
    let Ok(progs) = native_programs(dxil.data) else { return t };
    for p in progs {
        let Ok(prog) = ir::build(&p.patched_code(), p.wave64, p.vgprs) else { continue };
        // `DISASM=<hash prefix>`: print the named programs in SP3 syntax.
        if std::env::var("DISASM").is_ok_and(|d| hash.starts_with(&d)) {
            for blk in &prog.blocks {
                println!("{hash} {:?} block @{:#x}", p.stage, blk.offset);
                for i in &blk.insts {
                    println!("    {}", i.machine.text(p.wave64));
                }
            }
        }
        let mut defs = HashMap::new();
        for blk in &prog.blocks {
            for i in &blk.insts {
                for (_, v) in &i.writes {
                    defs.insert(*v, i);
                }
            }
        }
        for blk in &prog.blocks {
            for i in &blk.insts {
                one(&mut t, &hash, p.stage, i, &defs);
            }
        }
    }
    t
}

fn main() {
    let path = std::env::args().nth(1).expect("archive path");
    let stride: usize = std::env::args().nth(2).map_or(1, |s| s.parse().expect("stride"));
    let data = std::fs::read(path).expect("read");
    let jobs = sources(&data);
    let t = jobs
        .par_iter()
        .enumerate()
        .filter(|(i, _)| i % stride == 0)
        .map(|(_, s)| s.bytes().map(|b| container(&b)).unwrap_or_default())
        .reduce(Tally::new, |mut a, b| {
            for (k, (n, hs)) in b {
                let e = a.entry(k).or_default();
                e.0 += n;
                e.1.extend(hs);
            }
            a
        });
    let show = std::env::var("SHOW").ok();
    for (k, (n, hs)) in &t {
        println!("MIMG {n:>8} insts {:>6} containers  {k}", hs.len());
        if show.as_deref().is_some_and(|s| k.contains(s)) {
            println!("      e.g. {}", hs.iter().take(8).cloned().collect::<Vec<_>>().join(" "));
        }
    }
}
