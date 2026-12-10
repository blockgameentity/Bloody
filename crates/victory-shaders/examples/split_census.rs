//! `split_census <shaders.rpf>`: compute and mesh programs that are wave64 on
//! the console, and so run as two 32-lane host subgroups on a wave-32 GPU, and
//! the wave-wide cross-lane instructions in them that the emitter answers per
//! host half when the lane rendezvous is off (`VICTORY_LANE_XCHG`, the
//! default): a ballot count, a lowest/highest set bit of a 64-bit mask, an
//! `mbcnt` of a mask other than -1, a readlane past lane 31 or of a dynamic
//! lane, a branch or compare on a whole 64-bit mask. `v_readfirstlane` is
//! counted apart: wrong only when the value differs between the halves.
//! A *compaction* is the append idiom: a 64-bit ballot count, an atomic add
//! and an `mbcnt` of a mask in one program. Static (no device).
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

const VCC: u8 = 106;
const EXEC: u8 = 126;
const MINUS_ONE: u8 = 193;

const KINDS: [&str; 7] = ["bcnt64", "ff64", "mbcnt_mask", "readlane_hi", "mask_branch", "mask_cmp", "readfirstlane"];

struct Row {
    hash: String,
    stage: &'static str,
    counts: [usize; 7],
    atomics: usize,
}

impl Row {
    fn degrades(&self) -> bool {
        self.counts[..6].iter().any(|&n| n > 0)
    }
    fn compaction(&self) -> bool {
        self.counts[0] > 0 && self.counts[2] > 0 && self.atomics > 0
    }
}

fn is_mask(op: &Operand) -> bool {
    matches!(op, Operand::Scalar { dwords: 2, .. } | Operand::Scalar { code: VCC | EXEC, .. })
}

fn scan(p: &victory_shader::native::NativeProgram) -> Option<([usize; 7], usize)> {
    let ir = victory_shader::ir::build(&p.patched_code(), p.wave64, p.vgprs).ok()?;
    let mut c = [0usize; 7];
    let mut atomics = 0;
    for inst in ir.blocks.iter().flat_map(|b| &b.insts) {
        let name = inst.name();
        if name.contains("atomic") || name.starts_with("ds_add_rtn") || name.starts_with("ds_add_u32") {
            atomics += 1;
        }
        match (name, &inst.fields) {
            ("s_bcnt1_i32_b64" | "s_bcnt0_i32_b64", _) => c[0] += 1,
            ("s_ff1_i32_b64" | "s_ff0_i32_b64" | "s_flbit_i32_b64" | "s_flbit_i32_i64", _) => c[1] += 1,
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", Fields::Valu(v)) => {
                if !matches!(v.src.first(), Some(Operand::Const(MINUS_ONE)) | Some(Operand::Literal(0xffff_ffff))) {
                    c[2] += 1;
                }
            }
            ("v_readlane_b32" | "v_writelane_b32", Fields::Valu(v)) => {
                let hi = match v.src.get(1) {
                    Some(Operand::Const(k)) if *k <= 64 => *k >= 32,
                    Some(Operand::Literal(k)) => *k >= 32,
                    _ => true,
                };
                if hi {
                    c[3] += 1;
                }
            }
            ("s_cbranch_vccz" | "s_cbranch_vccnz", _) => c[4] += 1,
            (n, Fields::Sop { src, .. }) if n.starts_with("s_cmp") && n.ends_with("_u64") && src.iter().any(is_mask) => c[5] += 1,
            ("v_readfirstlane_b32", _) => c[6] += 1,
            _ => {}
        }
    }
    Some((c, atomics))
}

fn main() {
    let archive = std::path::PathBuf::from(std::env::args().nth(1).expect("archive"));
    let data = std::fs::read(&archive).expect("read");
    let saved = std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache/victory/cache/shader-names/shaders.names"));
    let _ = victory_shaders::names::install(saved, &archive);
    let rows: Vec<Row> = sources(&data)
        .par_iter()
        .flat_map_iter(|s| {
            let mut out = Vec::new();
            let Some(bytes) = s.bytes() else { return out };
            let Ok(c) = Container::parse(&bytes) else { return out };
            let Some(part) = c.part(FourCC::DXIL) else { return out };
            let Ok(progs) = native_programs(part.data) else { return out };
            let hash = victory_shaders::names::hash16(&bytes);
            for p in progs.iter().filter(|p| p.wave64 && matches!(p.stage, HwStage::Cs | HwStage::Ms)) {
                if let Some((counts, atomics)) = scan(p) {
                    let stage = if p.stage == HwStage::Cs { "compute" } else { "mesh" };
                    out.push(Row { hash: hash.clone(), stage, counts, atomics });
                }
            }
            out
        })
        .collect();
    let mut by_stage: BTreeMap<&str, [usize; 4]> = BTreeMap::new();
    let mut by_kind: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for r in &rows {
        let e = by_stage.entry(r.stage).or_default();
        e[0] += 1;
        e[1] += usize::from(r.degrades());
        e[2] += usize::from(r.compaction());
        e[3] += usize::from(r.counts[6] > 0);
        for (k, &n) in KINDS.iter().zip(&r.counts) {
            if n > 0 {
                *by_kind.entry((r.stage, k)).or_default() += 1;
            }
        }
    }
    for (stage, [all, bad, comp, rfl]) in &by_stage {
        println!("{stage}: {all} split wave64 programs, {bad} with a per-half cross-lane op, {comp} compactions, {rfl} with readfirstlane");
    }
    for ((stage, kind), n) in &by_kind {
        println!("  {stage} {kind}: {n} programs");
    }
    let culling = |n: &str| ["Cull", "cull", "Compact", "compact", "Meshlet", "meshlet", "Instance", "Append", "Visib"].iter().any(|k| n.contains(k));
    let mut named: Vec<(String, &Row)> = rows
        .iter()
        .filter(|r| r.degrades())
        .map(|r| (victory_shaders::names::full_name_of(&r.hash).unwrap_or_default(), r))
        .collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    named.dedup_by(|a, b| a.1.hash == b.1.hash);
    for (name, r) in named.iter().filter(|(n, _)| culling(n)) {
        let what: Vec<String> = KINDS.iter().zip(&r.counts).filter(|(_, n)| **n > 0).map(|(k, n)| format!("{k} {n}")).collect();
        println!("CULL {} {} {} [{}] atomics {}{}", r.hash, r.stage, name, what.join(", "), r.atomics, if r.compaction() { " COMPACTION" } else { "" });
    }
    let mut fams: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (name, r) in &named {
        let fam = name.split(':').next().unwrap_or("").to_owned();
        let e = fams.entry(fam).or_default();
        e.0 += 1;
        e.1 += usize::from(r.compaction());
    }
    let mut fams: Vec<_> = fams.into_iter().collect();
    fams.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (fam, (n, comp)) in fams.iter().take(40) {
        println!("FAMILY {fam}: {n} programs, {comp} compactions");
    }
}
