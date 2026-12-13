//! `capture_ref`'s first-divergence search: `ARCHDIFF_REF_EXPLAIN=<hash prefix>:<group>` cuts the
//! job's program after instruction `k` (`archive::end_after`) and compares the registers still read
//! after the cut, on the workgroup `group` with the chain's memory as it stands when that
//! workgroup runs. Bisects for the first cut that differs (a divergence that later converges
//! again can hide; `ARCHDIFF_REF_SCAN=<stride>` scans every stride-th cut instead).

use std::collections::{BTreeMap, BTreeSet};

use victory_shader::gfx10::Instruction;
use victory_shader::ir::Reg;
use victory_shader::native::{NativeProgram, StageIo};

use super::capture_ref::{prepare, setup_from};
use super::fake::{Mem, Side};
use super::wg::{self, WgVerdict};

/// The verdict of `program` cut after instruction `k`, live registers only.
fn cut(program: &NativeProgram, list: &[Instruction], k: usize, block: &[u64], group: [u32; 3], host: u32) -> WgVerdict {
    let prog = super::archive::end_after(program, list, k);
    let live: BTreeSet<Reg> = super::archive::read_after(program, list[k].offset);
    let run = || -> Result<WgVerdict, String> {
        let (l, p, io) = prepare(&prog)?;
        let StageIo::Cs(cs) = &prog.io else { return Err("not compute".into()) };
        let t = cs.threads.map(|x| x.max(1));
        let total = (t[0] * t[1] * t[2]) as usize;
        let width = if prog.wave64 { 64 } else { 32 };
        let s = setup_from(&prog, block, group)?;
        let waves = wg::console_waves(&prog, &p, &io, &s, t, total, width)?;
        let mut native_mem = Mem::new(0, Side::Native, Vec::new());
        for (k, &byte) in prog.code.iter().enumerate() {
            native_mem.poke(super::native::CODE_BASE + k as u64, 1, u64::from(byte));
        }
        let runs = wg::native_group(&l, prog.wave64, waves, &mut native_mem, &s.pointers, &mut BTreeMap::new())?;
        wg::compare_translated(&prog, &p, &s, 0, host, Some(&live), t, total, width, &runs, &native_mem)
    };
    run().unwrap_or_else(WgVerdict::Skip)
}

/// Prints the first cut of `program` whose live registers differ on workgroup `group`.
pub(super) fn explain(program: &NativeProgram, list: &[Instruction], block: &[u64], group: [u32; 3], host: u32) {
    // A translation reading a variable before any store (`ub:`) alone does not count. With
    // `ARCHDIFF_REF_MEM=1` only memory counts: the emitter drops a write nothing reads after the
    // cut, so a register compared at the cut's end can show its older value (an artefact).
    let mem_only = std::env::var("ARCHDIFF_REF_MEM").is_ok_and(|v| v == "1");
    // `ARCHDIFF_REF_MEM=v`: memory and vector registers only (a scalar mask is represented differently by design).
    let v_only = std::env::var("ARCHDIFF_REF_MEM").is_ok_and(|v| v == "v");
    let counts = |c: &str| if mem_only { c.starts_with("mem:") } else if v_only { c.starts_with("mem:") || c.contains(" V(") } else { !c.starts_with("ub:") };
    let bad = |k: usize| matches!(cut(program, list, k, block, group, host), WgVerdict::Mismatch(m) if m.iter().any(|c| counts(&c.0)));
    let last = list.len() - 1;
    // `ARCHDIFF_REF_CUT=<k>`: that cut, compared as is (with `ARCHDIFF_SHOW=1` its live registers).
    let k = if let Some(k) = std::env::var("ARCHDIFF_REF_CUT").ok().and_then(|v| v.parse::<usize>().ok()) {
        k.min(last)
    } else if let Some(stride) = std::env::var("ARCHDIFF_REF_SCAN").ok().and_then(|v| v.parse::<usize>().ok()) {
        let Some(hit) = (0..=last).step_by(stride.max(1)).find(|&k| bad(k)) else {
            println!("    explain: no cut differs");
            return;
        };
        (hit.saturating_sub(stride.max(1) - 1)..=hit).find(|&k| bad(k)).unwrap_or(hit)
    } else {
        if !bad(last) {
            println!("    explain: the whole program's live registers agree (only stores or dead registers differ)");
            return;
        }
        // Invariant: cut `lo` agrees (or lo = 0 untested), cut `hi` differs.
        let (mut lo, mut hi) = (0usize, last);
        if bad(0) {
            hi = 0;
        }
        while hi > lo + 1 {
            let mid = (lo + hi) / 2;
            if bad(mid) { hi = mid } else { lo = mid }
        }
        hi
    };
    for i in &list[k.saturating_sub(8)..=k] {
        println!("    {:5x}  {}", i.offset, i.text(program.wave64));
    }
    println!("    first divergence after #{k} (group {group:?}):");
    match cut(program, list, k, block, group, host) {
        WgVerdict::Mismatch(m) => m.iter().for_each(|c| println!("      {} {}", c.0, c.1.chars().take(200).collect::<String>())),
        other => println!("      (the cut now reads {other:?})"),
    }
}
