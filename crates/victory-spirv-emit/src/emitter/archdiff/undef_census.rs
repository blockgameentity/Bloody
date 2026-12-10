//! Archive census for the gate rule "no read of an undefined variable"
//! (`crate::undef_check`): every container of `shaders.rpf` translated as a run
//! would (`driver::translate`), each module checked; counts by stage and by
//! what the read value is used for.
//!
//! `[ARCHDIFF_LIMIT=n] cargo nextest run -p victory-spirv-emit undef_census
//! --run-ignored all --no-capture` (all cores; run it `nice` through `scripts/heavy`).

use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_game::sgd5;

use super::archive;
use crate::undef_check::undefined_reads;

/// A short content tag for the table (not the shader-names hash).
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3))
}

#[test]
#[ignore = "reads and translates the whole of shaders.rpf"]
fn undef_census() {
    let Some(data) = archive::open() else { return };
    let limit: usize = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).take(limit).collect();
    let rows: Vec<(String, String, String, Vec<String>)> = records
        .par_iter()
        .filter_map(|r| {
            let bytes = r.unpack()?;
            let t = std::panic::catch_unwind(|| crate::driver::translate(&bytes)).ok()?.ok()?;
            let found = undefined_reads(&t.spirv);
            let kinds: Vec<String> = found.iter().map(|f| f.use_kind.clone()).collect();
            Some((format!("{:016x}", fnv(&bytes)), r.name.unwrap_or("").to_owned(), format!("{:?}", t.stage), kinds))
        })
        .collect();
    let mut by_stage: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut by_kind: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut examples: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (hash, name, stage, kinds) in &rows {
        let e = by_stage.entry(stage.clone()).or_default();
        e.0 += 1;
        if !kinds.is_empty() {
            e.1 += 1;
        }
        let mut seen: Vec<&String> = kinds.iter().collect();
        seen.sort();
        seen.dedup();
        for k in seen {
            let n = kinds.iter().filter(|x| *x == k).count();
            let e = by_kind.entry(k.clone()).or_default();
            e.0 += 1;
            e.1 += n;
            let ex = examples.entry(k.clone()).or_default();
            if ex.len() < 4 {
                ex.push(format!("{hash}({name})"));
            }
        }
    }
    println!("{} containers translated of {}", rows.len(), records.len());
    for (s, (n, bad)) in &by_stage {
        println!("stage {s}: {n} modules, {bad} with an undefined read");
    }
    for (k, (programs, reads)) in &by_kind {
        println!("use {k}: {programs} modules, {reads} reads, e.g. {:?}", examples[k]);
    }
}

/// `ARCHDIFF_SPV=<module.spv>`: the undefined reads of one module.
#[test]
fn undef_one() {
    let Ok(path) = std::env::var("ARCHDIFF_SPV") else { return };
    for r in undefined_reads(&std::fs::read(path).expect("module")) {
        println!("%{} = load %{}: {}", r.load, r.var, r.use_kind);
    }
}

/// With `VICTORY_ZERO_REGS=1` the mesh programs that read undefined registers
/// (the high half a `v_fma_mixlo_f16` keeps, position registers a correlated
/// branch defines) read none, and still validate.
#[test]
fn zero_regs_leave_no_undefined_read() {
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "ms") };
    let mut entries = archive::compute(&data, "MSNC_VS_Cable_LocalShadow", 1);
    entries.extend(archive::compute(&data, "MS_VS_TransformD_c5fd36bb", 2));
    entries.extend(archive::compute(&data, "MS_VS_Transform_0c91b99b", 2));
    assert!(entries.len() >= 5, "{} programs", entries.len());
    for e in entries {
        let before = crate::driver::translate_program(&e.program).expect("translate");
        unsafe { std::env::set_var("VICTORY_ZERO_REGS", "1") };
        let after = crate::driver::translate_program(&e.program).expect("translate");
        unsafe { std::env::remove_var("VICTORY_ZERO_REGS") };
        let (b, a) = (undefined_reads(&before.spirv).len(), undefined_reads(&after.spirv).len());
        println!("{}: {b} undefined reads -> {a}, {} -> {} bytes", e.name, before.spirv.len(), after.spirv.len());
        assert_eq!(a, 0, "{}", e.name);
        assert!(crate::validate::validate(&after.spirv).reason().is_none(), "{} invalid", e.name);
    }
}

/// `ARCHDIFF_UNDEF=<name part>` (`ARCHDIFF_STAGE=ms`, at most 4): the registers whose reads
/// the static check flags, with what the read value feeds.
#[test]
fn undef_registers() {
    let (Some(data), Ok(name)) = (archive::open(), std::env::var("ARCHDIFF_UNDEF")) else { return };
    for e in archive::compute(&data, &name, 4) {
        let (module, regs) = crate::driver::translate_with_registers(&e.program).expect("translate");
        let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for r in undefined_reads(&module) {
            let name = regs.iter().find(|(_, v)| *v == r.var).map_or(format!("%{}", r.var), |(reg, _)| format!("{reg:?}"));
            by.entry(name).or_default().push(r.use_kind);
        }
        println!("{}: {by:?}", e.name);
    }
}
