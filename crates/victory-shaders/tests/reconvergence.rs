//! Re-translate only state machines from a previous warm. The old directory
//! is strictly read-only, so a change of translator identity is harmless.
use victory_shaders::{
    fast_cache::{CachedSpirv, decode_zstd},
    sources::sources,
};
use victory_spirv::{
    ops::{ExecutionMode, Op},
    parse::parse,
};
use victory_spirv_emit::{
    driver,
    validate::{Validity, validate},
};

#[test]
#[ignore = "reads the title archive and an old SPIR-V cache"]
fn reconvergence_retry() {
    let dir = std::path::PathBuf::from(std::env::var("VICTORY_OLD_SPIRV").unwrap());
    let archive = std::fs::read(std::env::var("VICTORY_RPF").unwrap()).unwrap();
    let mut machine = 0;
    let mut recovered = 0;
    let mut before = 0;
    let mut after = 0;
    let mut seen = std::collections::BTreeSet::new();
    for src in sources(&archive) {
        let Some(bytes) = src.bytes() else { continue };
        let hash = victory_shaders::names::hash16(&bytes);
        if !seen.insert(hash.clone()) {
            continue;
        }
        let Ok(raw) = std::fs::read(dir.join(&hash[..2]).join(format!("{hash}.zst"))) else {
            continue;
        };
        let old: CachedSpirv = decode_zstd(&raw).unwrap();
        let code = parse(&old.spirv).unwrap();
        if !code.iter().any(|i| i.op == Op::Switch as u32 && i.operands.len() > 10) {
            continue;
        }
        let mode = |i: &victory_spirv::parse::Instruction<'_>| {
            i.op == Op::ExecutionMode as u32
                && i.operands.get(1) == Some(&(ExecutionMode::MaximallyReconvergesKHR as u32))
        };
        if !code.iter().any(mode) {
            continue;
        }
        machine += 1;
        let tr = victory_shader::emit::with_program(&hash, || driver::translate(&bytes)).unwrap();
        if tr.machine {
            eprintln!("machine {hash}");
            continue;
        }
        assert!(matches!(validate(&tr.spirv), Validity::Valid), "{hash}");
        assert!(parse(&tr.spirv).unwrap().iter().any(mode), "{hash} lost reconvergence");
        eprintln!("recovered {hash} {} -> {}", old.spirv.len(), tr.spirv.len());
        before += old.spirv.len();
        after += tr.spirv.len();
        recovered += 1;
    }
    eprintln!("reconvergence: {recovered}/{machine} structured, {before} -> {after} bytes");
    assert!(machine > 0);
}
