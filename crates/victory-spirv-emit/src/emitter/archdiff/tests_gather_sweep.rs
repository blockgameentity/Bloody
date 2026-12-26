//! Every program of the title's archive that gathers (`image_gather4*`),
//! translated and validated: the proof that `OpImageGather` (`gather.rs`) does
//! not refuse or invalidate a module the sample path translated.
//!
//! `cargo nextest run -p victory-spirv-emit gather_sweep --run-ignored all --no-capture`
//! (`GATHER_SWEEP_STAGES=cs,ps,ms`, default all three; `GATHER_SWEEP_LIMIT=n` for a sample; `VICTORY_GATHER=0` for the old
//! path, to tell a new failure from an old one). Prints counts and the first failures.

use std::collections::BTreeMap;

use victory_game::sgd5;
use victory_shader::native::{HwStage, native_programs};
use victory_shader::{Container, FourCC};

use super::archive;

fn gathers(program: &victory_shader::native::NativeProgram) -> bool {
    victory_shader::gfx10::decode(&program.code)
        .is_ok_and(|list| list.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_gather4"))))
}

#[test]
#[ignore = "reads the title's archive (minutes); run by hand"]
fn gather_sweep() {
    let Some(data) = archive::open() else { return };
    let wanted = std::env::var("GATHER_SWEEP_STAGES").unwrap_or_else(|_| "cs,ps,ms".into());
    let stages: Vec<HwStage> = wanted
        .split(',')
        .filter_map(|s| match s.trim() {
            "cs" => Some(HwStage::Cs),
            "ps" => Some(HwStage::Ps),
            "ms" => Some(HwStage::Ms),
            _ => None,
        })
        .collect();
    // `GATHER_SWEEP_LIMIT=n`: stop after n gathering programs (a bounded sample).
    let limit: usize = std::env::var("GATHER_SWEEP_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let (mut seen, mut ok) = (0usize, 0usize);
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    let mut invalid: Vec<(String, String)> = Vec::new();
    let mut done = std::collections::HashSet::new();
    for record in sgd5::records(&data) {
        if seen >= limit {
            break;
        }
        let Some(name) = record.name else { continue };
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        if !done.insert(hash.clone()) {
            continue;
        }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        for program in programs.into_iter().filter(|p| stages.contains(&p.stage) && gathers(p)) {
            seen += 1;
            let translated =
                victory_shader::emit::with_program(&hash, || crate::driver::translate_with_registers(&program));
            match translated {
                Ok((module, _)) => match crate::validate::validate(&module) {
                    crate::validate::Validity::Invalid(why) => {
                        invalid.push((format!("{hash} {name} {:?}", program.stage), why.lines().next().unwrap_or("").to_owned()));
                    }
                    _ => ok += 1,
                },
                Err(e) => {
                    let why = e.to_string();
                    let class: String = why.chars().take(80).collect();
                    *refused.entry(class).or_default() += 1;
                }
            }
        }
    }
    println!("gather_sweep: {seen} gathering programs, {ok} valid, {} invalid, {} refused", invalid.len(), refused.values().sum::<usize>());
    for (why, n) in &refused {
        println!("  refused x{n}: {why}");
    }
    for (what, why) in invalid.iter().take(20) {
        println!("  INVALID {what}: {why}");
    }
    assert!(invalid.is_empty(), "{} gathering programs translate to invalid SPIR-V", invalid.len());
}

/// Check every offset sample against the archive census. Disable the optional array
/// alias so each console instruction maps to exactly one SPIR-V sample.
#[test]
#[ignore = "reads the title's shader archive"]
fn sample_offset_sweep() {
    use victory_spirv::{Op, parse::parse};
    let Some(data) = archive::open() else { return };
    // SAFETY: this test runs alone under nextest.
    unsafe { std::env::set_var("VICTORY_ARRAY_AS_2D", "0") };
    let mut done = std::collections::HashSet::new();
    let mut totals = (0, 0, 0);
    for record in sgd5::records(&data) {
        let Some(name) = record.name else { continue };
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        if !done.insert(hash.clone()) { continue; }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        for program in programs.iter().filter(|p| p.stage == HwStage::Ps) {
            let Ok(list) = victory_shader::gfx10::decode(&program.code) else { continue };
            let count = list.iter().filter(|i| i.name() == Some("image_sample_o")).count();
            if count == 0 { continue; }
            let module = crate::driver::translate_program(program).unwrap().spirv;
            if let Some(error) = super::super::tests::validate(&module) {
                panic!("{hash} {name}: {error}");
            }
            let emitted = parse(&module).unwrap().iter().filter(|i| {
                i.op == Op::ImageSampleImplicitLod as u32 && i.operands.get(4) == Some(&8)
            }).count();
            println!("{hash} {name}: {emitted}/{count} offset samples");
            totals.0 += 1;
            totals.1 += count;
            totals.2 += emitted;
        }
    }
    assert_eq!(totals, (4, 31, 31));
}

/// Ray marching through a light volume is independent of the BVH builder.
/// Check all permutations before changing the RT-off dispatch policy.
#[test]
#[ignore = "reads the title's shader archive"]
fn local_light_march_sweep() {
    let data = archive::open().expect("title archive");
    let mut seen = std::collections::BTreeSet::new();
    for record in sgd5::records(&data) {
        let Some(name) = record.name else {continue};
        if !name.contains("CS_GatherRaymarchedLocalLights") {continue}
        let bytes = record.unpack().expect("light shader");
        let hash = archive::hash16(&bytes);
        if !seen.insert(hash.clone()) {continue}
        let c = Container::parse(&bytes).unwrap();
        let programs = native_programs(c.part(FourCC::DXIL).unwrap().data).unwrap();
        let cs = programs.iter().find(|p| p.stage == HwStage::Cs).expect("compute shader");
        let code = victory_shader::gfx10::decode(&cs.code).unwrap();
        assert!(!code.iter().any(|i|i.name().is_some_and(|op|op.starts_with("image_bvh"))),"{name}");
        let module = victory_shader::emit::with_program(&hash, || crate::driver::translate_program(cs))
            .unwrap_or_else(|e|panic!("{hash} {name}: {e}")).spirv;
        assert_eq!(crate::validate::validate(&module),crate::validate::Validity::Valid,"{name}");
        println!("{hash} {name} {} instructions {} bytes",code.len(),module.len());
    }
    assert_eq!(seen.len(),33);
}

/// `VICTORY_SAMPLED_ARRAYS`: image samples of the three programs it was made for, off and on.
/// `cargo nextest run -p victory-spirv-emit sampled_arrays_census --run-ignored all --no-capture`
#[test]
#[ignore = "reads the title's shader archive"]
fn sampled_arrays_census() {
    use victory_spirv::parse::parse;
    let data = archive::open().expect("title archive");
    // PS (material), PS_DeferredPedTexturedNC, CS_TAA2_Resolve.
    let mut left = vec!["a08d5dedcc10d0b7", "4768db2bb62abfb1", "225f7456a170b50e"];
    for record in sgd5::records(&data) {
        if left.is_empty() { break }
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        let Some(at) = left.iter().position(|h| *h == hash) else { continue };
        left.remove(at);
        let container = Container::parse(&bytes).unwrap();
        let programs = native_programs(container.part(FourCC::DXIL).unwrap().data).unwrap();
        for program in programs.iter().filter(|p| matches!(p.stage, HwStage::Ps | HwStage::Cs)) {
            let list = victory_shader::gfx10::decode(&program.code).unwrap();
            let console = list
                .iter()
                .filter(|i| i.name().is_some_and(|n| n.starts_with("image_sample") || n.starts_with("image_gather4")))
                .count();
            let count = |on: &str| {
                // SAFETY: this test runs alone under nextest.
                unsafe { std::env::set_var("VICTORY_SAMPLED_ARRAYS", on) };
                let module = victory_shader::emit::with_program(&hash, || crate::driver::translate_program(program))
                    .unwrap_or_else(|e| panic!("{hash}: {e}"))
                    .spirv;
                assert_eq!(crate::validate::validate(&module), crate::validate::Validity::Valid, "{hash} on={on}");
                let ops = parse(&module).unwrap().iter().filter(|i| matches!(i.op, 87..=94 | 96 | 97)).count();
                (ops, module.len())
            };
            let (off, on) = (count("0"), count("1"));
            println!("{hash} {:?}: console {console}, off {} ({} B), on {} ({} B)", program.stage, off.0, off.1, on.0, on.1);
            assert!(on.0 < off.0, "{hash}: {} -> {}", off.0, on.0);
        }
    }
    assert!(left.is_empty(), "not in the archive: {left:?}");
}
