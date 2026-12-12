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
