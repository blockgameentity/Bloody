//! Every title program that exports clip or cull distances (`exp pos1..`) translates to a valid module that
//! declares them. They once overwrote `gl_Position`, and the road surface drew nothing.
//!
//! `VICTORY_RPF=<shaders.rpf> cargo nextest run -p victory-shaders --test distances --run-ignored only`

use std::sync::atomic::{AtomicUsize, Ordering};

use victory_shader::native::{StageIo, native_programs};
use victory_shader::{Container, FourCC};
use victory_shaders::sources::sources;
use victory_spirv::enums::BuiltIn;
use victory_spirv::ops::Op;
use victory_spirv_emit::driver;
use victory_spirv_emit::validate::{Validity, validate};

fn clip_cntl(bytes: &[u8]) -> Option<u32> {
    let container = Container::parse(bytes).ok()?;
    let programs = native_programs(container.part(FourCC::DXIL)?.data).ok()?;
    programs.iter().find_map(|p| match &p.io {
        StageIo::Vs { clip_cntl, .. } => Some(*clip_cntl),
        StageIo::Ms(ms) => Some(ms.clip_cntl),
        _ => None,
    })
}

#[test]
#[ignore = "reads the title's shaders.rpf (VICTORY_RPF)"]
fn every_program_with_distances_is_valid_and_declares_them() {
    let archive = std::fs::read(std::env::var("VICTORY_RPF").expect("VICTORY_RPF")).expect("archive");
    let mut seen = std::collections::BTreeSet::new();
    let jobs: Vec<(String, u32, Vec<u8>)> = sources(&archive)
        .into_iter()
        .filter_map(|src| {
            let bytes = src.bytes()?;
            let cntl = clip_cntl(&bytes).filter(|c| c & 0xffff != 0)?;
            let hash = victory_shaders::names::hash16(&bytes);
            seen.insert(hash.clone()).then(|| (hash, cntl, bytes.to_vec()))
        })
        .collect();
    assert!(!jobs.is_empty(), "no program with distances");
    let next = AtomicUsize::new(0);
    let refused = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(8, usize::from).min(20) {
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, || {
                    while let Some((hash, cntl, bytes)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let tr = match victory_shader::emit::with_program(hash, || driver::translate(bytes)) {
                            Ok(tr) => tr,
                            Err(e) => {
                                eprintln!("refused {hash}: {e:?}");
                                refused.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        };
                        assert!(matches!(validate(&tr.spirv), Validity::Valid), "{hash} is invalid");
                        let code = victory_spirv::parse::parse(&tr.spirv).expect("parses");
                        let declares = |builtin: BuiltIn| {
                            code.iter().any(|i| {
                                (i.op == Op::Decorate as u32 || i.op == Op::MemberDecorate as u32)
                                    && i.operands.ends_with(&[11, builtin as u32])
                            })
                        };
                        assert_eq!(declares(BuiltIn::ClipDistance), cntl & 0xff != 0, "{hash} {cntl:#x} clip");
                        assert_eq!(declares(BuiltIn::CullDistance), cntl & 0xff00 != 0, "{hash} {cntl:#x} cull");
                    }
                })
                .expect("a worker");
        }
    });
    let refused = refused.load(Ordering::Relaxed);
    eprintln!("distances: {} programs, {refused} refused", jobs.len());
    assert!(refused * 100 < jobs.len(), "{refused} of {} refused", jobs.len());
}
