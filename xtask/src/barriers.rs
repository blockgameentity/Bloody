//! The barrier census: `cargo xtask shaders --barriers`.
//!
//! Every multi-block compute program with `s_barrier` in the pack, classified
//! by how its barriers are reached (`victory_spirv_emit::emitter::barrier_flow`)
//! and translated both ways (what the driver chooses now, and the forced
//! per-lane state machine), so the SPIR-V size of each class is measured.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result};

use victory_shader::{Container, FourCC, ir, native_programs, structure};
use victory_shaders::names::archive_under;
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::translate_with;
use victory_spirv_emit::emitter::barrier_flow::{BarrierFlow, classify};

/// Words of SPIR-V and counts for one class.
#[derive(Default, Clone, Copy)]
struct Tally {
    programs: usize,
    /// Programs the driver (auto) still emitted as a state machine, or failed.
    chosen_words: usize,
    machine_words: usize,
    translated: usize,
    both: usize,
    /// The driver's module is byte-identical to the machine's.
    same: usize,
}

pub fn run(roots: &[PathBuf], jobs: usize) -> Result<()> {
    let archive = archive_under(roots).context("--barriers needs the title's shaders.rpf")?;
    let data = std::fs::read(&archive).with_context(|| archive.display().to_string())?;
    let found = sources(&data);
    let threads = match jobs {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    let next = AtomicUsize::new(0);
    let classes = [
        BarrierFlow::Uniform,
        BarrierFlow::UniformLoop,
        BarrierFlow::Divergent,
    ];
    let tallies = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut local = [Tally::default(); 3];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(source) = found.get(i) else { break };
                        let Some(bytes) = source.bytes() else { continue };
                        if !bytes.starts_with(b"DXBC") {
                            continue;
                        }
                        census(&bytes, &mut local, &classes, &source.label());
                    }
                    local
                })
            })
            .collect();
        let mut total = [Tally::default(); 3];
        for w in workers {
            let part = w.join().expect("a census worker");
            for (t, p) in total.iter_mut().zip(part) {
                t.programs += p.programs;
                t.chosen_words += p.chosen_words;
                t.machine_words += p.machine_words;
                t.translated += p.translated;
                t.both += p.both;
                t.same += p.same;
            }
        }
        total
    });
    println!("barrier census over {} record(s)", found.len());
    for (class, t) in classes.iter().zip(tallies) {
        println!(
            "  {class:?}: {} programs, {} translated by the driver, {} also as a machine ({} identical to it); \
             driver {} words, machine (same programs) {} words",
            t.programs, t.translated, t.both, t.same, t.chosen_words, t.machine_words
        );
    }
    Ok(())
}

fn census(container: &[u8], local: &mut [Tally; 3], classes: &[BarrierFlow; 3], label: &str) {
    let Ok(parsed) = Container::parse(container) else { return };
    let Some(part) = parsed.parts.iter().find(|p| p.fourcc == FourCC::DXIL) else { return };
    let Ok(programs) = native_programs(part.data) else { return };
    for program in programs {
        if program.stage != victory_shader::native::HwStage::Cs {
            continue;
        }
        let Ok(p) = ir::build(&program.patched_code(), program.wave64, program.vgprs) else {
            continue;
        };
        if p.blocks.len() < 2
            || !p.blocks.iter().any(|b| b.insts.iter().any(|i| i.name() == "s_barrier"))
        {
            continue;
        }
        let Ok(st) = structure::structure(&p) else { continue };
        let class = classify(&program, &p, &st);
        let Some(slot) = classes.iter().position(|c| *c == class) else { continue };
        let t = &mut local[slot];
        t.programs += 1;
        let chosen = translate_with(&program, false);
        if let Ok(c) = &chosen {
            t.translated += 1;
            t.chosen_words += c.spirv.len() / 4;
            if let Ok(m) = translate_with(&program, true) {
                t.both += 1;
                t.same += usize::from(c.spirv == m.spirv);
                t.machine_words += m.spirv.len() / 4;
                if std::env::var_os("VICTORY_BARRIER_LIST").is_some() {
                    println!(
                        "  {class:?} {label} blocks={} auto={} machine={}",
                        p.blocks.len(),
                        c.spirv.len() / 4,
                        m.spirv.len() / 4
                    );
                }
            }
        }
    }
}
