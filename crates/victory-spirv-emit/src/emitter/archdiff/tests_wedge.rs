//! Skinned-mesh wedges (visual fault #1): the split-wave hazards of the mesh programs that draw skinned
//! characters, at host wave 32, one program per line plus each hazard.
//!
//! `ARCHDIFF_STAGE=ms ARCHDIFF_HASH=17e639cc,11bde143 ARCHDIFF_SURF=MS scripts/shell cargo nextest run -p
//! victory-spirv-emit mesh_hazards --run-ignored all --no-capture`

use super::archive;
use crate::emitter::split_hazard::collect;

#[test]
#[ignore = "reads shaders.rpf; ARCHDIFF_STAGE=ms ARCHDIFF_HASH=<hex,..> ARCHDIFF_SURF=<name filter>"]
fn mesh_hazards() {
    let (Some(data), Ok(filter)) = (archive::open(), std::env::var("ARCHDIFF_SURF")) else { return };
    for e in archive::compute(&data, &filter, 64) {
        let (res, seen) = collect(|| {
            victory_shader::emit::with_host_max_wave(32, || {
                victory_shader::emit::with_program(&e.hash, || crate::driver::translate_program(&e.program))
            })
        });
        let words = res.map(|t| t.spirv.len() / 4).map_err(|er| er.to_string());
        println!("{} {} {words:?}: {} split hazards", e.hash, e.name, seen.len());
        for h in &seen {
            println!("  {:#06x} {} uniform={} {}", h.offset, h.kind, h.uniform, h.detail.lines().next().unwrap_or(""));
        }
    }
}

/// The console ABI uses a group pitch in v5. Compare the rounded hardware
/// group size with the source group and output bounds before changing it.
#[test]
#[ignore = "reads shaders.rpf"]
fn mesh_group_pitch_census() {
    use victory_shader::{Container, FourCC, native::{StageIo, native_programs}, psv::Psv};
    let data = archive::open().expect("ARCHDIFF_ARCHIVE");
    let mut counts = std::collections::BTreeMap::new();
    let mut seen = std::collections::HashSet::new();
    for record in victory_game::sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        for program in programs {
            let StageIo::Ms(ms) = &program.io else { continue };
            let hash = archive::hash16(&bytes);
            if !seen.insert(hash.clone()) { continue; }
            let source = container.part(FourCC::PSV0)
                .and_then(|part| Psv::parse(part.data).ok())
                .filter(|p| p.is_stage(program.stage))
                .map_or(0, |p| p.threads[0]);
            let pitch = if source == 0 { ms.threads } else {
                source.max(ms.max_vertices).max(ms.max_primitives)
            };
            let key = (ms.threads, source, ms.max_vertices, ms.max_primitives, pitch);
            let n = counts.entry(key).or_insert(0usize);
            *n += 1;
            if (pitch != ms.threads && *n == 1) || hash == "b9adf17360a237a7" {
                println!("mesh {hash} {:?} {key:?}", record.name);
            }
        }
    }
    assert!(!counts.is_empty());
    for (key, n) in counts { println!("pitch {key:?} x{n}"); }
}
