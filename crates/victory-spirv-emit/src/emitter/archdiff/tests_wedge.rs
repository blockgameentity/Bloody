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
