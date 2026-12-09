//! How many of AMD's unsigned divide expansions the archive holds and how
//! many the lift replaces: `udiv_census <shaders.rpf>`.
use rayon::prelude::*;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::{names, sources::sources};

fn main() {
    let path = std::path::PathBuf::from(std::env::args().nth(1).expect("rpf"));
    let data = std::fs::read(&path).unwrap();
    let rows: Vec<([usize; 8], bool)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            if let Ok(only) = std::env::var("ONLY") {
                if names::hash16(&bytes) != only {
                    return None;
                }
            }
            let c = Container::parse(&bytes).ok()?;
            if std::env::var_os("VICTORY_UDIV_WHY").is_some() { eprintln!("== {}", names::hash16(&bytes)); }
            let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            let mut t = [0usize; 8];
            let mut any = false;
            let show = std::env::var_os("SHOW").is_some();
            for p in progs {
                let Ok(ir) = victory_shader::ir::build(&p.patched_code(), p.wave64, p.vgprs) else { continue };
                let r = victory_spirv_emit::emitter::udiv::census(&ir);
                if show {
                    let (offs, refused) = victory_spirv_emit::emitter::udiv::unmatched(&ir);
                    if !offs.is_empty() {
                        println!("{} unmatched {:x?} shaped-but-refused {refused}", names::hash16(&bytes), offs);
                    }
                }
                for k in 0..8 {
                    t[k] += r[k];
                }
                any |= r[0] > 0;
            }
            Some((t, any))
        })
        .collect();
    let mut t = [0usize; 8];
    let mut shaders = 0;
    for (r, any) in &rows {
        for k in 0..8 {
            t[k] += r[k];
        }
        shaders += usize::from(*any);
    }
    println!("containers {} with a reciprocal estimate {shaders}", rows.len());
    println!("rcp_iflag anchors {} lifted {} (q only {}, r only {}, both {}, uniform {}), signed-wrapper operands {}, 64-bit estimates {}", t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
}
