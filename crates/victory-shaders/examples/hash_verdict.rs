//! `hash_verdict <shaders.rpf> <hash>...`: translates each named container
//! (our hash, `names::hash16`) at the host wave of `VICTORY_HOST_MAX_WAVE`
//! (default 64) and prints its name and verdict: `ok <bytes>`, `invalid
//! <spirv-val finding>` or `refused <reason>`. Only the named records are
//! translated; the archive is scanned once.
use rayon::prelude::*;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::names::hash16;
use victory_shaders::sources::sources;
use victory_spirv_emit::validate::{Validity, validate};

fn main() {
    let mut args = std::env::args().skip(1);
    let rpf = args.next().expect("usage: hash_verdict <shaders.rpf> <hash>...");
    let wanted: Vec<String> = args.collect();
    let wave = std::env::var("VICTORY_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    victory_shader::emit::set_host_max_wave(wave);
    let data = std::fs::read(&rpf).expect("the archive reads");
    let all = sources(&data);
    let hits: Vec<(String, String, Vec<u8>)> = all
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let hash = hash16(&bytes);
            wanted.contains(&hash).then(|| (hash, s.label(), bytes.into_owned()))
        })
        .collect();
    let found = hits.len();
    for (hash, name, bytes) in hits {
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        for p in native_programs(dxil.data).unwrap_or_default() {
            let verdict = match victory_spirv_emit::driver::translate_program(&p) {
                Err(e) => format!("refused {e}"),
                Ok(t) => match validate(&t.spirv) {
                    Validity::Invalid(e) => format!("invalid {}", e.lines().next().unwrap_or("")),
                    _ => format!("ok {} bytes, {} literal samplers", t.spirv.len(), t.samplers.len()),
                },
            };
            println!("{hash} {:?} {name}: {verdict}", p.stage);
        }
    }
    println!("{found} of {} found (host wave {wave})", wanted.len());
}
