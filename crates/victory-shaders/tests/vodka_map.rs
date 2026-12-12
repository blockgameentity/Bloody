//! Hash table for comparing with `skuza-oss/vodka` (a fork of larp, GPL-3.0): that
//! project keys its per-program rules (`crates/larp-shader/src/emit/by_hash.rs`) and its
//! hand-written replacements (`shaders/replace/<hash>.<stage>.hlsl`) by the first 8 bytes
//! of BLAKE3 over the raw container, big-endian (`by_hash::hash`), and its lowering
//! `TABLE` by the same over the container's `DXIL` part (`by_hash::key`). Ours is
//! `victory_shaders::names::hash16` (XXH3-128). This writes one line per container:
//! `blake3(container) blake3(DXIL part) ours name`, the input of `docs/vodka-map.md`.
//!
//! `VODKA_ARCHIVE=<shaders.rpf> VODKA_OUT=<file> cargo nextest run -p victory-shaders
//! --test vodka_map --run-ignored only`

use victory_shader::{Container, FourCC};
use victory_shaders::sources::{Source, sources};

fn b3(bytes: &[u8]) -> String {
    let h = blake3::hash(bytes);
    format!("{:016x}", u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes")))
}

#[test]
#[ignore = "reads the title's shaders.rpf (VODKA_ARCHIVE)"]
fn vodka_hash_table() {
    let archive = std::env::var("VODKA_ARCHIVE").expect("VODKA_ARCHIVE");
    let out = std::env::var("VODKA_OUT").expect("VODKA_OUT");
    let data = std::fs::read(&archive).expect("archive");
    let mut lines = Vec::new();
    for src in sources(&data) {
        let name = match &src {
            Source::Packed(r) => r.name.unwrap_or("?").replace(char::is_whitespace, "_"),
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
        };
        let Some(bytes) = src.bytes() else { continue };
        let dxil = Container::parse(&bytes)
            .ok()
            .and_then(|c| c.part(FourCC::DXIL).map(|p| b3(p.data)))
            .unwrap_or_else(|| "-".into());
        let ours = victory_shaders::names::hash16(&bytes);
        lines.push(format!("{} {dxil} {ours} {name}", b3(&bytes)));
    }
    lines.sort();
    lines.dedup();
    assert!(!lines.is_empty(), "no containers in {archive}");
    std::fs::write(&out, lines.join("\n") + "\n").expect("write");
}
