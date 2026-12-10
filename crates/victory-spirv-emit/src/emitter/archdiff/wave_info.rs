//! Census: which bits of `s3` (`MergedWaveInfo`) the title's mesh programs read.
//!
//! The emitter seeds `s3 = threads | wave_id << 24` (`emitter/mod.rs`) and the
//! archdiff runs copy that convention, so a wrong `[7:0]`/`[15:8]` can never
//! show as a mismatch. `ARCHDIFF_STAGE=ms cargo nextest run -p victory-spirv-emit
//! wave_info_census --run-ignored all --no-capture`.

use std::collections::BTreeMap;

use victory_shader::ir::{Reg, build};

use super::archive;

/// The bit field an instruction reading `s3` takes out of it.
fn field(text: &str) -> String {
    let lit = |t: &str| {
        t.split("lit(0x").nth(1).and_then(|r| u32::from_str_radix(r.trim_end_matches(')').split(')').next()?, 16).ok())
    };
    let op = text.split_whitespace().next().unwrap_or("");
    match op {
        "s_bfe_u32" | "s_bfe_i32" => match lit(text) {
            Some(v) => format!("[{}+{}]", v & 0x1f, (v >> 16) & 0x7f),
            None => format!("{op} {text}"),
        },
        "s_and_b32" => match lit(text) {
            Some(v) => format!("mask {v:#x}"),
            None => text.to_owned(),
        },
        _ => op.to_owned(),
    }
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn wave_info_census() {
    let Some(data) = archive::open() else { return };
    let mut by_field: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut programs = 0;
    for e in archive::compute(&data, "", usize::MAX) {
        programs += 1;
        let Ok(p) = build(&e.program.patched_code(), e.program.wave64, e.program.vgprs) else { continue };
        let mut seen = Vec::new();
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if inst.reads.iter().any(|r| r.0 == Reg::S(3)) {
                seen.push(field(&inst.machine.text(e.program.wave64)));
            }
            if inst.writes.iter().any(|w| w.0 == Reg::S(3)) {
                break;
            }
        }
        seen.dedup();
        for f in seen {
            by_field.entry(f).or_default().push(format!("{}({})", e.hash, e.name));
        }
    }
    println!("{programs} programs");
    for (f, names) in &by_field {
        println!("{f}: {} programs, e.g. {:?}", names.len(), &names[..names.len().min(4)]);
    }
}
