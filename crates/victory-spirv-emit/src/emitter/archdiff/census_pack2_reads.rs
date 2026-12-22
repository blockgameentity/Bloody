//! The signature rows of `shaders.rpf` and how pixel programs read `pack2` attributes: what the
//! private `Location`s of the high halves (`VICTORY_PACK2_CHANNELS`) rest on.
//! Results: `docs/status/pack2-row2-2026-12-22.md`.

use std::collections::{BTreeMap, BTreeSet};

use victory_shader::native::StageIo;
use victory_shader::pack2::{high_location, high_row};

use super::archive::open;
use super::census_pack2::{all_programs, outputs};

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn pack2_reads() {
    let data = open().expect("shaders.rpf");
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    let mut bump = |key: String| *count.entry(key).or_default() += 1;
    // Effects of the pixel programs that read a high half of a row that is its own `row2`.
    let mut fixed: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for p in &all_programs(&data) {
        let rows: BTreeSet<u8> = match &p.program.io {
            StageIo::Ps { inputs, .. } => inputs.iter().filter(|i| i.pack2).map(|i| i.row).collect(),
            _ => outputs(&p.program).iter().filter(|o| o.pack2).map(|o| o.row).collect(),
        };
        let locations: BTreeSet<u32> = rows.iter().map(|&r| high_location(high_row(r).expect("row in the table"))).collect();
        assert_eq!(locations.len(), rows.len(), "{} {}: two pack2 rows share a Location {rows:?}", p.hash, p.name);
        for o in outputs(&p.program) {
            bump(format!("output row {:2} pack2 {}", o.row, o.pack2));
        }
        let StageIo::Ps { inputs, .. } = &p.program.io else { continue };
        for i in inputs {
            bump(format!("input row {:2} pack2 {}", i.row, i.pack2));
        }
        let mut broken = false;
        for inst in &victory_shader::gfx10::decode(&p.program.code).expect("decodes") {
            let text = inst.text(p.program.wave64);
            if !text.starts_with("v_interp") || text.starts_with("v_interp_p1") {
                continue;
            }
            let Some(at) = text.find("attr") else { continue };
            let number: String = text[at + 4..].chars().take_while(char::is_ascii_digit).collect();
            let Some(i) = inputs.iter().find(|i| number.parse() == Ok(i.attr)) else { continue };
            let op = text.split(' ').next().unwrap_or("");
            let high = text.ends_with(" high");
            bump(format!("read {op} high {high} pack2 {} fp16 {}", i.pack2, i.fp16));
            broken |= high && i.pack2 && i.row2 == i.row;
        }
        if broken {
            let family = p.name.split('_').take(2).collect::<Vec<_>>().join("_");
            fixed.entry(family).or_default().insert(p.hash.clone());
        }
    }
    for (key, n) in count {
        println!("CENSUS {key}: {n}");
    }
    println!("pixel programs that read a high half of a row that is its own row2: {}", fixed.values().map(BTreeSet::len).sum::<usize>());
    let mut by_size: Vec<_> = fixed.iter().map(|(name, set)| (set.len(), name)).collect();
    by_size.sort_unstable_by(|a, b| b.cmp(a));
    for (n, name) in by_size.iter().take(20) {
        println!("FIXED {n:5} {name}");
    }
}
