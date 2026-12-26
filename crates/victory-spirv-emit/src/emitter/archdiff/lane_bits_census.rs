//! Which archive programs `lane_bits.rs` changes: every program with a planned site is translated
//! with `VICTORY_MASK_LANE_BITS=0` and without, at host wave 32, and the new module validated.
//!
//! `[LANE_BITS_OUT=<tsv>] cargo nextest run -p victory-spirv-emit --lib lane_bits_census
//! --run-ignored all --no-capture` (`RAYON_NUM_THREADS` cores). The list has `hash stage sites
//! halves verdict name`: `same` (nothing reads the bit), `CHANGED`, `INVALID`, `error`.

use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::{NativeProgram, native_programs};
use victory_shader::{Container, FourCC, structure};

use super::archive;
use crate::emitter::{lane_bits, literal_mask};

/// Planned sites and half writes of EXEC.
fn sites(program: &NativeProgram) -> Option<(usize, usize)> {
    let p = victory_shader::spill::build(program).ok()?;
    let st = structure::structure(&p).ok()?;
    Some(lane_bits::LaneBits::plan(&p, &st, &literal_mask::constant_words(&p)).census())
}

fn module(program: &NativeProgram) -> Result<Vec<u8>, String> {
    victory_shader::emit::with_host_max_wave(32, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_program(program)))
            .map_err(|_| "panic".to_owned())?
            .map(|t| t.spirv)
            .map_err(|e| e.to_string())
    })
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn lane_bits_census() {
    let Some(data) = archive::open() else { return };
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let mut found: Vec<(String, String, NativeProgram, usize, usize)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let Some(bytes) = r.unpack() else { return Vec::new() };
            let Ok(container) = Container::parse(&bytes) else { return Vec::new() };
            let Some(dxil) = container.part(FourCC::DXIL) else { return Vec::new() };
            let hash = archive::hash16(&bytes);
            native_programs(dxil.data)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|p| {
                    let (n, halves) = sites(&p)?;
                    (n + halves > 0).then(|| (hash.clone(), r.name.unwrap_or("?").to_owned(), p, n, halves))
                })
                .collect()
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found.dedup_by(|a, b| a.0 == b.0 && a.2.stage == b.2.stage);
    found.sort_by_key(|f| std::cmp::Reverse(f.2.code.len()));
    println!("{} records, {} programs with a site", records.len(), found.len());
    let run = || found.par_iter().with_max_len(1).map(|f| module(&f.2)).collect::<Vec<_>>();
    // SAFETY: the pool is idle between the passes, and the test is alone in its process.
    unsafe { std::env::set_var("VICTORY_MASK_LANE_BITS", "0") };
    let old = run();
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_MASK_LANE_BITS") };
    let new = run();
    let mut out = std::env::var("LANE_BITS_OUT").ok().and_then(|f| std::fs::File::create(f).ok());
    let mut tally: BTreeMap<String, usize> = BTreeMap::new();
    for ((f, old), new) in found.iter().zip(&old).zip(&new) {
        let verdict = match (old, new) {
            (Ok(a), Ok(b)) if a == b => "same".to_owned(),
            (_, Ok(b)) => match crate::validate::validate(b).reason() {
                None if old.is_ok() => "CHANGED".to_owned(),
                None => "NEW".to_owned(),
                Some(_) => "INVALID".to_owned(),
            },
            (Ok(_), Err(_)) => "LOST".to_owned(),
            (Err(_), Err(_)) => "error".to_owned(),
        };
        *tally.entry(format!("{:?} {verdict}", f.2.stage)).or_default() += 1;
        if let Some(out) = &mut out {
            let _ = writeln!(out, "{}\t{:?}\t{}\t{}\t{verdict}\t{}", f.0, f.2.stage, f.3, f.4, f.1);
        }
    }
    println!("{tally:#?}");
    assert!(!tally.keys().any(|k| k.contains("INVALID") || k.contains("LOST")));
}
