//! `depth_mode_census <shaders.rpf> [-v] [--translate]`: the pixel programs of the archive by their
//! `DB_SHADER_CONTROL` depth statement: `Z_EXPORT_ENABLE` (bit 0), `CONSERVATIVE_Z_EXPORT` (bits 13-14: 0 any,
//! 1 less than source Z, 2 greater than source Z, 3 reserved) and `Z_ORDER` (bits 4-5). Static, CPU only.
//! `-v` lists every depth-writing program; `--translate` translates the ones that state less/greater and
//! counts the `DepthLess`/`DepthGreater` execution modes of the module (`VICTORY_HOST_MAX_WAVE=32` as NVIDIA).
use rayon::prelude::*;
use std::collections::BTreeMap;
use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;

/// `OpExecutionMode` (16) operands' mode words of a module.
fn exec_modes(spirv: &[u8]) -> Vec<u32> {
    let w: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut out) = (5, Vec::new());
    while at < w.len() {
        let (op, len) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        if op == 16 {
            out.push(w[at + 2]);
        }
        at += len.max(1);
    }
    out
}

fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let rest: Vec<String> = args.collect();
    let (verbose, translate) = (rest.iter().any(|a| a == "-v"), rest.iter().any(|a| a == "--translate"));
    let rows: Vec<(String, u32, Option<String>)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let c = Container::parse(&bytes).ok()?;
            let dxil = c.part(FourCC::DXIL)?;
            let progs = native_programs(dxil.data).ok()?;
            let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
            Some(
                progs
                    .iter()
                    .filter(|p| p.stage == HwStage::Ps)
                    .filter_map(|p| {
                        let StageIo::Ps { db_shader_control, .. } = &p.io else { return None };
                        let stated = victory_shader::depth_mode::mode(*db_shader_control).is_some();
                        let note = (translate && stated).then(|| {
                            match victory_shader::emit::with_program(&hash, || victory_spirv_emit::driver::translate_program(p)) {
                                Ok(t) => format!("modes={:?}", exec_modes(&t.spirv)),
                                Err(e) => format!("refused: {e}"),
                            }
                        });
                        Some((hash.clone(), *db_shader_control, note))
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .flatten()
        .collect();
    let mut tally: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let (mut pixel, mut depth) = (0usize, 0usize);
    // Conservative bits set while Z export is off: the field is only meaningful with Z_EXPORT_ENABLE.
    let mut stray = 0usize;
    for (hash, db, note) in &rows {
        pixel += 1;
        let (cons, order) = (victory_shader::depth_mode::conservative_z_export(*db), (db >> 4) & 3);
        if db & 1 == 0 {
            stray += usize::from(cons != 0);
            continue;
        }
        depth += 1;
        *tally.entry((cons, order)).or_default() += 1;
        if verbose || note.is_some() {
            println!("{hash}|cons={cons}|z_order={order}|db={db:#x}|{}", note.as_deref().unwrap_or(""));
        }
    }
    println!("pixel programs {pixel}, Z_EXPORT_ENABLE {depth}, conservative bits set without Z export {stray}");
    for ((cons, order), n) in &tally {
        let name = ["any", "less", "greater", "reserved"][*cons as usize];
        let zo = ["LATE_Z", "EARLY_Z_THEN_LATE_Z", "RE_Z", "EARLY_Z_THEN_RE_Z"][*order as usize];
        println!("CONSERVATIVE_Z_EXPORT={cons} ({name}) Z_ORDER={order} ({zo}): {n}");
    }
}
