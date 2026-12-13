//! `ARCHDIFF_VIEW_ACCESSES=1 ARCHDIFF_HASH=<hash,...>`: every table-slot view access of a program, with
//! the largest offset it can reach statically and whether the emitted check bounds it by the view's
//! stamped length, to set against the stamped lengths a run's `VICTORY_DUMP_VIEWS` prints.
//!
//! One line per `(table param, +offset)`: `ro`/`rw` = loads/stores seen, `max` = the largest constant
//! `inst_offset` of the accesses, `span` = the bytes one access moves, `need` = `max + span` when no
//! access adds a dynamic term (`offen` VGPR, `idxen` index, SGPR `soffset`; `dyn` otherwise: only the
//! view's stride or data bounds those), the length under which that access reads zero or is dropped.
//! Then the bound: `store: len (soffset out)` for a MUBUF store/atomic under `VICTORY_VIEW_DIRECT`
//! (stamped length vs `inst_offset + offen`, the guard's reach vs the whole address;
//! `VICTORY_SOFFSET_RANGE=0`: soffset counted against the length too), `load: len` for a MUBUF load
//! under `VICTORY_LOAD_BOUNDS`, `smem: whole` for `s_buffer_load_*` (`imm + soffset`, `VICTORY_SMEM_BOUNDS`).

use std::collections::BTreeMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::resource::{Address, Site, Source};

use super::archive;

#[derive(Default, Debug)]
struct Row {
    loads: usize,
    stores: usize,
    max_const: u32,
    dynamic: bool,
    span: u32,
    kinds: std::collections::BTreeSet<&'static str>,
}

fn bytes_of(name: &str) -> u32 {
    match name.rsplit('_').next().unwrap_or("") {
        "dwordx2" => 8,
        "dwordx3" => 12,
        "dwordx4" => 16,
        "dwordx8" => 32,
        "dwordx16" => 64,
        "ubyte" | "sbyte" | "byte" => 1,
        "ushort" | "sshort" | "short" => 2,
        _ => 4,
    }
}

/// `(param, byte offset, slot offset is dynamic)` of the table slot a descriptor loads from.
fn slot_of(source: &Source, scalar: &[(Site, Address)]) -> Option<(usize, u32, bool)> {
    source.leaves().into_iter().find_map(|leaf| match leaf {
        Source::Loaded { load, first } => scalar
            .iter()
            .find(|(at, _)| at == load)
            .map(|(_, a)| (a.param, a.offset.wrapping_add(u32::from(*first) * 4), a.dynamic.is_some())),
        _ => None,
    })
}

fn no_soffset(op: &Operand) -> bool {
    matches!(op, Operand::Scalar { code: 125, .. } | Operand::Const(128))
}

/// The report of one program, one line per table slot.
pub(super) fn report(program: &victory_shader::native::NativeProgram) -> Result<Vec<String>, String> {
    let (p, res) = crate::driver::tracked(program).map_err(|e| e.to_string())?;
    let mut rows: BTreeMap<(usize, u32, bool), Row> = BTreeMap::new();
    for d in &res.descriptors {
        let Some(slot) = slot_of(&d.source, &res.scalar) else { continue };
        let Some(inst) = p.blocks.get(d.site.0).and_then(|b| b.insts.get(d.site.1)) else { continue };
        let name = inst.name();
        let row = rows.entry(slot).or_default();
        row.span = row.span.max(bytes_of(name));
        let store = name.contains("store") || name.contains("atomic");
        let (reach, kind) = match &inst.fields {
            Fields::Buffer { offset, offen, idxen, soffset, .. } => {
                row.dynamic |= *offen || *idxen || !no_soffset(soffset);
                let kind = if store { "store: len (soffset out)" } else { "load: len (LOAD_BOUNDS)" };
                (u32::from(*offset), kind)
            }
            Fields::Smem { offset, soffset, .. } => {
                row.dynamic |= !no_soffset(soffset);
                (*offset as u32, "smem: whole (imm + soffset)")
            }
            _ => (0, "none"),
        };
        if store {
            row.stores += 1;
        } else {
            row.loads += 1;
        }
        row.max_const = row.max_const.max(reach);
        row.kinds.insert(kind);
    }
    Ok(rows
        .into_iter()
        .map(|((param, off, dynamic_slot), r)| {
            let need = if r.dynamic { "dyn".to_owned() } else { (r.max_const + r.span).to_string() };
            format!(
                "  table param {param} slot +{off:#x}{} ro {} rw {} max {:#x} span {} need {need}  {}",
                if dynamic_slot { " (dynamic slot)" } else { "" },
                r.loads,
                r.stores,
                r.max_const,
                r.span,
                r.kinds.iter().copied().collect::<Vec<_>>().join(", "),
            )
        })
        .collect())
}

#[test]
fn view_accesses() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_VIEW_ACCESSES")) else { return };
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_default();
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    victory_shader::emit::set_host_max_wave(32);
    for e in archive::compute(&data, &filter, limit) {
        println!("{} {}", e.hash, e.name);
        match report(&e.program) {
            Ok(lines) => lines.iter().for_each(|l| println!("{l}")),
            Err(why) => println!("  refused: {why}"),
        }
    }
}
