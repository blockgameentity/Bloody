//! Where a packed FP16 (`pack2`) vertex or mesh output's second row is.
//!
//! An export dword of such an output holds two 16-bit values: the channels of the entry's row A,
//! two per dword, then from the next whole dword those of a second 16-bit row B. We transport the
//! low halves in the `Location` of row A and the high halves in that of row B, which is what a
//! pixel program reads them from (`PsInput::row2`). No output entry names B: it is the next 16-bit
//! row of the `PSV0` output signature that none names. Results:
//! `docs/status/pack2-row2-2026-12-22.md`.
//!
//! `VICTORY_PACK2_CHANNELS` (on): the high halves go to a private `Location` of row A instead, as the
//! hardware has them: `exp param` dword k is what `attr.k` reads, either half. No row B, `PSV0` or
//! layout is then involved, and both stages derive the `Location` from row A's number alone.

use crate::io::Io;
use crate::native::{HwStage, NativeProgram, StageIo, VsOutput};
use crate::psv::{Psv, PsvComponent};

/// `PSVShaderKind` the console's containers give a mesh program, beside DirectXShaderCompiler's 7.
const PSV_CONSOLE_MESH: u8 = 13;

/// `VICTORY_PACK2_PSV_ROW` (on unless `0`, keyed): the second row comes from `PSV0`; `0`: `row + 1`.
fn enabled() -> bool {
    std::env::var_os("VICTORY_PACK2_PSV_ROW").is_none_or(|v| v != "0")
}

/// Bit of a row number that names the high halves of the `pack2` row below it (rows end at 21).
pub const HIGH_ROW: u8 = 0x80;

/// The `Location` of the high halves of row `r`, all below the parameters' 8: rows of the archive's
/// 0..=17 are coloured so that no program's `pack2` rows share one (census `pack2_reads`).
const HIGH_LOCATION: [u8; 18] = [2, 0, 0, 2, 5, 1, 1, 4, 3, 3, 6, 2, 2, 6, 4, 3, 4, 1];

/// The `Location` a [`HIGH_ROW`] row takes.
pub fn high_location(row: u8) -> u32 {
    u32::from(HIGH_LOCATION[usize::from(row & !HIGH_ROW)])
}

/// `VICTORY_PACK2_CHANNELS` (on unless `0`, keyed): the row the high halves of the `pack2` row
/// `row` are transported as; `None`: the switch is off, or the table has no such row.
pub fn high_row(row: u8) -> Option<u8> {
    let on = std::env::var_os("VICTORY_PACK2_CHANNELS").is_none_or(|v| v != "0");
    (on && usize::from(row) < HIGH_LOCATION.len()).then_some(HIGH_ROW | row)
}

/// `(row, second row)` of every `pack2` per-vertex output, in row order, each second row claimed
/// once. `None`: the signature has no row left for this output, so it is row A alone and nothing
/// else may be written for it. Per-primitive outputs (`param` bit 7) index another signature and
/// are left out (the title has none).
pub fn second_rows(psv: &Psv, outputs: &[VsOutput]) -> Vec<(u8, Option<u8>)> {
    let named = |r: u8| outputs.iter().any(|o| o.param & 0x80 == 0 && o.row == r);
    let half = |r: u8| {
        psv.outputs_at(u32::from(r))
            .any(|e| matches!(e.component, PsvComponent::F16 | PsvComponent::U16 | PsvComponent::I16))
    };
    let mut rows: Vec<u8> = outputs.iter().filter(|o| o.pack2 && o.param & 0x80 == 0).map(|o| o.row).collect();
    rows.sort_unstable();
    rows.dedup();
    let mut claimed: Vec<u8> = Vec::new();
    rows.into_iter()
        .map(|row| {
            let found = (u16::from(row) + 1..=255).map(|r| r as u8).find(|&r| half(r) && !named(r) && !claimed.contains(&r));
            claimed.extend(found);
            (row, found)
        })
        .collect()
}

/// [`second_rows`] of `program` under the container's `PSV0` part, when the switch is on and the
/// part describes the program; empty otherwise (every output then keeps `row + 1`).
pub fn program_second_rows(program: &NativeProgram, psv: Option<&Psv>) -> Vec<(u8, Option<u8>)> {
    let outputs: &[VsOutput] = match &program.io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return Vec::new(),
    };
    match psv {
        Some(p) if enabled() && (p.is_stage(program.stage) || program.stage == HwStage::Ms && p.stage == PSV_CONSOLE_MESH) => {
            second_rows(p, outputs)
        }
        _ => Vec::new(),
    }
}

impl Io {
    /// Sets what [`program_second_rows`] found.
    pub fn set_pack2_rows(&mut self, rows: Vec<(u8, Option<u8>)>) {
        self.pack2_rows = rows;
    }

    /// The row the high halves of the `pack2` output at `row` go to; `None`: they have no row.
    pub fn pack2_second_row(&self, row: u8) -> Option<u8> {
        if let Some(high) = high_row(row) {
            return Some(high);
        }
        match self.pack2_rows.iter().find(|&&(at, _)| at == row) {
            Some(&(_, second)) => second,
            None => row.checked_add(1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::Usage;
    use crate::psv::{PsvElement, PsvInterp};

    fn element(row: u8, component: PsvComponent) -> PsvElement {
        PsvElement {
            name: "TEXCOORD".into(),
            semantic_index: u32::from(row),
            rows: 1,
            start_row: row,
            cols: 4,
            start_col: 0,
            allocated: true,
            semantic_kind: 0,
            component,
            interp: PsvInterp::Linear,
            dynamic_mask: 0,
            stream: 0,
        }
    }

    fn psv(half: &[u8], full: &[u8]) -> Psv {
        let outputs = half.iter().map(|&r| element(r, PsvComponent::F16)).chain(full.iter().map(|&r| element(r, PsvComponent::F32)));
        Psv { stage: 1, outputs: outputs.collect(), ..Psv::default() }
    }

    fn out(row: u8, pack2: bool) -> VsOutput {
        VsOutput { usage: Usage::Generic, row, param: row, fp16: pack2, pack2 }
    }

    #[test]
    fn the_second_row_is_the_next_unnamed_half_row() {
        // Rows 9 (pack2), 10 (F32, named), 11 (F16): the title's skinned ped.
        assert_eq!(second_rows(&psv(&[9, 11], &[10]), &[out(9, true), out(10, false)]), [(9, Some(11))]);
        assert_eq!(second_rows(&psv(&[2, 3], &[]), &[out(2, true)]), [(2, Some(3))]);
    }

    #[test]
    fn two_outputs_claim_two_rows() {
        assert_eq!(
            second_rows(&psv(&[1, 2, 3, 4], &[]), &[out(2, true), out(1, true)]),
            [(1, Some(3)), (2, Some(4))]
        );
    }

    #[test]
    fn no_row_left() {
        // ptfx: every later half row is named.
        assert_eq!(second_rows(&psv(&[8, 9], &[10]), &[out(8, true), out(9, false), out(10, false)]), [(8, None)]);
        // A per-primitive entry of the same row number names another signature's row.
        let primitive = VsOutput { param: 0x80, ..out(2, false) };
        assert_eq!(second_rows(&psv(&[1, 2], &[]), &[out(1, true), primitive]), [(1, Some(2))]);
    }
}
