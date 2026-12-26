//! `VICTORY_SMEM_ROWS` (default on, `=0` off, keyed): dwords of a scalar load that no view can end
//! between share one range check.
//!
//! The console range-checks every dword of an `s_buffer_load_*` on its own, so the exact rule
//! (`load_bounds_emit.rs`) spends a compare and a select per dword past the first: 15 of each on an
//! `_x16`. But a view's length is a whole number of **granules**, and the container says which
//! (`NativeProgram::used`, by table slot):
//!
//! - a constant buffer: 16 bytes. HLSL lays a cbuffer out in 16-byte registers (every CBV of the live frame
//!   dumps w236-w242 is whole: 256, 480, 544 and 1392 bytes. They are *not* all multiples of 256);
//! - a structured buffer: its declared stride, since the view is made of a number of elements (live: 14144 / 136,
//!   998400 / 416, 42991392 / 48, 448000 / 32, 4096 / 64). A stride of one dword says nothing: a *raw* view
//!   is declared that way, and one of 260 bytes is live.
//!
//! So a dword is in range when the first dword of its granule is: it takes that dword's condition, and
//! only the first of each granule is compared. Where the load starts in its granule is known from a constant
//! offset, or from [`Phases`] for a computed one (an index scaled by the row or the stride; then modulo the
//! granule's power-of-two part, which a 32-bit wrap keeps).
//!
//! - **Exact** for a view that ends on a granule: every dword reads what the per-dword rule reads.
//! - For a view that does not (none seen; the host cuts a length only where the memory behind it ends) the
//!   rest of its last granule reads the bytes that are there, where the console reads zeros. A dword in range is
//!   never dropped, which `VICTORY_SMEM_WHOLE=1` does for a load across the end.
//! - Never an unmapped byte: the guard's reach bounds the whole access apart from these conditions.
//! - A view the container does not name, or names twice with different strides, an offset of unknown residue and a
//!   program without `VICTORY_VIEW_DIRECT` keep the per-dword rule.
//!
//! No branch per granule: one cost 7-9 % on the RTX 4090 (`225f7456`, `b2c93c42`), against 1-5 % won here.

use std::collections::HashMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Block, Inst, Reg, Value};
use victory_shader::resource::Address;
use victory_shader::{ResourceType, RootType};

use super::Emitter;
use super::memory_guard::DWORD;
use super::sampler_pick::literal_values;
use super::wide_loads::Row;

/// A constant buffer register: 16 bytes.
const ROW: u32 = 16;

/// `VICTORY_SMEM_ROWS=0`: the per-dword rule for every view.
pub(crate) fn on() -> bool {
    super::switch::default_on("VICTORY_SMEM_ROWS")
}

/// The granules a view's length is a whole number of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Granule {
    /// The structure stride, or [`ROW`].
    bytes: u32,
    /// The largest power of two in it: what an offset's residue survives a 32-bit wrap at.
    pow2: u32,
    /// A constant buffer: the view starts on a row as well.
    cbuffer: bool,
}

impl Granule {
    fn new(kind: ResourceType, bytes: u32) -> Granule {
        Granule { bytes, pow2: 1 << bytes.trailing_zeros(), cbuffer: kind == ResourceType::Cbv }
    }

    /// What the start of every element is a multiple of, as far as a wide load asks for it: 16 or 8 bytes.
    fn row_align(self) -> Option<u32> {
        match self.pow2 {
            _ if self.cbuffer => Some(ROW),
            _ if !super::wide_loads::structs() => None,
            ROW.. => Some(ROW),
            8 => Some(8),
            _ => None,
        }
    }

    /// Per dword of an `n`-dword load, the first dword of the load in the same granule. `residue`: the
    /// offset modulo `modulus`, one of the two sizes.
    fn leaders(modulus: u32, residue: u32, n: u8) -> Vec<u8> {
        let of = |k: u8| (residue + DWORD * u32::from(k)) / modulus;
        (0..n).map(|k| (0..k).find(|&j| of(j) == of(k)).unwrap_or(k)).collect()
    }
}

impl Emitter<'_> {
    /// The granule of the view in table slot `at`, by the container's list of the descriptors read.
    fn view_granule(&self, at: Address) -> Option<Granule> {
        let param = self.program.layout.get(at.param)?;
        if at.dynamic.is_some() || at.register.is_some() || param.root != RootType::Table {
            return None;
        }
        let here = self.program.used.iter().filter(|u| {
            u.root == RootType::Table && u.user_data == param.user_data && u.table_offset_dwords * DWORD == at.offset
        });
        let mut found = None;
        for u in here {
            let bytes = match u.kind {
                ResourceType::Cbv => ROW,
                ResourceType::Srv if u.dwords == 4 && u.stride.is_multiple_of(DWORD) && u.stride > DWORD => u.stride,
                _ => return None,
            };
            // Two declarations of one slot: both must say the same.
            let granule = Granule::new(u.kind, bytes);
            if found.is_some_and(|f| f != granule) {
                return None;
            }
            found = Some(granule);
        }
        found
    }

    /// For each dword of this `n`-dword table load, the dword whose range check decides it too: itself where
    /// nothing is known. `at`: the constant offset, if it is one.
    pub(super) fn smem_leaders(&mut self, inst: &Inst, table: Address, at: Option<u32>, n: u8) -> Vec<u8> {
        self.smem_shared(inst, table, at, n).unwrap_or_else(|| (0..n).collect())
    }

    fn smem_shared(&mut self, inst: &Inst, table: Address, at: Option<u32>, n: u8) -> Option<Vec<u8>> {
        // Without the reach in the bound a load past the length could touch an unmapped page.
        if n == 1 || !self.view_direct() || !self.offsets_unclamped() || !on() {
            return None;
        }
        let granule = self.view_granule(table)?;
        let (modulus, residue) = self.phase_in(inst, granule, at)?;
        Some(Granule::leaders(modulus, residue, n))
    }

    /// Where in its row this `n`-dword load of a constant buffer (`VICTORY_WIDE_STRUCTS`: or of a structured one)
    /// starts, when that is known and the load is worth widening (`wide_loads.rs`).
    pub(super) fn smem_row(&mut self, inst: &Inst, table: Address, at: Option<u32>, n: u8) -> Option<Row> {
        if n == 1 || !self.view_direct() || !self.offsets_unclamped() || !super::wide_loads::enabled() {
            return None;
        }
        let granule = self.view_granule(table)?;
        let align = granule.row_align()?;
        self.phase_in(inst, granule, at).map(|(_, residue)| Row { at: residue % align, align, indexed: false })
    }

    /// The same for a `buffer_load_dwordxN` at element `index` + `constant` of a structured buffer. The stride the
    /// index is multiplied by is the stamped one, so the whole address is rounded down, not the base alone.
    pub(super) fn struct_row(&self, table: Address, constant: u32, n: u8) -> Option<Row> {
        if n == 1 || !self.view_direct() || !self.offsets_unclamped() || !super::wide_loads::enabled() {
            return None;
        }
        let granule = self.view_granule(table).filter(|g| !g.cbuffer)?;
        let align = granule.row_align()?;
        Some(Row { at: (constant & !3) % align, align, indexed: true })
    }

    /// The load's offset modulo the granule, or its power of two: `(modulus, residue)`.
    fn phase_in(&mut self, inst: &Inst, granule: Granule, at: Option<u32>) -> Option<(u32, u32)> {
        if let Some(c) = at {
            return Some((granule.bytes, (c & !3) % granule.bytes));
        }
        let Fields::Smem { offset, soffset: Operand::Scalar { code: code @ ..106, .. }, .. } = &inst.fields else { return None };
        let value = inst.read(Reg::S(*code))?;
        let low = self.row_phases.get_or_insert_with(|| Phases::new(&self.ir.blocks)).of(&self.ir.blocks, value, granule.pow2)?;
        let residue = (*offset as u32).wrapping_add(low) % granule.pow2;
        // The hardware drops the low two bits of the sum.
        residue.is_multiple_of(DWORD).then_some((granule.pow2, residue))
    }
}

/// How many values one query looks at.
const BUDGET: u32 = 64;

/// Scalar values known modulo a power of two.
pub(crate) struct Phases {
    literals: HashMap<Value, u32>,
    /// Where each scalar instruction's result is made: `(block, instruction)`.
    defs: HashMap<Value, (usize, usize)>,
    phis: HashMap<Value, (usize, usize)>,
}

impl Phases {
    fn new(blocks: &[Block]) -> Phases {
        let (mut defs, mut phis) = (HashMap::new(), HashMap::new());
        for (i, block) in blocks.iter().enumerate() {
            defs.extend(block.insts.iter().enumerate().filter_map(|(j, inst)| match inst.fields {
                Fields::Sop { .. } => inst.writes.iter().find(|w| matches!(w.0, Reg::S(_))).map(|w| (w.1, (i, j))),
                _ => None,
            }));
            phis.extend(block.phis.iter().enumerate().map(|(j, p)| (p.value, (i, j))));
        }
        Phases { literals: literal_values(blocks), defs, phis }
    }

    /// `v % pow2`, when the program's scalar arithmetic fixes it.
    fn of(&self, blocks: &[Block], v: Value, pow2: u32) -> Option<u32> {
        self.low(blocks, v, pow2, &mut Vec::new(), &mut { BUDGET })
    }

    /// `assumed`: the loop joins being decided, with the residue their first argument gave.
    fn low(&self, blocks: &[Block], v: Value, pow2: u32, assumed: &mut Vec<(Value, u32)>, budget: &mut u32) -> Option<u32> {
        if let Some(&w) = self.literals.get(&v) {
            return Some(w % pow2);
        }
        if let Some(&(_, low)) = assumed.iter().find(|a| a.0 == v) {
            return Some(low);
        }
        *budget = budget.checked_sub(1)?;
        if let Some(&(i, j)) = self.phis.get(&v) {
            // The entry edge's residue, if every other edge keeps it (an induction over the loop's trips).
            let args = &blocks[i].phis[j].args;
            let first = self.low(blocks, *args.first()?, pow2, assumed, budget)?;
            assumed.push((v, first));
            let same = args.iter().skip(1).all(|&a| self.low(blocks, a, pow2, assumed, budget) == Some(first));
            assumed.pop();
            return same.then_some(first);
        }
        let &(i, j) = self.defs.get(&v)?;
        let inst = &blocks[i].insts[j];
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        let constant = |k: usize| match src.get(k) {
            Some(Operand::Literal(w)) => Some(*w),
            Some(Operand::Const(c)) => Some(super::operands::const_value(*c) as u32),
            Some(Operand::Scalar { code, .. }) => self.literals.get(&inst.read(Reg::S(*code))?).copied(),
            _ => None,
        };
        let mut low = |k: usize| match src.get(k) {
            Some(Operand::Scalar { code, .. }) => self.low(blocks, inst.read(Reg::S(*code))?, pow2, assumed, budget),
            _ => constant(k).map(|w| w % pow2),
        };
        let r = match inst.name() {
            "s_mov_b32" => low(0)?,
            "s_add_u32" | "s_add_i32" => low(0)?.wrapping_add(low(1)?),
            "s_sub_u32" | "s_sub_i32" => low(0)?.wrapping_sub(low(1)?),
            "s_lshl_b32" => match constant(1)? & 31 {
                k if (1 << k) >= pow2 => 0,
                k => low(0)? << k,
            },
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let k = u32::from(inst.name().as_bytes()[6] - b'0');
                (if (1 << k) >= pow2 { 0 } else { low(0)? << k }).wrapping_add(low(1)?)
            }
            "s_mul_i32" => match (0..2).any(|k| constant(k).is_some_and(|w| w.is_multiple_of(pow2))) {
                true => 0,
                false => low(0)?.wrapping_mul(low(1)?),
            },
            "s_and_b32" => match (0..2).any(|k| constant(k).is_some_and(|w| w.is_multiple_of(pow2))) {
                true => 0,
                false => low(0)? & low(1)?,
            },
            "s_or_b32" => low(0)? | low(1)?,
            // `s_addk_i32` reads the register it writes.
            "s_addk_i32" => {
                let own = inst.writes.iter().find(|w| w.1 == v)?.0;
                let before = inst.read(own)?;
                self.low(blocks, before, pow2, assumed, budget)?.wrapping_add(i32::from((*imm)? as i16) as u32)
            }
            _ => return None,
        };
        Some(r % pow2)
    }
}

#[cfg(test)]
#[path = "tests_smem_rows.rs"]
mod tests;
