//! `VICTORY_WIDE_LOADS` (default on, `=0` = `Aligned 4` everywhere; keyed): 16 bytes in one machine instruction where the
//! address is known to be on a 16-byte boundary.
//!
//! NVIDIA's compiler splits a vector load that claims less than its own size into one 32-bit load a component
//! (hand-made modules, 2026-12-25: two `uvec4` reads are eight `LDG` at `Aligned 4`, two `LDG.128` at `Aligned 16`). Every
//! load of the big kernels was such a piece. Two kinds of address are on the boundary by construction:
//!
//! - a **descriptor record**: descriptors are 32 bytes, in a heap or table of them;
//! - a **constant buffer's rows**: D3D12 places a constant buffer on 256 bytes (the views of the live dumps
//!   w243-w251 that are not structured: all on 16), and the container names the slots that hold one
//!   (`smem_rows.rs`, which also knows where in its row a load starts).
//!
//! `VICTORY_WIDE_STRUCTS=1` (off, keyed; `=1` only) adds a third:
//!
//! - an **element of a structured buffer** whose declared stride is a multiple of 16, or of 8 (then in pairs of dwords): a
//!   view starts at `FirstElement * stride` of its resource. In seven live dumps (w242-w301) every such view was on 16
//!   bytes. Programs read these as constants (`s_buffer_load_*`) and by index (`buffer_load_dwordxN idxen`).
//!
//! The claim is made true, not trusted: the address is rounded down first, so one that breaks the rule reads the
//! wrong words and does not fault. A record at such an address was never stamped. Rounding down stays inside the 4 KiB
//! page, and so inside the range the guard admitted.

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::memory_guard::DWORD;
use super::view_direct::SlotRecord;

pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_WIDE_LOADS")
}

/// `VICTORY_WIDE_STRUCTS=1`: the elements of structured buffers too.
pub(crate) fn structs() -> bool {
    std::env::var_os("VICTORY_WIDE_STRUCTS").is_some_and(|v| v == "1")
}

/// Where a load starts in the rows its buffer is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    /// The offset modulo `align`.
    pub at: u32,
    /// 16, or 8: what the buffer's start is on.
    pub align: u32,
    /// The offset holds an index times a stride read at run time: `at` is the container's word for it, so the whole
    /// address is rounded down.
    pub indexed: bool,
}

/// Whether a constant buffer's base is rounded down: always, but for `archdiff`, whose fake buffers all start at the
/// stamp's magic (`0x..5676`) and never on a row. A unit test of the rows turns it on.
#[cfg(not(test))]
fn floors_bases() -> bool {
    true
}

#[cfg(test)]
thread_local! {
    static FLOORS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn force_floor() {
    FLOORS.with(|f| f.set(true));
}

#[cfg(test)]
fn floors_bases() -> bool {
    FLOORS.with(std::cell::Cell::get)
}

impl Emitter<'_> {
    /// `n` components of `elem` at `address`, which is on `n * 4` bytes.
    fn load_wide(&mut self, b: &mut Builder, elem: Id, address: Id, n: u32) -> Id {
        let ty = if n == 1 { elem } else { b.vector(elem, n) };
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, ty);
        let ptr = self.direct_ptr(b, ptr_ty, address);
        b.load_aligned(ty, ptr, n * DWORD)
    }

    /// `address` rounded down to 16 bytes.
    fn row_floor(&mut self, b: &mut Builder, address: Id) -> Id {
        self.floor_to(b, address, 16)
    }

    fn floor_to(&mut self, b: &mut Builder, address: Id, align: u32) -> Id {
        let u64_ = b.int(64, false);
        let mask = b.constant_u64(!u64::from(align - 1));
        b.bitwise_and(u64_, address, mask)
    }

    /// Loads both 16-byte halves of a descriptor slot from 16-byte aligned address `at`.
    fn load_slot_halves(&mut self, b: &mut Builder, at: Id) -> SlotRecord {
        let (u32_, u64_) = (self.types.u32_, b.int(64, false));
        let sixteen = b.constant_u64(16);
        let upper = b.iadd(u64_, at, sixteen);
        let [first, second] = [at, upper].map(|addr| self.load_wide(b, u32_, addr, 4));
        let [tag, byte_len] = [0, 3].map(|k| b.composite_extract(u32_, first, k));
        let [lo, hi, stride] = [0, 1, 2].map(|k| b.composite_extract(u32_, second, k));
        SlotRecord { tag, byte_len, lo, hi, stride }
    }

    /// The record at `table_u64 + table_off`, in two loads of 16 bytes.
    pub(super) fn slot_halves(&mut self, b: &mut Builder, table_u64: Id, table_off: Id) -> SlotRecord {
        let u64_ = b.int(64, false);
        let off = b.uconvert(u64_, table_off);
        let at = b.iadd(u64_, table_u64, off);
        let at = self.row_floor(b, at);
        self.load_slot_halves(b, at)
    }

    /// The record at `table_u64 + table_off` when `ok`, else from the zero page at `zeros`
    /// (both 16-byte aligned), in two loads of 16 bytes without branching on `ok`.
    pub(super) fn slot_halves_redirect(
        &mut self,
        b: &mut Builder,
        table_u64: Id,
        table_off: Id,
        ok: Id,
        zeros: Id,
    ) -> SlotRecord {
        let u64_ = b.int(64, false);
        let off = b.uconvert(u64_, table_off);
        let at = b.iadd(u64_, table_u64, off);
        let at = self.row_floor(b, at);
        let at = b.select(u64_, ok, at, zeros);
        self.load_slot_halves(b, at)
    }

    /// `n` dwords at `base + offset`, which starts at `row` of a buffer of such rows: one value of up to four, or
    /// `v4i32` chunks, as `load_chunks` answers.
    pub(super) fn load_rows(&mut self, b: &mut Builder, base: Id, offset: Id, row: Row, n: u8) -> Vec<Id> {
        let (i32_, u32_, u64_) = (self.types.i32_, self.types.u32_, b.int(64, false));
        let Row { at: row, align, indexed } = row;
        // Dwords of a row, and the load's first one in its row.
        let (per, first, n) = (align / DWORD, row / DWORD, u32::from(n));
        let base = if floors_bases() && !indexed { self.floor_to(b, base, align) } else { base };
        // The load's own first byte; the rows follow from it by constants.
        let at = match b.int32_value(offset) {
            Some(c) => {
                let c = b.constant_u64(u64::from((c & !3) - row));
                b.iadd(u64_, base, c)
            }
            None => {
                let row = b.constant_u32(row);
                let start = b.isub(u32_, offset, row);
                let start = b.uconvert(u64_, start);
                b.iadd(u64_, base, start)
            }
        };
        let at = if floors_bases() && indexed { self.floor_to(b, at, align) } else { at };
        let mut words = Vec::new();
        let mut whole = Vec::new();
        for r in 0..(first + n).div_ceil(per) {
            // The words of this row that are asked for.
            let (from, to) = (first.max(per * r) - per * r, (first + n).min(per * r + per) - per * r);
            let (from, count) = match (from, to - from) {
                (_, 1) => (from, 1),
                (0 | 2, 2) => (from, 2),
                _ => (0, per),
            };
            let step = b.constant_u64(u64::from(align * r + DWORD * from));
            let address = b.iadd(u64_, at, step);
            let value = self.load_wide(b, i32_, address, count);
            whole.push(value);
            for k in first.max(per * r)..(first + n).min(per * r + per) {
                words.push(if count == 1 { value } else { b.composite_extract(i32_, value, k - per * r - from) });
            }
        }
        if first == 0 && per == 4 && n.is_multiple_of(4) {
            return whole;
        }
        words
            .chunks(4)
            .map(|w| {
                if let [one] = w {
                    return *one;
                }
                let ty = b.vector(i32_, w.len() as u32);
                b.composite_construct(ty, w)
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "tests_wide_structs.rs"]
mod tests;
