//! `VICTORY_UNTAGGED`: what a table-loaded buffer descriptor reads when its slot carries no
//! `VIEW` tag (`vVIE`, `0x4549_5676`).
//!
//! `descriptor::record` (victory-gpu) writes `[tag, i, generation]` into a slot when the title
//! creates a view through the D3D12 API, and the stamper adds the device address, byte length and
//! stride. The title never writes a hardware V# into a table slot, so an untagged slot is one
//! nobody made: zero (never written, or freed), stale title data, or a root parameter whose
//! "table" is really a plain buffer (the tag check was added for those, `8316ce62`).
//!
//! - `table` (default, the old behaviour): the table's own address is the buffer base. Right for
//!   a direct buffer misread as a table; for an unwritten slot the shader reads the neighbouring
//!   descriptor words as data (wild matrices, wrong light counts).
//! - `zero`: no base. The shader reads the console's answer for an unbound buffer (0) and a
//!   store is discarded.
//! - `vsharp`: the slot is a GFX10 V# the title wrote itself: base = `w0 | (w1 & 0xffff) << 32`,
//!   stride = `w1 >> 16 & 0x3fff`, `num_records` = `w2` (0 = no base, as on the console). A
//!   zero slot reads 0. Stores stay discarded (only loads take the raw base).

use std::cell::Cell;

use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::Emitter;
use super::memory_guard::DWORD;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Table,
    Zero,
    Vsharp,
}

thread_local! {
    static FORCE: Cell<Option<Mode>> = const { Cell::new(None) };
}

/// Tests set the mode without touching the process environment.
#[cfg(test)]
pub(crate) fn force(mode: Option<Mode>) {
    FORCE.with(|f| f.set(mode));
}

/// `VICTORY_UNTAGGED=zero|vsharp`; anything else is the table fallback.
pub(crate) fn mode() -> Mode {
    FORCE.with(Cell::get).unwrap_or_else(|| match std::env::var("VICTORY_UNTAGGED").as_deref() {
        Ok("zero") => Mode::Zero,
        Ok("vsharp") => Mode::Vsharp,
        _ => Mode::Table,
    })
}

impl Emitter<'_> {
    /// The buffer base for an untagged slot (`base`: the table as a `PhysicalStorageBuffer`
    /// array pointer, the slot at byte `table_off`). `table_u64` is the old fallback.
    pub(super) fn untagged_base(&mut self, b: &mut Builder, base: Id, table_off: Id, table_u64: Id) -> Id {
        let zero64 = b.constant_u64(0);
        match mode() {
            Mode::Table => table_u64,
            Mode::Zero => zero64,
            Mode::Vsharp => {
                let (u32_, u64_) = (self.types.u32_, b.int(64, false));
                let w = |e: &mut Self, b: &mut Builder, at: u32| {
                    let off = b.constant_u32(at);
                    let at = b.iadd(u32_, table_off, off);
                    let ptr = e.dword_pointer(b, base, at, 0);
                    b.load_aligned(u32_, ptr, DWORD)
                };
                let (w0, w1, w2) = (w(self, b, 0), w(self, b, 4), w(self, b, 8));
                let mask = b.constant_u32(0xffff);
                let hi = b.bitwise_and(u32_, w1, mask);
                let (lo64, hi64) = (b.uconvert(u64_, w0), b.uconvert(u64_, hi));
                let shift = b.constant_u64(32);
                let hi64 = b.shift_left(u64_, hi64, shift);
                let addr = b.bitwise_or(u64_, lo64, hi64);
                let zero32 = b.constant_u32(0);
                let has = b.inotequal(self.types.bool_, w2, zero32);
                b.select(u64_, has, addr, zero64)
            }
        }
    }

    /// The element stride of an untagged slot: `default` unless `vsharp` reads one from word 1.
    pub(super) fn untagged_stride(&mut self, b: &mut Builder, base: Id, table_off: Id, default: Id) -> Id {
        if mode() != Mode::Vsharp {
            return default;
        }
        let u32_ = self.types.u32_;
        let four = b.constant_u32(4);
        let at = b.iadd(u32_, table_off, four);
        let ptr = self.dword_pointer(b, base, at, 0);
        let w1 = b.load_aligned(u32_, ptr, DWORD);
        let sixteen = b.constant_u32(16);
        let field = b.shift_right_logical(u32_, w1, sixteen);
        let mask = b.constant_u32(0x3fff);
        let stride = b.bitwise_and(u32_, field, mask);
        let zero = b.constant_u32(0);
        let has = b.inotequal(self.types.bool_, stride, zero);
        b.select(u32_, has, stride, default)
    }
}
