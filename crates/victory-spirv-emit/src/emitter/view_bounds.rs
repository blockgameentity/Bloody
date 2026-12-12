//! `VICTORY_VIEW_BOUNDED_LOADS=1` (off by default): a load through a descriptor-table view
//! reads zero past the view's byte length, as the console's buffer range check does
//! (`num_records`).
//!
//! Stores and atomics through a table view already resolve to address 0 when
//! `offset + width > byte_len` (the length `victory-gpu` stamps at `+12` of the slot, 0 =
//! unknown: no check; `resolve_table_address` with `allow_raw_fallback = false`). Loads took
//! the view's base unchecked, so a read past a view that ends inside an import got the
//! neighbouring bytes instead of the console's zero. With the switch on, a table load resolves
//! through `resolve_table_bounded`: the same helper body with the length test applied to the
//! load's `access_end`, and the raw fallback kept for a slot without the view tag (a root
//! buffer, not a view). The check is whole-access: a `dwordx4` whose last dword passes the end
//! reads four zeros (the console checks per dword; such a straddle is rare and is counted by
//! `archdiff`'s capture listing before anyone relies on it).
//!
//! Each bounded load calls the helper (no per-block cache: the end differs per access). Off,
//! no instruction changes.

use victory_shader::ir::Inst;
use victory_shader::resource::Address;
use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::Emitter;
use crate::Error;

/// Whether the switch is on. Keyed in both shader caches (`victory-shaders`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_VIEW_BOUNDED_LOADS").is_some_and(|v| v == "1")
}

impl Emitter<'_> {
    /// `offset + span`, or 0 when it wraps (the helper refuses an end of 0).
    pub(crate) fn access_end(&self, b: &mut Builder, offset: Id, span: Id) -> Id {
        let end = b.iadd(self.types.u32_, offset, span);
        let wrapped = b.ult(self.types.bool_, end, offset);
        let zero32 = b.constant_u32(0);
        b.select(self.types.u32_, wrapped, zero32, end)
    }

    /// The device address a load of the bytes up to `access_end` reads through the table view
    /// at `table_addr`: 0 past the stamped length (or for a null table root), the table's own
    /// address for a slot that is not a view.
    pub(crate) fn resolve_table_bounded(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        access_end: Id,
    ) -> Result<Id, Error> {
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let fallback = b.constant_bool(true);
        let u64_ = b.int(64, false);
        let fn_id = *self.helpers.resolve_bounded.get_or_insert_with(|| b.id());
        Ok(b.call(u64_, fn_id, &[table_u64, table_off, fallback, access_end]))
    }
}
