//! `VICTORY_TABLE_REACH=1` (off, keyed): the descriptor-table check of `resolve_table_bounds_root` and
//! `resolve_table_view_root` is one compare against the table's reach, not a guard scan per resolve.
//!
//! Both helpers first ask the guard "do the 28 bytes of the slot at `table + off` lie in one range"
//! (`ptr_check_admits`: the hot pair, then the binary search, every call). The table is a root
//! parameter, so its base is one value per dispatch; the range holding it ends at one place. The call
//! site asks `ptr_check_root_reach(slot)` (operands: constants, so `gvn` numbers every site of a slot as
//! one call and `VICTORY_RESOLVE_LICM` can hoist it) and passes the answer in; the helper then checks
//! `off + 28 <= reach`, one add and one compare. `821d3abe93c582a1` has 64 resolve sites on a few table
//! slots: 64 scans become one per slot.
//!
//! Same table, same snapshot, same range as the scan: an access that starts at the table's base range
//! and ends inside it is exactly an access the scan admits. The two differ only for a slot that starts
//! in the base's range and ends in another one past a gap (the scan admits it, this refuses it: reads
//! zero), the difference `view_direct.rs` documents for every view. Nothing is trusted from the title or
//! the stamp: the view's own address is still bounded by `ptr_check_reach` inside the helper.
//! `VICTORY_TABLE_REACH` unset or `0`: the scan, as before.
//!
//! Why the stamped view itself is not trusted (the idea this replaced): a stamped slot has no free
//! word (`+0` tag, `+4`/`+8` record, `+12` length, `+16` address, `+24` stride/texture, `+28` seal), a
//! restamp stores length and address as two separate compare-and-swaps a running draw can read between,
//! a record the title just made has the tag with the previous occupant's `+12..+24`, and an import
//! retired since the stamp is only reopened at the next publish. The guard table is the one place that
//! knows what is live at the moment the shader runs.

use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::Emitter;

/// Bytes of a stamped slot a resolve reads: tag (+0), byte length (+12), address (+16..+24), stride (+24..+28).
pub(super) const SLOT_READ_BYTES: u64 = 28;

thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces the switch on this thread (`None`: the environment again). Tests.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|c| c.set(on));
}

/// Whether the switch is on (`VICTORY_TABLE_REACH=0` disables).
pub(crate) fn enabled() -> bool {
    FORCE.with(std::cell::Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_TABLE_REACH").is_none_or(|v| v != "0"))
}

impl Emitter<'_> {
    /// Whether a by-slot resolve takes the table's reach as an operand.
    pub(super) fn table_reach_on(&self) -> bool {
        enabled()
            && self.ptr_check.is_some()
            && self.parameters.is_some()
            && !self.sparse_direct()
            && !std::env::var("VICTORY_PTR_FORM").is_ok_and(|v| v == "stub")
    }

    /// `off + 28 <= reach`, in 64 bits (a wrapping `off` cannot pass).
    pub(super) fn table_slot_fits(&mut self, b: &mut Builder, table_off: Id, reach: Id) -> Id {
        let (bool_, u64_) = (self.types.bool_, b.int(64, false));
        let off = b.uconvert(u64_, table_off);
        let span = b.constant_u64(SLOT_READ_BYTES);
        let end = b.iadd(u64_, off, span);
        let reach = b.uconvert(u64_, reach);
        b.ule(bool_, end, reach)
    }
}
