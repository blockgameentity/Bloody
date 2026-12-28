//! `VICTORY_SOFFSET_RANGE` (on by default, `=0` the old rule): a MUBUF access's `soffset` is part
//! of its address but not of its range check on RDNA2 (`victory_isa_ref::buffer`: the checked
//! offset is `inst_offset + vgpr_offset`). Before this, a store or load through a stamped table view
//! compared `soffset + inst_offset + vaddr + span` with the stamped length, so a title that keeps
//! the dynamic part of its address in `soffset` (`CS_MaterialTiles`: `buffer_store_dword v0, v0,
//! s[4:7], s9 offset:4`, `s9 = (bitA * 30 + bitB) * 16`) lost every access whose `soffset` the
//! stamped length did not reach, where the console stores (its check sees `offset:4` only).
//!
//! The memory-safety bound is unchanged: the whole address (`soffset` included) must stay inside
//! the guard range holding the view (`reach`). Only the stamped length stops counting `soffset`:
//! `offset + span <= min(want + soffset, reach)` is `rel + span <= want && offset + span <= reach`.

use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::Emitter;
use super::view_direct::View;

/// Whether `soffset` stays out of the stamped length's range check.
pub(crate) fn enabled() -> bool {
    FORCE.with(std::cell::Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_SOFFSET_RANGE").is_none_or(|v| v != "0"))
}

thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces the switch on this thread (`None`: the environment again). Tests.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|c| c.set(on));
}

/// `want + soffset` saturating at `u32::MAX`, the stamped length as seen from the full offset.
#[allow(dead_code)] pub(crate) fn widened(want: u32, soffset: u32) -> u32 {
    want.saturating_add(soffset)
}

impl Emitter<'_> {
    /// `view` with its bound as the console checks it: `len' = min(want + soffset, reach)` when an SGPR
    /// `soffset` is added (`VICTORY_SOFFSET_RANGE`), and for an access with no index (`idxen` off)
    /// through a structured view (stamped stride > a dword) only `reach`: the V# is `OOB_SELECT` 1 and
    /// checks the index alone (`VICTORY_BOUNDS_STRUCT_OFFEN`, as `load_bounds` does for loads).
    pub(crate) fn view_console_bound(&mut self, b: &mut Builder, view: View, soffset: Option<Id>, idxen: bool) -> View {
        let (bool_, u32_) = (self.types.bool_, self.types.u32_);
        let mut len = view.len;
        if let Some(soffset) = soffset.filter(|_| enabled()) {
            let sum = b.iadd(u32_, view.want, soffset);
            let wrapped = b.ult(bool_, sum, view.want);
            let max = b.constant_u32(u32::MAX);
            let widened = b.select(u32_, wrapped, max, sum);
            let shorter = b.ult(bool_, widened, view.reach);
            len = b.select(u32_, shorter, widened, view.reach);
        }
        if !idxen && super::load_bounds::structured_offen() {
            let dword = b.constant_u32(4);
            let structured = b.ugt(bool_, view.stamped, dword);
            len = b.select(u32_, structured, view.reach, len);
        }
        View { len, ..view }
    }
}

#[cfg(test)]
mod tests {
    use super::widened;
    use victory_isa_ref::buffer::{Access, Vsharp, in_range};

    /// Our check on a raw access (bytes `rel .. rel + 4`, `soffset` outside the check) against the oracle.
    fn ours(want: u32, reach: u32, soffset: u32, rel: u32) -> bool {
        let len = widened(want, soffset).min(reach);
        let offset = u64::from(soffset) + u64::from(rel);
        offset + 4 <= u64::from(len)
    }

    #[test]
    fn matches_the_console_range_check_where_memory_is_there() {
        let v = |n| Vsharp { base: 0, stride: 0, num_records: n, swizzle: false, add_tid: false, oob_select: 3 };
        let acc = |rel| Access { index: 0, offset: rel, lane: 0, dwords: 1, bytes: 0, whole: false };
        for want in [8u32, 16, 1920, 14400] {
            for soffset in [0u32, 16, 480, 1916, 14384, 15000] {
                for rel in [0u32, 4, 8, 12] {
                    let reach = 1 << 20;
                    let console = in_range(&v(want), &acc(rel)) & 1 != 0;
                    let device = ours(want, reach, soffset, rel);
                    // Inside the guard range, ours is exactly the console's answer.
                    if u64::from(soffset) + u64::from(rel) + 4 <= u64::from(reach) {
                        assert_eq!(device, console, "want {want} soffset {soffset} rel {rel}");
                    }
                    // Never past the range holding the view.
                    assert!(!device || u64::from(soffset) + u64::from(rel) + 4 <= u64::from(reach));
                }
            }
        }
    }

    #[test]
    fn the_material_tiles_store_passes_with_a_short_length() {
        // `s9` up to (31 * 30 + 29) * 16, `offset:4`, a length of 1920 bytes.
        let s9 = (31 * 30 + 29) * 16;
        assert!(ours(1920, 1 << 24, s9, 4));
        assert!(!{
            // The old rule: soffset counted against the length.
            let old = 1920u32;
            u64::from(s9) + 4 + 4 <= u64::from(old)
        });
    }
}
