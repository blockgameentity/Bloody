//! Structure views to slot values (`docs/rt-plan.md` step 4, section 2.4).
//!
//! A program reads a top level through a shader view of dimension 11
//! (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`): no resource,
//! the top level's title address in description words 4 and 5 (vodka's
//! `descriptor::structure_address`). Under `VICTORY_HOST_RT=1` the stamped
//! slot of such a view holds the address of that title address's *cell*
//! (`dxr_record::cells`), which the queue points at the host top level built
//! there, or 0 for none: the translated walk takes 0 as a miss, so a view seen
//! before its build costs a shadowless frame, never a query on a null
//! structure. Without the switch the slot is stamped as before (the same 0: a
//! view with no resource has no buffer).

use crate::descriptor::View;

/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`.
pub const DIMENSION: u32 = 11;

/// The title address of the top level a view names, if it is a structure
/// view (0 is no structure).
pub(crate) fn title_address(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(d)) if d[1] == DIMENSION => {
            Some(u64::from(d[4]) | u64::from(d[5]) << 32).filter(|&a| a != 0)
        }
        _ => None,
    }
}

/// What a structure view's slot holds: `Some(cell address or 0)` for a
/// structure view under `VICTORY_HOST_RT=1`, `None` for any other view (or
/// without the switch), which the stamp handles as it always did.
pub(crate) fn slot_value(view: &View) -> Option<u64> {
    if !crate::dxr_host::enabled() {
        return None;
    }
    let title = title_address(view)?;
    crate::dxr_host::count(crate::dxr_host::C::ViewsStamped, 1);
    Some(crate::dxr_record::submit::cell_address(title))
}

/// What the slot of a structure view holds at +12: the mark that tells a cut
/// walk (`rt_sites::cut`) that +16 is a cell's address. With no cell the size
/// stays, so the walk reads nothing.
pub(crate) fn slot_size(cell: u64, size: u32) -> u32 {
    if cell != 0 { victory_shader::rt_sites::cut::STRUCTURE_MARK } else { size }
}

#[cfg(test)]
#[path = "dxr_view_tests.rs"]
mod tests;
