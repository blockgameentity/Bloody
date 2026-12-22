//! The command lists' method tables under `VICTORY_FREE_HOOKS` (`crate::free_hooks`): *counted*
//! (the original method, plus a per-thread call count) before the window and *free* (the count, and
//! nothing else) in it. Without the switch neither is used.
//!
//! A list takes its table when it is made and at each Reset, so a list open while the window begins
//! keeps the one it opened with. What the title reads back or waits for stays the original method in
//! both: queries, Close, Reset, `ResolveQueryData`, the bottom-of-pipe writes, the value waits and the
//! upload memory.

use super::{Barrier, CopyLocation, IndexView, Rect, This, VertexView, state};
use crate::free_hooks::{Kind, flush_counts, mode, note};
use crate::object::Table;

/// One method slot (older lists' layout) and its three versions.
pub(super) struct Hook {
    pub(super) slot: usize,
    #[cfg_attr(not(test), allow(dead_code, reason = "the table test reads it"))]
    pub(super) original: *const (),
    pub(super) counted: *const (),
    pub(super) free: *const (),
}

macro_rules! hooks {
    ($( [$($slot:literal),+] $name:ident $kind:ident $orig:path : fn($($a:ident: $t:ty),*) $(-> $r:ty = $zero:expr)?; )*) => {
        mod counted {
            use super::*;
            $(
                pub(super) extern "win64" fn $name($($a: $t),*) $(-> $r)? {
                    note(Kind::$kind);
                    $orig($($a),*)
                }
            )*
        }
        mod free {
            use super::*;
            $(
                pub(super) extern "win64" fn $name($($a: $t),*) $(-> $r)? {
                    $(let _ = $a;)*
                    note(Kind::$kind);
                    $($zero)?
                }
            )*
        }
        const RECORDING: &[Hook] = &[$($(
            Hook { slot: $slot, original: $orig as *const (), counted: counted::$name as *const (), free: free::$name as *const () },
        )+)*];
    };
}

hooks! {
    [12] draw Draw state::draw: fn(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32);
    [13] draw_indexed Draw state::draw_indexed: fn(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    [14] dispatch Dispatch state::dispatch: fn(this: This, x: u32, y: u32, z: u32);
    [15] copy_buffer_region Copy crate::list::copy_buffer_region: fn(this: This, dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    [16] copy_texture_region Copy crate::list::copy_texture_region: fn(this: This, dst: *const CopyLocation, x: u32, y: u32, z: u32, src: *const CopyLocation, source_box: *const [u32; 6]);
    [17] copy_resource Copy crate::list::copy_resource: fn(this: This, dst: This, src: This);
    [19] resolve Copy crate::list::resolve: fn(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    [20] topology State state::topology: fn(this: This, topology: u32);
    [21] viewports State state::viewports: fn(this: This, count: u32, views: *const [f32; 6]);
    [22] scissors State state::scissors: fn(this: This, count: u32, rects: *const [i32; 4]);
    [23] blend_factor State state::blend_factor: fn(this: This, factor: *const [f32; 4]);
    [24] stencil_ref State state::stencil_ref: fn(this: This, reference: u32);
    [25] set_pipeline Pipeline crate::list::set_pipeline: fn(this: This, pipeline: This);
    [26] barrier Barrier crate::list::barrier: fn(this: This, count: u32, barriers: *const Barrier) -> u32 = 0;
    [32] heaps State state::heaps: fn(this: This, count: u32, heaps: *const This);
    [33] compute_root_signature State state::compute_root_signature: fn(this: This, signature: This);
    [34] graphics_root_signature State state::graphics_root_signature: fn(this: This, signature: This);
    [35] root_table_c State state::root_table_c: fn(this: This, slot: u32, handle: u64);
    [36] root_table State state::root_table: fn(this: This, slot: u32, handle: u64);
    [37] compute_constant State state::compute_constant: fn(this: This, slot: u32, value: u32, offset: u32);
    [38] graphics_constant State state::graphics_constant: fn(this: This, slot: u32, value: u32, offset: u32);
    [39] compute_constants State state::compute_constants: fn(this: This, slot: u32, count: u32, values: *const u32, offset: u32);
    [40] graphics_constants State state::graphics_constants: fn(this: This, slot: u32, count: u32, values: *const u32, offset: u32);
    [41] root_cbv_c State state::root_cbv_c: fn(this: This, slot: u32, address: u64);
    [42] root_cbv State state::root_cbv: fn(this: This, slot: u32, address: u64);
    [43] root_srv_c State state::root_srv_c: fn(this: This, slot: u32, address: u64);
    [44] root_srv State state::root_srv: fn(this: This, slot: u32, address: u64);
    [45] root_uav_c State state::root_uav_c: fn(this: This, slot: u32, address: u64);
    [46] root_uav State state::root_uav: fn(this: This, slot: u32, address: u64);
    [47] index_buffer State state::index_buffer: fn(this: This, view: *const IndexView);
    [48] vertex_buffers State state::vertex_buffers: fn(this: This, start: u32, count: u32, views: *const VertexView);
    [50] targets State state::targets: fn(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64);
    [51] clear_dsv Copy crate::list::clear_dsv: fn(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32, rects: *const Rect);
    [52] clear_rtv Copy crate::list::clear_rtv: fn(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect);
    [59] execute_indirect Indirect crate::list::execute_indirect: fn(this: This, signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    [60] copy_memory Copy crate::list::copy_memory: fn(this: This, dst: u64, src: u64, len: u64, flags: u32);
    [78] dispatch_x Dispatch crate::list::dispatch_x: fn(this: This, x: u32, y: u32, z: u32, flags: u32);
    [83] copy_texture_region_x Copy crate::list::copy_texture_region_x: fn(this: This, dst: *const CopyLocation, x: u32, y: u32, z: u32, src: *const CopyLocation, source_box: *const [u32; 6], flags: u32);
    [84] copy_resource_x Copy crate::list::copy_resource_x: fn(this: This, dst: This, src: This, flags: u32);
    [98] dispatch_mesh_x Dispatch state::dispatch_mesh_x: fn(this: This, x: u32, flags: u64, indirect: u64, payload: u64);
    [127] dispatch_mesh Draw state::dispatch_mesh: fn(this: This, x: u32, y: u32, z: u32);
    [129, 130] sync Barrier crate::list::sync: fn(this: This, flags: u32, control: u32, address: u64, size: u64);
    [142] sample_mask_x State crate::list::sample_mask_x: fn(this: This, mask: u64);
    [146] barrier_groups Barrier crate::list::barrier_groups: fn(this: This, count: u32, groups: *const u8);
}

/// `Close` stays the original in both, and hands this thread's counts over.
extern "win64" fn close(this: This) -> crate::object::HRESULT {
    note(Kind::Lists);
    flush_counts();
    super::close(this)
}

/// Slots of the older layout end here: a larger slot is one only newer lists have, and is not shifted.
const OLD_SLOTS: usize = 140;

/// Where `slot` of the older layout is in a table of this age; `None` when it has no such method.
pub(super) const fn place(slot: usize, newer: bool) -> Option<usize> {
    if slot >= OLD_SLOTS {
        if newer { Some(slot) } else { None }
    } else if newer {
        Some(super::newer_slot(slot))
    } else {
        Some(slot)
    }
}

const fn table(newer: bool, free: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < RECORDING.len() {
        let hook = &RECORDING[i];
        if let Some(at) = place(hook.slot, newer) {
            f[at] = if free { hook.free } else { hook.counted };
        }
        i += 1;
    }
    if let Some(at) = place(9, newer) {
        f[at] = close as *const ();
    }
    f
}

static COUNTED: Table<160> = Table(table(false, false));
static COUNTED_NEWER: Table<160> = Table(table(true, false));
static FREE: Table<160> = Table(table(false, true));
static FREE_NEWER: Table<160> = Table(table(true, true));

/// The table a list made or Reset now takes; `None` without the switch (the original one).
pub(super) fn table_for(newer: bool) -> Option<&'static Table<160>> {
    match mode() {
        crate::free_hooks::OFF => None,
        crate::free_hooks::WAITING => Some(if newer { &COUNTED_NEWER } else { &COUNTED }),
        _ => Some(if newer { &FREE_NEWER } else { &FREE }),
    }
}

#[cfg(test)]
#[path = "free_hooks_tests.rs"]
mod tests;
