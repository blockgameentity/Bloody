//! Glue for Blood `low_stamp::walk` (`VICTORY_BLOOD_LOW_STAMP=0` disables).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_blood::low_stamp::{
    LOW_FL_CONSTANTS, LOW_FL_CX16, LOW_FL_FREE, LOW_FL_PLACED, LOW_FL_RECORDING, LOW_FL_SWIZZLED,
    LOW_FL_UAV_TRACK, LowStampArgs,
};

use super::low::Rest;
use crate::resource::low_arena::Pieces;

/// Whether the Blood fused low-arena stamp walk is enabled (default on;
/// `VICTORY_BLOOD_LOW_STAMP=0` disables and restores the Rust loop).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_BLOOD_LOW_STAMP").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_cx16() -> bool {
    static HAS: AtomicU8 = AtomicU8::new(0);
    match HAS.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::is_x86_feature_detected!("cmpxchg16b");
            HAS.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn has_cx16() -> bool {
    false
}

/// Runs the fused Blood low-arena walk when applicable.
/// Returns `Some(Ok((rest, stamped, written, bytes)))` on completion, `Some(Err(()))` when the
/// table head does not prove a table (`NO_HEAD`), or `None` to fall back to the Rust loop.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_walk(
    table: u64,
    max_slots: usize,
    pieces: &Pieces,
    constants_on: bool,
    placed_on: bool,
    swizzled: bool,
    recording: bool,
    free: bool,
) -> Option<Result<(Rest, u32, u32, u32, u64), ()>> {
    if !enabled() || !table.is_multiple_of(8) || crate::resource::title_stamp::census::enabled() {
        return None;
    }
    let mut flags = 0u32;
    if constants_on { flags |= LOW_FL_CONSTANTS; }
    if placed_on { flags |= LOW_FL_PLACED; }
    if swizzled { flags |= LOW_FL_SWIZZLED; }
    if recording { flags |= LOW_FL_RECORDING; }
    if free { flags |= LOW_FL_FREE; }
    if has_cx16() { flags |= LOW_FL_CX16; }
    if crate::phys::vram_tiles_wait::ledger_on() || crate::phys::vram_tiles::written::tracking() {
        flags |= LOW_FL_UAV_TRACK;
    }

    let mut spans_lo = [0u64; 8];
    let mut spans_hi = [0u64; 8];
    let sl = pieces.len.min(8);
    for (i, &(lo, hi)) in pieces.spans[..sl].iter().enumerate() {
        spans_lo[i] = lo;
        spans_hi[i] = hi;
    }
    let mut tex_keys = [0u64; 16];
    let mut tex_vol = [0u32; 16];
    let mut run = |shape_tags_ptr, shape_is_buf_ptr, shape_lean_ptr| {
        let mut args = LowStampArgs {
            table_addr: table,
            max_slots: max_slots as u64,
            delta: pieces.delta,
            span_len: sl as u64,
            spans_lo,
            spans_hi,
            shape_tags_ptr,
            shape_is_buf_ptr,
            shape_lean_ptr,
            unindexed_ptr: super::super::stamp_memo::unindexed_bits_mut_ptr() as u64,
            written_gen_ptr: crate::hazard::written_gen_ptr() as u64,
            written_count_ptr: crate::hazard::written_count_ptr() as u64,
            tex_keys_ptr: tex_keys.as_mut_ptr() as u64,
            tex_vol_ptr: tex_vol.as_mut_ptr() as u64,
            cbv_stride: super::super::stamp_view::cbv_stride(),
            flags,
            ..Default::default()
        };
        // SAFETY: `table` covers `max_slots * 32` aligned descriptor bytes; `unindexed_ptr`,
        // `written_*_ptr`, `tex_*`, and (when non-null) `shape_*` arrays are live and aligned.
        let ok = if victory_blood::stamp_v4::low_walk_rec_eligible(&args)
            && super::super::stamp_memo::blood::v4::enabled()
        {
            unsafe { victory_blood::stamp_v4::low_walk_rec(&mut args) }
        } else if victory_blood::stamp_v3::low_walk_rec_eligible(&args)
            && super::super::stamp_memo::blood::v3::enabled()
        {
            unsafe { victory_blood::stamp_v3::low_walk_rec(&mut args) }
        } else {
            unsafe { victory_blood::low_stamp::walk(&mut args) }
        };
        (ok, args)
    };
    let (ok, args) = super::super::stamp_cbv_placed::with_low_table(|t, b, l| run(t as u64, b as u64, l as u64))
        .unwrap_or_else(|| run(0, 0, 0));
    if !ok {
        return Some(Err(()));
    }
    if args.refused_unsealed != 0 {
        super::super::stamp::REFUSED_UNSEALED.fetch_add(args.refused_unsealed, Relaxed);
    }
    if args.tex_keys_len != 0 {
        let n = (args.tex_keys_len as usize).min(16);
        let mut pairs = [(0usize, false); 32];
        let mut out_len = 0usize;
        for i in 0..n {
            let addr = tex_keys[i];
            let meta = tex_vol[i];
            let volatile = (meta & 1) != 0;
            pairs[out_len] = (addr as usize, volatile);
            out_len += 1;
            if (meta & 2) != 0 && crate::hazard::maybe_written(addr) {
                let id = meta >> 2;
                if let Some(key) = super::super::stamp_cbv_placed::with_desc(id, |desc| {
                    crate::hazard::placed_owner(addr, desc)
                }) && key != addr as usize
                {
                    pairs[out_len] = (key, volatile);
                    out_len += 1;
                }
            }
        }
        super::super::table_shared::note_texture_keys(&pairs[..out_len]);
    }
    if args.wrote_events != 0 {
        crate::counters::memory::wrote_stamp_many(args.wrote_at, args.wrote_events, args.wrote_bytes);
    }
    let rest = Rest::from_raw(
        args.done,
        args.first as usize,
        args.end as usize,
        args.len as usize,
        args.zeros,
        args.foreign != 0,
    );
    Some(Ok((rest, args.stamped, args.written, args.left, args.bytes)))
}
