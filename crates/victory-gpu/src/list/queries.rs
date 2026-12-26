//! Query resolves and the 32/64-bit label writes.

use super::*;

fn query_shape(kind: u32) -> (Written, u64) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
pub(super) extern "win64" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_LABELS);
    if count == 0 {
        return;
    }
    let Some((_, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (_, bytes) = query_shape(kind);
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    let pieces = bytes / 8;
    let seq_base = crate::fence_serial::next_seq_range(u64::from(count) * pieces);
    if defer::take(this, || defer::Op::ResolveQueries { buffer, offset, seq_base, kind, count }) {
        return;
    }
    resolve_queries_at(this, kind, count, buffer, offset, seq_base);
}

pub(crate) fn resolve_queries_at(this: This, kind: u32, count: u32, buffer: This, offset: u64, seq_base: u64) {
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = query_shape(kind);
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    let pieces = bytes / 8;
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..pieces {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write_with_seq(this, at as u64, what, 8, seq_base + i * pieces + piece);
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
pub(super) extern "win64" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_LABELS);
    if address == 0 {
        return;
    }
    let seq = crate::fence_serial::next_seq();
    let v = u64::from(value);
    if defer::take(this, || defer::Op::Write { address, value: v, seq, kind: 0, bytes: 4 }) {
        return;
    }
    defer_write_with_seq(this, address, Written::Value(v), 4, seq);
    value_written(this, address, v);
}
pub(super) extern "win64" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_LABELS);
    if address == 0 {
        return;
    }
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let seq = crate::fence_serial::next_seq();
    let kind = match flags {
        GPU_TIMESTAMP => 1,
        SYSTEM_TIMESTAMP => 2,
        _ => 0,
    };
    if defer::take(this, || defer::Op::Write { address, value, seq, kind, bytes: 8 }) {
        return;
    }
    let what = match kind {
        1 => Written::GpuTimestamp,
        2 => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write_with_seq(this, address, what, 8, seq);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    let _ = (this, address, value);
}

pub(crate) fn defer_write_with_seq(this: This, address: u64, what: Written, bytes: usize, seq: u64) {
    if address == 0 {
        return;
    }
    crate::phys::vram_tiles_wait::record_list(this as usize, &[(address, bytes as u64)]);
    crate::phys::vram_tiles::written::note_range(address, bytes as u64);
    crate::gpu_writes::uses::wrote(this as usize, address, bytes as u64);
    if let Written::Value(v) = what
        && value_wait_diag::logging_events()
    {
        let at = vulkan(this).map_or(0, |l| l.stream().len());
        value_wait_diag::event(this, at, 'S', address, v);
        if !this.is_null() {
            // SAFETY: `this` is one of our lists.
            unsafe { (*this.cast::<List>()).has_diag_event.store(true, std::sync::atomic::Ordering::Release) };
        }
    }
    if crate::fence_serial::on() || crate::overlap::policy().hold_writes || value_wait_hold() {
        crate::fence_serial::hold_with_seq(this, address, what, bytes, seq);
        return;
    }
    if let Written::Value(v) = what {
        value_wait_diag::wrote(address, v);
    }
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}
