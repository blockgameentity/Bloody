//! The VB/CBV input preview a frame dump carries, split from `frame_dump` to
//! keep that module under the line cap.
//!
//! `VICTORY_FRAME_DUMP` records, for up to 160 `DrawIndexed` calls, what the
//! title's buffers held at submission (its vertex, its indices, its first
//! constant buffer, and the root arguments in force). A draw that paints
//! nothing over black is usually a draw reading the wrong bytes, and this is
//! where that shows.

use super::{FrameState, dump_path, state};

pub(crate) fn record_draw_inputs(indices: u32, first: u32, base: i32, list_stride: Option<u32>) {
    if dump_path().is_none() {
        return;
    }
    let mut st = state().lock();
    let key = (indices, first, base);
    if st.queued_draw_inputs.len() >= 160
        || st.draw_inputs.contains_key(&key)
        || st.queued_draw_inputs.iter().any(|(k, _)| *k == key)
    {
        return;
    }
    st.queued_draw_inputs
        .push((key, Some(crate::list::views::live_draw_bind())));
    st.queued_roots
        .push(format!(" list_stride={list_stride:?}{}", roots_summary()));
}

/// The root arguments in force at record time: per root its first descriptor's
/// eight words, then each of the next seven 32-byte slots as `tag:texslot`.
pub(crate) fn roots_summary() -> String {
    let mut out = String::new();
    for (slot, at) in crate::list::roots::parameters(false) {
        if at < 0x10000 {
            continue;
        }
        let rd = |off: u64| -> u32 {
            // SAFETY: a root argument addresses title memory that holds at
            // least a few descriptors; only a dump reads it.
            unsafe { ((at + off) as *const u32).read_unaligned() }
        };
        let w: Vec<String> = (0..112u64).map(|i| format!("{:x}", rd(i * 4))).collect();
        out.push_str(&format!(" r{slot}@{at:#x}=[{}]", w.join(" ")));
    }
    out
}

/// Reads the queued previews now that the title has submitted their draws.
pub(crate) fn capture_draw_inputs(st: &mut FrameState) {
    let queued = std::mem::take(&mut st.queued_draw_inputs);
    let roots = std::mem::take(&mut st.queued_roots);
    for ((key, bind), roots) in queued.into_iter().zip(roots) {
        let mut summary = preview_draw_inputs(key.0, key.1, key.2, bind);
        summary.push_str(&roots);
        st.draw_inputs.insert(key, summary);
    }
}

pub(crate) fn preview_draw_inputs(count: u32, first: u32, base: i32, bind: Option<(u64, u64, u32)>) -> String {
    let (vb, ib, stride) = bind.unwrap_or((0, 0, 0));
    let root0 = crate::list::roots::parameters(false)
        .into_iter()
        .find(|(s, _)| *s == 0)
        .map(|(_, a)| a)
        .unwrap_or(0);
    let cb_host = match crate::descriptor::view(root0) {
        Some(crate::descriptor::View::Constant(buf, _)) => buf,
        _ => 0,
    };
    let idx0 = if ib >= 0x10000 {
        // SAFETY: `ib` is the title's bound index buffer memory.
        unsafe { *((ib + u64::from(first) * 2) as *const u16) }
    } else {
        0
    };
    let v_idx = (i64::from(base) + i64::from(idx0)).max(0) as u64;
    let stride_u64 = u64::from(stride.max(16));
    let v_words = if vb >= 0x10000 {
        // SAFETY: `vb` is the title's bound vertex buffer memory.
        unsafe { std::slice::from_raw_parts((vb + v_idx * stride_u64) as *const u32, 4) }
    } else {
        &[0, 0, 0, 0]
    };
    let batch = (v_words[1] & 0xff) as u64;
    // The vertices the draw's indices span (16-bit indices, as `idx0`): a
    // draw whose glyphs are missing shows which part of the buffer it reads.
    let span = if ib >= 0x10000 && count > 0 {
        // SAFETY: the title's bound index buffer holds `first + count` indices.
        let indices = unsafe {
            std::slice::from_raw_parts((ib + u64::from(first) * 2) as *const u16, count as usize)
        };
        let (lo, hi) = indices
            .iter()
            .fold((u16::MAX, 0), |(lo, hi), &i| (lo.min(i), hi.max(i)));
        format!(" verts={lo}..={hi}")
    } else {
        String::new()
    };
    let mut summary = format!(
        "vb={vb:#x} ib={ib:#x} stride={stride} idx0={idx0}{span} v0=[{:08x} {:08x} ({:.1},{:.1})]",
        v_words[0],
        v_words[1],
        f32::from_bits(v_words[2]),
        f32::from_bits(v_words[3]),
    );
    if ib >= 0x10000 && vb >= 0x10000 && (count == 774 || count == 870) && stride == 24 {
        // Every index triple of a rect-list draw with its vertices
        // (x y z color u v), to `rects-<count>.txt` beside the dump.
        let mut text = String::new();
        // SAFETY: the title's bound index buffer holds `first + count` indices.
        let all = unsafe {
            std::slice::from_raw_parts((ib + u64::from(first) * 2) as *const u16, count as usize)
        };
        for tri in all.chunks(3) {
            for &i in tri {
                let at = vb + (i64::from(base) + i64::from(i)).max(0) as u64 * 24;
                // SAFETY: a probe read of the bound vertex buffer.
                let w: [u32; 6] = std::array::from_fn(|k| unsafe {
                    ((at + k as u64 * 4) as *const u32).read_unaligned()
                });
                text.push_str(&format!(
                    "{i}:({:.1},{:.1},{:.1}) {:08x} uv({:.4},{:.4})  ",
                    f32::from_bits(w[0]),
                    f32::from_bits(w[1]),
                    f32::from_bits(w[2]),
                    w[3],
                    f32::from_bits(w[4]),
                    f32::from_bits(w[5])
                ));
            }
            text.push('\n');
        }
        if let Some(dir) = dump_path().and_then(|p| p.parent()) {
            let _ = std::fs::write(dir.join(format!("rects-{count}.txt")), text);
        }
    }
    if ib >= 0x10000 && vb >= 0x10000 && count >= 6 && stride >= 8 {
        // SAFETY: the title's bound index and vertex buffers; a probe read.
        let idx =
            unsafe { std::slice::from_raw_parts((ib + u64::from(first) * 2) as *const u16, 9) };
        summary.push_str(&format!(" idx={idx:?} verts:"));
        for &i in &idx[..6] {
            let at = vb + (i64::from(base) + i64::from(i)).max(0) as u64 * u64::from(stride);
            let w: Vec<String> = (0..(stride / 4).min(6) as u64)
                // SAFETY: as above.
                .map(|k| {
                    format!("{:08x}", unsafe {
                        ((at + k * 4) as *const u32).read_unaligned()
                    })
                })
                .collect();
            summary.push_str(&format!(" [{}]", w.join(" ")));
        }
    }
    summary.push_str(&super::quads::cells(vb, ib, first, count, base, stride));
    if cb_host >= 0x10000 {
        let mut cb = [0.0f32; 16];
        // SAFETY: `cb_host` is the title's bound constant buffer memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (cb_host + batch * 64) as *const f32,
                cb.as_mut_ptr(),
                16,
            );
        }
        summary.push_str(&format!(
            " cb[b={batch} add=({:.2},{:.2},{:.2},{:.2}) mul=({:.2},{:.2},{:.2},{:.2}) tx={:.3} ty={:.3}]",
            cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7], cb[11], cb[15],
        ));
    }
    summary
}

