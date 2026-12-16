//! The VB/CBV input preview a frame dump carries, split from `frame_dump` to
//! keep that module under the line cap.
//!
//! `VICTORY_FRAME_DUMP` records, for up to 160 `DrawIndexed` calls, what the
//! title's buffers held at submission (its vertex, its indices, its first
//! constant buffer, and the root arguments in force). A draw that paints
//! nothing over black is usually a draw reading the wrong bytes, and this is
//! where that shows.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{FrameState, PassRecord, PipelineMeta, Slot4Value, dump_path, state};

static LAST_R0: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_draw_inputs(this: crate::object::This, indices: u32, first: u32, base: i32, list_stride: Option<u32>) {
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
        .push(format!(" list_stride={list_stride:?}{}", roots_summary(this)));
}

/// The root arguments in force at record time: per root its first descriptor's
/// eight words, then each of the next seven 32-byte slots as `tag:texslot`.
pub(crate) fn roots_summary(this: crate::object::This) -> String {
    let mut out = String::new();
    for (slot, at) in crate::list::roots::parameters_in(this, false) {
        if at < 0x10000 {
            continue;
        }
        if slot == 0 {
            LAST_R0.store(at, Ordering::Relaxed);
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

/// `count` words at title address `addr`, when all of them are readable.
pub(super) fn read_words(addr: u64, count: usize) -> Option<Vec<u32>> {
    read_u32s_checked(addr, count)
}

fn read_u32s_checked(addr: u64, count: usize) -> Option<Vec<u32>> {
    if addr < 0x10000 {
        return None;
    }
    let end = crate::resource::readable_end(addr)?;
    let bytes = (count as u64).checked_mul(4)?;
    if addr.checked_add(bytes)? > end {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: `addr..addr+bytes` is within `readable_end(addr)`.
        out.push(unsafe { ((addr + (i as u64) * 4) as *const u32).read_unaligned() });
    }
    Some(out)
}

/// Dumps key `r0` descriptor table slots (`+544, +768, +1600, +1760, +2752,
/// +2848, +5216`) and follows `r0[+2752] -> material_buf[rc4[1]] -> heap[idx*32]`
/// for the first `PS_DeferredTextured` draw in the frame.
pub(super) fn audit_material_chain(
    passes: &[PassRecord],
    slot4: &rustc_hash::FxHashMap<u64, Slot4Value>,
    root_tables: &rustc_hash::FxHashMap<u64, [u64; 3]>,
    pipes: &HashMap<u64, PipelineMeta>,
) -> String {
    let mut out = format!("[GBUFFER AUDIT] heap={:#x}\n", crate::list::heap_roots::start_addr());
    let dump_slot = |out: &mut String, label: &str, base: u64, off: u64| {
        if let Some(w) = read_u32s_checked(base + off, 8) {
            let gpu = u64::from(w[4]) | (u64::from(w[5]) << 32);
            let v = crate::descriptor::view(base + off);
            out.push_str(&format!(
                "  {label}+{off:<4}: tag={:#010x} sz={:#x} gpu={gpu:#x} w6={:#x} mark={:#010x} view={v:?}\n",
                w[0], w[3], w[6], w[7]
            ));
        } else {
            out.push_str(&format!("  {label}+{off:<4}: UNREADABLE\n"));
        }
    };
    // 1. Audit first PS_DeferredTextured (02d5be9a2b352def or any PS_DeferredTextured with rc4[1] != 0)
    let mut gbuf_sample = None;
    let mut tl_sample = None;
    let mut fog_sample = None;
    let mut post_sample = None;
    let mut light_sample = None;
    for pass in passes {
        for d in &pass.draws {
            let Some(meta) = pipes.get(&d.key.pipeline_raw) else { continue };
            let Some(off) = d.param_offset else { continue };
            if gbuf_sample.is_none()
                && (meta.label.contains("02d5be9a2b352def") || meta.label.contains("9e93b8cb9fa4a3a8"))
                && let Some(&r012) = root_tables.get(&off)
            {
                let rc4 = slot4.get(&off).copied();
                gbuf_sample = Some((meta.label.clone(), off, r012, rc4));
            }
            if tl_sample.is_none()
                && meta.label.contains("TL_PS_PBR_MATERIAL_STANDARD")
                && let Some(&r012) = root_tables.get(&off)
            {
                let rc4 = slot4.get(&off).copied();
                tl_sample = Some((meta.label.clone(), off, r012, rc4));
            }
            if fog_sample.is_none()
                && meta.label.contains("PS_CompositeIndirectDrawBlend")
                && let Some(&r012) = root_tables.get(&off)
            {
                fog_sample = Some((meta.label.clone(), off, r012));
            }
            if post_sample.is_none()
                && (meta.label.contains("PS_CompositeNoise") || meta.label.contains("PS_CompositeNMBNoise"))
                && let Some(&r012) = root_tables.get(&off)
            {
                post_sample = Some((meta.label.clone(), off, r012));
            }
            if light_sample.is_none()
                && (meta.label.contains("PSPointLight") || meta.label.contains("PSSpotLight"))
                && let Some(&r012) = root_tables.get(&off)
            {
                light_sample = Some((meta.label.clone(), off, r012));
            }
        }
    }
    if let Some((lbl, off, r012, rc4)) = gbuf_sample {
        out.push_str(&format!("  GBUF draw: {lbl} param=+{off} rc4={rc4:?} r0={:#x} r1={:#x} r2={:#x}\n", r012[0], r012[1], r012[2]));
        if r012[0] >= 0x10000 {
            for o in [0u64, 1600, 1760, 2688, 2720, 2752, 2784, 2816, 2848, 5216] {
                dump_slot(&mut out, "gbuf.r0", r012[0], o);
            }
            // Scan all slots 0..200 in gbuf.r0 for large buffers (>= 1 MiB)
            out.push_str("  gbuf.r0 large buffers (sz >= 0x100000):\n");
            for i in 0..200u64 {
                let o = i * 32;
                if let Some(w) = read_u32s_checked(r012[0] + o, 8)
                    && w[0] == 0x4549_5676
                    && w[3] >= 0x10_0000
                {
                    let gpu = u64::from(w[4]) | (u64::from(w[5]) << 32);
                    out.push_str(&format!("    slot {i:<3} (+{o:<4}): sz={:#x} gpu={gpu:#x} w6={:#x}\n", w[3], w[6]));
                }
            }
            // Follow r0+2752 if it has a host buffer
            if let Some(Slot4Value::Constants([_, mat_off])) = rc4
                && mat_off != 0
            {
                let view = crate::descriptor::view(r012[0] + 2752);
                let host_base = match view {
                    Some(crate::descriptor::View::Placed(_, _, d)) => {
                        Some(u64::from(d[10]) | (u64::from(d[11]) << 32))
                    }
                    Some(crate::descriptor::View::Shader(res, _)) => {
                        crate::resource::buffer_bytes(res as crate::object::This).map(|(p, _)| p as u64)
                    }
                    Some(crate::descriptor::View::Constant(buf, _)) => Some(buf),
                    _ => None,
                };
                if let Some(base) = host_base {
                    let mat_addr = base.wrapping_add(u64::from(mat_off));
                    if let Some(mw) = read_u32s_checked(mat_addr, 8) {
                        out.push_str(&format!("  mat@{mat_addr:#x}: [{:x} {:x} {:x} {:x} {:x} {:x} {:x} {:x}]\n",
                            mw[0], mw[1], mw[2], mw[3], mw[4], mw[5], mw[6], mw[7]));
                        let heap = crate::list::heap_roots::start_addr();
                        if heap >= 0x10000 {
                            for &idx in mw.iter().filter(|&&v| v != 0 && v < 1_245_184).take(4) {
                                let slot_addr = heap + u64::from(idx) * 32;
                                if let Some(hw) = read_u32s_checked(slot_addr, 8) {
                                    let v = crate::descriptor::view(slot_addr);
                                    out.push_str(&format!(
                                        "    heap[{idx}]@{slot_addr:#x}: tag={:#010x} w6(slot)={:#x} mark={:#010x} view={v:?}\n",
                                        hw[0], hw[6], hw[7]
                                    ));
                                }
                            }
                        }
                    } else {
                        out.push_str(&format!("  mat@{mat_addr:#x}: UNREADABLE (base={base:#x})\n"));
                    }
                }
            }
        }
    }
    if let Some((lbl, off, r012, rc4)) = tl_sample {
        out.push_str(&format!("  TL draw: {lbl} param=+{off} rc4={rc4:?} r0={:#x} r1={:#x} r2={:#x}\n", r012[0], r012[1], r012[2]));
        // Every view slot the TL program reads, with its stamped length (see `views`).
        out.push_str(&super::views::describe(&lbl, r012));
        if r012[0] >= 0x10000 {
            for o in [0u64, 128, 672, 768, 1728, 1952, 2336, 3008, 3968, 4000, 4032, 4224, 4288, 4672, 5696] {
                dump_slot(&mut out, "tl.r0", r012[0], o);
            }
            if let Some(crate::descriptor::View::Constant(host, _)) = crate::descriptor::view(r012[0] + 5696)
                && let Some(w) = read_u32s_checked(host, 8)
            {
                out.push_str(&format!(
                    "    tl.r0+5696@{host:#x}: u32=[{:#x} {:#x} {} {} {} {} {} {}] f32=[{:.6}, {:.6}]\n",
                    w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
                    f32::from_bits(w[0]), f32::from_bits(w[1]),
                ));
            }
            if let Some(crate::descriptor::View::Placed(_, _, d)) = crate::descriptor::view(r012[0] + 672) {
                let host = u64::from(d[10]) | (u64::from(d[11]) << 32);
                if let Some(w) = read_u32s_checked(host, 4) {
                    out.push_str(&format!(
                        "    tl.r0+672@{host:#x}: f32=[{:.6}, {:.6}, {:.6}, {:.6}] hex=[{:08x} {:08x} {:08x} {:08x}]\n",
                        f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]), f32::from_bits(w[3]),
                        w[0], w[1], w[2], w[3],
                    ));
                }
            } else if let Some(crate::descriptor::View::Shader(res, _)) = crate::descriptor::view(r012[0] + 672)
                && let Some((p, _)) = crate::resource::buffer_bytes(res as crate::object::This)
                && let Some(w) = read_u32s_checked(p as u64, 4)
            {
                let host = p as u64;
                out.push_str(&format!(
                    "    tl.r0+672@{host:#x}: f32=[{:.6}, {:.6}, {:.6}, {:.6}] hex=[{:08x} {:08x} {:08x} {:08x}]\n",
                    f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]), f32::from_bits(w[3]),
                    w[0], w[1], w[2], w[3],
                ));
            }
        }
        if r012[1] >= 0x10000 {
            for o in [0u64, 32, 64, 96, 128, 192, 224, 256] {
                dump_slot(&mut out, "tl.r1", r012[1], o);
            }
        }
    }
    if let Some((lbl, off, r012)) = fog_sample {
        out.push_str(&format!("  FOG draw: {lbl} param=+{off} r0={:#x} r1={:#x} r2={:#x}\n", r012[0], r012[1], r012[2]));
        if r012[1] >= 0x10000 {
            for o in [0u64, 32, 64, 96, 128, 160, 192] {
                dump_slot(&mut out, "fog.r1", r012[1], o);
            }
        }
    }
    if let Some((lbl, off, r012)) = post_sample {
        out.push_str(&format!("  POST draw: {lbl} param=+{off} r0={:#x} r1={:#x} r2={:#x}\n", r012[0], r012[1], r012[2]));
        if r012[0] >= 0x10000 {
            // Compare the composite's scalar input with the separate r1 image.
            dump_slot(&mut out, "post.r0", r012[0], 128);
            let slot = crate::descriptor::view(r012[0].wrapping_add(128));
            if let (Some(host), Some(16..)) = super::views::host_and_full(slot)
                && let Some(w) = read_u32s_checked(host, 4)
            {
                out.push_str(&format!(
                    "    post.r0+128@{host:#x}: f32=[{:.6e}, {:.6e}, {:.6e}, {:.6e}]\n",
                    f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]), f32::from_bits(w[3]),
                ));
            }
        }
        if r012[1] >= 0x10000 {
            for o in [0u64, 128, 256, 448, 608, 672, 896, 928, 1024, 1152, 1184, 1216, 1344] {
                dump_slot(&mut out, "post.r1", r012[1], o);
            }
        }
    }
    if let Some((lbl, off, r012)) = light_sample {
        out.push_str(&format!("  LIGHT draw: {lbl} param=+{off} r0={:#x} r1={:#x} r2={:#x}\n", r012[0], r012[1], r012[2]));
        if r012[1] >= 0x10000 {
            for o in [0u64, 32, 64, 96, 128, 160, 192, 224, 256] {
                dump_slot(&mut out, "light.r1", r012[1], o);
            }
        }
    }
    out
}

