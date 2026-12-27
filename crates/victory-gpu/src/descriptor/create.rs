//! The title's descriptor calls: create and copy.

use super::*;

/// Says once that a constant buffer does not start on a 16-byte row, which the translator relies on.
#[cold]
fn cbv_off_row(address: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(address = format_args!("{address:#x}"), "a constant buffer view off a 16-byte row reads the wrong words: VICTORY_WIDE_LOADS=0");
    });
}

/// Device method.
pub(crate) extern "win64" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
    if handle == 0 {
        return;
    }
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        if address % 16 != 0 {
            cbv_off_row(address);
        }
        if inline()
            && let Some(w) = constant_words(address, size)
        {
            NAMED_WHOLE[0].add(1);
            write_record_slot(handle, "cbv", w, true);
            return;
        }
        record_non_uav(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "win64" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
    if handle == 0 {
        return;
    }
    let desc = words(desc);
    if let Some(d) = &desc {
        victory_vulkan::component_mapping::note_srv(d[0], d[1], d[2]);
    }
    record_non_uav(handle, View::Shader(resource as usize, desc));
}

/// Device method.
pub(crate) extern "win64" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
    if handle == 0 {
        return;
    }
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    if crate::phys::vram_tiles::written::tracking() || crate::phys::vram_tiles_wait::ledger_on() {
        for r in [resource, counter] {
            if !r.is_null()
                && let Some((at, len)) = crate::resource::buffer_bytes(r)
            {
                crate::phys::vram_tiles_wait::note_view(at as u64, len);
                crate::phys::vram_tiles::written::note_range(at as u64, len);
            }
        }
    }
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "win64" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
    if handle == 0 {
        return;
    }
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        victory_vulkan::component_mapping::note_srv(desc[0], desc[1], desc[2]);
        let (resource, desc) = normal_placed(false, resource, desc);
        if inline()
            && let Some(w) = placed_words_for(false, &resource, &desc)
        {
            write_record_slot(handle, "placed_srv", w, true);
            return;
        }
        record_non_uav(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "win64" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
    if handle == 0 {
        return;
    }
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(true, resource, desc);
        if crate::phys::vram_tiles::written::tracking() || crate::phys::vram_tiles_wait::ledger_on() {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if base >= 0x10000 {
                let len = if resource[0] == 1 {
                    u64::from(resource[4]) | (u64::from(resource[5]) << 32)
                } else {
                    let rdesc = crate::resource::ResourceDesc::from_words(resource);
                    crate::resource::texture_layout(&rdesc)
                        .map_or_else(|| u64::from(rdesc.buffer_byte_size()), |t| t.size)
                };
                crate::phys::vram_tiles_wait::note_view(base, len.max(1));
                crate::phys::vram_tiles::written::note_range(base, len.max(1));
            }
        }
        record(handle, View::Placed(true, resource, desc));
    }
}

/// A placed view as the title gives it carries bytes no view reads: the
/// padding of the resource description (words 1 and 13), of a shader
/// resource view's description (word 3), and the union's words past the
/// member of the view's dimension. The title leaves them as its stack held
/// them, so nearly every view of placed memory was a shape of its own: run
/// leak1 filled the 4,194,304 shapes the records can name in 20 minutes on
/// the water, then made 5.6 million table entries that nothing lets go
/// (3.3 GB), and the frame time doubled; the reported slow-down, white
/// picture and stuttering sound after long play. Those bytes are cleared.
/// With `VICTORY_PLACED_FOLD=1`, a buffer view's first element is folded
/// into its address and its buffer's width made the view's own length, so
/// views of one ring of buffers at many offsets are one shape (off: it
/// swapped clothing for single frames).
/// `VICTORY_PLACED_NORMAL=0`: kept as the title gave them, as before.
/// `VICTORY_PLACED_FOLD=1`: [`normal_placed`] also folds a buffer view's
/// first element into its address.
#[inline]
fn placed_fold() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_PLACED_FOLD").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

#[inline]
pub(super) fn normal_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let enabled = match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_PLACED_NORMAL").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    };
    if !enabled {
        return (resource, desc);
    }
    resource[1] = 0;
    resource[13] = 0;
    // The union's first word, and the words of the dimension's member
    // (unknown dimensions keep all of them).
    let (start, used) = if unordered {
        (2, match desc[1] {
            1 => 7,
            2 => 1,
            3 => 3,
            4 => 2,
            5 => 4,
            6 => 1,
            7 => 2,
            8 => 3,
            _ => 8,
        })
    } else {
        desc[3] = 0;
        (4, match desc[1] {
            1 => 5,
            2 => 3,
            3 => 5,
            4 => 4,
            5 => 6,
            6 => 1,
            7 => 2,
            8 => 3,
            9 => 3,
            10 => 5,
            11 => 2,
            _ => 6,
        })
    };
    if crate::pipeline::hook_switch::BIND_DESC_FAST.on() {
        let tail = (start + used).min(10);
        match tail {
            0..=2 => desc[2..10].fill(0),
            3 => desc[3..10].fill(0),
            4 => desc[4..10].fill(0),
            5 => desc[5..10].fill(0),
            6 => desc[6..10].fill(0),
            7 => desc[7..10].fill(0),
            8 => desc[8..10].fill(0),
            9 => desc[9] = 0,
            _ => {}
        }
    } else {
        for w in &mut desc[(start + used).min(10)..10] {
            *w = 0;
        }
    }
    // A buffer view of a buffer: its first element into its address
    // (`VICTORY_PLACED_FOLD=1`; off by default). With it on, characters'
    // clothing and caps changed to other variants of theirs for single frames
    // in cutscenes (the boat ride, RTX 5070, 2026-11-27): views the title
    // keeps apart were taken for one. `VICTORY_PLACED_NORMAL=0` (no
    // clearing either) had it gone too; the clearing above alone was our
    // own before this merge, and keeps the shapes from leaking.
    if resource[0] == 1 && desc[1] == 1 && placed_fold() {
        let (count, stride, flags) = if unordered { (desc[4], desc[5], desc[8]) } else { (desc[6], desc[7], desc[8]) };
        // (Raw: a flag of 1 in both kinds of view.)
        let element = if stride > 0 {
            u64::from(stride)
        } else if flags & 1 != 0 {
            4
        } else {
            crate::resource::element(desc[0]).map_or(0, |(bytes, _)| bytes)
        };
        if element > 0 {
            let first = u64::from(desc[start]) | u64::from(desc[start + 1]) << 32;
            let address = (u64::from(desc[10]) | u64::from(desc[11]) << 32).wrapping_add(first.wrapping_mul(element));
            let len = u64::from(count) * element;
            (desc[start], desc[start + 1]) = (0, 0);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            (resource[4], resource[5]) = (len as u32, (len >> 32) as u32);
        }
    }
    (resource, desc)
}

/// `VICTORY_SAMPLER_STATE=1` (Linux): the slot holds the console's own four sampler
/// words (S#), which a translated `image_sample*` hashes to pick its Vulkan
/// sampler, instead of a view record (nothing reads a sampler record here).
fn sharp_slot(handle: u64, desc: victory_shader::sampler_state::Desc) -> bool {
    if handle == 0 || !crate::pipeline::sampler_state::enabled() {
        return false;
    }
    let words = desc.to_sharp();
    // SAFETY: the handle is a sampler descriptor slot, 16 bytes.
    unsafe { (handle as *mut [u32; 4]).write_unaligned(words) };
    crate::pipeline::sampler_state::learn(words);
    crate::pipeline::sampler_state::log_made(handle, words, &desc);
    true
}

/// Device method.
pub(crate) extern "win64" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
    if let Some(desc) = words(desc) {
        if sharp_slot(handle, victory_shader::sampler_state::Desc::from_d3d12(&desc)) {
            return;
        }
        record_non_uav(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "win64" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_CREATE);
    if let Some(desc) = words(desc) {
        if sharp_slot(handle, victory_shader::sampler_state::Desc::from_console(&desc)) {
            return;
        }
        record_non_uav(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "win64" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_DESCRIPTOR_COPY);
    copy_run(count, dst, src, kind);
}

/// One run of a copy.
pub(super) fn copy_run(count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if src != 0 && crate::desc_trace::enabled() {
        crate::desc_trace::note_copy(dst, src, count, step);
    }
    if dst != 0 && src != 0 {
        if crate::pipeline::hook_switch::BIND_DESC_FAST.on() {
            // Overlap-safe register copies for the common 1-sampler (16 B), 1-view (32 B),
            // and 2-view (64 B) descriptor runs: avoids libc `memmove` PLT/branch overhead.
            // SAFETY: both ranges are descriptor slots the title owns; loads finish before stores.
            unsafe {
                match len {
                    32 => {
                        let v = (src as *const [u64; 4]).read_unaligned();
                        (dst as *mut [u64; 4]).write_unaligned(v);
                    }
                    16 => {
                        let v = (src as *const [u64; 2]).read_unaligned();
                        (dst as *mut [u64; 2]).write_unaligned(v);
                    }
                    64 => {
                        let lo = (src as *const [u64; 4]).read_unaligned();
                        let hi = ((src + 32) as *const [u64; 4]).read_unaligned();
                        (dst as *mut [u64; 4]).write_unaligned(lo);
                        ((dst + 32) as *mut [u64; 4]).write_unaligned(hi);
                    }
                    _ => std::ptr::copy(src as *const u8, dst as *mut u8, len as usize),
                }
            }
        } else {
            // SAFETY: both ranges are descriptor slots the title owns.
            // SAFETY: as above.
            unsafe {
                std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
            };
        }
    }
    // After the bytes are in: the heap's dirty note, the table generations and the tex-prep filter read the
    // slots the copy just wrote (`wrote` came first before, so a scan could take the range and read the old words).
    crate::list::heap_roots::wrote(dst, count);
}
