//! Stamping one 32-byte descriptor slot: what a shader reads out of it.
//!
//! A slot whose record names a view gets, in the title's own memory, the
//! device address of the buffer behind the view at `+16` and the Set 1 slot of
//! its texture at `+24`. Making a texture's image is the slow part (see
//! [`super::tex_lazy`]): with lazy textures (default) a placed texture without
//! an image yet is stamped with its address and the stand-in slot `0`, and a
//! worker stores the real slot when the image exists. A `View::Shader`
//! (render target read as data) is never deferred: a stand-in there froze the
//! GPU (`hr-rf6`).

use victory_vulkan::view_shape::{self, Fallback, ImageKind, ViewShape};

use super::stamp_cas;
use super::stamp_view::{buffer_view_window, committed_mip, uav_first_mip};
use super::tex_lazy::{self, Want};

mod depth_view;
use depth_view::depth_bit;
#[cfg(test)]
use depth_view::{backing_is_depth, depth_view_backing_from};
#[cfg(test)]
pub(super) use depth_view::DEPTH_VIEW_BACKING_OFF_TEST;
mod encode;
pub(super) use encode::{ViewUse, encode_tex_slot, resolved_shape};
#[cfg(test)]
pub(super) use encode::with_mapping;
use encode::encode_tex_slot_for;
#[cfg(test)]
use encode::{array_shape, sampler_state_on};
#[cfg(test)]
pub(super) use encode::SAMPLER_STATE_TEST;

/// Word `+28` of a CBV/SRV/UAV slot whose record we wrote (`descriptor::record`)
/// and still own. The title reuses freed descriptor pages for its own data: its
/// page allocator (`+0x4e9b480`) puts a 24-byte list node anywhere a reused
/// page ends, over what was a slot. A stale record at `+0..+12` still looks
/// like a view, and a NULL `next` at `+24` reads as "zero, ours": writing a
/// texture slot there was the `+0x4e9b4b2` crash (`next = 4`, `0x1c8`). Every
/// write of ours past `+12` needs this word: a node over `+16` or `+24` (its
/// pointer's high half, `0` or `0xf3`) clears it, so the slot is the title's.
pub(crate) const SLOT_MARK: u32 = u32::from_le_bytes(*b"vSTM");

/// The seal of a record: [`SLOT_MARK`] mixed with the record's own words `+4`
/// (`i`) and `+8` (`generation`). A constant mark was not enough
/// (`hang-fix3`, `+0x4e9b578`): the title's 24-byte list node can sit at
/// `slot+8..slot+32`, leaving `+0..+8` (tag, `i`) and the pad at `+28`
/// untouched while its `next` pointer lands over the generation. The stale
/// record still decoded (a `next` whose top bits read as a CONSTANT or PLACED
/// kind), the mark still matched, and the stamp wrote over the node's `owner`.
/// With the generation in the seal, a node there breaks it.
pub(crate) fn seal_of(i: u32, generation: u32) -> u32 {
    SLOT_MARK
        ^ i.wrapping_mul(0x9E37_79B1)
        ^ generation.rotate_left(13).wrapping_mul(0x85EB_CA6B)
}

/// The seal the record now at `slot` should carry.
pub(crate) fn seal_for(slot: u64) -> u32 {
    // SAFETY: a 32-byte CBV/SRV/UAV descriptor slot in title memory.
    let [i, generation] = unsafe { ((slot + 4) as *const [u32; 2]).read_unaligned() };
    seal_of(i, generation)
}

/// Whether `slot` still carries the seal of its own record.
pub(crate) fn owned(slot: u64) -> bool {
    // SAFETY: a 32-byte CBV/SRV/UAV descriptor slot in title memory.
    unsafe { ((slot + 28) as *const u32).read_unaligned() == seal_for(slot) }
}

/// Writes the seal of the record at `slot` (tests; `descriptor::record` seals
/// as it writes the record).
#[cfg(test)]
pub(crate) fn seal(slot: u64) {
    // SAFETY: as `owned`.
    unsafe { ((slot + 28) as *mut u32).write_unaligned(seal_for(slot)) };
}

/// What [`stamp_slot_with`] left in a slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stamp {
    /// Not a view, or one with no usable address.
    Nothing,
    /// Carries its device address (and its texture slot, if it has a texture).
    Done,
    /// Carries its device address (or CPU-readable placed texture) and the
    /// stand-in texture slot `0`: a placed texture whose image a worker owes.
    Owed,
    /// An unresolved buffer or texture binding. Schedule a bounded retry.
    Retry,
}

/// Whether a live Vulkan device is open and should refuse unimported title pointers.
/// Under `#[cfg(test)]`, `NO_IMPORT_TEST` simulates a thread with no Vulkan device/imports.
#[inline]
pub(super) fn live_vulkan() -> bool {
    #[cfg(test)]
    if crate::resource::NO_IMPORT_TEST.with(std::cell::Cell::get) {
        return false;
    }
    crate::record::shared_if_open().is_some()
}

/// A zero device address or raw title pointer while Vulkan is live must retry.
pub(super) fn missing_buffer(host: u64, dev: u64, size: u32, tex: u32) -> bool {
    size != 0 && tex == 0 && host >= 0x10000 && (dev == 0 || (dev == host && live_vulkan()))
}

/// Writes the buffer byte size at `+12` and device address at `+16` of the slot
/// at `slot_addr`. Refuses to touch a slot that does not carry [`SLOT_MARK`].
fn write_addr(slot_addr: u64, dev_addr: u64, byte_size: u32) -> bool {
    stamp_cas::write_size_addr(slot_addr, dev_addr, byte_size)
}

/// Writes the buffer byte size at `+12`, buffer address at `+16`, and texture
/// slot at `+24` of the slot at `slot_addr`. `false` when the slot is not ours
/// (no seal: the title reused the page for its own data) and nothing was
/// written: the caller must not treat the slot as stamped.
pub(super) fn write_words(slot_addr: u64, dev_addr: u64, byte_size: u32, tex_slot: u32) -> bool {
    // Already there (a copy of a stamped record, or stamped before): nothing to write.
    if stamp_cas::holds(slot_addr, dev_addr, byte_size, tex_slot) {
        return true;
    }
    write_changed(slot_addr, dev_addr, byte_size, tex_slot)
}

/// Caller already probed the stamp. The writes still validate ownership.
pub(super) fn write_changed(slot_addr: u64, dev_addr: u64, byte_size: u32, tex_slot: u32) -> bool {
    if !write_addr(slot_addr, dev_addr, byte_size) {
        return false;
    }
    tex_lazy::store_slot(slot_addr, tex_slot);
    true
}

/// Stamps refused because the slot no longer carries its seal (the title's
/// data over a stale record that still reads as a view).
pub(crate) static REFUSED_UNSEALED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stamps one 32-byte descriptor slot (see `roots::stamp_table_slots`).
#[cfg(test)]
pub(crate) fn stamp_slot(slot_addr: u64) -> Stamp {
    stamp_slot_with(slot_addr, None)
}

/// Stamps one 32-byte descriptor slot if it still carries `expected` (when
/// given) and remains unchanged across resource resolution.
pub(crate) fn stamp_slot_with(slot_addr: u64, expected: Option<[u32; 3]>) -> Stamp {
    let stamp = stamp_slot_inner(slot_addr, expected, None);
    if crate::desc_trace::enabled() {
        crate::desc_trace::note_stamp(slot_addr, ROUTE.with(|r| r.replace("full")));
    }
    stamp
}

thread_local! {
    /// How the last stamp of this thread was answered (`desc_trace`): `memo` or the whole way.
    static ROUTE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("full") };
}

pub(super) fn stamp_heap(slot: u64, words: [u32; 3], index: usize) -> Stamp {
    stamp_slot_inner(slot, Some(words), Some(index))
}

fn stamp_slot_inner(slot_addr: u64, expected: Option<[u32; 3]>, heap: Option<usize>) -> Stamp {
    use crate::descriptor::View;
    use super::stamp_stall::{table_phase, Phase};
    crate::counters::stamp_called();
    let words = match expected {
        Some(exp) if exp[0] == 0x4549_5676 => exp,
        _ => match crate::descriptor::record_at(slot_addr) {
            Some(w) => w,
            // Empty or non-record slot: settled for its current words; `heap_roots`
            // re-queues it automatically whenever the guest writes new words.
            None => return if expected.is_some() { Stamp::Done } else { Stamp::Nothing },
        },
    };
    if expected.is_some_and(|exp| exp != words) {
        return Stamp::Nothing;
    }
    let kind = words[2] >> 30;
    let is_lean_kind = matches!(kind, 1 | 2);
    // A constant view inside a run this thread has mapped (`stamp_cbv`): no memo, no table.
    let lean_view = if is_lean_kind {
        match super::stamp_cbv::run_stamp_or_parse(slot_addr, words, heap) {
            Ok(stamp) => return stamp,
            Err(parsed) => parsed,
        }
    } else {
        None
    };
    // A record stamped before on this thread (`stamp_memo`); the `stamp`
    // timer counts the stamps that go the whole way, `table_stamp` all of a table's.
    if (heap.is_none() || super::stamp_memo::heap_enabled()) && let Some(stamp) = super::stamp_memo::hit(slot_addr, words, heap) {
        if crate::desc_trace::enabled() {
            ROUTE.with(|r| r.set("memo"));
        }
        if is_lean_kind {
            super::stamp_cbv::memo_hit(kind);
        }
        return stamp;
    }
    // A constant view the memo has not seen: the lean path (`stamp_cbv`), or the whole stamp below.
    if is_lean_kind && let Some(stamp) = super::stamp_cbv::stamp_parsed(slot_addr, words, heap, lean_view) {
        return stamp;
    }
    // A resource's texture this thread stamped in an earlier frame (`VICTORY_STAMP_FRAME_KEEP=1`).
    if let Some(stamp) = super::stamp_frame_keep::stamp(slot_addr, words) {
        return stamp;
    }
    struct InvalidateScan;
    impl Drop for InvalidateScan {
        #[inline]
        fn drop(&mut self) {
            super::stamp_cbv::invalidate_scan_keys();
        }
    }
    let _invalidate_scan = InvalidateScan;
    let _stamp = crate::counters::time(crate::counters::Stage::Stamp);
    let mut memo = super::stamp_memo::Fill::begin(words);
    let before = super::stamp_frame_keep::before(words);
    let mut bound = None;
    let decode = crate::counters::time(crate::counters::Stage::ViewDecode);
    let decoded = crate::descriptor::live::pinned_view_of_record(words);
    decode.done();
    let Some((view, [buffer, _], held)) = decoded else {
        return if expected.is_some() { Stamp::Done } else { Stamp::Nothing };
    };
    super::stamp_cbv::note_whole_placed(&view);
    let (target_host, mut byte_size, buf_stride) = match view {
        View::Constant(buf, size) => (Some(buf), size, super::stamp_view::cbv_stride()),
        View::Placed(unordered, res_words, desc) => {
            let buf = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let total_sz = u64::from(crate::resource::ResourceDesc::from_words(res_words).buffer_byte_size());
            if buf != 0 && res_words[0] == 1 && desc[1] == 1 {
                let (off, sz, stride) = buffer_view_window(unordered, &desc, total_sz);
                (Some(buf.wrapping_add(off)), sz, stride)
            } else {
                ((buf != 0).then_some(buf), total_sz as u32, 0)
            }
        }
        View::Shader(_, desc) => match buffer {
            Some((ptr, sz)) => {
                if let Some(d) = desc {
                    let (off, vsz, stride) = buffer_view_window(false, &d, sz);
                    (Some(ptr.wrapping_add(off)), vsz, stride)
                } else {
                    (Some(ptr), sz.min(u64::from(u32::MAX)) as u32, 0)
                }
            }
            None => (None, 0, 0),
        },
        View::Unordered(_, _, desc) => match buffer {
            Some((ptr, sz)) => {
                if let Some(d) = desc {
                    let (off, vsz, stride) = buffer_view_window(true, &d, sz);
                    (Some(ptr.wrapping_add(off)), vsz, stride)
                } else {
                    (Some(ptr), sz.min(u64::from(u32::MAX)) as u32, 0)
                }
            }
            None => (None, 0, 0),
        },
        _ => (None, 0, 0),
    };
    let since = super::stamp_index::epoch();
    let dev_addr = match target_host {
        Some(buf) if buf >= 0x10000 => {
            let _phase = table_phase(Phase::BufferAddress, buf);
            if matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
                crate::phys::vram_tiles_wait::note_view(buf, u64::from(byte_size).max(1));
                crate::phys::vram_tiles::written::note_range(buf, u64::from(byte_size).max(1));
            }
            let addr = if matches!(view, View::Placed(_, res, _) if res[0] != 1) { crate::phys::vram_tiles::without_promotion(|| crate::resource::stamp_device_address(buf, u64::from(byte_size))) } else { crate::resource::stamp_device_address(buf, u64::from(byte_size)) };
            if addr == buf && live_vulkan() { 0 } else { addr }
        }
        _ => 0,
    };
    if let Some(host) = target_host
        && !matches!(view, View::Placed(_, res, _) if res[0] != 1)
    {
        use crate::resource::title_stamp::census::{self, Class};
        let class = if matches!(view, View::Constant(..)) { Class::Constants } else { Class::Buffers };
        census::note(class, host, dev_addr, u64::from(byte_size));
    }
    // The stamped length never runs past the device range the address lies in (`stamp_room`).
    let stamped = super::stamp_room::stamped_len(target_host, dev_addr, byte_size);
    let mut tag_ok = stamped == byte_size;
    if stamped != byte_size {
        memo.unclamped(byte_size);
        byte_size = stamped;
    }
    // A structure view under `VICTORY_HOST_RT=1`: the cell that names its host
    // top level, or 0 with no cell (`dxr_view`).
    #[cfg(target_arch = "x86_64")]
    let dev_addr = match crate::dxr_view::slot_value(&view) {
        Some(top) => {
            memo.refuse();
            tag_ok = false;
            byte_size = crate::dxr_view::slot_size(top, byte_size);
            top
        }
        None => dev_addr,
    };
    let mut owed = None;
    let mut retry_binding = false;
    let mut placed_owner = None;
    let mut texbuf_width = 0u32;
    let phase = table_phase(Phase::Texture, slot_addr);
    let tex_slot = match view {
        View::Shader(res, srv_desc) if res != 0 && target_host.is_none() => {
            let view_dxgi = srv_desc.map_or(0, |d| d[0]);
            let plane = crate::target::Plane::from_dxgi(view_dxgi);
            let desc = held.as_ref().map(crate::resource::pin::Pin::desc);
            let shape = resolved_shape(false, srv_desc.as_ref().map(|d| &d[..]), desc.as_ref());
            let first = if plane == crate::target::Plane::Default { srv_desc.map_or(0, |d| committed_mip(crate::resource::first_mip(&d), false)) } else { 0 };
            super::table_shared::note_texture(res, true);
            let epoch = super::stamp_frame_keep::epoch_before(res);
            let slot = crate::pipeline::vulkan::bind_sampled_texture(res, first, plane, view_dxgi, shape);
            retry_binding = slot == 0 && desc.is_some_and(|d| d.vulkan_image().is_ok());
            memo.resource_texture(res, slot);
            bound = Some(super::stamp_frame_keep::Bound { res, slot, storage: false, epoch });
            encode_tex_slot_for(slot, desc.as_ref(), plane, view_dxgi, shape, ViewUse::Sampled(Some(res)))
        }
        View::Unordered(res, _, uav_desc) if res != 0 && target_host.is_none() => {
            let view_dxgi = uav_desc.map_or(0, |d| d[0]);
            let desc = held.as_ref().map(crate::resource::pin::Pin::desc);
            let shape = resolved_shape(true, uav_desc.as_ref().map(|d| &d[..]), desc.as_ref());
            let first = uav_desc.map_or(0, |d| committed_mip(uav_first_mip(&d), true));
            super::table_shared::note_texture(res, true);
            let epoch = super::stamp_frame_keep::epoch_before(res);
            let slot = crate::pipeline::vulkan::bind_storage_texture(res, first, view_dxgi, shape);
            memo.storage_texture(res, slot);
            bound = Some(super::stamp_frame_keep::Bound { res, slot, storage: true, epoch });
            let enc = encode_tex_slot_for(slot, desc.as_ref(), crate::target::Plane::Default, view_dxgi, shape, ViewUse::Storage);
            let (enc, width) = super::texbuf::apply(res as u64, enc, desc.as_ref(), view_dxgi, dev_addr, first);
            texbuf_width = width;
            enc
        }
        View::Placed(false, res_words, view_words) => {
            let addr = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
            placed_owner = Some(addr);
            let desc = crate::resource::ResourceDesc::from_words(res_words);
            let view_dxgi = view_words[0];
            let plane = crate::target::Plane::from_dxgi(view_dxgi);
            // The view's most detailed mip: a streamed texture's view starts
            // past the levels it has no memory for yet.
            let first = crate::resource::first_mip(&view_words);
            let shape = resolved_shape(false, Some(&view_words[..]), Some(&desc));
            if super::table_shared::recording() {
                let volatile = crate::pipeline::placed_volatile::checked(addr, &desc);
                super::table_shared::note_texture(addr as usize, volatile);
                super::table_shared::note_texture(crate::hazard::placed_owner(addr, &desc), volatile);
            }
            if desc.vulkan_image().is_ok() {
                memo.texture(addr, &desc);
            }
            let slot = if desc.vulkan_image().is_err() {
                0
            } else if !tex_lazy::enabled() {
                let bound = crate::pipeline::vulkan::bind_placed_texture(addr, &desc, first, plane, view_dxgi, shape);
                if bound == 0 && addr >= 0x10000 {
                    retry_binding = true;
                }
                bound
            } else if let Some(slot) =
                crate::pipeline::vulkan::placed_texture_cached_job(addr, &desc, first, plane, view_dxgi, shape)
            {
                slot
            } else {
                // The image is a worker's to make; `words` says which texture
                // the slot wanted when stamping started.
                owed = Some(Want {
                    addr,
                    desc,
                    words,
                    first,
                    plane,
                    view_dxgi,
                    shape,
                    expect_dev_addr: dev_addr != 0,
                });
                0
            };
            // The image the view shows: a GPU-written alias's when there is one.
            let owner = (slot != 0).then(|| crate::hazard::placed_owner(addr, &desc));
            encode_tex_slot_for(slot, Some(&desc), plane, view_dxgi, shape, ViewUse::Sampled(owner))
        }
        View::Placed(true, res_words, view_words) if res_words[0] != 1 => {
            let addr = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
            let desc = crate::resource::ResourceDesc::from_words(res_words);
            let view_dxgi = view_words[0];
            let first = uav_first_mip(&view_words);
            let shape = resolved_shape(true, Some(&view_words[..]), Some(&desc));
            let slot = if desc.vulkan_image().is_err() {
                0
            } else {
                super::table_shared::note_texture(addr as usize, false);
                crate::pipeline::vulkan::bind_storage_placed(addr, &desc, first, view_dxgi, shape)
            };
            memo.storage_texture(addr as usize, slot);
            let enc = encode_tex_slot_for(slot, Some(&desc), crate::target::Plane::Default, view_dxgi, shape, ViewUse::Storage);
            let (enc, width) = super::texbuf::apply(addr, enc, Some(&desc), view_dxgi, dev_addr, first);
            texbuf_width = width;
            enc
        }
        _ => 0,
    };
    drop(phase);
    if texbuf_width != 0 && dev_addr == 0 {
        byte_size = texbuf_width;
    }
    retry_binding |= missing_buffer(target_host.unwrap_or(0), dev_addr, byte_size, tex_slot);
    memo.buffer(target_host, byte_size, dev_addr);
    // Eliminate TOCTOU clobbers: if the guest overwrote the slot while
    // `import_at` / texture lookup ran, do not write stamped words into it.
    if crate::descriptor::record_at(slot_addr) != Some(words) {
        return Stamp::Nothing;
    }
    if let Some(addr) = placed_owner
        && !super::heap_transient::is(slot_addr)
    {
        super::heap_owners::note(slot_addr, addr);
    }
    if let Some(want) = owed {
        if !write_addr(slot_addr, dev_addr, byte_size) {
            return Stamp::Nothing;
        }
        match tex_lazy::owe(slot_addr, want, dev_addr) {
            tex_lazy::OweOutcome::Owed => {
                note_stamped(slot_addr, dev_addr, byte_size, target_host, since);
                return Stamp::Owed;
            }
            tex_lazy::OweOutcome::Retry => {
                if crate::descriptor::record_at(slot_addr) == Some(words) {
                    tex_lazy::store_slot(slot_addr, 0);
                }
                note_stamped(slot_addr, dev_addr, byte_size, target_host, since);
                return Stamp::Retry;
            }
            tex_lazy::OweOutcome::Refused => {
                if crate::descriptor::record_at(slot_addr) == Some(words) {
                    tex_lazy::store_slot(slot_addr, 0);
                }
            }
        }
    } else {
        let word6 = if tex_slot != 0 { tex_slot } else { buf_stride };
        // `VICTORY_TITLE_ADDR`: a buffer view's address word may be its title address.
        // Under `VICTORY_TITLE_ADDR_FAST=1`, only unclamped non-DXR views are tagged (including kind 1/2),
        // so a tagged slot's `+12` size is always the record's full size.
        let fast = crate::resource::title_stamp::fast_enabled();
        let addr_word = match target_host {
            Some(host) if tex_slot == 0 && (if fast { tag_ok } else { !matches!(words[2] >> 30, 1 | 2) }) => {
                crate::resource::title_stamp::word(host, dev_addr, u64::from(byte_size))
            }
            _ => dev_addr,
        };
        if !write_words(slot_addr, addr_word, byte_size, word6) {
            // The seal is gone: the title's data lies over `+12..+32`. b13's
            // 34,615 "did not survive" warnings were these refused writes read back.
            REFUSED_UNSEALED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Stamp::Nothing;
        }
        if !retry_binding {
            memo.keep(word6, tex_slot, placed_owner);
            if let Some(bound) = bound.filter(|_| dev_addr == 0 && tag_ok) {
                super::stamp_frame_keep::learn(before, words, bound, byte_size, word6);
            }
        }
    }
    note_stamped(slot_addr, dev_addr, byte_size, target_host, since);
    let mirror_failed = heap.is_some_and(|i| {
        !retry_binding && tex_slot == 0 && target_host.is_some_and(|host| host != dev_addr)
            && !matches!(view, View::Placed(_, res, _) if res[0] != 1)
            && !super::heap_roots::heap_stamp::mirror_buffer(i, dev_addr, byte_size)
    });
    if retry_binding || mirror_failed {
        Stamp::Retry
    } else if dev_addr != 0 || tex_slot != 0 || target_host.is_none() {
        Stamp::Done
    } else {
        Stamp::Nothing
    }
}

#[path = "stamp_note.rs"]
mod stamp_note;
pub(super) use stamp_note::note_stamped;

#[cfg(test)]
#[path = "stamp_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "stamp_bench.rs"]
mod bench;
