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

use parking_lot::Mutex;

use super::tex_lazy::{self, Want};

/// Word `+28` of a CBV/SRV/UAV slot whose record we wrote (`descriptor::record`)
/// and still own. The title reuses freed descriptor pages for its own data: its
/// page allocator (`+0x4e9b480`) puts a 24-byte list node anywhere a reused
/// page ends, over what was a slot. A stale record at `+0..+12` still looks
/// like a view, and a NULL `next` at `+24` reads as "zero, ours": writing a
/// texture slot there was the `+0x4e9b4b2` crash (`next = 4`, `0x1c8`). Every
/// write of ours past `+12` needs this word: a node over `+16` or `+24` (its
/// pointer's high half, `0` or `0xf3`) clears it, so the slot is the title's.
pub(crate) const SLOT_MARK: u32 = u32::from_le_bytes(*b"vSTM");

/// Whether `slot` still carries [`SLOT_MARK`].
pub(crate) fn owned(slot: u64) -> bool {
    // SAFETY: a 32-byte CBV/SRV/UAV descriptor slot in title memory.
    unsafe { ((slot + 28) as *const u32).read_unaligned() == SLOT_MARK }
}

/// What [`stamp_slot`] left in a slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stamp {
    /// Not a view, or one with no device address.
    Nothing,
    /// Carries its device address (and its texture slot, if it has a texture).
    Done,
    /// Carries its device address and the stand-in texture slot `0`: a placed
    /// texture whose image a worker owes.
    Owed,
}

/// Writes the buffer byte size at `+12` and device address at `+16` of the slot
/// at `slot_addr`. Refuses to touch a slot that does not carry [`SLOT_MARK`].
fn write_addr(slot_addr: u64, dev_addr: u64, byte_size: u32) -> bool {
    // SAFETY: `slot_addr` is a valid 32-byte descriptor slot in title memory
    // (verified by `descriptor::view_of_record` and `slot_readable`): bytes
    // 12..16 hold the buffer byte length (0 for textures/unknown) and bytes
    // 16..24 hold the resolved buffer device address.
    if !owned(slot_addr) {
        return false;
    }
    unsafe {
        ((slot_addr + 12) as *mut u32).write_unaligned(byte_size);
        ((slot_addr + 16) as *mut u64).write_unaligned(dev_addr);
    }
    crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, slot_addr + 12, 12);
    true
}

/// Writes the buffer byte size at `+12`, buffer address at `+16`, and texture
/// slot at `+24` of the slot at `slot_addr`.
fn write_words(slot_addr: u64, dev_addr: u64, byte_size: u32, tex_slot: u32) {
    if !write_addr(slot_addr, dev_addr, byte_size) {
        return;
    }
    tex_lazy::store_slot(slot_addr, tex_slot);
}

/// Encodes a Set 1 / Set 2 texture slot for word `+24` (`s[rsrc + 6]`), setting
/// [`victory_vulkan::pipeline::UINT_IMAGE_BIT`] when `plane == Plane::Stencil`,
/// when `view_dxgi` (non-zero typed SRV/UAV format) resolves to an unsigned
/// integer Vulkan format (`*_UINT`), or when `desc` itself does.
pub(super) fn encode_tex_slot(
    slot: u32,
    desc: Option<&crate::resource::ResourceDesc>,
    plane: crate::target::Plane,
    view_dxgi: u32,
) -> u32 {
    if slot == 0 {
        return 0;
    }
    let view_fmt = (view_dxgi != 0)
        .then(|| victory_vulkan::format::from_console(view_dxgi))
        .flatten();
    let is_uint = plane == crate::target::Plane::Stencil
        || match view_fmt {
            Some(fmt) => victory_vulkan::format::is_uint(fmt),
            None => desc.is_some_and(|d| {
                d.vulkan_image()
                    .ok()
                    .is_some_and(|img| victory_vulkan::format::is_uint(img.format))
            }),
        };
    if is_uint {
        slot | victory_vulkan::pipeline::UINT_IMAGE_BIT
    } else {
        slot
    }
}

/// Extracts `MipSlice` from a `D3D12_UNORDERED_ACCESS_VIEW_DESC` (`TEXTURE2D` = 4,
/// `TEXTURE2DARRAY` = 5), where the union starts at word 2.
fn uav_first_mip(view: &[u32]) -> u32 {
    match *view {
        [_, 4 | 5, mip, ..] => mip.min(15),
        _ => 0,
    }
}

/// Stamps one 32-byte descriptor slot (see `roots::stamp_table_slots`).
pub(crate) fn stamp_slot(slot_addr: u64) -> Stamp {
    stamp_slot_with(slot_addr, None)
}

/// Computes `(first_byte_offset, view_byte_size, element_stride)` for a D3D12
/// SRV (`unordered = false`) or UAV (`unordered = true`) buffer view descriptor.
/// Returns `(0, total_size_u32, 0)` for non-buffer views or unknown formats.
fn buffer_view_window(unordered: bool, desc: &[u32], total_size: u64) -> (u64, u32, u32) {
    if desc.len() < 9 || desc[1] != 1 {
        return (0, total_size.min(u64::from(u32::MAX)) as u32, 0);
    }
    let (start, count, stride, flags) = if unordered {
        (2usize, desc[4], desc[5], desc[8])
    } else {
        (4usize, desc[6], desc[7], desc[8])
    };
    let element = if stride > 0 {
        u64::from(stride)
    } else if flags & 1 != 0 {
        4
    } else {
        crate::resource::element(desc[0]).map_or(0, |(bytes, _)| bytes)
    };
    if element == 0 {
        return (0, total_size.min(u64::from(u32::MAX)) as u32, 0);
    }
    let first = u64::from(desc[start]) | (u64::from(desc[start + 1]) << 32);
    let first_bytes = first.saturating_mul(element);
    let offset = if total_size == 0 || first_bytes < total_size {
        first_bytes
    } else {
        0
    };
    let rem = total_size.saturating_sub(offset);
    let view_bytes = u64::from(count).saturating_mul(element);
    let byte_size = if view_bytes > 0 && (total_size == 0 || view_bytes <= rem) {
        view_bytes
    } else {
        rem
    };
    (
        offset,
        byte_size.min(u64::from(u32::MAX)) as u32,
        element.min(u64::from(u32::MAX)) as u32,
    )
}

/// Stamps one 32-byte descriptor slot if it still carries `expected` (when
/// given) and remains unchanged across resource resolution.
pub(crate) fn stamp_slot_with(slot_addr: u64, expected: Option<[u32; 3]>) -> Stamp {
    use crate::descriptor::View;
    crate::counters::stamp_called();
    let Some(words) = crate::descriptor::record_at(slot_addr) else {
        // Empty or non-record slot: settled for its current words; `heap_roots`
        // re-queues it automatically whenever the guest writes new words.
        return if expected.is_some() { Stamp::Done } else { Stamp::Nothing };
    };
    if expected.is_some_and(|exp| exp != words) {
        return Stamp::Nothing;
    }
    let Some(view) = crate::descriptor::view_of_record(words) else {
        return if expected.is_some() { Stamp::Done } else { Stamp::Nothing };
    };
    let (target_host, byte_size, buf_stride) = match view {
        View::Constant(buf, size) => (Some(buf), size, 0),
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
        View::Shader(res, desc) => match crate::resource::buffer_bytes(res as super::This) {
            Some((ptr, sz)) => {
                if let Some(d) = desc {
                    let (off, vsz, stride) = buffer_view_window(false, &d, sz);
                    (Some((ptr as u64).wrapping_add(off)), vsz, stride)
                } else {
                    (Some(ptr as u64), sz.min(u64::from(u32::MAX)) as u32, 0)
                }
            }
            None => (None, 0, 0),
        },
        View::Unordered(res, _, desc) => match crate::resource::buffer_bytes(res as super::This) {
            Some((ptr, sz)) => {
                if let Some(d) = desc {
                    let (off, vsz, stride) = buffer_view_window(true, &d, sz);
                    (Some((ptr as u64).wrapping_add(off)), vsz, stride)
                } else {
                    (Some(ptr as u64), sz.min(u64::from(u32::MAX)) as u32, 0)
                }
            }
            None => (None, 0, 0),
        },
        _ => (None, 0, 0),
    };
    // The address first and always: it is valid for the GPU whatever happens
    // to the texture (H1: a deferred descriptor with no address froze the GPU).
    let dev_addr = match target_host {
        Some(buf) if buf >= 0x10000 => {
            let _ = crate::resource::import_at(buf);
            crate::resource::device_address_of(buf)
        }
        _ => 0,
    };
    let mut owed = None;
    let tex_slot = match view {
        View::Shader(res, srv_desc) if res != 0 && target_host.is_none() => {
            let view_dxgi = srv_desc.map_or(0, |d| d[0]);
            let plane = crate::target::Plane::from_dxgi(view_dxgi);
            let slot = crate::pipeline::vulkan::bind_sampled_texture(res, plane, view_dxgi);
            let desc = crate::resource::description_of(res as super::This);
            encode_tex_slot(slot, desc.as_ref(), plane, view_dxgi)
        }
        View::Unordered(res, _, uav_desc) if res != 0 && target_host.is_none() => {
            let view_dxgi = uav_desc.map_or(0, |d| d[0]);
            let slot = crate::pipeline::vulkan::bind_storage_texture(res, view_dxgi);
            let desc = crate::resource::description_of(res as super::This);
            encode_tex_slot(slot, desc.as_ref(), crate::target::Plane::Default, view_dxgi)
        }
        View::Placed(false, res_words, view_words) => {
            let addr = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
            let desc = crate::resource::ResourceDesc::from_words(res_words);
            let view_dxgi = view_words[0];
            let plane = crate::target::Plane::from_dxgi(view_dxgi);
            // The view's most detailed mip: a streamed texture's view starts
            // past the levels it has no memory for yet.
            let first = crate::resource::first_mip(&view_words);
            let slot = if desc.vulkan_image().is_err() {
                0
            } else if !tex_lazy::enabled() {
                crate::pipeline::vulkan::bind_placed_texture(addr, &desc, first, plane, view_dxgi)
            } else if let Some(slot) =
                crate::pipeline::vulkan::placed_texture_cached(addr, &desc, first, plane, view_dxgi)
            {
                slot
            } else {
                // The image is a worker's to make; `words` says which texture
                // the slot wanted when stamping started.
                owed = Some(Want { addr, desc, words, first, plane, view_dxgi });
                0
            };
            encode_tex_slot(slot, Some(&desc), plane, view_dxgi)
        }
        View::Placed(true, res_words, view_words) if res_words[0] != 1 => {
            let addr = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
            let desc = crate::resource::ResourceDesc::from_words(res_words);
            let view_dxgi = view_words[0];
            let first = uav_first_mip(&view_words);
            let slot = if desc.vulkan_image().is_err() {
                0
            } else {
                crate::pipeline::vulkan::bind_storage_placed(addr, &desc, first, view_dxgi)
            };
            encode_tex_slot(slot, Some(&desc), crate::target::Plane::Default, view_dxgi)
        }
        _ => 0,
    };
    // Eliminate TOCTOU clobbers: if the guest overwrote the slot while
    // `import_at` / texture lookup ran, do not write stamped words into it.
    if crate::descriptor::record_at(slot_addr) != Some(words) {
        return Stamp::Nothing;
    }
    if let Some(want) = owed {
        if !write_addr(slot_addr, dev_addr, byte_size) {
            return Stamp::Nothing;
        }
        if tex_lazy::owe(slot_addr, want, dev_addr) {
            return Stamp::Owed;
        }
        if crate::descriptor::record_at(slot_addr) == Some(words) {
            tex_lazy::store_slot(slot_addr, 0);
        }
    } else {
        let word6 = if tex_slot != 0 { tex_slot } else { buf_stride };
        write_words(slot_addr, dev_addr, byte_size, word6);
    }
    note_stamped(slot_addr, dev_addr);
    if dev_addr != 0 || tex_slot != 0 || target_host.is_none() {
        Stamp::Done
    } else {
        Stamp::Nothing
    }
}

/// What the shader will *read* back, once, per stamped slot: the tag check and
/// the resolved address are the two things its indirection depends on, and a
/// stamp that loses its value (title memory copied over, a second table at the
/// same address) is invisible otherwise. Only a stamp that did *not* survive is
/// a warning: a correct one is every slot of every frame, and 2000 of those
/// lines pushed a run's real error out of `report.txt`'s `last output`.
fn note_stamped(slot_addr: u64, dev_addr: u64) {
    if dev_addr == 0 {
        return;
    }
    use rustc_hash::FxHashSet as HashSet;
    const SHARDS: usize = 64;
    static SAID: [Mutex<Option<HashSet<(u64, u64)>>>; SHARDS] =
        [const { Mutex::new(None) }; SHARDS];
    let shard = &SAID[((slot_addr >> 5) as usize) & (SHARDS - 1)];
    if !shard
        .lock()
        .get_or_insert_with(HashSet::default)
        .insert((slot_addr, dev_addr))
    {
        return;
    }
    // SAFETY: the slot is the 32-byte descriptor slot just written, in title
    // memory.
    let (tag, read) = unsafe {
        ((slot_addr as *const u32).read_unaligned(), ((slot_addr + 16) as *const u64).read_unaligned())
    };
    let tagged = tag == 0x4549_5676;
    if !tagged || read != dev_addr {
        tracing::warn!(
            slot = format_args!("{slot_addr:#x}"),
            tag = format_args!("{tag:#x}"),
            stamped = format_args!("{dev_addr:#x}"),
            read_back = format_args!("{read:#x}"),
            tagged,
            "a descriptor slot's stamped address did not survive"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 32-byte slot in a 48-byte buffer, 8-aligned, holding a record we made
    /// (`+28` carries `SLOT_MARK`) over `fill`.
    fn owned_slot(mem: &mut [u8; 48], fill: u8) -> (u64, usize) {
        mem.fill(fill);
        let base = (mem.as_mut_ptr() as u64 + 7) & !7;
        let at = (base - mem.as_ptr() as u64) as usize;
        mem[at + 28..at + 32].copy_from_slice(&SLOT_MARK.to_le_bytes());
        (base, at)
    }

    #[test]
    fn the_stamp_writes_the_size_address_and_slot_and_nothing_else() {
        let mut mem = [0u8; 48];
        let (base, at) = owned_slot(&mut mem, 0xA5);
        write_words(base, 0x0123_4567_89ab_cdef, 0x40, 9);
        let slot = &mem[at..at + 32];
        assert_eq!(&slot[12..16], &0x40u32.to_le_bytes());
        assert_eq!(&slot[16..24], &0x0123_4567_89ab_cdefu64.to_le_bytes());
        assert_eq!(&slot[24..28], &9u32.to_le_bytes());
        assert_eq!(&slot[28..32], &SLOT_MARK.to_le_bytes(), "the mark stays");
        assert!(slot[..12].iter().all(|b| *b == 0xA5), "the record is the title's");
    }

    #[test]
    fn an_owed_slot_reads_the_stand_in_and_the_address_together() {
        // What `stamp_slot` leaves for an owed texture: address, then slot 0.
        let mut mem = [0u8; 48];
        let (base, at) = owned_slot(&mut mem, 0xFF);
        write_words(base, 0x7000_0000_1000, 0, 0);
        let slot = &mem[at..at + 32];
        assert_ne!(u64::from_le_bytes(slot[16..24].try_into().unwrap()), 0, "never published without an address");
        assert_eq!(u32::from_le_bytes(slot[24..28].try_into().unwrap()), 0, "the stand-in");
    }

    /// `+0x4e9b4b2`: the title reused a freed descriptor page and its
    /// allocator's list node (`next = NULL`, then a pointer) now lies over
    /// `+24..+40` of a slot whose stale record still reads as a view. No
    /// stamp write may touch it: the texture slot used to land in `next`.
    #[test]
    fn a_slot_the_title_reused_for_a_list_node_is_left_alone() {
        let mut mem = [0u8; 48];
        let (base, at) = owned_slot(&mut mem, 0x5A);
        mem[at + 24..at + 32].copy_from_slice(&0u64.to_le_bytes()); // node.next = NULL
        let before = mem;
        write_words(base, 0x7000_0000_1000, 0x40, 4);
        tex_lazy::store_slot(base, 4);
        assert_eq!(mem, before, "a NULL list pointer is not an owed stand-in");
        mem[at + 16..at + 24].copy_from_slice(&0x0000_00f3_bad8_cdf8u64.to_le_bytes());
        mem[at + 24..at + 32].copy_from_slice(&0x0000_00f3_bad8_cdf8u64.to_le_bytes()); // node over +16
        let before = mem;
        write_words(base, 0x7000_0000_1000, 0x40, 4);
        assert_eq!(mem, before, "a pointer's high half is not the mark");
    }

    #[test]
    fn a_slot_that_is_not_a_view_is_left_alone() {
        let mem = [0x11u8; 48];
        let base = (mem.as_ptr() as u64 + 7) & !7;
        assert_eq!(stamp_slot(base), Stamp::Nothing);
        assert!(mem.iter().all(|b| *b == 0x11));
    }

    #[test]
    fn a_slot_whose_record_changed_before_stamp_is_left_alone() {
        let mut slot = [0x5Au8; 40];
        let base = (slot.as_mut_ptr() as u64 + 7) & !7;
        let at = (base - slot.as_ptr() as u64) as usize;
        // Write a view tag and inline constant descriptor at +0..+12, then pass
        // a different `expected` record to simulate a concurrent guest overwrite.
        let cbv = [0x4549_5676u32, 0x0010_0000, 0x4001_0000];
        slot[at..at + 12].copy_from_slice(bytemuck::cast_slice(&cbv));
        let expected = [0x4549_5676u32, 0x0020_0000, 0x4001_0000];
        assert_eq!(stamp_slot_with(base, Some(expected)), Stamp::Nothing);
        assert!(slot[at + 16..at + 28].iter().all(|&b| b == 0x5A));
    }

    #[test]
    fn encode_tex_slot_flags_uint_formats_typeless_views_and_stencil_plane() {
        use crate::target::Plane;
        let bit = victory_vulkan::pipeline::UINT_IMAGE_BIT;
        let r32_uint = crate::resource::ResourceDesc::sampled(42, 240, 135);
        let r16_uint = crate::resource::ResourceDesc::sampled(57, 256, 256);
        let r8_uint = crate::resource::ResourceDesc::sampled(62, 64, 64);
        let rgba8_unorm = crate::resource::ResourceDesc::sampled(28, 256, 256);
        let r32_float = crate::resource::ResourceDesc::sampled(41, 256, 256);
        let r32_typeless = crate::resource::ResourceDesc::sampled(39, 240, 135).with_mips_and_flags(1, 0x4);
        let d32_s8 = crate::resource::ResourceDesc::sampled(19, 2560, 1440);
        assert_eq!(encode_tex_slot(0, Some(&r32_uint), Plane::Default, 0), 0);
        assert_eq!(encode_tex_slot(0, Some(&d32_s8), Plane::Stencil, 22), 0);
        assert_eq!(encode_tex_slot(17, Some(&r32_uint), Plane::Default, 0), 17 | bit);
        assert_eq!(encode_tex_slot(17, Some(&r16_uint), Plane::Default, 0), 17 | bit);
        assert_eq!(encode_tex_slot(17, Some(&r8_uint), Plane::Default, 0), 17 | bit);
        assert_eq!(encode_tex_slot(17, Some(&rgba8_unorm), Plane::Default, 0), 17);
        assert_eq!(encode_tex_slot(17, Some(&r32_float), Plane::Default, 0), 17);
        assert_eq!(encode_tex_slot(17, None, Plane::Default, 0), 17);
        // Typeless R32_TYPELESS (39) viewed as R32_UINT (42) sets UINT_IMAGE_BIT;
        // viewed as R32_FLOAT (41) or default (0) stays float.
        assert_eq!(encode_tex_slot(19, Some(&r32_typeless), Plane::Default, 42), 19 | bit);
        assert_eq!(encode_tex_slot(19, Some(&r32_typeless), Plane::Default, 41), 19);
        assert_eq!(encode_tex_slot(19, Some(&r32_typeless), Plane::Default, 0), 19);
        assert_eq!(encode_tex_slot(19, None, Plane::Default, 42), 19 | bit);
        // Combined D32S8 target: Depth SRV stays float, Stencil SRV sets UINT_IMAGE_BIT.
        assert_eq!(encode_tex_slot(23, Some(&d32_s8), Plane::Depth, 21), 23);
        assert_eq!(encode_tex_slot(24, Some(&d32_s8), Plane::Stencil, 22), 24 | bit);
        assert_eq!(encode_tex_slot(25, None, Plane::Stencil, 22), 25 | bit);
        // UAV MipSlice extraction for TEXTURE2D (4) and TEXTURE2DARRAY (5).
        assert_eq!(uav_first_mip(&[42, 4, 3, 0]), 3);
        assert_eq!(uav_first_mip(&[42, 5, 2, 0]), 2);
        assert_eq!(uav_first_mip(&[42, 1, 7, 0]), 0);
    }

    #[test]
    fn stamp_slot_binds_unordered_placed_uav_and_typeless_srv_with_uint_bit() {
        use crate::descriptor::View;
        use crate::resource::{ResourceDesc, create_committed, readback_test_descriptions};
        use crate::target::Plane;

        let bit = victory_vulkan::pipeline::UINT_IMAGE_BIT;
        let (heap, _) = readback_test_descriptions();
        // R32_TYPELESS (39) with ALLOW_UNORDERED_ACCESS (0x4).
        let desc = ResourceDesc::sampled(39, 256, 256).with_mips_and_flags(1, 0x4);
        let mut tex: crate::object::This = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let hr = create_committed(
            std::ptr::null(),
            &heap,
            0,
            &desc,
            0,
            std::ptr::null(),
            &iid,
            &mut tex,
        );
        assert_eq!(hr, 0);
        let res = tex as usize;

        // 1. View::Unordered with uav_desc[0] == 42 (R32_UINT) -> Set 2 slot | UINT_IMAGE_BIT.
        crate::pipeline::vulkan::test_seed_storage_slot(res, 42, 77, Some(desc));
        let mut mem = [0u8; 48];
        let (base, at) = owned_slot(&mut mem, 0);
        let mut uav_desc = [0u32; 10];
        uav_desc[0] = 42;
        uav_desc[1] = 4; // TEXTURE2D
        crate::descriptor::test_record(base, View::Unordered(res, 0, Some(uav_desc)));
        assert_eq!(stamp_slot(base), Stamp::Done);
        let word6 = u32::from_le_bytes(mem[at + 24..at + 28].try_into().unwrap());
        assert_eq!(word6, 77 | bit);

        // 2. View::Shader with srv_desc[0] == 42 (R32_UINT) on R32_TYPELESS (39) -> Set 1 slot | UINT_IMAGE_BIT.
        let mem_key = crate::resource::texture_memory(tex).map(|(p, d)| (p as usize, d));
        crate::pipeline::vulkan::test_seed_sampled_slot_with(res, Plane::Default, 42, 88, mem_key);
        let mut mem2 = [0u8; 48];
        let (base2, at2) = owned_slot(&mut mem2, 0);
        let mut srv_desc = [0u32; 10];
        srv_desc[0] = 42;
        srv_desc[1] = 4; // TEXTURE2D
        crate::descriptor::test_record(base2, View::Shader(res, Some(srv_desc)));
        assert_eq!(stamp_slot(base2), Stamp::Done);
        let word6_srv = u32::from_le_bytes(mem2[at2 + 24..at2 + 28].try_into().unwrap());
        assert_eq!(word6_srv, 88 | bit);

        // 3. View::Placed(true, ...) texture UAV with R32_UINT (42) on R32_TYPELESS (39).
        let placed_addr = 0x0000_5000_1000u64;
        // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
        let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
        let mut view_words = [0u32; 16];
        view_words[0] = 42; // R32_UINT
        view_words[1] = 4; // TEXTURE2D
        view_words[2] = 0; // MipSlice = 0
        view_words[10] = placed_addr as u32;
        view_words[11] = (placed_addr >> 32) as u32;
        let placed_slot = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 5;
        crate::pipeline::vulkan::test_seed_storage_placed_slot(placed_addr, 0, 42, placed_slot, desc);
        let mut mem3 = [0u8; 48];
        let (base3, at3) = owned_slot(&mut mem3, 0);
        crate::descriptor::test_record(base3, View::Placed(true, res_words, view_words));
        assert_eq!(stamp_slot(base3), Stamp::Done);
        let word6_placed = u32::from_le_bytes(mem3[at3 + 24..at3 + 28].try_into().unwrap());
        assert_eq!(word6_placed, placed_slot | bit);

        crate::pipeline::vulkan::forget_texture_slots(res);
        crate::pipeline::vulkan::forget_texture_slots(placed_addr as usize);
        let release: extern "win64" fn(crate::object::This) -> u32 = unsafe {
            let vtbl = *(tex as *const *const usize);
            std::mem::transmute(*vtbl.add(2))
        };
        release(tex);
    }
}
