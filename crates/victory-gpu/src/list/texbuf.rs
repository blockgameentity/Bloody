//! Buffer-form UAV views of texture resources (`VICTORY_UAV_TEX_BUFFER=1`, off by default).
//!
//! A title UAV whose resource is a texture (not a buffer) has no host address, so the stamp
//! wrote address 0 and any `buffer_store_format_*` through it was dropped by the pointer guard
//! with no trace (`PS_ResetExposure`'s 5x1 `R32G32B32A32_FLOAT` exposure texture, read back by
//! `PS_CompositeNMBNoise` with `image_load`). With the switch on, such a slot is *tagged*: word
//! `+24` carries the Set 2 storage-image slot, [`TEXBUF_BIT`] and the texel size, word `+12` the
//! image width; shaders built with the switch (`victory-spirv-emit` `emitter/texbuf.rs`) turn
//! the access into an image write/read of the same `VkImage` the SRV of the resource names.
//!
//! Without the switch the slot keeps address 0 and every texture UAV stamped with it is counted
//! per resource and logged every 10 s ([`note_untagged`]) so the silent drop shows up.

use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_vulkan::pipeline::{TEXBUF_BIT, TEXBUF_DWORDS_SHIFT};

/// Whether tagging is on (`VICTORY_UAV_TEX_BUFFER=1`, opt-in). The emitter
/// (`victory-spirv-emit` `emitter/texbuf.rs`) reads the variable with the same rule, and both
/// are keyed in the shader caches.
pub(super) fn enabled() -> bool {
    enabled_for(std::env::var_os("VICTORY_UAV_TEX_BUFFER").as_deref())
}

fn enabled_for(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// log2 of the texel bytes of a `VkFormat` raw value the tagged path serves: any uncompressed
/// colour format of 1, 2, 4, 8 or 16 bytes per texel (the storage image does the channel
/// conversion). `None` for block-compressed, depth/stencil and odd sizes.
pub(super) fn texel_log2(format_raw: i32) -> Option<u32> {
    victory_vulkan::format::color_texel_log2(format_raw)
}

/// The tagged word `+24` and the width for a slot already encoded as `encoded` (a Set 2 slot
/// plus dimension/uint bits), or `None` when the resource is not a plain 2D one-layer texture
/// of a served format. `dimension` is D3D12's (3 = 2D).
pub(super) fn tag(encoded: u32, format_raw: i32, dimension: u32, layers: u32, width: u32) -> Option<(u32, u32)> {
    let log2 = texel_log2(format_raw)?;
    if encoded == 0 || dimension != 3 || layers != 1 || width == 0 {
        return None;
    }
    Some((encoded | TEXBUF_BIT | (log2 << TEXBUF_DWORDS_SHIFT), width))
}

/// Applies [`tag`] to a UAV texture view's stamp: returns the word to stamp and the width for
/// `+12` (0 = untouched). Placed texture UAVs that already have a real device address (`dev_addr
/// != 0`) keep their untagged address and `total_sz` byte length — tagging them without replacing
/// `+12` would divert buffer-form accesses into out-of-bounds `(i % total_sz, i / total_sz)` image
/// coordinates. Counts address-0 views that stay untagged.
pub(super) fn apply(
    key: u64,
    encoded: u32,
    desc: Option<&crate::resource::ResourceDesc>,
    view_dxgi: u32,
    dev_addr: u64,
    first_mip: u32,
) -> (u32, u32) {
    apply_with(enabled(), key, encoded, desc, view_dxgi, dev_addr, first_mip)
}

fn apply_with(
    on: bool,
    key: u64,
    encoded: u32,
    desc: Option<&crate::resource::ResourceDesc>,
    view_dxgi: u32,
    dev_addr: u64,
    first_mip: u32,
) -> (u32, u32) {
    if dev_addr != 0 {
        return (encoded, 0);
    }
    let image = desc.and_then(|d| d.vulkan_image().ok());
    let format = (view_dxgi != 0)
        .then(|| victory_vulkan::format::from_console(view_dxgi))
        .flatten()
        .or(image.as_ref().map(|i| i.format));
    let tagged = (|| {
        if !on || first_mip != 0 {
            return None;
        }
        let (d, img) = (desc?, image.as_ref()?);
        tag(encoded, format?.as_raw(), d.dimension(), d.array_layers(), img.width)
    })();
    match tagged {
        Some((word, width)) => (word, width),
        None => {
            let shape = image.as_ref().map_or((0, 0), |i| (i.width, i.height));
            note_untagged(key, shape, view_dxgi);
            (encoded, 0)
        }
    }
}

type Tally = FxHashMap<(u64, u32, u32, u32), u64>;

static ADDR0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("uav.tex_addr0".to_string(), ADDR0.load(std::sync::atomic::Ordering::Relaxed)));
}

static UNTAGGED: Mutex<Option<(Tally, Instant)>> = Mutex::new(None);

/// Counts a texture UAV stamped with address 0 and no tag: a buffer-form access through it is
/// dropped. Logged every 10 s (top 8 by count) and into `counters` (`uav.tex_addr0`).
pub(super) fn note_untagged(key: u64, (w, h): (u32, u32), view_dxgi: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    ADDR0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut guard = UNTAGGED.lock();
    let (tally, last) = guard.get_or_insert_with(|| (Tally::default(), Instant::now()));
    *tally.entry((key, w, h, view_dxgi)).or_default() += 1;
    if last.elapsed() < Duration::from_secs(10) {
        return;
    }
    *last = Instant::now();
    let mut top: Vec<_> = tally.iter().map(|(k, n)| (*n, *k)).collect();
    top.sort_unstable_by(|a, b| b.cmp(a));
    let said: Vec<String> = top
        .iter()
        .take(8)
        .map(|(n, (k, w, h, f))| format!("{k:#x} {w}x{h} dxgi {f} x{n}"))
        .collect();
    tracing::warn!(
        resources = tally.len(),
        top = ?said,
        "texture UAVs stamped with address 0 (buffer-form stores/loads through them are dropped; VICTORY_UAV_TEX_BUFFER=1 tags them)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tagging_is_off_unless_the_switch_is_one() {
        use std::ffi::OsStr;
        assert!(!enabled_for(None));
        assert!(enabled_for(Some(OsStr::new("1"))));
        assert!(!enabled_for(Some(OsStr::new("0"))));
    }

    #[test]
    fn tags_a_linear_float4_texture() {
        let _serial = crate::test_serial::lock();
        let enc = 7 | victory_vulkan::pipeline::IMAGE_DIM_2D;
        let (word, w) = tag(enc, 109, 3, 1, 5).unwrap();
        assert_eq!(w, 5);
        assert_ne!(word & TEXBUF_BIT, 0);
        assert_eq!(word & 0x3ffff, 7);
        assert_eq!((word >> TEXBUF_DWORDS_SHIFT) & 7, 4);
        assert_eq!(word & victory_vulkan::pipeline::UINT_IMAGE_BIT, 0);
    }

    #[test]
    fn keeps_the_uint_bit_and_refuses_the_rest() {
        let _serial = crate::test_serial::lock();
        let enc = 9 | victory_vulkan::pipeline::UINT_IMAGE_BIT;
        let (word, _) = tag(enc, 98, 3, 1, 4096).unwrap();
        assert_ne!(word & victory_vulkan::pipeline::UINT_IMAGE_BIT, 0);
        assert_eq!((word >> TEXBUF_DWORDS_SHIFT) & 7, 2);
        assert!(tag(0, 109, 3, 1, 5).is_none(), "no storage slot");
        assert!(tag(enc, 109, 4, 1, 5).is_none(), "3D");
        assert!(tag(enc, 109, 3, 2, 5).is_none(), "array");
        assert!(tag(enc, 145, 3, 1, 5).is_none(), "BC7 block format");
        assert!(tag(enc, 126, 3, 1, 5).is_none(), "depth");
        assert_eq!(tag(enc, 37, 3, 1, 5).map(|t| (t.0 >> TEXBUF_DWORDS_SHIFT) & 7), Some(2), "R8G8B8A8_UNORM, 4 bytes");
        assert_eq!(tag(enc, 97, 3, 1, 5).map(|t| (t.0 >> TEXBUF_DWORDS_SHIFT) & 7), Some(3), "R16G16B16A16_SFLOAT, 8 bytes");
        assert!(tag(enc, 109, 3, 1, 0).is_none(), "no width");
    }

    #[test]
    fn tag_bits_do_not_overlap_the_slot_or_dimension() {
        let _serial = crate::test_serial::lock();
        use victory_vulkan::pipeline::{IMAGE_DIM_MASK, SAMPLED_COUNT, UINT_IMAGE_BIT};
        let used = (SAMPLED_COUNT - 1) | IMAGE_DIM_MASK | UINT_IMAGE_BIT;
        let mine = TEXBUF_BIT | (7 << TEXBUF_DWORDS_SHIFT);
        assert_eq!(used & mine, 0);
    }

    #[test]
    fn apply_leaves_placed_dev_addr_and_nonzero_mip_untagged() {
        let _serial = crate::test_serial::lock();
        let desc = crate::resource::ResourceDesc::sampled(2, 5, 1); // 5x1 R32G32B32A32_FLOAT
        let enc = 7 | victory_vulkan::pipeline::IMAGE_DIM_2D;
        // Placed texture UAV with a real device address keeps its untagged word6 and byte_size.
        let (word_placed, w_placed) = apply_with(true, 0x10000, enc, Some(&desc), 2, 0x7000_0000, 0);
        assert_eq!((word_placed, w_placed), (enc, 0));
        // Non-zero mip slice stays untagged so mip-0 width is never stamped for a smaller mip.
        let (word_mip, w_mip) = apply_with(true, 0x10000, enc, Some(&desc), 2, 0, 1);
        assert_eq!((word_mip, w_mip), (enc, 0));
        // Committed address-0 mip-0 texture UAV is tagged with TEXBUF_BIT and its width when enabled.
        let (word_ok, w_ok) = apply_with(true, 0x10000, enc, Some(&desc), 2, 0, 0);
        assert_ne!(word_ok & TEXBUF_BIT, 0);
        assert_eq!(w_ok, 5);
        // When off, address-0 mip-0 stays untagged.
        let (word_off, w_off) = apply_with(false, 0x10000, enc, Some(&desc), 2, 0, 0);
        assert_eq!((word_off, w_off), (enc, 0));
    }
}
