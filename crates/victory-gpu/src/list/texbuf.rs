//! Buffer-form UAV views of texture resources (`VICTORY_UAV_TEX_BUFFER`: default = small linear textures only, `=1` every one, `=0` none).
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

/// Which texture UAVs get tagged (`VICTORY_UAV_TEX_BUFFER`; the emitter, `victory-spirv-emit`
/// `emitter/texbuf.rs`, reads the variable with the same rule, and both are keyed in the shader
/// caches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// `=0`.
    Off,
    /// Default: only the proven case, a one-texel-high, mip-less 2D texture of at most
    /// [`EXPOSURE_MAX_WIDTH`] texels (the 5x1 exposure/grade texture). A larger or taller texture
    /// stays address 0, as before the switch.
    Exposure,
    /// `=1`: every plain 2D one-layer texture of a served format.
    All,
}

/// Widest texture the default mode tags. The exposure texture is 5x1; 64 leaves room for a
/// per-view-class array without reaching a real image.
pub(super) const EXPOSURE_MAX_WIDTH: u32 = 64;

#[cold]
fn init_mode(slot: &std::sync::atomic::AtomicU8) -> Mode {
    let m = mode_for(std::env::var_os("VICTORY_UAV_TEX_BUFFER").as_deref());
    let tag = match m {
        Mode::Off => 1,
        Mode::Exposure => 2,
        Mode::All => 3,
    };
    slot.store(tag, std::sync::atomic::Ordering::Relaxed);
    m
}

#[inline]
pub(super) fn mode() -> Mode {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::Exposure,
        3 => Mode::All,
        _ => init_mode(&MODE),
    }
}

fn mode_for(value: Option<&std::ffi::OsStr>) -> Mode {
    match value.and_then(std::ffi::OsStr::to_str) {
        Some("0") => Mode::Off,
        Some("1") => Mode::All,
        _ => Mode::Exposure,
    }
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
/// `+12` (0 = untouched).
///
/// A texture view that already has a real device address (`dev_addr != 0`: a *placed* texture
/// over title memory) is never tagged. Its byte length is the texture's `buffer_byte_size`, 0,
/// so a tagged word `+24` without a width in `+12` made the shader's tag test fail (`flag &&
/// width != 0`) while the typed-buffer path still decoded the word's kind bits as a format code
/// (the stamped log2 texel size at bits 24..26): a buffer-form load of memory a texture view
/// aliases (what the ped skinning programs do) converted its data wrongly. That was the
/// `at-92` clothing damage of the first default-on run. Counted per outcome (`uav.tex_*`).
pub(super) fn apply(
    key: u64,
    encoded: u32,
    desc: Option<&crate::resource::ResourceDesc>,
    view_dxgi: u32,
    dev_addr: u64,
    first_mip: u32,
) -> (u32, u32) {
    apply_with(mode(), key, encoded, desc, view_dxgi, dev_addr, first_mip)
}

fn apply_with(
    mode: Mode,
    key: u64,
    encoded: u32,
    desc: Option<&crate::resource::ResourceDesc>,
    view_dxgi: u32,
    dev_addr: u64,
    first_mip: u32,
) -> (u32, u32) {
    let image = desc.and_then(|d| d.vulkan_image().ok());
    if dev_addr != 0 {
        if let (Some(img), true) = (&image, mode != Mode::Off) {
            if small(img.width, img.height, desc.map_or(1, |d| d.mip_count())) {
                note(&PLACED_SMALL, "placed texture UAV with a device address stays untagged", key, img.width, img.height, view_dxgi);
            }
        }
        return (encoded, 0);
    }
    let format = (view_dxgi != 0)
        .then(|| victory_vulkan::format::from_console(view_dxgi))
        .flatten()
        .or(image.as_ref().map(|i| i.format));
    let tagged = (|| {
        if mode == Mode::Off || first_mip != 0 {
            return None;
        }
        let (d, img) = (desc?, image.as_ref()?);
        if mode == Mode::Exposure && !small(img.width, img.height, d.mip_count()) {
            return None;
        }
        tag(encoded, format?.as_raw(), d.dimension(), d.array_layers(), img.width)
    })();
    let shape = image.as_ref().map_or((0, 0), |i| (i.width, i.height));
    let mips = desc.map_or(1, |d| d.mip_count());
    match tagged {
        Some((word, width)) => {
            note(&TAGGED, "texture UAV tagged as a buffer-form view", key, shape.0, shape.1, view_dxgi);
            (word, width)
        }
        None => {
            let warn = should_warn_untagged(mode, shape.0, shape.1, mips);
            note_untagged_level(key, shape, view_dxgi, warn);
            (encoded, 0)
        }
    }
}

/// Whether an untagged address-0 texture UAV is unexpected and warrants a WARN.
/// In `Mode::Exposure` (the default paired with `victory-spirv-emit`), regular
/// 2D UAV images (e.g. 1920x1080, 2048x2048) are intentionally left untagged,
/// so only exposure-shaped UAVs that failed to tag (or `Mode::All`/`Mode::Off`)
/// log at WARN; everything else stays counted in `uav.tex_addr0` at DEBUG.
fn should_warn_untagged(mode: Mode, width: u32, height: u32, mips: u32) -> bool {
    match mode {
        Mode::Exposure => small(width, height, mips),
        Mode::All | Mode::Off => true,
    }
}

/// The default mode's shape: one texel row, at most [`EXPOSURE_MAX_WIDTH`] wide, one mip
/// (`mips` is the description's count; the first-mip argument of a placed view passes 0).
fn small(width: u32, height: u32, mips: u32) -> bool {
    height == 1 && width != 0 && width <= EXPOSURE_MAX_WIDTH && mips <= 1
}

static TAGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLACED_SMALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts one outcome and logs the first of each kind (the exposure texture shows up here
/// when it is tagged, or in `uav.tex_placed_small` when its device address keeps it out).
fn note(counter: &std::sync::atomic::AtomicU64, what: &str, key: u64, w: u32, h: u32, view_dxgi: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    if counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::info!(key = format_args!("{key:#x}"), width = w, height = h, dxgi = view_dxgi, "{what} (first)");
    }
}

type Tally = FxHashMap<(u64, u32, u32, u32), u64>;

static ADDR0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    let get = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
    out.push(("uav.tex_addr0".to_string(), get(&ADDR0)));
    out.push(("uav.tex_tagged".to_string(), get(&TAGGED)));
    out.push(("uav.tex_placed_small".to_string(), get(&PLACED_SMALL)));
}

static UNTAGGED: Mutex<Option<(Tally, Instant)>> = Mutex::new(None);

/// Counts a texture UAV stamped with address 0 and no tag: counted in `counters`
/// (`uav.tex_addr0`) and logged every 10 s (top 8 by count) at WARN when unexpected
/// (or DEBUG when `Mode::Exposure` intentionally skipped a full-size 2D texture).
fn note_untagged_level(key: u64, (w, h): (u32, u32), view_dxgi: u32, warn: bool) {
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
    if warn {
        tracing::warn!(
            resources = tally.len(),
            top = ?said,
            "texture UAVs stamped with address 0 failed to tag (buffer-form stores/loads through them are dropped)"
        );
    } else {
        tracing::debug!(
            resources = tally.len(),
            top = ?said,
            "non-exposure 2D texture UAVs left untagged under VICTORY_UAV_TEX_BUFFER=exposure"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_selects_a_mode() {
        use std::ffi::OsStr;
        assert_eq!(mode_for(None), Mode::Exposure, "unset: the narrow default");
        assert_eq!(mode_for(Some(OsStr::new("exposure"))), Mode::Exposure);
        assert_eq!(mode_for(Some(OsStr::new("1"))), Mode::All);
        assert_eq!(mode_for(Some(OsStr::new("0"))), Mode::Off);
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
        for mode in [Mode::Exposure, Mode::All] {
            // Placed texture UAV with a real device address keeps its untagged word6 and byte_size.
            let (word_placed, w_placed) = apply_with(mode, 0x10000, enc, Some(&desc), 2, 0x7000_0000, 0);
            assert_eq!((word_placed, w_placed), (enc, 0));
            // Non-zero mip slice stays untagged so mip-0 width is never stamped for a smaller mip.
            let (word_mip, w_mip) = apply_with(mode, 0x10000, enc, Some(&desc), 2, 0, 1);
            assert_eq!((word_mip, w_mip), (enc, 0));
            // Committed address-0 mip-0 texture UAV is tagged with TEXBUF_BIT and its width.
            let (word_ok, w_ok) = apply_with(mode, 0x10000, enc, Some(&desc), 2, 0, 0);
            assert_ne!(word_ok & TEXBUF_BIT, 0, "{mode:?}");
            assert_eq!(w_ok, 5);
        }
        // `=0`: address-0 mip-0 stays untagged.
        let (word_off, w_off) = apply_with(Mode::Off, 0x10000, enc, Some(&desc), 2, 0, 0);
        assert_eq!((word_off, w_off), (enc, 0));
    }

    /// The default tags the exposure texture's shape and nothing bigger: a 1280x720 or a 32x16 UAV
    /// texture (the top of the untagged tally of every run) keeps address 0 and its plain word.
    #[test]
    fn the_default_tags_only_a_small_one_row_texture() {
        let _serial = crate::test_serial::lock();
        let enc = 7 | victory_vulkan::pipeline::IMAGE_DIM_2D;
        let tagged = |w: u64, h: u32, mode| {
            let desc = crate::resource::ResourceDesc::sampled(2, w, h);
            apply_with(mode, 1, enc, Some(&desc), 2, 0, 0).0 & TEXBUF_BIT != 0
        };
        assert!(tagged(5, 1, Mode::Exposure), "the 5x1 exposure texture");
        assert!(tagged(64, 1, Mode::Exposure));
        assert!(!tagged(65, 1, Mode::Exposure), "wider than the cap");
        assert!(!tagged(32, 16, Mode::Exposure), "more than one row");
        assert!(!tagged(1280, 720, Mode::Exposure));
        assert!(tagged(32, 16, Mode::All) && tagged(1280, 720, Mode::All), "`=1` keeps the wide form");
        let mipped = crate::resource::ResourceDesc::sampled(2, 8, 1).with_mips_and_flags(3, 0);
        assert_eq!(apply_with(Mode::Exposure, 1, enc, Some(&mipped), 2, 0, 0).0 & TEXBUF_BIT, 0, "a mip chain");
    }

    #[test]
    fn warn_level_matches_expected_untagged_policy() {
        let _serial = crate::test_serial::lock();
        // Default Mode::Exposure intentionally skips regular 2D UAV images (no false WARN).
        assert!(!should_warn_untagged(Mode::Exposure, 1920, 1080, 1));
        assert!(!should_warn_untagged(Mode::Exposure, 3840, 2160, 1));
        assert!(!should_warn_untagged(Mode::Exposure, 2048, 2048, 1));
        // Exposure-shaped texture that failed to tag (e.g. non-zero mip or bad format) still WARNs.
        assert!(should_warn_untagged(Mode::Exposure, 5, 1, 1));
        assert!(should_warn_untagged(Mode::Exposure, 64, 1, 1));
        // Mode::All and Mode::Off always WARN on untagged texture UAVs.
        assert!(should_warn_untagged(Mode::All, 1920, 1080, 1));
        assert!(should_warn_untagged(Mode::Off, 1920, 1080, 1));
    }
}
