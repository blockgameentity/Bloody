//! Which form of the pointer guard this device can have, settled before anything is translated for it.
//!
//! The flat table ([`victory_shader::guard_flat`], `VICTORY_GUARD_FLAT`) names 64 KiB pages below 64 GiB and one window past
//! that. NVIDIA gives a buffer such an address; another driver may put every buffer near the top of the address space, where
//! the table refuses all of it and the title's memory reads 0. So [`settle`] makes two buffers the way the title's memory gets
//! its own and looks at their addresses. Where the table cannot name them the run uses the bucket directory, exactly as with
//! `VICTORY_GUARD_FLAT=0`: that variable is set for this process, so the emitter and both cache keys follow it, and the
//! translator's sources (whose hash names the shader cache) know nothing of this.
//!
//! What comes later is held to what was settled ([`admit`]): memory the table cannot name is refused with an error,
//! not handed out and read as 0.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use victory_shader::guard_flat;

use crate::device::Device;

const SWITCH: &str = "VICTORY_GUARD_FLAT";

/// Set once [`settle`] found that the flat table serves this device.
static FLAT: AtomicBool = AtomicBool::new(false);

/// Whether the shaders' guard is the flat table and the device was found fit for it.
pub(crate) fn flat() -> bool {
    FLAT.load(Relaxed)
}

/// Whether the switch leaves the flat table on (the words of the emitter's `switch::default_on`).
fn asked(value: Option<&str>) -> bool {
    !value.is_some_and(|v| ["0", "off", "false"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

/// The pad behind a sparse window of `size` bytes and the room to start it on a 4 GiB boundary, 0 for what a buffer of at
/// most `max` bytes (0 = no limit known) has no space for.
pub(crate) fn window_room(size: u64, max: u64) -> (u64, u64) {
    let fits = |bytes: u64| max == 0 || size.saturating_add(bytes) <= max;
    let pad = if fits(victory_shader::emit::SPARSE_PAD_BYTES) { victory_shader::emit::SPARSE_PAD_BYTES } else { 0 };
    (pad, if fits(pad + (4 << 30)) { 4 << 30 } else { 0 })
}

/// Why the flat table cannot serve a device that gave buffers the `(address, bytes)` of `seen` and whose sparse window, when
/// one is asked for, has `(size, the most bytes of a buffer)`.
fn unfit(seen: &[(u64, u64)], window: Option<(u64, u64)>) -> Option<String> {
    if let Some((base, bytes)) = seen.iter().find(|r| !guard_flat::whole(r.0, r.1)) {
        return Some(format!("a buffer of {bytes} bytes is at {base:#x}, not on a 64 KiB page below 64 GiB"));
    }
    let (size, max) = window?;
    let (pad, slack) = window_room(size, max);
    // Without the pad the window's last 4 GiB are refused; without the slack it may start off its boundary.
    (size != 0 && (pad == 0 || slack == 0 || size + pad < 8 << 30))
        .then(|| format!("a sparse window of {size} bytes has no room for its pad and alignment in a buffer of at most {max}"))
}

/// Addresses the driver gives: two host imports of 1 MiB, the size and kind most of the title's memory comes in, or without
/// that extension one upload heap.
fn sample(device: &Device) -> Result<Vec<(u64, u64)>, String> {
    const BYTES: usize = 1 << 20;
    if !device.extensions.external_memory_host {
        // SAFETY: freed below, before the device goes; nothing uses it.
        let mut heap = unsafe { device.heap(crate::resource::Class::Upload, BYTES as u64) }?;
        let seen = heap.address().map(|a| (a, BYTES as u64));
        // SAFETY: made on this device just now and never used.
        unsafe { heap.destroy(device.device()) };
        return seen.map(|s| vec![s]).ok_or_else(|| "an upload heap has no device address".to_owned());
    }
    let layout = std::alloc::Layout::from_size_align(2 * BYTES, 1 << 16).map_err(|e| e.to_string())?;
    // SAFETY: the layout has a size.
    let pages = unsafe { std::alloc::alloc_zeroed(layout) };
    if pages.is_null() {
        return Err("no host memory to import".to_owned());
    }
    let seen = (0..2)
        .map(|i| {
            let (import, memory, buffer) = crate::mirror::import(device, pages as usize + i * BYTES, BYTES as u64)?;
            Ok((import.device_address, crate::mirror::Held::new(device, memory, buffer, import.device_address)))
        })
        .collect::<Result<Vec<_>, String>>();
    let out = seen.as_ref().map(|s| s.iter().map(|(at, _)| (*at, BYTES as u64)).collect()).map_err(Clone::clone);
    // The table does not list them any more: dropping them then frees them now, not at a later retirement.
    if let Ok(held) = &seen {
        held.iter().for_each(|(_, h)| h.unlist());
    }
    drop(seen);
    // SAFETY: allocated above with this layout; the imports over it are gone and no command ever named them.
    unsafe { std::alloc::dealloc(pages, layout) };
    out
}

/// `(clamped window size, tightest sparse buffer limit)` for `unfit`.
fn window_spec(caps: crate::device::SparseCaps, wanted: u64) -> (u64, u64) {
    (caps.clamped_window_bytes(wanted), caps.max_sparse_buffer_bytes())
}

/// Chooses the guard's form for `device`. Call it before the host's wave width is stated, which translation waits for.
pub fn settle(device: &Device) {
    if flat() || !asked(std::env::var(SWITCH).ok().as_deref()) || !crate::command::pointer_check_enabled() {
        return;
    }
    if !device.extensions.buffer_device_address {
        return; // no table of either form: `sanitize::open` says so
    }
    let window = crate::sparse_window::requested()
        .then(|| window_spec(device.extensions.sparse, crate::sparse_window::wanted_bytes()));
    let why = match sample(device) {
        Ok(seen) => unfit(&seen, window),
        Err(e) => Some(format!("no address to judge by: {e}")),
    };
    let Some(why) = why else {
        FLAT.store(true, Relaxed);
        return;
    };
    tracing::warn!(%why, "the guard's flat table cannot serve this device: the bucket directory is used, as with VICTORY_GUARD_FLAT=0");
    // SAFETY: every reader in this process goes through `std::env`, which locks; what a driver thread reads with
    // `getenv` is safe beside it in the C libraries this runs on (glibc since 2.41, Windows). Only an unfit device gets here.
    unsafe { std::env::set_var(SWITCH, "0") };
}

/// [`settle`] for an offline translation, which has no device: NVIDIA's addresses are known to fit (every import of w309..w325,
/// 15,000 of them), and for another adapter a device is made to ask.
pub(crate) fn settle_from_adapter(vendor: u32) {
    const NVIDIA: u32 = 0x10de;
    if vendor == NVIDIA || flat() || !asked(std::env::var(SWITCH).ok().as_deref()) || !crate::command::pointer_check_enabled() {
        return;
    }
    match crate::device::create(c"victory guard form", &[]) {
        Ok(Some(device)) => settle(&device),
        Ok(None) => {}
        Err(e) => tracing::warn!(%e, "no device to choose the guard's form by: these translations use the flat table"),
    }
}

/// Whether memory at `base` may be handed to shaders. `paged`: it must also start on a page, or its first bytes read 0.
pub(crate) fn admit(base: u64, bytes: u64, paged: bool) -> Result<(), String> {
    admit_with(flat(), base, bytes, paged).inspect_err(|e| {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::error!("{e}");
        }
    })
}

fn admit_with(flat: bool, base: u64, bytes: u64, paged: bool) -> Result<(), String> {
    let below = base.checked_add(bytes).is_some_and(|end| end <= u64::from(guard_flat::TOP_HIGH) << 32);
    if !flat || below && (!paged || guard_flat::whole(base, bytes)) {
        return Ok(());
    }
    Err(format!(
        "memory refused: {bytes} bytes at device address {base:#x}, which the guard's flat table cannot name (64 KiB pages below 64 GiB); run with VICTORY_GUARD_FLAT=0"
    ))
}

/// Whether the flat table, when it is the guard's form, serves a sparse window at `base` of `bytes` with its pad.
pub(crate) fn window_ok(base: u64, bytes: u64) -> bool {
    window_ok_with(flat(), base, bytes)
}

fn window_ok_with(flat: bool, base: u64, bytes: u64) -> bool {
    !flat || guard_flat::window(&[(base, bytes)]).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    #[test]
    fn a_4090_keeps_the_flat_table() {
        let seen = [(0x0808_0000, MIB), (0x9_2620_0000, MIB)];
        assert_eq!(unfit(&seen, None), None);
        assert_eq!(unfit(&seen, Some((512 * GIB, 1 << 40))), None);
        assert_eq!(unfit(&seen, Some((512 * GIB, 0))), None, "no limit known");
        assert_eq!(window_room(512 * GIB, 1 << 40), (victory_shader::emit::SPARSE_PAD_BYTES, 4 * GIB));
        assert!(window_ok_with(true, 0x5d_0000_0000, 512 * GIB + victory_shader::emit::SPARSE_PAD_BYTES));
    }

    #[test]
    fn high_or_unaligned_buffers_and_a_cramped_window_take_the_directory() {
        assert!(unfit(&[(0xffff_8001_0000_0000, MIB)], None).is_some(), "the top half of the address space");
        assert!(unfit(&[(1 << 32, MIB), (64 * GIB, MIB)], None).is_some());
        assert!(unfit(&[(64 * GIB - MIB / 2, MIB)], None).is_some(), "across the top");
        assert!(unfit(&[(0x1_0000_1000, MIB)], None).is_some());
        let low = [(1 << 32, MIB)];
        assert!(unfit(&low, Some((512 * GIB, 512 * GIB))).is_some(), "no pad");
        assert!(unfit(&low, Some((512 * GIB, 512 * GIB + victory_shader::emit::SPARSE_PAD_BYTES))).is_some(), "no slack");
        assert!(unfit(&low, Some((2 * GIB, 0))).is_some(), "too small for a window");
        assert_eq!(unfit(&low, Some((0, 0))), None, "no window at all");
    }

    #[test]
    fn later_memory_is_refused_only_where_the_flat_table_is_in_use() {
        for (base, paged, ok) in [
            (1 << 32, true, true),
            (0x1_0000_1000, true, false),
            (0x1_0000_1000, false, true),
            (64 * GIB, true, false),
            (64 * GIB, false, false),
            (u64::MAX - 8, false, false),
        ] {
            assert_eq!(admit_with(true, base, MIB, paged).is_ok(), ok, "{base:#x} {paged}");
            assert!(admit_with(false, base, MIB, paged).is_ok(), "{base:#x}: the directory names any range");
        }
        assert!(!window_ok_with(true, 32 * GIB, 516 * GIB), "a window that starts inside the table");
        assert!(!window_ok_with(true, 0x5d_0001_0000, 516 * GIB));
        assert!(window_ok_with(false, 32 * GIB, 516 * GIB));
    }

    #[test]
    fn sparse_address_space_size_caps_window_room_and_guard() {
        let low = [(1 << 32, MIB)];
        let tight_as = crate::device::SparseCaps {
            address_space_size: 512 * GIB,
            max_buffer_size: 1 << 40,
            ..Default::default()
        };
        let (size, max) = window_spec(tight_as, 512 * GIB);
        assert_eq!((size, max), (512 * GIB, 512 * GIB));
        assert_eq!(window_room(size, max), (0, 0));
        assert!(unfit(&low, Some((size, max))).is_some());

        let no_slack_as = crate::device::SparseCaps {
            address_space_size: 512 * GIB + victory_shader::emit::SPARSE_PAD_BYTES,
            max_buffer_size: 1 << 40,
            ..Default::default()
        };
        let (size, max) = window_spec(no_slack_as, 512 * GIB);
        assert_eq!(window_room(size, max), (victory_shader::emit::SPARSE_PAD_BYTES, 0));
        assert!(unfit(&low, Some((size, max))).is_some());

        let roomy = crate::device::SparseCaps {
            address_space_size: 1 << 40,
            max_buffer_size: 1 << 40,
            ..Default::default()
        };
        let (size, max) = window_spec(roomy, 512 * GIB);
        assert_eq!(window_room(size, max), (victory_shader::emit::SPARSE_PAD_BYTES, 4 * GIB));
        assert_eq!(unfit(&low, Some((size, max))), None);
    }

    #[test]
    fn the_switch_has_the_emitters_words() {
        assert!(asked(None) && asked(Some("1")) && asked(Some("")));
        assert!(!asked(Some("0")) && !asked(Some(" OFF ")) && !asked(Some("false")));
    }
}
