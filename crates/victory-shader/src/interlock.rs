//! Primitive-ordered pixel shading (POPS) and `VK_EXT_fragment_shader_interlock`.
//!
//! The console runs some pixel programs in primitive order per pixel: overlapping
//! fragments enter the program's UAV read-modify-write section one after another, in
//! the order their primitives were drawn (D3D12 rasterizer ordered views). The hardware
//! marks such a program in `DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER` (bit 16 on
//! GFX10; `SPI_SHADER_PGM_RSRC2_PS.LOAD_COLLISION_WAVEID`, bit 25, is set with it).
//! Measured over the title's `shaders.rpf` (12,101 pixel program records): exactly ten
//! carry the bit, both registers, and they are the ten `PS_PedTexturedCutOutTint_Zero`
//! builds `code_patch/pops.rs` already knows by code hash. The bit is the detection;
//! no hash list is involved.
//!
//! The host spelling is `SPV_EXT_fragment_shader_interlock`
//! (`FragmentShaderPixelInterlockEXT`, `PixelInterlockOrderedEXT`, Begin/End around the
//! program). It needs the `fragmentShaderPixelInterlock` device feature, so a
//! translation depends on the device: the backend states it ([`set_supported`]) and it is
//! part of the SPIR-V cache folder ([`key_suffix`], `-il`). `VICTORY_INTERLOCK=0` keeps the
//! old unordered translation; a device without the feature gets it too (counted in
//! [`unsupported`]).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// `DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER`.
pub const DB_PRIMITIVE_ORDERED: u32 = 1 << 16;

/// `SPI_SHADER_PGM_RSRC2_PS.LOAD_COLLISION_WAVEID` (the collision wave id arrives in an SGPR).
pub const RSRC2_LOAD_COLLISION_WAVEID: u32 = 1 << 25;

/// Whether a pixel program's `DB_SHADER_CONTROL` makes it primitive ordered.
pub fn is_pops(db_shader_control: u32) -> bool {
    db_shader_control & DB_PRIMITIVE_ORDERED != 0
}

/// The device's answer: 0 not stated, 1 no, 2 yes.
static DEVICE: AtomicU8 = AtomicU8::new(0);
static ORDERED: AtomicU64 = AtomicU64::new(0);
static UNSUPPORTED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// States whether the device has `fragmentShaderPixelInterlock` (a backend, once).
pub fn set_supported(on: bool) {
    DEVICE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Whether a backend has stated the device's answer.
pub fn stated() -> bool {
    DEVICE.load(Ordering::Relaxed) != 0 || HERE.with(std::cell::Cell::get).is_some()
}

/// Whether the device has the feature (this thread's override, else the backend's
/// answer; none stated = no).
pub fn supported() -> bool {
    if let Some(on) = HERE.with(std::cell::Cell::get) {
        return on;
    }
    match DEVICE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => false,
    }
}

/// `VICTORY_INTERLOCK=0`: translate POPS programs as before.
#[inline]
pub fn switch_on() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => switch_init(&STATE),
    }
}

#[cold]
fn switch_init(state: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_INTERLOCK").map_or(true, |v| v.trim() != "0");
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether a POPS program gets the interlock: the device has it and the switch is on.
#[inline]
pub fn enabled() -> bool {
    switch_on() && supported()
}

/// `f` with this thread's device answer stated as `on`.
pub fn with_supported<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let before = HERE.with(|c| c.replace(Some(on)));
    let out = f();
    HERE.with(|c| c.set(before));
    out
}

/// The SPIR-V cache folder part: `-il` when POPS programs are made with the interlock.
pub fn key_suffix() -> &'static str {
    if enabled() { "-il" } else { "" }
}

/// A POPS program was translated with the interlock.
pub fn note_ordered() {
    ORDERED.fetch_add(1, Ordering::Relaxed);
}

/// A POPS program was translated without it (device lacks the feature, or the switch is off).
pub fn note_unordered() {
    if switch_on() {
        UNSUPPORTED.fetch_add(1, Ordering::Relaxed);
    }
}

/// POPS programs translated in this process with the interlock.
pub fn ordered() -> u64 {
    ORDERED.load(Ordering::Relaxed)
}

/// POPS programs translated in this process on a device without the feature (`interlock.unsupported`).
pub fn unsupported() -> u64 {
    UNSUPPORTED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_16_of_db_shader_control_is_the_marker() {
        assert!(is_pops(0x0001_0240));
        assert!(!is_pops(0x0000_1050));
        assert!(!is_pops(0x0000_0010));
    }

    #[test]
    fn the_device_decides_the_key() {
        with_supported(true, || assert!(enabled() || !switch_on()));
        with_supported(false, || {
            assert!(!enabled());
            assert_eq!(key_suffix(), "");
        });
    }
}
