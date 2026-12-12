//! The float mode both sides of a comparison run with.
//!
//! The reference takes the program's own `FLOAT_MODE` (its `f32` denormal mode
//! applies to every `f32` operation, `victory_isa_ref::Operands::denorm32`);
//! the translation is made for the device `ARCHDIFF_FLOAT_CONTROLS` names and
//! the simulator honours the execution modes it declares:
//!
//! - unset or `radv`: a device offering every denormal mode, 16 and 64 bits
//!   sharing one (RADV on RDNA2, the Steam Deck): `DenormFlushToZero 32`;
//! - `nvidia`: what the RTX 4090 reports (no `f32` mode, `DenormPreserve 16`);
//! - `none`: no float controls (no execution mode at all);
//! - a hex number: [`victory_shader::float_mode::support`] bits.

use victory_shader::float_mode::{self, support};
use victory_shader::native::NativeProgram;

/// The float controls of the device the translation is made for.
pub fn device_bits() -> u32 {
    match std::env::var("ARCHDIFF_FLOAT_CONTROLS").as_deref() {
        Ok("none") => 0,
        Ok("nvidia") => support::STATED | support::PRESERVE16 | support::INDEPENDENT_ALL,
        Ok(hex) if !hex.is_empty() && hex != "radv" => {
            u32::from_str_radix(hex.trim_start_matches("0x"), 16).map_or(support::RADV_LIKE, |b| b | support::STATED)
        }
        _ => support::RADV_LIKE,
    }
}

/// `f` with the reference reading `program`'s denormal mode and translations made for
/// [`device_bits`].
pub fn scoped<T>(program: &NativeProgram, f: impl FnOnce() -> T) -> T {
    let denorm32 = program.float_mode.map_or(3, |m| m.0 >> 4 & 3);
    with_denorm32(denorm32, || float_mode::with_float_controls(device_bits(), f))
}

thread_local! {
    /// The reference's `f32` denormal mode on this thread (`FLOAT_MODE[5:4]`, 3 = keep).
    static DENORM32: std::cell::Cell<u8> = const { std::cell::Cell::new(3) };
}

/// `f` with the reference on this thread running the `f32` denormal mode `field`.
pub fn with_denorm32<T>(field: u8, f: impl FnOnce() -> T) -> T {
    let before = DENORM32.replace(field & 3);
    let out = f();
    DENORM32.set(before);
    out
}

/// The reference's `f32` denormal mode on this thread.
pub(super) fn denorm32_here() -> u8 {
    DENORM32.get()
}

/// A denormal `f32` word as the zero of its sign, when `field` flushes (its bit `keep` is clear:
/// 1 for inputs, 2 for results).
pub(super) fn flush_if(field: u8, keep: u8, w: u32) -> u32 {
    if field & keep == 0 && w & 0x7f80_0000 == 0 { w & 0x8000_0000 } else { w }
}

impl super::native::Native<'_> {
    /// The VOP3 output modifier on a result, then the denormal flush of an `f32` one (the
    /// modifier scales before the result is written, so `0.5 * x` can make a denormal).
    pub(super) fn omod_flushed(&self, name: &str, omod: u8, r: u32) -> u32 {
        let r = super::native_src::omod(name, omod, r);
        if omod != 0 && name.ends_with("_f32") { flush_if(denorm32_here(), 2, r) } else { r }
    }
}
