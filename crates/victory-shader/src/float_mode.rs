//! The console's per-program float mode and the host's float controls.
//!
//! Every native program record carries the `FLOAT_MODE` byte its `PGM_RSRC1`
//! is programmed with (record `+0x44`, [`crate::native`]): bits `[1:0]` the
//! `f32` rounding mode, `[3:2]` the `f16`/`f64` one (0 = nearest even), `[5:4]`
//! the `f32` denormal mode and `[7:6]` the `f16`/`f64` one. A denormal mode is
//! two bits: bit 0 lets denormal *inputs* through, bit 1 denormal *results*
//! (0 flushes both, 3 keeps both). The D3D12 default, and every program of the
//! title's archive, is `0xc0`: `f32` denormals flushed in and out, `f16`/`f64`
//! denormals kept (census: `archdiff::tests_float_mode`).
//!
//! The host side is `VK_KHR_shader_float_controls` (core 1.2): a device that
//! offers `shaderDenormFlushToZeroFloat32` takes `OpExecutionMode
//! DenormFlushToZero 32`, and then flushes as the console does with no
//! per-instruction cost. A device that does not (the RTX 4090 reports neither
//! flush nor preserve for `f32`) keeps today's translation. What the device
//! offers is stated once by the backend ([`set_float_controls`], from the
//! queried properties) and is part of every shader cache key
//! ([`key_suffix`]), so a module made for one device is never served to another.

use std::sync::atomic::{AtomicU32, Ordering};

/// The `FLOAT_MODE` byte of one native program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FloatMode(pub u8);

/// One denormal mode field: what a float instruction does with denormals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Denorm {
    /// 0: denormal inputs and results are flushed to a zero of the same sign.
    Flush,
    /// 1: denormal inputs are used, denormal results flushed.
    FlushResults,
    /// 2: denormal inputs are flushed, denormal results kept.
    FlushInputs,
    /// 3: denormals are kept, in and out.
    Keep,
}

impl Denorm {
    fn of(bits: u8) -> Denorm {
        match bits & 3 {
            0 => Denorm::Flush,
            1 => Denorm::FlushResults,
            2 => Denorm::FlushInputs,
            _ => Denorm::Keep,
        }
    }

    /// Whether a denormal input is read as a zero.
    pub fn flushes_inputs(self) -> bool {
        matches!(self, Denorm::Flush | Denorm::FlushInputs)
    }

    /// Whether a denormal result is written as a zero.
    pub fn flushes_results(self) -> bool {
        matches!(self, Denorm::Flush | Denorm::FlushResults)
    }
}

impl FloatMode {
    /// The D3D12 default: `f32` denormals flushed, `f16`/`f64` kept, nearest even.
    pub const D3D: FloatMode = FloatMode(0xc0);

    /// The `f32` denormal mode (`[5:4]`).
    pub fn denorm32(self) -> Denorm {
        Denorm::of(self.0 >> 4)
    }

    /// The `f16` and `f64` denormal mode (`[7:6]`).
    pub fn denorm16_64(self) -> Denorm {
        Denorm::of(self.0 >> 6)
    }

    /// The `f32` rounding mode (`[1:0]`, 0 = nearest even).
    pub fn round32(self) -> u8 {
        self.0 & 3
    }

    /// The `f16`/`f64` rounding mode (`[3:2]`).
    pub fn round16_64(self) -> u8 {
        self.0 >> 2 & 3
    }
}

/// What the device offers of `VK_KHR_shader_float_controls`, as bits.
pub mod support {
    /// `shaderDenormFlushToZeroFloat16/32/64`.
    pub const FTZ16: u32 = 1 << 0;
    pub const FTZ32: u32 = 1 << 1;
    pub const FTZ64: u32 = 1 << 2;
    /// `shaderDenormPreserveFloat16/32/64`.
    pub const PRESERVE16: u32 = 1 << 3;
    pub const PRESERVE32: u32 = 1 << 4;
    pub const PRESERVE64: u32 = 1 << 5;
    /// `denormBehaviorIndependence`: `32_BIT_ONLY` (16 and 64 share one mode).
    pub const INDEPENDENT_32: u32 = 1 << 6;
    /// `denormBehaviorIndependence`: `ALL` (every width on its own).
    pub const INDEPENDENT_ALL: u32 = 1 << 7;
    /// `shaderSignedZeroInfNanPreserveFloat16/32/64`.
    pub const INFNAN16: u32 = 1 << 8;
    pub const INFNAN32: u32 = 1 << 9;
    pub const INFNAN64: u32 = 1 << 10;
    /// Set whenever a backend stated the support, so "stated: nothing" differs
    /// from "never stated".
    pub const STATED: u32 = 1 << 31;
    /// An AMD-like device (RADV on RDNA2, the Steam Deck): every mode, 16 and 64 sharing one.
    pub const RADV_LIKE: u32 = STATED | FTZ16 | FTZ32 | FTZ64 | PRESERVE16 | PRESERVE32 | PRESERVE64 | INDEPENDENT_32 | INFNAN16 | INFNAN32 | INFNAN64;
}

/// The execution modes a module declares: `(execution mode, bit width)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub modes: Vec<(Mode, u32)>,
}

/// A SPIR-V denormal execution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// `DenormPreserve` (4459).
    Preserve,
    /// `DenormFlushToZero` (4460).
    FlushToZero,
}

impl Plan {
    /// Whether the module flushes `f32` denormals in and out by execution mode.
    pub fn flushes32(&self) -> bool {
        self.modes.contains(&(Mode::FlushToZero, 32))
    }

    /// The plan for a module that declares `f16` (`has16`) and `f64` (`has64`)
    /// types: a width it never uses is left out where the device's
    /// independence allows it (`ALL`: each on its own; `32_BIT_ONLY`: the
    /// `f16`/`f64` pair only when neither is used; `NONE`: never).
    pub fn trimmed(&self, bits: u32, has16: bool, has64: bool) -> Plan {
        let keep = |w: u32| match w {
            16 if bits & support::INDEPENDENT_ALL != 0 => has16,
            64 if bits & support::INDEPENDENT_ALL != 0 => has64,
            16 | 64 if bits & support::INDEPENDENT_32 != 0 => has16 || has64,
            _ => true,
        };
        Plan { modes: self.modes.iter().copied().filter(|&(_, w)| keep(w)).collect() }
    }
}

/// The mode a field asks for, if Vulkan has one: a mixed field (flush one side
/// only) has none, and keeps the driver's default.
fn wanted(d: Denorm) -> Option<Mode> {
    match d {
        Denorm::Flush => Some(Mode::FlushToZero),
        Denorm::Keep => Some(Mode::Preserve),
        Denorm::FlushResults | Denorm::FlushInputs => None,
    }
}

fn offered(bits: u32, mode: Mode, width: u32) -> bool {
    use support::*;
    let bit = match (mode, width) {
        (Mode::FlushToZero, 16) => FTZ16,
        (Mode::FlushToZero, 32) => FTZ32,
        (Mode::FlushToZero, 64) => FTZ64,
        (Mode::Preserve, 16) => PRESERVE16,
        (Mode::Preserve, 32) => PRESERVE32,
        _ => PRESERVE64,
    };
    bits & bit != 0
}

/// The execution modes a program of `mode` gets on a device offering `bits`.
///
/// Each width is declared only where the device offers that mode, and the
/// device's `denormBehaviorIndependence` is honoured: `32_BIT_ONLY` takes the
/// `f16` and `f64` modes together or not at all, `NONE` takes all three widths
/// with one mode or nothing. A program with no stated mode (a test's) gets none.
pub fn plan(mode: Option<FloatMode>, bits: u32) -> Plan {
    use support::*;
    let Some(mode) = mode else { return Plan::default() };
    let (w32, w16_64) = (wanted(mode.denorm32()), wanted(mode.denorm16_64()));
    let mut modes = Vec::new();
    if bits & INDEPENDENT_ALL != 0 {
        if let Some(m) = w32.filter(|&m| offered(bits, m, 32)) {
            modes.push((m, 32));
        }
        for width in [16, 64] {
            if let Some(m) = w16_64.filter(|&m| offered(bits, m, width)) {
                modes.push((m, width));
            }
        }
    } else if bits & INDEPENDENT_32 != 0 {
        if let Some(m) = w32.filter(|&m| offered(bits, m, 32)) {
            modes.push((m, 32));
        }
        if let Some(m) = w16_64.filter(|&m| offered(bits, m, 16) && offered(bits, m, 64)) {
            modes.extend([(m, 16), (m, 64)]);
        }
    } else if let Some(m) = w32.filter(|&m| Some(m) == w16_64 && [16, 32, 64].iter().all(|&w| offered(bits, m, w))) {
        modes.extend([(m, 16), (m, 32), (m, 64)]);
    }
    modes.sort_by_key(|&(_, w)| w);
    Plan { modes }
}

static STATED_BITS: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The device's float controls ([`support`] bits), as its backend queried them.
pub fn set_float_controls(bits: u32) {
    STATED_BITS.store(bits | support::STATED, Ordering::Relaxed);
}

fn env_float_controls() -> (bool, u32) {
    // 0 unset, 1 off ("0"), 2 parsed.
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static BITS: AtomicU32 = AtomicU32::new(0);
    let state = STATE.load(Ordering::Acquire);
    if state == 0 {
        let raw = std::env::var("VICTORY_FLOAT_CONTROLS").ok();
        let off = raw.as_deref().is_some_and(|v| v == "0");
        let bits = if off {
            0
        } else {
            raw.as_deref()
                .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
                .map_or(0, |b| if b == 0 { 0 } else { b | support::STATED })
        };
        BITS.store(bits, Ordering::Relaxed);
        STATE.store(if off { 1 } else { 2 }, Ordering::Release);
        return (off, bits);
    }
    (state == 1, BITS.load(Ordering::Acquire))
}

/// The float controls translations are made for: this thread's override, else
/// what a backend stated, else `VICTORY_FLOAT_CONTROLS=<hex bits>`, else none
/// (no execution mode: the translation every device takes).
pub fn float_controls() -> u32 {
    // `VICTORY_FLOAT_CONTROLS=0`: never declare a mode, whatever the device offers.
    let (off, env_bits) = env_float_controls();
    if off {
        return 0;
    }
    if let Some(bits) = HERE.with(std::cell::Cell::get) {
        return bits;
    }
    match STATED_BITS.load(Ordering::Relaxed) {
        0 => env_bits,
        bits => bits,
    }
}

/// Whether a backend (or the environment) stated the float controls yet.
pub fn float_controls_stated() -> bool {
    let (off, _) = env_float_controls();
    off || float_controls() & support::STATED != 0
}

/// `f` with this thread's float controls stated as `bits`.
pub fn with_float_controls<T>(bits: u32, f: impl FnOnce() -> T) -> T {
    let before = HERE.with(|c| c.replace(Some(bits)));
    let out = f();
    HERE.with(|c| c.set(before));
    out
}

/// The cache-key part: empty when no mode can be declared, else `-fc<hex>`
/// of the support bits that decide a plan.
pub fn key_suffix() -> String {
    let bits = float_controls() & !support::STATED;
    if bits == 0 { String::new() } else { format!("-fc{bits:02x}") }
}

#[cfg(test)]
mod tests {
    use super::support::*;
    use super::*;

    const NVIDIA_4090: u32 = STATED | PRESERVE16 | INDEPENDENT_ALL;

    #[test]
    fn the_d3d_mode_reads_as_flushed_f32_and_kept_f16() {
        let m = FloatMode::D3D;
        assert_eq!(m.denorm32(), Denorm::Flush);
        assert_eq!(m.denorm16_64(), Denorm::Keep);
        assert_eq!((m.round32(), m.round16_64()), (0, 0));
        assert!(Denorm::FlushInputs.flushes_inputs() && !Denorm::FlushInputs.flushes_results());
        assert!(Denorm::FlushResults.flushes_results() && !Denorm::FlushResults.flushes_inputs());
    }

    #[test]
    fn a_radv_like_device_flushes_f32_and_keeps_f16_and_f64_together() {
        let p = plan(Some(FloatMode::D3D), RADV_LIKE);
        assert_eq!(p.modes, vec![(Mode::Preserve, 16), (Mode::FlushToZero, 32), (Mode::Preserve, 64)]);
        assert!(p.flushes32());
    }

    #[test]
    fn the_4090_offers_no_f32_mode_and_keeps_today_s_f32() {
        let p = plan(Some(FloatMode::D3D), NVIDIA_4090);
        assert_eq!(p.modes, vec![(Mode::Preserve, 16)]);
        assert!(!p.flushes32());
    }

    #[test]
    fn thirty_two_bit_only_takes_f16_and_f64_together_or_not_at_all() {
        let bits = STATED | FTZ32 | PRESERVE16 | INDEPENDENT_32;
        assert_eq!(plan(Some(FloatMode::D3D), bits).modes, vec![(Mode::FlushToZero, 32)]);
    }

    #[test]
    fn no_independence_takes_one_mode_for_every_width_or_none() {
        let bits = STATED | FTZ16 | FTZ32 | FTZ64 | PRESERVE16 | PRESERVE32 | PRESERVE64;
        assert!(plan(Some(FloatMode::D3D), bits).modes.is_empty(), "f32 flush and f16 keep cannot share");
        let all_flush = plan(Some(FloatMode(0x00)), bits);
        assert_eq!(all_flush.modes, vec![(Mode::FlushToZero, 16), (Mode::FlushToZero, 32), (Mode::FlushToZero, 64)]);
    }

    #[test]
    fn mixed_fields_and_unstated_programs_get_no_mode() {
        assert!(plan(Some(FloatMode(0x10 | 0xc0)), RADV_LIKE).modes.iter().all(|&(_, w)| w != 32));
        assert!(plan(None, RADV_LIKE).modes.is_empty());
        assert!(plan(Some(FloatMode::D3D), 0).modes.is_empty());
    }

    #[test]
    fn unused_widths_are_left_out_where_independence_allows() {
        let radv = plan(Some(FloatMode::D3D), RADV_LIKE);
        assert_eq!(radv.trimmed(RADV_LIKE, false, false).modes, vec![(Mode::FlushToZero, 32)]);
        assert_eq!(radv.trimmed(RADV_LIKE, true, false), radv, "32_BIT_ONLY keeps the pair");
        let nv = plan(Some(FloatMode::D3D), NVIDIA_4090);
        assert!(nv.trimmed(NVIDIA_4090, false, true).modes.is_empty());
        assert_eq!(nv.trimmed(NVIDIA_4090, true, false), nv);
    }

    #[test]
    fn the_key_follows_the_device() {
        assert_eq!(with_float_controls(0, key_suffix), "");
        let radv = with_float_controls(RADV_LIKE, key_suffix);
        let nv = with_float_controls(NVIDIA_4090, key_suffix);
        assert!(!radv.is_empty() && !nv.is_empty() && radv != nv);
    }
}
