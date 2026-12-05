//! The floating-point state a guest thread starts in.
//!
//! A thread's x87 control word and MXCSR decide rounding, x87 precision and
//! what happens to denormals, so a thread that starts with the host's
//! defaults computes differently from one the console started. Linux starts
//! a thread with x87 `0x037F` (extended precision); the x64 Windows ABI uses
//! `0x027F` (53-bit double). The console's runtime rounds to nearest, leaves
//! every exception masked, keeps no x87 double-precision control (24-bit) and
//! sets both flush-to-zero and denormals-are-zero in MXCSR. [`FpState::CONSOLE`]
//! is that state; [`apply`] loads it on the calling thread, and [`probe`]
//! reports what is really in the registers under `VICTORY_FP_STATE=1`, once
//! per distinct value, so a thread that starts from something else is visible
//! instead of silent.

/// MXCSR bits 7-12: every exception masked, as both Linux and the console do.
const MXCSR_EXCEPTIONS_MASKED: u32 = 0x1F80;
/// MXCSR bit 6: denormals are zero.
const MXCSR_DAZ: u32 = 1 << 6;
/// MXCSR bit 15: flush to zero.
const MXCSR_FTZ: u32 = 1 << 15;
/// x87 control word bits 0-5 (every exception masked) and bit 6, which the
/// architectural defaults set and the hardware reads back as 1.
const X87_EXCEPTIONS_MASKED: u16 = 0x7F;

/// The rounding MXCSR (bits 13-14) and the x87 control word ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    Nearest = 0,
    Down = 1,
    Up = 2,
    Truncate = 3,
}

/// x87 precision control (control word bits 8-9), as bits of mantissa.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Single = 0,
    Double = 2,
    Extended = 3,
}

impl Precision {
    const fn bits(self) -> u16 {
        (self as u16) << 8
    }
}

/// The MXCSR a thread starts with: `rounding`, every exception masked, and
/// denormals flushed and read as zero when `flush_denormals`. Pure, so the
/// console's value is checked on any CPU.
pub const fn mxcsr(rounding: Rounding, flush_denormals: bool) -> u32 {
    let mut bits = MXCSR_EXCEPTIONS_MASKED | ((rounding as u32) << 13);
    if flush_denormals {
        bits |= MXCSR_FTZ | MXCSR_DAZ;
    }
    bits
}

/// The x87 control word for a precision, every exception masked.
pub const fn x87_control(precision: Precision) -> u16 {
    X87_EXCEPTIONS_MASKED | precision.bits()
}

/// A thread's floating-point control state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FpState {
    /// The x87 control word (precision and exception masks).
    pub x87_control: u16,
    /// MXCSR (rounding, denormal handling, exception masks).
    pub mxcsr: u32,
}

impl FpState {
    /// What the console's runtime leaves in a new thread: round to nearest,
    /// 24-bit x87, flush-to-zero and denormals-are-zero. `0x007F` / `0x9FC0`.
    pub const CONSOLE: FpState = FpState {
        x87_control: x87_control(Precision::Single),
        mxcsr: mxcsr(Rounding::Nearest, true),
    };

    /// The x64 Windows ABI's: 53-bit x87, no denormal flushing. `0x027F` /
    /// `0x1F80` -- what the host would give a thread on Windows.
    pub const ABI: FpState = FpState {
        x87_control: x87_control(Precision::Double),
        mxcsr: mxcsr(Rounding::Nearest, false),
    };
}

/// Loads `state` into the calling thread's FP control registers. A no-op
/// off x86-64, where there is no x87 or MXCSR to load.
#[cfg(target_arch = "x86_64")]
pub fn apply(state: FpState) {
    let (x87, mxcsr) = (state.x87_control, state.mxcsr);
    // SAFETY: loads two control registers from locals, clears the pending x87
    // exception flags first so a stale one cannot trap on the load.
    unsafe {
        std::arch::asm!(
            "fnclex",
            "fldcw [{x87}]",
            "ldmxcsr [{mxcsr}]",
            x87 = in(reg) &x87,
            mxcsr = in(reg) &mxcsr,
            options(nostack, preserves_flags),
        )
    };
}

/// See [`apply`]: nothing to load off x86-64.
#[cfg(not(target_arch = "x86_64"))]
pub fn apply(_state: FpState) {}

/// The calling thread's FP state, read back from the registers.
#[cfg(target_arch = "x86_64")]
pub fn current() -> FpState {
    let (mut x87, mut mxcsr): (u16, u32) = (0, 0);
    // SAFETY: stores both control registers into locals.
    unsafe {
        std::arch::asm!("fnstcw [{x87}]", x87 = in(reg) &mut x87, options(nostack, preserves_flags));
        std::arch::asm!("stmxcsr [{mxcsr}]", mxcsr = in(reg) &mut mxcsr, options(nostack, preserves_flags));
    }
    FpState {
        x87_control: x87,
        mxcsr,
    }
}

/// `VICTORY_FP_STATE`: report the calling thread's FP state (`1`; `0` off).
fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VICTORY_FP_STATE").is_some_and(|v| v != "0" && v != "false")
    })
}

/// Distinct states already reported. Eight is more than the three a thread
/// can start from (host default, ABI, console); a ninth distinct value is
/// dropped rather than flooding the log.
const SLOTS: usize = 8;
static SEEN: [std::sync::atomic::AtomicU64; SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; SLOTS];

/// Logs the calling thread's FP state once per distinct value, when
/// `VICTORY_FP_STATE` is set: one line per value seen in the whole process,
/// with both registers in hex, so `grep -c` on it counts distinct states.
#[cfg(target_arch = "x86_64")]
pub fn probe() {
    use std::sync::atomic::{AtomicU64, Ordering};
    if !enabled() {
        return;
    }
    let state = current();
    // Bit 63 marks an occupied slot; x87 and MXCSR leave it free.
    let key = 1u64 << 63 | u64::from(state.x87_control) << 32 | u64::from(state.mxcsr);
    if SEEN.iter().any(|s| s.load(Ordering::Relaxed) == key) {
        return;
    }
    let claimed = SEEN.iter().any(|s: &AtomicU64| {
        s.compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    });
    if !claimed {
        return;
    }
    let (x87, mxcsr) = (state.x87_control, state.mxcsr);
    if state == FpState::CONSOLE {
        tracing::info!(
            x87 = format_args!("{x87:#06x}"),
            mxcsr = format_args!("{mxcsr:#06x}"),
            "guest thread FP state: the console's"
        );
    } else {
        tracing::warn!(
            x87 = format_args!("{x87:#06x}"),
            mxcsr = format_args!("{mxcsr:#06x}"),
            console = format_args!(
                "{:#06x}/{:#06x}",
                FpState::CONSOLE.x87_control,
                FpState::CONSOLE.mxcsr
            ),
            "guest thread FP state: not the console's"
        );
    }
}

/// See [`probe`]: no MXCSR to read off x86-64.
#[cfg(not(target_arch = "x86_64"))]
pub fn probe() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_console_state_is_round_to_nearest_with_flushing() {
        let console = FpState::CONSOLE;
        assert_eq!(console.mxcsr, 0x9FC0);
        assert_eq!(console.x87_control, 0x007F);
        // Rounding bits 13-14 are zero, both denormal bits are set, and
        // every exception is masked.
        assert_eq!(console.mxcsr & 0b11 << 13, 0, "round to nearest");
        assert_eq!(
            console.mxcsr & (MXCSR_FTZ | MXCSR_DAZ),
            MXCSR_FTZ | MXCSR_DAZ
        );
        assert_eq!(
            console.mxcsr & MXCSR_EXCEPTIONS_MASKED,
            MXCSR_EXCEPTIONS_MASKED
        );
        assert_eq!(
            console.x87_control & 0x0F00,
            0,
            "no double-precision control"
        );
    }

    #[test]
    fn every_rounding_mode_lands_in_bits_13_and_14() {
        for (mode, bits) in [
            (Rounding::Nearest, 0x0000),
            (Rounding::Down, 0x2000),
            (Rounding::Up, 0x4000),
            (Rounding::Truncate, 0x6000),
        ] {
            assert_eq!(mxcsr(mode, false) & 0x6000, bits, "{mode:?}");
        }
        // The default, with no flushing: what the host gives a thread today.
        assert_eq!(mxcsr(Rounding::Nearest, false), 0x1F80);
    }

    #[test]
    fn x87_precision_control_names_the_mantissa() {
        assert_eq!(x87_control(Precision::Single), 0x007F);
        assert_eq!(x87_control(Precision::Double), 0x027F);
        assert_eq!(x87_control(Precision::Extended), 0x037F);
        assert_eq!(FpState::ABI.x87_control, 0x027F);
        assert_eq!(FpState::ABI.mxcsr, 0x1F80);
    }

    #[test]
    fn applying_the_console_state_reads_back_as_written() {
        // Runs on any x86-64 host CPU: only control registers, no title code.
        let saved = current();
        apply(FpState::CONSOLE);
        assert_eq!(current(), FpState::CONSOLE);
        apply(FpState::ABI);
        assert_eq!(current(), FpState::ABI);
        apply(saved);
    }
}
