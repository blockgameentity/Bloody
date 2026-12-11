//! NaN/Inf and range probes, device half (`VICTORY_RANGE_PROBE`, PLAN §24 R4).
//!
//! The classification and the report are portable and live in
//! [`victory_formats::range_probe`]: what a count of NaN or of infinity means
//! for a given console pixel format, and the summary and table a hint log
//! prints. What is missing is one thing — somewhere to read the numbers from.
//!
//! A reduction would be a compute dispatch after a pass's last write into its
//! destination image, writing into a storage buffer (one record per pass: nan,
//! inf, min, max and the unit count), a copy into a readback buffer, and a wait
//! for it at the frame's end. That whole side is deliberately absent rather
//! than half-wired: [`open`] is the constructor and it answers `None`, so a run
//! with the switch set lists its passes and prints `not probed` instead of a
//! number no device produced. See [`Reductions`] for exactly what would land
//! where.
//!
//! Completely inert when the switch is unset: one `OnceLock` check.

use std::ffi::OsStr;
use std::sync::OnceLock;

use victory_formats::range_probe::{Pass, Stats};

/// The switch this behaves under.
pub const SWITCH: &str = "VICTORY_RANGE_PROBE";

/// Whether a switch's value turns it on: set, and neither empty nor `0`.
fn is_on(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether `VICTORY_RANGE_PROBE` asks for the report, read once.
///
/// Unset is inert: no pass is recorded and nothing is dispatched.
pub fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| is_on(std::env::var_os(SWITCH).as_deref()))
}

/// The device side of a probe: the storage buffer a reduction writes, its
/// readback twin, the compute pipeline and the fence that says the readback is
/// done. Nothing implements this yet — that absence is the seam, and it is
/// left here rather than filled in with a call that no device answers:
///
/// * **Where it would be created** — beside the other per-device probes, from
///   [`open`], when [`asked`] is true and a device exists.
/// * **Where a pass would be named** — the pass table already numbers and names
///   every dispatch of a presented frame (`frame_dump`), so a `Pass` here is
///   that index and name plus the destination image's DXGI format and extent.
/// * **Where the dispatch would go** — after the pass's last write into that
///   image, in the recorded stream (`record`), which is where a barrier is
///   already placed; the readback's fence is waited with the frame's other
///   timeline waits, not on its own.
/// * **What it would produce** — [`Stats`] per pass, which
///   [`victory_formats::range_probe::Report`] renders. A format whose channels
///   are not floats gets no NaN count however the device reads it
///   ([`victory_formats::range_probe::Reduction::counts_nan`]), so an integer
///   image is skipped before it costs a dispatch.
pub trait Reductions {
    /// Runs one pass's reduction, or `None` when the readback did not arrive.
    fn reduce(&mut self, pass: &Pass) -> Option<Stats>;
}

/// The constructor: `Some` when `VICTORY_RANGE_PROBE` is set and the device
/// half could be made. Today it is always `None` — the buffer, the pipeline and
/// the readback described on [`Reductions`] are not written.
pub fn open() -> Option<Box<dyn Reductions>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_empty_and_zero_are_inert() {
        let _serial = crate::test_serial::lock();
        assert!(!is_on(None));
        assert!(!is_on(Some(OsStr::new(""))));
        assert!(!is_on(Some(OsStr::new("0"))));
    }

    #[test]
    fn any_other_value_asks_for_the_report() {
        let _serial = crate::test_serial::lock();
        for value in ["1", "true", "yes", "2"] {
            assert!(is_on(Some(OsStr::new(value))), "{value}");
        }
    }

    #[test]
    fn the_device_half_is_a_seam_and_says_so() {
        let _serial = crate::test_serial::lock();
        // Nothing makes a buffer: the constructor is the documented, unused
        // place where the device side would land.
        assert!(open().is_none());
        assert_eq!(SWITCH, "VICTORY_RANGE_PROBE");
    }
}
