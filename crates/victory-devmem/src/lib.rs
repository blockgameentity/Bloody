//! `VICTORY_DEVMEM`: title buffers in GPU memory (design: `docs/design/devmem.md`).
//!
//! This crate is the pure half: no Vulkan, no mprotect. The host glue lives in
//! `victory-gpu::devmem` and feeds it events (a submission read or wrote a
//! range, the title's CPU touched a granule, the GPU went idle) and executes
//! the [`Action`]s it answers.

pub mod arena;
pub mod bitmap;
pub mod coherence;
pub mod dirty;
#[cfg(windows)]
mod dirty_win;
pub mod epoch;
pub mod exec;
pub mod park;
mod park_sys;
#[cfg(test)]
mod park_multi_tests;
#[cfg(windows)]
pub mod winmem;
pub mod ledger;
pub mod policy;
pub mod title;
pub mod uma;
pub mod vram;
pub mod vram_tiles;
pub mod vram_tiles_alias;

/// The unit everything is tracked in: the console's 64 KiB page.
pub const GRANULE: u64 = 64 << 10;

/// `VICTORY_DEVMEM`: unset/`0` off, `census` records and reports only (behaviour
/// neutral), `1` places ranges the policy accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Census,
    On,
}

impl Mode {
    pub fn parse(v: Option<&str>) -> Mode {
        match v.map(str::trim) {
            None | Some("") | Some("0") | Some("off") => Mode::Off,
            Some("census") => Mode::Census,
            Some(_) => Mode::On,
        }
    }
}

/// What the host must do, in order, answered by [`coherence::Coherence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Copy the granule host -> VRAM (staged), then protect the title's views.
    Upload { granule: u64 },
    /// Wait for the GPU to be past the last write, copy VRAM -> host, unprotect.
    Readback { granule: u64 },
    /// Point the import table back at the host pages (restamp descriptors).
    Rehost { granule: u64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("census")), Mode::Census);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
    }
}
