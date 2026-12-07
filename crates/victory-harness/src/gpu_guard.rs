//! Compatibility stubs for the removed per-boot GPU guard.
//!
//! Kernel Xid lines during a run are still surfaced in `report.txt` and
//! `report.json` via [`crate::report::Report::kernel_xid`], while runs are no
//! longer aborted or refused on per-boot GPU strikes or `gpu.STOP`.

use anyhow::Result;

/// No-op compatibility entry point for `victory-soak gpu-check`.
pub fn preflight() -> Result<()> {
    Ok(())
}

/// No-op run watch kept for API compatibility; never aborts a soak run.
#[allow(dead_code)]
pub struct Watch;

#[allow(dead_code)]
impl Watch {
    /// Starts a no-op watch for `child`.
    pub fn start(_child: u32) -> Watch {
        Watch
    }

    /// Always returns `None` so driver log lines never abort a soak run.
    pub fn trouble(&self) -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_and_watch_never_block_or_abort() {
        assert!(preflight().is_ok());
        let watch = Watch::start(std::process::id());
        assert_eq!(watch.trouble(), None);
    }
}
