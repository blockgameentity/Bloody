//! The portable half of Streamline (`cfg(not(windows))`): shared mode table,
//! portable `UpscaleDispatch` capture types (`D2`), and delegation to Linux NGX.

#[path = "abi.rs"]
pub(crate) mod abi;
#[path = "latewarp_abi.rs"]
pub mod latewarp_abi;
#[path = "plan.rs"]
pub mod plan;

use std::sync::atomic::{AtomicU64, Ordering};

pub use plan::{
    COLOUR, DEPTH, EXPOSURE, MOTION, Mode, OUTPUT, REACTIVE, TRANSPARENCY, Taken, UpscaleDispatch,
};
pub type Upscale = UpscaleDispatch;

static BINK_MOVIES_OPEN: AtomicU64 = AtomicU64::new(0);

/// Whether FidelityFX calls are interposed (`VICTORY_DLSS=1` or `VICTORY_FRAMEGEN=1`).
pub fn serving() -> bool {
    crate::ngx::serving()
}

/// Whether DLSS Super Resolution is currently active on upscale dispatches.
pub fn upscaling() -> bool {
    crate::ngx::upscaling()
}

/// Routes a captured FidelityFX `ffxDispatch` upscale payload to Linux NGX.
pub fn upscale(up: &UpscaleDispatch) -> Taken {
    crate::ngx::upscale(up)
}

/// Releases DLSS resources when the title destroys its FidelityFX context.
pub fn upscaler_destroyed(context: usize) {
    crate::ngx::upscaler_destroyed(context);
}

/// Counts an upscale dispatch forwarded back to the title's own upscaler.
pub fn forwarded() {
    crate::ngx::forwarded();
}

pub fn note_bink_movie() {}

pub fn bink_movie_opened() {
    BINK_MOVIES_OPEN.fetch_add(1, Ordering::Relaxed);
}

pub fn bink_movie_closed() {
    #[allow(deprecated)]
    let _ = BINK_MOVIES_OPEN.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
}
