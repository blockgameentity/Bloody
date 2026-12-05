//! What the card was actually asked to do, against what a title asked for.
//!
//! `CommandBuffer::draw` and `dispatch` return early unless the state Vulkan
//! requires is there -- a rendering pass open and a graphics pipeline bound
//! for a draw, a compute pipeline for a dispatch -- because a console title
//! reaches them when the pipeline it bound never existed on this device. A
//! stream therefore records a draw in every case, and whether any `vkCmdDraw`
//! followed can only be answered here, at the gate.
//!
//! A frame that shows nothing and a frame that works look identical in a
//! submission's counts; these two numbers are what tells them apart.

use std::sync::atomic::{AtomicU64, Ordering};

static DRAWS: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static ISSUED_DRAWS: AtomicU64 = AtomicU64::new(0);
static ISSUED_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// One draw or dispatch put in a command buffer, and whether the card was
/// asked to run it (`recorded`) or the gate refused it.
pub(crate) fn note(recorded: bool, dispatch: bool) {
    let (asked, issued) = if dispatch {
        (&DISPATCHES, &ISSUED_DISPATCHES)
    } else {
        (&DRAWS, &ISSUED_DRAWS)
    };
    asked.fetch_add(1, Ordering::Relaxed);
    if recorded {
        issued.fetch_add(1, Ordering::Relaxed);
    } else {
        // Only the first refusal is kept: the ones after it are the same
        // pass's, and the first is the one a reader has to explain.
        let _ = FIRST_REFUSED.compare_exchange(
            0,
            1 | u64::from(dispatch),
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
    }
}

/// The first draw or dispatch the gate *refused*, as `(was it a dispatch,
/// drawn?, dispatched?)` counts at that moment, or `None` when the card was
/// asked for every one of them.
///
/// The counts say a frame issued fewer draws than the title recorded; they do
/// not say whether it was the first draw of the first pass or the last of the
/// last, and a bring-up that gets one of those wrong looks identical in them.
pub fn first_refused() -> Option<(bool, u64, u64)> {
    let at = FIRST_REFUSED.load(Ordering::Acquire);
    (at > 0).then(|| {
        (
            at & 1 == 1,
            DRAWS.load(Ordering::Acquire),
            DISPATCHES.load(Ordering::Acquire),
        )
    })
}

/// One bit says whether the first refusal was a dispatch; the rest is unused.
static FIRST_REFUSED: AtomicU64 = AtomicU64::new(0);

/// `(a title asked for, the card was asked to run)` for draws.
pub fn draws() -> (u64, u64) {
    (
        DRAWS.load(Ordering::Relaxed),
        ISSUED_DRAWS.load(Ordering::Relaxed),
    )
}

/// `(a title asked for, the card was asked to run)` for dispatches.
pub fn dispatches() -> (u64, u64) {
    (
        DISPATCHES.load(Ordering::Relaxed),
        ISSUED_DISPATCHES.load(Ordering::Relaxed),
    )
}
