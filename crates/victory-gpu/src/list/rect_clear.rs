//! `ClearRenderTargetView` / `ClearDepthStencilView` with rectangles and with
//! views of one mip or array slice (D3D12 semantics), and the counters that say
//! how many of each the title made.
//!
//! The warnings this replaces ("a title depth clear of rectangles clears the
//! whole view", "a pass target names a mip or array slice of its resource")
//! turn into `clear_rects.*` and `target_subviews.*` in `counters-*.json`:
//! `recorded` / `view` are the handled cases; `disabled` counts the same calls
//! under `VICTORY_CLEAR_RECTS=0` / `VICTORY_TARGET_SUBVIEWS=0` (the old whole-view
//! behaviour), where they are said (bounded) as before.

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vulkan::clear_area::{ClearArea, Outcome, plan_area, subviews_enabled};

use crate::object::This;

static RECORDED: AtomicU64 = AtomicU64::new(0);
static WHOLE: AtomicU64 = AtomicU64::new(0);
static EMPTY: AtomicU64 = AtomicU64::new(0);
static DISABLED: AtomicU64 = AtomicU64::new(0);
static SUB_VIEW: AtomicU64 = AtomicU64::new(0);
static DEPTH: AtomicU64 = AtomicU64::new(0);
static COLOUR: AtomicU64 = AtomicU64::new(0);
static POINTS: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("clear_rects.recorded", &RECORDED),
        ("clear_rects.covering_whole_view", &WHOLE),
        ("clear_rects.empty_dropped", &EMPTY),
        ("clear_rects.disabled", &DISABLED),
        ("clear_rects.depth", &DEPTH),
        ("clear_rects.colour", &COLOUR),
        ("clear_rects.of_sub_view", &SUB_VIEW),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
    let (sub, base, fallback) = crate::target::attach::counts();
    out.push(("target_subviews.sub_view".to_owned(), sub));
    out.push(("target_subviews.base_view".to_owned(), base));
    out.push(("target_subviews.fallback".to_owned(), fallback));
    out.push(("target_subviews.named_by_title".to_owned(), POINTS.load(Relaxed)));
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

/// A pass over a view that names a mip or slice was asked for (counted for the report).
pub(crate) fn note_named_sub_view() {
    register();
    POINTS.fetch_add(1, Relaxed);
}

/// What `clear_target` records for one title clear of `rects` on the view
/// `view` of `extent` texels at `(mip, layer)`: `None` = nothing to clear;
/// otherwise the area to carry (`None` inside = the old whole-image clear,
/// with both switches off).
pub(crate) fn area_for(
    view: u64,
    extent: (u32, u32),
    sub: (u32, u32),
    rects: &[[i32; 4]],
    depth: bool,
) -> Option<Option<ClearArea>> {
    register();
    let (outcome, area) = plan_area(view, extent, sub, rects);
    match outcome {
        Outcome::Nothing => {
            EMPTY.fetch_add(1, Relaxed);
            return None;
        }
        Outcome::Covering => {
            WHOLE.fetch_add(1, Relaxed);
        }
        Outcome::Rects => {
            RECORDED.fetch_add(1, Relaxed);
            if depth { &DEPTH } else { &COLOUR }.fetch_add(1, Relaxed);
        }
        Outcome::Ignored => {
            let n = DISABLED.fetch_add(1, Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::warn!(n, rects = rects.len(), first = ?rects.first(),
                    "a title clear of rectangles clears the whole view (VICTORY_CLEAR_RECTS=0)");
            }
        }
        Outcome::Plain => {}
    }
    if (sub.0 != 0 || sub.1 != 0) && subviews_enabled() {
        SUB_VIEW.fetch_add(1, Relaxed);
    }
    Some(area)
}

/// The D3D12 `RECT`s of a clear call as `[left, top, right, bottom]`.
///
/// # Safety
///
/// `rects` must point at `count` rectangles, or be null.
pub(crate) unsafe fn read_rects(count: u32, rects: *const super::Rect) -> smallvec::SmallVec<[[i32; 4]; 4]> {
    if count == 0 || rects.is_null() {
        return smallvec::SmallVec::new();
    }
    // SAFETY: the caller vouches for `count` rectangles.
    unsafe { std::slice::from_raw_parts(rects, count as usize) }
        .iter()
        .map(|r| [r.left, r.top, r.right, r.bottom])
        .collect()
}

/// Reports a colour/depth clear's key facts (bounded), for a run's log.
pub(crate) fn say(this: This, depth: bool, rects: &[[i32; 4]], sub: (u32, u32)) {
    use std::sync::atomic::AtomicU64;
    static SAID: AtomicU64 = AtomicU64::new(0);
    if rects.is_empty() && sub == (0, 0) {
        return;
    }
    let n = SAID.fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(n, list = format_args!("{:#x}", this as usize), depth, rects = rects.len(), first = ?rects.first(), mip = sub.0, slice = sub.1,
            "a title clear of rectangles or of a mip/slice view is recorded as such");
    }
}
