//! What the title asks for and this host leaves out without a word: `RSSetShadingRate`, and the fields of a stream
//! pipeline's blend and raster descriptions that nothing reads. Counts only; nothing here changes what is drawn.
//! `ignored_census.*` in `counters-*.json`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::{object::This, sharded::Sharded};

/// `D3D12_SHADING_RATE` as `x << 2 | y`, each 0..=2 (1, 2 or 4 pixels): 11 slots, the last for anything else.
static RATES: [Sharded; 12] = [const { Sharded::new() }; 12];
/// Calls with a combiner other than `PASSTHROUGH`: the rate then also depends on the primitive or an image.
static COMBINED: Sharded = Sharded::new();

const NAMES: [&str; 7] = [
    "stream.alpha_to_coverage",
    "stream.independent_blend",
    "stream.logic_op",
    "stream.depth_clip_off",
    "stream.line_or_multisample",
    "stream.forced_samples",
    "stream.conservative",
];
static STREAMS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

/// `ignored_census.*` counters.
pub(crate) fn counts() -> Vec<(String, u64)> {
    let mut out: Vec<_> =
        NAMES.iter().zip(&STREAMS).map(|(name, n)| (format!("ignored_census.{name}"), n.load(Relaxed))).collect();
    for (rate, n) in RATES.iter().enumerate() {
        let name = if rate == 11 { "other".into() } else { format!("{}x{}", 1 << (rate >> 2), 1 << (rate & 3)) };
        // 3, 7: no such rate.
        if rate & 3 != 3 || rate == 11 {
            out.push((format!("ignored_census.shading_rate.{name}"), n.get()));
        }
    }
    out.push(("ignored_census.shading_rate.combined".into(), COMBINED.get()));
    out
}

/// `RSSetShadingRate(rate, combiners)`: counted, not applied (every pixel is shaded).
pub(crate) extern "win64" fn shading_rate(_: This, rate: u32, combiners: *const [u32; 2]) {
    let known = rate <= 10 && rate & 3 != 3;
    RATES[if known { rate as usize } else { 11 }].add(1);
    // SAFETY: null, or the two combiners of the call.
    if unsafe { combiners.as_ref() }.is_some_and(|both| *both != [0, 0]) {
        COMBINED.add(1);
    }
}

fn count(at: usize, yes: bool) {
    if yes {
        STREAMS[at].fetch_add(1, Relaxed);
    }
}

/// The fields of a `D3D12_BLEND_DESC` that `stream_state::blend` leaves out.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_BLEND_DESC` (2 + 8 x 10 words).
pub(super) unsafe fn blend(data: *const u8) {
    // SAFETY: the caller vouches for the description.
    let words = unsafe { data.cast::<[u32; 82]>().read_unaligned() };
    let (targets, _) = words[2..].as_chunks::<10>();
    count(0, words[0] != 0);
    // Another target's blending is now applied by `stream_state::blend_rest` (`pipeline::independent_blend`);
    // keep counting here for comparison. The write mask (last word) is applied too.
    count(1, words[1] != 0 && targets[1..].iter().any(|t| (t[0] | targets[0][0]) != 0 && t[..8] != targets[0][..8]));
    count(2, targets[0][1] != 0);
}

/// The fields of a `D3D12_RASTERIZER_DESC` that `raster_mode::stream` leaves out.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_RASTERIZER_DESC` (11 words).
pub(super) unsafe fn raster(data: *const u8) {
    // SAFETY: the caller vouches for the description.
    let words = unsafe { data.cast::<[u32; 11]>().read_unaligned() };
    // `words[6]` (`DepthClipEnable`) is now applied by `pipeline::depth_clip`; keep counting here for comparison.
    count(3, words[6] == 0);
    count(4, words[7] != 0 || words[8] != 0);
    count(5, words[9] != 0);
    count(6, words[10] != 0);
}

#[cfg(test)]
#[path = "ignored_census_tests.rs"]
mod tests;
