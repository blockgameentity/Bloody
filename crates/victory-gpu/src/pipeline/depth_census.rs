//! How often the title asks for the two depth states this host does not apply: depth bounds and depth bias.
//! Counts only; nothing here changes what is drawn. `depth_census.*` in `counters-*.json`.
//!
//! * **Depth bounds.** `OMSetDepthBounds(min, max)` is list slot 68 (0x220), 70 (0x230) on newer lists: the title's
//!   state flush (`+0x33390`) calls it with the pair in xmm1/xmm2 whenever the pair changes, (0, 1) included. The test
//!   itself is `DB_DEPTH_CONTROL` bit 3 of the pipeline: a narrow range without that bit does nothing.
//! * **Depth bias.** `PA_SU_SC_MODE_CNTL` bits 11, 12, 13 enable the polygon offset for front faces, back faces and
//!   lines/points. Both values known from w259 (`0x201a40`, `0x201a42`) have 11 and 12 set, so the bits alone do not say
//!   that a bias is in use: the scale and offset (`PA_SU_POLY_OFFSET_*`) do. Where a state block keeps those is not
//!   known, so [`poly_offset`] looks for words shaped like them. A find is a candidate, not a proof.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use crate::sharded::Sharded;

/// Lines per kind (bounds, pipelines): 32 in all, so the ranges of a run's lights cannot crowd out the pipelines.
const LINES: usize = 16;

/// The distinct value sets seen, up to [`LINES`]; after that a caller pays one load.
struct Distinct<T> {
    full: AtomicBool,
    seen: Mutex<Vec<T>>,
}

impl<T: PartialEq> Distinct<T> {
    const fn new() -> Self {
        Self { full: AtomicBool::new(false), seen: Mutex::new(Vec::new()) }
    }

    /// Whether `value` is new and still has a line.
    fn first(&self, value: T) -> bool {
        if self.full.load(Relaxed) {
            return false;
        }
        let mut seen = self.seen.lock();
        if seen.len() >= LINES || seen.contains(&value) {
            return false;
        }
        seen.push(value);
        self.full.store(seen.len() >= LINES, Relaxed);
        true
    }
}

static BOUNDS_CALLS: Sharded = Sharded::new();
static BOUNDS_NARROW: Sharded = Sharded::new();
static BOUNDS_SEEN: Distinct<[u32; 2]> = Distinct::new();
static PIPELINES_SEEN: Distinct<Asked> = Distinct::new();

const NAMES: [&str; 12] = [
    "native.pipelines",
    "native.no_state_block",
    "native.no_depth_word",
    "native.no_raster_word",
    "native.bounds_enable",
    "native.offset_front",
    "native.offset_back",
    "native.offset_para",
    "native.offset_value_candidate",
    "stream.pipelines",
    "stream.bias_nonzero",
    "stream.bounds_enable",
];
static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

fn count(at: usize, yes: bool) {
    if yes {
        COUNTS[at].fetch_add(1, Relaxed);
    }
}

/// `depth_census.*` counters.
pub(crate) fn counts() -> Vec<(String, u64)> {
    let mut out: Vec<_> =
        NAMES.iter().zip(&COUNTS).map(|(name, n)| (format!("depth_census.{name}"), n.load(Relaxed))).collect();
    out.push(("depth_census.bounds_calls".into(), BOUNDS_CALLS.get()));
    out.push(("depth_census.bounds_calls_narrow".into(), BOUNDS_NARROW.get()));
    out
}

/// Whether a range can reject anything: every pair but one that holds all of 0..=1 (a NaN counts as narrow).
fn narrow(min: f32, max: f32) -> bool {
    !(min <= 0.0 && max >= 1.0)
}

/// `OMSetDepthBounds(min, max)` was called.
pub(crate) fn bounds(min: f32, max: f32) {
    BOUNDS_CALLS.add(1);
    if narrow(min, max) {
        BOUNDS_NARROW.add(1);
    }
    if BOUNDS_SEEN.first([min.to_bits(), max.to_bits()]) {
        tracing::info!(min, max, "depth census: the title sets depth bounds (not applied)");
    }
}

/// What one pipeline asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Asked {
    /// `DB_DEPTH_CONTROL` bit 3.
    bounds: bool,
    /// `PA_SU_SC_MODE_CNTL` bits 11..13: front, back, lines and points.
    offset: u32,
    /// Bytes before `tail_end` (negative: after it) and `[clamp, front scale, front offset, back scale, back offset]`.
    values: Option<(isize, [u32; 5])>,
}

fn asked(words: &[u32], tail_end: usize, depth: Option<u32>, raster: Option<u32>) -> Asked {
    Asked {
        bounds: depth.is_some_and(|w| w & 1 << 3 != 0),
        offset: raster.map_or(0, |w| w >> 11 & 7),
        values: poly_offset(words, tail_end),
    }
}

/// The first five words that read as `PA_SU_POLY_OFFSET_CLAMP, _FRONT_SCALE, _FRONT_OFFSET, _BACK_SCALE, _BACK_OFFSET`
/// (consecutive registers, `0x28b7c..=0x28b8c`): floats of a sensible size, the same pair for both faces, not all zero.
fn poly_offset(words: &[u32], tail_end: usize) -> Option<(isize, [u32; 5])> {
    let sane = |w: u32| {
        let size = f32::from_bits(w).abs();
        size == 0.0 || (1e-7..=1e8).contains(&size)
    };
    let zero = |w: u32| w << 1 == 0;
    words.windows(5).enumerate().find_map(|(i, w)| {
        let pairs = w[1..3] == w[3..5] && !(zero(w[1]) && zero(w[2]));
        (pairs && w.iter().all(|&w| sane(w)))
            .then(|| (tail_end as isize - 4 * i as isize, [w[0], w[1], w[2], w[3], w[4]]))
    })
}

/// A native description without a graphics-state block.
pub(super) fn no_state_block() {
    count(1, true);
}

/// A native description's state block, its `DB_DEPTH_CONTROL` and its `PA_SU_SC_MODE_CNTL` where they were found.
pub(super) fn native(words: &[u32], tail_end: usize, depth: Option<u32>, raster: Option<u32>) {
    let asked = asked(words, tail_end, depth, raster);
    count(0, true);
    count(2, depth.is_none());
    count(3, raster.is_none());
    count(4, asked.bounds);
    for face in 0..3 {
        count(5 + face, asked.offset >> face & 1 != 0);
    }
    count(8, asked.values.is_some());
    if PIPELINES_SEEN.first(asked) {
        let floats = asked.values.map(|(_, w)| w.map(f32::from_bits));
        tracing::info!(
            bounds_enable = asked.bounds,
            offset_enables = format_args!("{:#05b}", asked.offset),
            tail_end,
            candidate_before_end = ?asked.values.map(|(at, _)| at),
            clamp_scale_offset_scale_offset = ?floats,
            depth = ?depth.map(|w| format!("{w:#x}")),
            raster = ?raster.map(|w| format!("{w:#x}")),
            "depth census: a pipeline's depth bounds and polygon offset (not applied)"
        );
    }
}

/// A stream's `D3D12_RASTERIZER_DESC`: its `DepthBias` (an integer), `DepthBiasClamp` and `SlopeScaledDepthBias`.
pub(super) fn stream_raster(bias: u32, clamp: u32, slope: u32) {
    count(9, true);
    if bias == 0 && slope << 1 == 0 {
        return;
    }
    count(10, true);
    // Kept in the pipelines' set: the integer bias stands where a register block has its offset.
    if PIPELINES_SEEN.first(Asked { bounds: false, offset: 0, values: Some((0, [clamp, slope, bias, slope, bias])) }) {
        tracing::info!(
            bias = bias as i32,
            clamp = f32::from_bits(clamp),
            slope = f32::from_bits(slope),
            "depth census: a stream pipeline has a depth bias (applied: `depth_bias`)"
        );
    }
}

/// A stream's `D3D12_DEPTH_STENCIL_DESC1` (subobject 21): `DepthBoundsTestEnable` is the word after the 52 bytes of the
/// older description.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_DEPTH_STENCIL_DESC1`.
pub(super) unsafe fn stream_depth1(data: *const u8) {
    // SAFETY: the caller vouches for the 56 bytes.
    count(11, unsafe { data.add(52).cast::<u32>().read_unaligned() } != 0);
}

#[cfg(test)]
#[path = "depth_census_tests.rs"]
mod tests;
