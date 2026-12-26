//! The depth bias of the title's stream pipelines (`D3D12_RASTERIZER_DESC`'s `DepthBias`, `DepthBiasClamp`,
//! `SlopeScaledDepthBias`), which was read and dropped until 2026-12-26: ~8,600 pipelines a run state one, shadow casters
//! by their values (1 with slope 1; slope 1.81..2.27 with clamp 0.00225..0.00375).
//!
//! Dynamic state in the numbers of `victory_vulkan::raster::bias`: one slot of `super::dynamic`'s block holds the bias or
//! "off", so whatever is bound next, in this pass or another, undoes it. No pipeline differs by its bias. A native
//! description's offset is not known (`depth_census`) and not applied.
//!
//! `VICTORY_DEPTH_BIAS=0`: off for every draw, the picture until then. Counters `depth_bias.*`; the first 32 different
//! ones a run binds are logged by name.

use std::sync::OnceLock;

use parking_lot::Mutex;
use victory_vulkan::dynamic::DynamicState;
use victory_vulkan::raster::{DepthBias, bias::for_host};

use super::draw_state::{Shaders, State};
use crate::sharded::Sharded;

fn parse(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off"))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_DEPTH_BIAS").ok().as_deref()))
}

const NAMES: [&str; 8] =
    ["pipelines", "binds", "binds.clamped", "binds.no_colour", "binds.no_depth", "binds.d16", "binds.d24", "binds.d32f"];
static COUNTS: [Sharded; NAMES.len()] = [const { Sharded::new() }; NAMES.len()];

/// `depth_bias.*` counters.
pub(crate) fn counts() -> Vec<(String, u64)> {
    NAMES.iter().zip(&COUNTS).map(|(name, n)| (format!("depth_bias.{name}"), n.get())).collect()
}

/// `DepthBias`, `DepthBiasClamp` and `SlopeScaledDepthBias` as the description holds them.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_RASTERIZER_DESC`.
pub(super) unsafe fn stream(data: *const u8) -> [u32; 3] {
    // SAFETY: the caller vouches for the description; these follow its fill mode, cull mode and front face.
    unsafe { data.add(12).cast::<[u32; 3]>().read_unaligned() }
}

/// A description's three words as `f32` bits of this host's constant, clamp and slope, for a pipeline that draws into the
/// console's depth format `dxgi` (0: none stated); `None` for no bias.
pub(super) fn described([bias, clamp, slope]: [u32; 3], dxgi: u32) -> Option<[u32; 3]> {
    let stated = DepthBias::from_d3d12(bias as i32 as f32, f32::from_bits(clamp), f32::from_bits(slope));
    let host = for_host(stated, dxgi)?;
    COUNTS[0].add(1);
    Some([host.constant, host.clamp, host.slope].map(f32::to_bits))
}

/// The one call of `state`: its bias, or none.
pub(super) fn state(state: &State, has_depth: bool) -> DynamicState {
    state_in(enabled(), state, has_depth)
}

fn state_in(on: bool, state: &State, has_depth: bool) -> DynamicState {
    match state.depth_bias {
        Some(bits) if on && has_depth => {
            let [constant, clamp, slope] = bits.map(f32::from_bits);
            DynamicState::DepthBias { constant, clamp, slope }
        }
        _ => DynamicState::DepthBiasEnable(false),
    }
}

/// Counts a bind of a pipeline with a bias, by the pass it is bound in.
pub(crate) fn note_bind(state: &State) {
    use ash::vk::Format as F;
    let Some([_, clamp, _]) = state.depth_bias else {
        return;
    };
    COUNTS[1].add(1);
    if clamp << 1 != 0 {
        COUNTS[2].add(1);
    }
    let Some(formats) = state.formats.as_ref() else {
        return;
    };
    if formats.0.is_empty() {
        COUNTS[3].add(1);
    }
    COUNTS[match formats.1.map(F::from_raw) {
        None => 4,
        Some(F::D16_UNORM | F::D16_UNORM_S8_UINT) => 5,
        Some(F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT) => 6,
        Some(_) => 7,
    }]
    .add(1);
}

/// How many different biased pipelines a run names.
const NAMED: usize = 32;

/// The first bind of a pipeline with a bias: names it, unless it was named or [`NAMED`] were.
pub(super) fn note_first_bind(shaders: &Shaders, bias: [u32; 3]) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    if let Some(line) = first(&mut SEEN.lock(), shaders, bias) {
        tracing::info!(applied = enabled(), "depth bias: {line}");
    }
}

fn first(seen: &mut Vec<String>, shaders: &Shaders, bias: [u32; 3]) -> Option<String> {
    if seen.len() >= NAMED {
        return None;
    }
    let [constant, clamp, slope] = bias.map(f32::from_bits);
    let stages: Vec<String> =
        shaders.iter().map(|s| format!("{} {}", s.stage, victory_shaders::names::label(s.hash()))).collect();
    let line = format!("constant={constant} clamp={clamp} slope={slope} {}", stages.join(" + "));
    if seen.contains(&line) {
        return None;
    }
    seen.push(line.clone());
    Some(line)
}

#[cfg(test)]
#[path = "depth_bias_tests.rs"]
mod tests;
