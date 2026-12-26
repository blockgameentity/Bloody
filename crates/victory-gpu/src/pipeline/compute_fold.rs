//! `VICTORY_WG_FOLD`: the folded sibling of a made compute pipeline (`victory_vulkan::wg_fold`).
//!
//! The base pipeline is made as always (same module, same key, same warm entry); when its SPIR-V
//! can be folded a second pipeline is made from the rewritten module on the same layout and
//! registered under the base's handle. Binds, books, statistics and default indirect dispatches keep using
//! the base; a direct dispatch records the sibling. A refused or failed sibling leaves the base as
//! it was.

use ash::vk;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Layout, Pipeline};

/// Makes and registers `base`'s sibling when `VICTORY_WG_FOLD` asks and `spirv` folds.
pub(super) fn attach(device: &Device, layout: &Layout, cache: vk::PipelineCache, hash: &str, spirv: &[u8], base: &Pipeline) {
    let Some(threads) = victory_vulkan::wg_fold::target() else { return };
    if !layout.supports_wg_fold_push() {
        tracing::debug!(hash, "wg fold: layout lacks dispatch-X push range, left unfolded");
        return;
    }
    let indirect = std::env::var("VICTORY_WG_FOLD_INDIRECT").is_ok_and(|s| {
        s == "1" || s.split(',').map(str::trim).any(|p| p.len() >= 4 && hash.starts_with(p))
    });
    // `VICTORY_WG_FOLD_SUBGROUP=1`: a module with subgroup ops folds when its group is whole subgroups
    // of the device's width along x (a module translated for another width is the translator's cache
    // folder's business: this device's `subgroup_size` is the width the title's modules were made for
    // on every NVIDIA run, wave 32).
    let subgroup = if victory_vulkan::wg_fold::subgroup_fold_enabled() { device.subgroup_size() } else { 0 };
    let folded = match victory_vulkan::wg_fold::fold_subgroup(spirv, threads, indirect, subgroup) {
        Ok(f) => f,
        Err(why) => {
            tracing::debug!(hash, why, "wg fold: left as it is");
            return;
        }
    };
    let module = match device.shader_module(&folded.spirv) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(hash, %e, "wg fold: the folded module is not a module, left unfolded");
            return;
        }
    };
    let began = std::time::Instant::now();
    match Pipeline::compute(device, layout, &module, cache) {
        Ok(sibling) => {
            // `VICTORY_SHADER_STATS=1 VICTORY_GPL=0`: the sibling's registers beside the base's (`compute:<hash>`), to see
            // whether the wider group fits the same occupancy.
            victory_vulkan::shader_stats::log(device, sibling.handle(), &format!("wgfold-k{}-{}:{hash}", folded.k, if indirect { "indirect" } else { "direct" }));
            tracing::info!(
                hash,
                k = folded.k,
                indirect,
                local = ?folded.local,
                ms = began.elapsed().as_secs_f64() * 1e3,
                "wg fold: a folded compute pipeline is made"
            );
            victory_vulkan::wg_fold::register(base.handle(), sibling, folded.k, indirect);
        }
        Err(e) => tracing::warn!(hash, %e, "wg fold: the folded pipeline was refused, left unfolded"),
    }
}
