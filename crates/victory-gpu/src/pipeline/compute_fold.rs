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
    let indirect = std::env::var("VICTORY_WG_FOLD_INDIRECT").is_ok_and(|s| {
        s == "1" || s.split(',').map(str::trim).any(|p| p.len() >= 4 && hash.starts_with(p))
    });
    let fold = if indirect { victory_vulkan::wg_fold::fold_indirect } else { victory_vulkan::wg_fold::fold };
    let folded = match fold(spirv, threads) {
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
