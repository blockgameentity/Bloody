//! `VICTORY_WG_FOLD`: the folded sibling of a made compute pipeline (`victory_vulkan::wg_fold`).
//!
//! The base pipeline is made as always (same module, same key, same warm entry); when its SPIR-V
//! can be folded a second pipeline is made from the rewritten module on the same layout and
//! registered under the base's handle. Binds, books, statistics and default indirect dispatches keep using
//! the base; a direct dispatch records the sibling. A refused or failed sibling leaves the base as
//! it was.
//!
//! With `VICTORY_WG_FOLD_LAZY` (default on), the sibling is registered as pending and queued
//! onto the compute workers on the first direct dispatch that could use it (`x >= k`).
//! An offline warm builds it with the base all the same ([`Siblings::Eager`]).

use ash::vk;
use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Layout, Pipeline};

/// When a compute pipeline's sibling is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Siblings {
    /// As `VICTORY_WG_FOLD_LAZY` says: a pipeline the title dispatches.
    AsSet,
    /// With its base, whatever the switch says. An offline warm never dispatches, so a deferred sibling would never
    /// be built, yet the warm index records the entry as built with it (`wg-fold-v1` in `warm_index::key`).
    Eager,
}

impl Siblings {
    /// Whether the sibling waits for the first direct dispatch that can use it; `lazy` = the switch.
    fn deferred(self, lazy: bool) -> bool {
        lazy && self == Self::AsSet
    }
}

fn build_sibling(
    device: &Device,
    layout: &Layout,
    cache: vk::PipelineCache,
    hash: &str,
    folded: &victory_vulkan::wg_fold::Folded,
    indirect: bool,
) -> Option<Pipeline> {
    let module = match device.shader_module(&folded.spirv) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(hash, %e, "wg fold: the folded module is not a module, left unfolded");
            return None;
        }
    };
    let began = std::time::Instant::now();
    match Pipeline::compute(device, layout, &module, cache) {
        Ok(sibling) => {
            // `VICTORY_SHADER_STATS=1 VICTORY_GPL=0`: the sibling's registers beside the base's (`compute:<hash>`), to see
            // whether the wider group fits the same occupancy.
            victory_vulkan::shader_stats::log(
                device,
                sibling.handle(),
                &format!("wgfold-k{}-{}:{hash}", folded.k, if indirect { "indirect" } else { "direct" }),
            );
            victory_vulkan::wg_fold::note_v2_features(folded.features);
            tracing::info!(
                hash,
                k = folded.k,
                indirect,
                v2 = folded.features.v2,
                flattened = folded.features.flattened,
                lds = folded.features.lds_partitioned,
                local_idx = folded.features.local_index_remapped,
                large = folded.features.large_module,
                local = ?folded.local,
                folded_local = ?folded.folded_local,
                ms = began.elapsed().as_secs_f64() * 1e3,
                "wg fold: a folded compute pipeline is made"
            );
            Some(sibling)
        }
        Err(e) => {
            tracing::warn!(hash, %e, "wg fold: the folded pipeline was refused, left unfolded");
            None
        }
    }
}

fn sibling_lane(spirv_bytes: usize) -> super::async_make::Lane {
    use super::async_make::Lane;
    if spirv_bytes > super::compute::GIANT_SPIRV {
        Lane::GiantCompute
    } else if spirv_bytes > super::compute::BIG_SPIRV {
        Lane::BigCompute
    } else {
        Lane::Compute
    }
}

/// Queue priority of a deferred sibling: the normal tier, shortest first. Its base runs meanwhile, so it never goes
/// ahead of a core pass whose dispatches are dropped until it is made (`compute::rt_adjusted`).
fn sibling_priority(spirv_bytes: usize) -> usize {
    super::compute::NORMAL_TIER.saturating_add(spirv_bytes)
}

/// Makes and registers `base`'s sibling when `VICTORY_WG_FOLD` asks and `spirv` folds.
/// Under `VICTORY_WG_FOLD_LAZY` (default on), defers compilation until the first direct dispatch with `x >= k` ([`Siblings`]).
pub(super) fn attach(
    device: &Device,
    layout: &'static Layout,
    cache: vk::PipelineCache,
    hash: &str,
    spirv: &[u8],
    base: &Pipeline,
    siblings: Siblings,
) {
    let Some(threads) = victory_vulkan::wg_fold::target() else { return };
    if !layout.supports_wg_fold_push() {
        tracing::debug!(hash, "wg fold: layout lacks dispatch-X push range, left unfolded");
        return;
    }
    let v2 = victory_vulkan::wg_fold::v2_enabled();
    let indirect = victory_vulkan::wg_fold::indirect_enabled_for(hash, v2);
    // `VICTORY_WG_FOLD_SUBGROUP=1` (or `VICTORY_WG_FOLD_V2=1`): a module with subgroup ops folds when
    // its group is whole subgroups of the device's width (`subgroup_size` is the width the title's
    // modules were made for on every NVIDIA run, wave 32).
    let subgroup = if v2 || victory_vulkan::wg_fold::subgroup_fold_enabled() {
        device.subgroup_size()
    } else {
        0
    };
    let folded = match victory_vulkan::wg_fold::fold_selected(spirv, threads, indirect, subgroup, v2) {
        Ok(f) => f,
        Err(why) => {
            tracing::debug!(hash, why, "wg fold: left as it is");
            return;
        }
    };
    if !siblings.deferred(victory_vulkan::wg_fold::lazy_enabled()) {
        if let Some(sibling) = build_sibling(device, layout, cache, hash, &folded, indirect) {
            victory_vulkan::wg_fold::register(base.handle(), sibling, folded.k, indirect);
        }
        return;
    }
    let base_handle = base.handle();
    let k = folded.k;
    let hash = hash.to_owned();
    victory_vulkan::wg_fold::register_pending(base_handle, k, indirect, move |generation| {
        let spirv_bytes = folded.spirv.len();
        let lane = sibling_lane(spirv_bytes);
        super::async_make::submit_prioritized(
            lane,
            sibling_priority(spirv_bytes),
            Box::new(move || {
                let Some(queue) = crate::record::shared() else {
                    return;
                };
                let device = queue.device();
                let _big_guard = (spirv_bytes > super::compute::SERIALIZED_SPIRV)
                    .then(|| super::giant_permit::acquire_for(spirv_bytes));
                if let Some(sibling) = build_sibling(device, layout, cache, &hash, &folded, indirect) {
                    victory_vulkan::wg_fold::finish_pending(base_handle, generation, sibling);
                    // The base was saved when it was made; this compile came after that.
                    super::vk_cache::save_compute_soon();
                }
            }),
        );
    });
}

#[cfg(test)]
#[path = "compute_fold_tests.rs"]
mod tests;
