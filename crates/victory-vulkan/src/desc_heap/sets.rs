//! Sets 1 and 2 in the heap: the reserved region a heap pipeline's mapping
//! points its legacy `set 1` (combined image sampler array) and `set 2`
//! (storage image array) bindings at.
//!
//! Every write the descriptor-buffer path makes to a slot (`update_sampled`,
//! `clear_sampled`, `update_storage_raw`) is mirrored here, at heap index
//! `SET1_BASE + slot` / `SET2_BASE + slot`, from the create info the view was
//! made with ([`super::views`]). Change-only: [`Mirror`]'s record skips a write
//! that names what the index already names. The sampler heap holds one sampler,
//! at index 0, which is the stand-in sampler every Set 1 descriptor carries
//! today (the console S# is ignored; a mapping with array stride 0 shares it).

use ash::vk;

use super::views;

/// First heap index of Set 1. Above the title's highest index (341,414, so
/// 360,000 leaves room) and below the cap: Set 1 ends at 622,144 and Set 2 at
/// 884,288 of 1,045,552.
pub const SET1_BASE: u32 = 360_000;

/// First heap index of Set 2.
pub const SET2_BASE: u32 = SET1_BASE + crate::pipeline::SAMPLED_COUNT;

/// Whether the mirror is asked for at all, decided once.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(super::asked)
}

fn write(index: u32, ty: vk::DescriptorType, view_raw: u64, layout: vk::ImageLayout) {
    use ash::vk::Handle as _;
    let Some(stored) = views::lookup(view_raw) else {
        return;
    };
    let _ = vk::ImageView::from_raw(view_raw);
    super::with(|mirror| {
        stored.with_info(|info| {
            if let Err(e) = mirror.write_image_as(index, ty, info, layout) {
                tracing::warn!(index, "heap set mirror: {e}");
            }
        })
    });
}

/// Set 1 `slot` now holds `view_raw` (a sampled view) in `layout`.
pub fn sampled(slot: u32, view_raw: u64, layout: vk::ImageLayout) {
    if on() {
        write(SET1_BASE + slot, vk::DescriptorType::SAMPLED_IMAGE, view_raw, layout);
    }
}

/// Set 2 `slot` now holds `view_raw` (a storage view, `GENERAL`).
pub fn storage(slot: u32, view_raw: u64) {
    if on() {
        write(SET2_BASE + slot, vk::DescriptorType::STORAGE_IMAGE, view_raw, vk::ImageLayout::GENERAL);
    }
}

/// Fills both regions with the stand-in views and writes the shared sampler, so
/// no slot a shader can reach is zero bytes. One-time, at the first `Bound`.
pub fn prefill(sampled_view: u64, storage_view: u64, sampler: &vk::SamplerCreateInfo<'_>) {
    if !on() {
        return;
    }
    super::with(|mirror| {
        if let Err(e) = mirror.write_sampler(0, sampler) {
            tracing::warn!("heap set mirror: {e}");
        }
    });
    let (Some(s), Some(t)) = (views::lookup(sampled_view), views::lookup(storage_view)) else {
        tracing::warn!("heap set mirror: the stand-in views were not recorded");
        return;
    };
    let began = std::time::Instant::now();
    super::with(|mirror| {
        for slot in 0..crate::pipeline::SAMPLED_COUNT {
            s.with_info(|i| {
                let _ = mirror.write_image_as(
                    SET1_BASE + slot,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    i,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            });
            t.with_info(|i| {
                let _ = mirror.write_image_as(
                    SET2_BASE + slot,
                    vk::DescriptorType::STORAGE_IMAGE,
                    i,
                    vk::ImageLayout::GENERAL,
                );
            });
        }
    });
    tracing::info!(ms = began.elapsed().as_secs_f64() * 1e3, "heap sets 1 and 2 filled with the stand-ins");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_regions_clear_the_title_and_fit_the_cap() {
        assert!(SET1_BASE > super::super::TITLE_HIGHEST);
        let end = SET2_BASE + crate::pipeline::SAMPLED_COUNT;
        assert!(u64::from(end) <= 1_045_552);
        assert!(SET2_BASE >= SET1_BASE + crate::pipeline::SAMPLED_COUNT);
    }
}
