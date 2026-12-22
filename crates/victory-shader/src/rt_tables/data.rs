//! One module per tabled program.
mod irradiance_shadow;
mod irradiance_shadow_far;
mod shadows_mixed;
mod shadows_shared;
mod laser_light;
mod deferred_gather_mixed32;
mod deferred_gather_shared32;
mod gather_alpha_far;
mod primary_gather_far;
mod irradiance_gather_far;
mod trace_rays_binned_far;
mod trace_rays_binned;
mod ppr_raytrace;
mod gather_alpha;
mod irradiance_gather;
mod primary_gather;

/// Every entry.
pub static TABLE: &[&super::Entry] = &[
    &irradiance_shadow::ENTRY,
    &irradiance_shadow_far::ENTRY,
    &shadows_mixed::ENTRY,
    &shadows_shared::ENTRY,
    &laser_light::ENTRY,
    &deferred_gather_mixed32::ENTRY,
    &deferred_gather_shared32::ENTRY,
    &gather_alpha_far::ENTRY,
    &primary_gather_far::ENTRY,
    &irradiance_gather_far::ENTRY,
    &trace_rays_binned_far::ENTRY,
    &trace_rays_binned::ENTRY,
    &ppr_raytrace::ENTRY,
    &gather_alpha::ENTRY,
    &irradiance_gather::ENTRY,
    &primary_gather::ENTRY,
];
