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
mod raytrace_vbuffer_binned;
mod raytrace_vbuffer_binned_far;
mod raytrace_vbuffer_mixed;
mod raytrace_vbuffer_mixed_far;
mod raytrace_vbuffer_shared;
mod raytrace_vbuffer_shared_far;
mod deferred_gather_shared;
mod screen_probes_trace_rays_bvh_mixed_shader_binning_with_far;
mod screen_probes_trace_rays_bvh_shared_shader_binning;
mod screen_probes_trace_rays_bvh_mixed_shader_binning;
mod deferred_gather_mixed;
mod screen_probes_trace_rays_bvh_shared_shader_binning_with_far;

/// Every entry.
pub static TABLE: &[&super::Entry] = &[
    &irradiance_shadow::ENTRY,
    &irradiance_shadow_far::ENTRY,
    &shadows_mixed::ENTRY,
    &laser_light::ENTRY,
    &deferred_gather_mixed32::ENTRY,
    &deferred_gather_shared32::ENTRY,
    &gather_alpha_far::ENTRY,
    &primary_gather_far::ENTRY,
    &irradiance_gather_far::ENTRY,
    &trace_rays_binned_far::ENTRY,
    &deferred_gather_shared::ENTRY,
    &screen_probes_trace_rays_bvh_mixed_shader_binning_with_far::ENTRY,
    &screen_probes_trace_rays_bvh_shared_shader_binning::ENTRY,
    &screen_probes_trace_rays_bvh_mixed_shader_binning::ENTRY,
    &deferred_gather_mixed::ENTRY,
    &screen_probes_trace_rays_bvh_shared_shader_binning_with_far::ENTRY,
    &trace_rays_binned::ENTRY,
    &ppr_raytrace::ENTRY,
    &gather_alpha::ENTRY,
    &irradiance_gather::ENTRY,
    &primary_gather::ENTRY,
    &raytrace_vbuffer_binned::ENTRY,
    &raytrace_vbuffer_binned_far::ENTRY,
    &raytrace_vbuffer_mixed::ENTRY,
    &raytrace_vbuffer_mixed_far::ENTRY,
    &raytrace_vbuffer_shared::ENTRY,
    &raytrace_vbuffer_shared_far::ENTRY,
];

/// The entries with a site of the approximate class.
pub static APPROXIMATE: &[&super::Entry] = &[
    &shadows_shared::ENTRY,
];
