//! The Vulkan backend: the host graphics API, and the only one.
//!
//! The console's memory model is Vulkan's (a GPU address is a CPU address,
//! memory is unified), which is why the host API is Vulkan directly rather
//! than another API translated onto it. The design and the mapping are in
//! `docs/vulkan-backend.md`.
//!
//! What lives here, bottom up: the loader opened at run time ([`loader`]), an
//! instance and its adapters ([`instance`]), the logical device and its one
//! queue ([`device`]), memory and buffers ([`heap`], [`buffer`], [`image`],
//! [`blocks`], [`resource`]), recording ([`command`]), what a pipeline binds
//! ([`descriptor`], [`pipeline`]), the command stream a console list records
//! ([`stream`]), and the window's frames ([`swapchain`], [`presenter`]).
//!
//! Nothing assumes a driver exists: every entry point answers `Ok(None)` or
//! an error naming what is missing, so the tests skip cleanly on a machine
//! with no Vulkan at all.

pub mod accel;
pub mod accel_passes;
pub mod allocator;
pub mod ambient;
pub mod barrier_ask;
pub mod barrier_census;
pub mod barrier_ranges;
pub mod bisect;
pub mod breadcrumbs;
pub mod blocks;
pub mod budget;
pub mod buffer;
pub mod capture;
pub mod cache;
pub mod cache_identity;
mod cache_io;
mod cache_merge;
pub mod checkpoints;
pub mod command;
pub mod buffer_drain;
pub mod copy_memory;
pub mod component_mapping;
pub mod copy_region;
pub mod defrag;
pub mod depth_copy;
pub mod indirect_clamp;
mod depth_copy_plan;
mod depth_copy_spv;
#[cfg(test)]
mod depth_class_tests;
pub mod depth_stencil;
pub mod desc_heap;
pub mod device_heap;
pub mod guard_form;
pub mod guarded;
pub mod image_rows;
pub mod tex_feedback;
pub mod descriptor;
pub mod detile;
pub mod device;
pub mod driver_error;
#[cfg(target_os = "linux")]
pub mod dmabuf;
pub mod dynamic;
pub mod footprint;
pub mod format;
pub mod frame;
pub mod frame_warp;
pub mod gather;
pub mod scatter;
pub mod frame_graph;
pub mod hdr;
pub mod heap;
pub mod host_copy;
pub mod image;
pub mod image_alloc;
pub mod instance;
pub mod loader;
pub mod local_read;
pub mod mesh_test;
pub mod mirror;
pub mod null_census;
pub mod overlay;
pub mod pipeline;
pub mod pipeline_binary;
pub mod pipeline_library;
pub mod pipeline_live;
pub mod png;
pub mod present;
pub mod present_pace;
pub mod presenter;
pub mod query;
pub mod raster;
pub mod raster_mode;
pub mod readback;
pub mod draw_stats;
pub mod mark_kinds;
pub mod repeat_probe;
pub mod readback_async;
pub mod readback_grid;
pub mod resource;
pub mod robust;
pub mod rt_alias;
pub mod devmem_bitmap;
pub mod sampler_state;
pub mod sanitize;
mod sanitize_blood;
pub mod mesh_probe;
pub mod mesh_scratch;
pub mod sanitize_publish;
pub mod ptr_pagedir;
pub mod ptr_pagedir_stage;
pub mod title_pages;
mod title_pages_open;
pub mod shader_stats;
pub mod sparse_window;
pub mod view_kind;
pub mod view_shape;
pub mod signature;
pub mod slice_carry;
pub mod staging;
pub mod stats;
pub mod stream;
mod stream_clear;
pub mod stream_opt;
pub mod suballoc;
pub mod subgroup;
pub mod submit2;
pub mod surface;
pub mod swapchain;
pub mod sync;
pub mod clear_area;
pub mod depth_load;
pub mod open_pass;
pub mod stencil_copy;
pub mod target_layout;
pub mod title_barrier;
pub mod viewport_trail;
pub mod table_mirror;
pub mod tex_cache;
pub mod texture;
pub mod timestamps;
pub mod translate;
pub mod upload;
pub mod waitstat;
/// Warming the pipeline cache: the driver's compiled code, made ahead of a run.
pub mod warm;
pub mod vram_ledger;
pub mod wg_fold;
pub mod xqueue_fast;

#[cfg(test)]
mod blocks_tests;
#[cfg(test)]
mod command_tests;
#[cfg(test)]
mod copy_memory_tests;
#[cfg(test)]
mod descriptor_tests;
#[cfg(test)]
mod dynamic_tests;
#[cfg(all(test, target_os = "linux"))]
mod gates;
#[cfg(test)]
mod heap_tests;
#[cfg(all(test, target_os = "linux"))]
mod cache_tests;
#[cfg(test)]
mod image_alloc_tests;
#[cfg(test)]
mod instance_tests;
#[cfg(test)]
mod present_tests;
#[cfg(test)]
mod query_tests;
#[cfg(test)]
mod resource_tests;
#[cfg(test)]
mod sanitize_tests;
#[cfg(test)]
mod stream_opt_tests;
mod record_lean;
#[cfg(test)]
mod stream_plan_cost;
#[cfg(test)]
mod suballoc_tests;
#[cfg(test)]
mod swapchain_tests;

/// Which way [`image::Image::new`] gets an image's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryMode {
    /// One `vkAllocateMemory` per image: what every image did before
    /// `PLAN.md` §10.
    Dedicated,
    /// A range of a 256 MiB block shared with the other images
    /// ([`blocks`]), which is §10's path.
    Blocks,
}

/// The memory mode `VICTORY_IMAGE_BLOCKS` asks for: blocks unless it is `0`
/// (or `off`/`false`), which is `PLAN.md` §19's fallback to today's
/// allocation per image.
///
/// An environment variable rather than a capability: §10's path needs no
/// device feature, so there is nothing for [`device::CapsMask`] to hide.
pub fn image_blocks() -> MemoryMode {
    image_mode(std::env::var("VICTORY_IMAGE_BLOCKS").ok().as_deref())
}

/// The mode a `VICTORY_IMAGE_BLOCKS` value asks for, spelled out so the
/// default is testable without a process environment.
pub fn image_mode(value: Option<&str>) -> MemoryMode {
    match value {
        Some("0" | "off" | "false" | "no") => MemoryMode::Dedicated,
        _ => MemoryMode::Blocks,
    }
}

/// A present mode, for callers that do not depend on `ash`.
pub use ash::vk::PresentModeKHR as PresentMode;
pub use device::{Caps, CapsMask, Device, MaskError, create};
pub use instance::{
    Info, SURFACE_EXTENSION, SWAPCHAIN_COLORSPACE_EXTENSION, available, hdr_instance_extensions,
    instance_extensions, loader_version, probe, swapchain_colorspace_offered,
};
pub use presenter::Presenter;
pub use surface::HdrCaps;
