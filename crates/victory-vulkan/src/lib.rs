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
//! [`resource`]), recording ([`command`]), what a pipeline binds
//! ([`descriptor`], [`pipeline`]), the command stream a console list records
//! ([`stream`]), and the window's frames ([`swapchain`], [`presenter`]).
//!
//! Nothing assumes a driver exists: every entry point answers `Ok(None)` or
//! an error naming what is missing, so the tests skip cleanly on a machine
//! with no Vulkan at all.

pub mod allocator;
pub mod budget;
pub mod buffer;
pub mod cache;
pub mod bisect;
pub mod command;
pub mod copy_memory;
pub mod copy_region;
pub mod descriptor;
pub mod device;
#[cfg(target_os = "linux")]
pub mod dmabuf;
pub mod footprint;
pub mod format;
pub mod frame;
pub mod heap;
pub mod image;
pub mod instance;
pub mod loader;
pub mod mirror;
pub mod depth_stencil;
pub mod dynamic;
pub mod pipeline;
pub mod pipeline_library;
pub mod present;
pub mod png;
pub mod presenter;
pub mod readback;
pub mod query;
pub mod raster;
pub mod resource;
pub mod robust;
pub mod signature;
pub mod stats;
pub mod stream;
pub mod suballoc;
pub mod submit2;
pub mod surface;
pub mod upload;
pub mod sync;
pub mod swapchain;
pub mod target_layout;
pub mod texture;
/// Warming the pipeline cache: the driver's compiled code, made ahead of a run.
pub mod warm;
pub mod translate;

#[cfg(all(test, target_os = "linux"))]
mod gates;
#[cfg(test)]
mod command_tests;
#[cfg(test)]
mod copy_memory_tests;
#[cfg(test)]
mod dynamic_tests;
#[cfg(test)]
mod descriptor_tests;
#[cfg(test)]
mod heap_tests;
#[cfg(test)]
mod instance_tests;
#[cfg(test)]
mod present_tests;
#[cfg(test)]
mod query_tests;
#[cfg(test)]
mod resource_tests;
#[cfg(test)]
mod suballoc_tests;
#[cfg(test)]
mod swapchain_tests;

pub use instance::{
    Info, SURFACE_EXTENSION, available, instance_extensions, loader_version, probe,
};
pub use device::{Device, create};
pub use presenter::Presenter;
/// A present mode, for callers that do not depend on `ash`.
pub use ash::vk::PresentModeKHR as PresentMode;
