//! Devices: the logical device the backend submits everything through.
//!
//! An instance says which adapters exist; this module turns one of them into
//! something that can be used. The backend runs on a single queue, so the
//! choice is made once: the first adapter with a queue family that can do
//! graphics and compute, and one queue from that family at priority 1.0.
//!
//! Nothing here assumes a driver exists. [`create`] answers `Ok(None)` when
//! the loader is missing or no adapter qualifies, so every test skips
//! cleanly on a machine with no Vulkan at all.

mod adapter;
mod caps;
mod create;
mod dynamic_state;
mod extras;
mod fault;
mod fault_khr;
mod features;
pub mod float_controls;
pub mod interlock;
mod memory;
mod device_cache;
mod lane_order;
pub use lane_order::rewrite_waits;
mod queue;
mod tile_queue;
mod ray_tracing;
mod shader;
mod sparse_caps;
mod table;

pub use shader::ShaderModule;

/// The adapter and the queue family the device will be made on: what `create`
/// picks and what `adapter` ranks.
#[derive(Clone, Copy)]
pub(in crate::device) struct Chosen {
    pub(in crate::device) physical: ash::vk::PhysicalDevice,
    pub(in crate::device) family: u32,
}

pub use caps::{Caps, CapsMask, Feature, MaskError, apply};
pub use create::{Device, create};
#[cfg(test)]
pub(crate) use create::mock;
pub use extras::{Extras, binding_report_asked};
pub use features::{Eds3, Extensions};
pub use queue::{
    COMPUTE_PRIORITY, ComputePlan, PRIORITY, TransferPlan, compute_plan, family,
    resolve_compute_plan, transfer_plan, wanted,
};
pub use ray_tracing::RayTracing;
pub use sparse_caps::SparseCaps;
pub(crate) use table::DeviceTable;

#[cfg(test)]
mod tests;
