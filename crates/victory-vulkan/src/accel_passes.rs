//! The compute passes a host acceleration-structure build needs before it
//! (`docs/rt-plan.md` 2.2 and step 3): console formats Vulkan cannot build
//! from, decoded into transient buffers, and the top level's instance
//! records made Vulkan's. Each is GLSL in `accel_passes/*.comp` (the GPU form
//! of a CPU reference in victory-gpu `dxr_vk`). GRT checks decoded fixture
//! values. The compiled words live in `accel_passes/*_spv.rs`.
//!
//! All three read and write through buffer device addresses given as push
//! constants (32 bytes each, scalar layout, the `*Args` structs below), use
//! 64 invocations a group and need `bufferDeviceAddress` (core 1.2; every
//! device with acceleration structures has it). Ported from vodka's
//! `bvh.rs` / `rt.rs` passes (<https://github.com/skuza-oss/vodka>, GPL-3.0
//! like this project).

#[path = "accel_passes/instances_spv.rs"]
mod instances_spv;
#[path = "accel_passes/packed_index_spv.rs"]
mod packed_index_spv;
#[path = "accel_passes/quantised_spv.rs"]
mod quantised_spv;
#[path = "accel_passes/decode.rs"]
mod decode;
#[path = "accel_passes/instance.rs"]
mod instance;
pub use decode::{Decode, Decoders};
pub use instance::{Instance, InstanceStats, MISSED_KEPT, STATS_WORDS, patch_instance, transform_usable};

/// Invocations per group of every pass.
pub const GROUP: u32 = 64;

/// One pass: its words, its source (for the drift test) and its push
/// constants' size.
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    pub name: &'static str,
    pub words: &'static [u32],
    pub source: &'static str,
    pub push_bytes: u32,
}

/// Packed index buffer (format 53) to `UINT16` triangles
/// (`dxr_vk::decode_packed`). Groups: `ceil(ceil(triangles / 2) / 64)`; the
/// output holds `ceil(triangles / 2) * 12` bytes.
pub const PACKED_INDEX: Pass = Pass {
    name: "packed_index",
    words: packed_index_spv::PACKED_INDEX,
    source: include_str!("accel_passes/packed_index.comp"),
    push_bytes: size_of::<PackedIndexArgs>() as u32,
};

/// Quantised positions (format 16) to `R32G32B32_SFLOAT`
/// (`dxr_vk::decode_quantised`). Groups: `ceil(vertices / 64)`.
pub const QUANTISED: Pass = Pass {
    name: "quantised",
    words: quantised_spv::QUANTISED,
    source: include_str!("accel_passes/quantised.comp"),
    push_bytes: size_of::<QuantisedArgs>() as u32,
};

/// Title instance records to Vulkan's (`dxr_vk::patch_instance`). Groups:
/// `ceil(count / 64)`.
pub const INSTANCES: Pass = Pass {
    name: "instances",
    words: instances_spv::INSTANCES,
    source: include_str!("accel_passes/instances.comp"),
    push_bytes: size_of::<InstancesArgs>() as u32,
};

pub const ALL: [Pass; 3] = [PACKED_INDEX, QUANTISED, INSTANCES];

/// [`PACKED_INDEX`]'s push constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedIndexArgs {
    /// The title's packed buffer (4-aligned).
    pub src: u64,
    pub dst: u64,
    /// Readable bytes at `src` (`dxr_vk::packed_index_bytes`, capped by the
    /// import): reads past it count as a missing triangle.
    pub bytes: u32,
    pub triangles: u32,
    pub vertices: u32,
    /// 1: corners 0 and 2 swapped (stride word bit 15).
    pub swap: u32,
}

/// [`QUANTISED`]'s push constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuantisedArgs {
    /// The 32-byte header before the vertex buffer.
    pub header: u64,
    pub src: u64,
    pub dst: u64,
    pub vertices: u32,
    /// Bytes between vertices, a multiple of 4.
    pub stride: u32,
}

/// [`INSTANCES`]' push constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstancesArgs {
    pub src: u64,
    pub dst: u64,
    /// `(title, host)` u64 pairs, sorted by title.
    pub table: u64,
    pub count: u32,
    pub entries: u32,
    /// [`STATS_WORDS`] zeroed words the pass counts into.
    pub stats: u64,
}

/// Groups for `n` items of one invocation each.
pub fn groups(n: u32) -> u32 {
    n.div_ceil(GROUP)
}

/// Bytes of [`PACKED_INDEX`]'s output for `triangles` (two per invocation).
pub fn packed_index_out_bytes(triangles: u32) -> u64 {
    u64::from(triangles.div_ceil(2)) * 12
}

#[cfg(test)]
#[path = "accel_passes_tests.rs"]
mod tests;
