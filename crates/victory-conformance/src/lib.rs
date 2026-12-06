//! Console state as Vulkan's pipeline state: one pure table per piece, and the
//! rows Vulkan cannot express refused by name rather than drawn as the nearest
//! thing (PLAN §24 R6).
//!
//! The halves already in the tree are `victory_vulkan::raster::bias` (a depth
//! bias' unit, its clamp, the reversed-Z compare op), `raster::shadow` (a
//! comparison sampler's op and its border) and `victory_gpu`'s
//! `state_conformance` (depth, stencil, blend read three ways and held to each
//! other). This crate is the sampler state D3D12 states and Vulkan's sampler
//! desc needs, which no other module translates: the filter words, the three
//! address modes, the comparison function, the min/max reduction and the
//! border colour.
//!
//! Pure: every function takes the title's numbers (D3D12 enumerations, in
//! `u32` where the console's own decode produces them) and answers Vulkan's,
//! with no device and no command. What a caller does with a refusal is the
//! caller's business; what this crate will not do is guess.

pub mod blend;
pub mod depth_stencil;
pub mod format;
pub mod sampler;
