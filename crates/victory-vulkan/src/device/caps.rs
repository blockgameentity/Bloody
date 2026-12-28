//! `VICTORY_CAPS_MASK`: the fast paths a run is told to do without, so the
//! fallback runs on the card that offers them (`PLAN.md` §2.1 rule 3).
//!
//! Pure: no adapter is asked anything and nothing is created, so the `pascal`
//! preset is table-tested on a machine with no Vulkan at all. `apply` is the
//! whole of it -- `(mask, Caps) -> Result<Caps, MaskError>` -- and the mask
//! value it returns is what the soak's `overrides` banner states.
//!
//! A masked feature is *not promised*: every phase asks [`Caps`], and a phase
//! that finds its feature hidden takes §2.1's fallback row. The extension may
//! still be listed on the device; nothing calls into it.

use std::fmt;

use super::Extensions;

/// The device's capabilities as one value: [`Extensions`] is what every phase
/// asks, so that is what the mask edits.
pub type Caps = Extensions;

/// One fast path §2.1's fallback table names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    /// `VK_EXT_descriptor_heap` (P1's fast path).
    DescriptorHeap,
    /// Resizable BAR: a `DEVICE_LOCAL | HOST_VISIBLE` type whose heap covers
    /// \>= 90% of the largest device-local heap (rule 1, P2). An old card's
    /// 256 MiB BAR window is not this, which is why it is a capability.
    Rebar,
    /// `VK_EXT_map_memory_placed` with `memoryUnmapReserve` (P2).
    MapMemoryPlaced,
    /// Vulkan 1.4 `hostImageCopy`: the upload path, and NVIDIA's BAR1 cost.
    HostImageCopy,
    /// `VK_EXT_memory_budget`.
    MemoryBudget,
    /// `VK_EXT_memory_priority`.
    MemoryPriority,
    /// `VK_EXT_pageable_device_local_memory`.
    PageableDeviceLocalMemory,
    /// `sparseResidencyImage2D` (P6).
    SparseResidencyImage2D,
    /// `VK_EXT_memory_decompression` / `VK_NV_memory_decompression` (P7).
    MemoryDecompression,
    /// `fragmentShaderBarycentric` (P12).
    Barycentrics,
    /// `VK_EXT_mesh_shader`.
    MeshShader,
    /// `VK_KHR_pipeline_binary` (P11).
    PipelineBinary,
    /// `VK_EXT_graphics_pipeline_library` (with `VK_KHR_pipeline_library`).
    GraphicsPipelineLibrary,
    /// `VK_KHR_device_fault` / `VK_EXT_device_fault`.
    DeviceFault,
    /// Acceleration structure and ray-tracing pipeline, and the query with
    /// them (a query needs a structure to traverse).
    RayTracing,
    /// The inline query alone.
    RayQuery,
}

impl Feature {
    /// Every feature a mask may name, in the order a listing prints them.
    pub const ALL: [Feature; 16] = [
        Feature::DescriptorHeap,
        Feature::Rebar,
        Feature::MapMemoryPlaced,
        Feature::HostImageCopy,
        Feature::MemoryBudget,
        Feature::MemoryPriority,
        Feature::PageableDeviceLocalMemory,
        Feature::SparseResidencyImage2D,
        Feature::MemoryDecompression,
        Feature::Barycentrics,
        Feature::MeshShader,
        Feature::PipelineBinary,
        Feature::GraphicsPipelineLibrary,
        Feature::DeviceFault,
        Feature::RayTracing,
        Feature::RayQuery,
    ];

    /// The token this feature is written as in `VICTORY_CAPS_MASK`.
    pub fn name(self) -> &'static str {
        match self {
            Feature::DescriptorHeap => "descriptor_heap",
            Feature::Rebar => "rebar",
            Feature::MapMemoryPlaced => "map_memory_placed",
            Feature::HostImageCopy => "host_image_copy",
            Feature::MemoryBudget => "memory_budget",
            Feature::MemoryPriority => "memory_priority",
            Feature::PageableDeviceLocalMemory => "pageable_device_local_memory",
            Feature::SparseResidencyImage2D => "sparse_residency_image2d",
            Feature::MemoryDecompression => "memory_decompression",
            Feature::Barycentrics => "barycentrics",
            Feature::MeshShader => "mesh_shader",
            Feature::PipelineBinary => "pipeline_binary",
            Feature::GraphicsPipelineLibrary => "graphics_pipeline_library",
            Feature::DeviceFault => "device_fault",
            Feature::RayTracing => "ray_tracing",
            Feature::RayQuery => "ray_query",
        }
    }

    /// Which feature a token names: the mask's own name, its Vulkan extension
    /// name, or one of the spellings an earlier build accepted.
    pub fn parse(token: &str) -> Option<Feature> {
        let key = token.to_ascii_lowercase().replace(['-', '.'], "_");
        Some(match key.as_str() {
            "descriptor_heap" | "vk_ext_descriptor_heap" => Feature::DescriptorHeap,
            "rebar" | "resizable_bar" => Feature::Rebar,
            "map_memory_placed" | "vk_ext_map_memory_placed" => Feature::MapMemoryPlaced,
            "host_image_copy" | "vk_ext_host_image_copy" => Feature::HostImageCopy,
            "memory_budget" | "vk_ext_memory_budget" => Feature::MemoryBudget,
            "memory_priority" | "vk_ext_memory_priority" => Feature::MemoryPriority,
            "pageable_device_local_memory" | "vk_ext_pageable_device_local_memory" => {
                Feature::PageableDeviceLocalMemory
            }
            "sparse_residency_image2d" | "sparse_residency_image_2d" => {
                Feature::SparseResidencyImage2D
            }
            "memory_decompression"
            | "vk_ext_memory_decompression"
            | "vk_nv_memory_decompression" => Feature::MemoryDecompression,
            "barycentrics"
            | "barycentric"
            | "fragment_shader_barycentric"
            | "fragment_shader_barycentric_khr" => Feature::Barycentrics,
            "mesh_shader" | "mesh_shaders" | "vk_ext_mesh_shader" => Feature::MeshShader,
            "pipeline_binary" | "vk_khr_pipeline_binary" => Feature::PipelineBinary,
            "graphics_pipeline_library" | "vk_ext_graphics_pipeline_library" => {
                Feature::GraphicsPipelineLibrary
            }
            "device_fault" | "vk_khr_device_fault" | "vk_ext_device_fault" => Feature::DeviceFault,
            "ray_tracing" | "ray_tracing_pipeline" | "acceleration_structure" => {
                Feature::RayTracing
            }
            "ray_query" | "vk_khr_ray_query" => Feature::RayQuery,
            _ => return None,
        })
    }

    /// This feature's bit in [`CapsMask`].
    fn bit(self) -> u16 {
        let index = Feature::ALL.iter().position(|f| *f == self).unwrap_or(0);
        1 << index
    }
}

/// Why a mask was refused. Both variants are loud on purpose: a mask that
/// silently hides nothing would make a fallback run look like a baseline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MaskError {
    /// The name is not one this build masks.
    Unknown { name: String },
    /// Not a comma-separated list of names at all (a space, `=`, a stray
    /// comma).
    Malformed { name: String },
}

impl MaskError {
    /// Every valid name, sorted, as the error lists them.
    pub fn valid_names() -> String {
        let mut names: Vec<&str> = Feature::ALL.iter().map(|f| f.name()).collect();
        names.sort_unstable();
        format!("{}, or the `pascal` preset", names.join(", "))
    }

    /// The name that was refused, for a report that wants it on its own.
    pub fn name(&self) -> &str {
        match self {
            MaskError::Unknown { name } | MaskError::Malformed { name } => name,
        }
    }
}

impl fmt::Display for MaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MaskError::Unknown { name } => write!(
                f,
                "VICTORY_CAPS_MASK: unknown feature `{name}`; valid names are {}",
                Self::valid_names()
            ),
            MaskError::Malformed { name } => write!(
                f,
                "VICTORY_CAPS_MASK: `{name}` is not a feature name (comma-separated list of {}); \
                 a space, `=` or a stray comma is not a separator",
                Self::valid_names()
            ),
        }
    }
}

impl std::error::Error for MaskError {}

/// The features this run is told to do without, as a value a report can print.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapsMask {
    hidden: u16,
}

impl CapsMask {
    /// Hides nothing: a plain run.
    pub fn none() -> Self {
        Self::default()
    }

    /// `pascal`: everything a GTX 1060 lacks, so both cards run one path set.
    pub fn pascal() -> Self {
        let mut mask = Self::default();
        for feature in Feature::ALL {
            if feature != Feature::RayQuery {
                mask.hidden |= feature.bit();
            }
        }
        mask
    }

    /// The mask this run was started with, or an error naming what is wrong
    /// with `VICTORY_CAPS_MASK`.
    pub fn from_env() -> Result<Self, MaskError> {
        Self::parse(&std::env::var("VICTORY_CAPS_MASK").unwrap_or_default())
    }

    /// `feature,feature`: comma-separated, case-insensitive, surrounding
    /// whitespace trimmed. `pascal` may be one of the entries and is expanded
    /// where it stands, so `pascal,ray_query` is the preset plus the query.
    pub fn parse(text: &str) -> Result<Self, MaskError> {
        let mut mask = Self::default();
        if text.trim().is_empty() {
            return Ok(mask);
        }
        for raw in text.split(',') {
            let token = raw.trim();
            if token.is_empty() || !token.chars().all(is_name_char) {
                return Err(MaskError::Malformed {
                    name: token.to_owned(),
                });
            }
            if token.eq_ignore_ascii_case("pascal") {
                mask.hidden |= Self::pascal().hidden;
                continue;
            }
            match Feature::parse(token) {
                Some(feature) => mask.hidden |= feature.bit(),
                None => {
                    return Err(MaskError::Unknown {
                        name: token.to_owned(),
                    });
                }
            }
        }
        Ok(mask)
    }

    /// Whether `feature` was hidden.
    pub fn hides(self, feature: Feature) -> bool {
        self.hidden & feature.bit() != 0
    }

    /// Nothing hidden.
    pub fn is_empty(self) -> bool {
        self.hidden == 0
    }

    /// How many features are hidden.
    pub fn count(self) -> usize {
        Feature::ALL.iter().filter(|f| self.hides(**f)).count()
    }

    /// The hidden features, in listing order: the report's value.
    pub fn names(self) -> Vec<&'static str> {
        Feature::ALL
            .iter()
            .filter(|f| self.hides(**f))
            .map(|f| f.name())
            .collect()
    }

    /// The canonical one-line form: `none`, `pascal` when the mask is exactly
    /// the preset, or the names comma-joined.
    pub fn describe(self) -> String {
        if self.is_empty() {
            "none".to_owned()
        } else if self == Self::pascal() {
            "pascal".to_owned()
        } else {
            self.names().join(",")
        }
    }

    /// Hides what this mask names, and what depends on it, on `caps`.
    ///
    /// Features with no field on [`Extensions`] yet (`rebar`,
    /// `map_memory_placed`, `sparse_residency_image2d`,
    /// `memory_decompression`, `barycentrics` and `mesh_shader`) change
    /// nothing here: no phase offers them today, and
    /// the mask still names them, so a phase that grows one asks
    /// [`hides`](Self::hides) rather than assuming. `descriptor_heap` has a
    /// field now (P1) and is hidden below.
    pub(super) fn hide_caps(self, mut caps: Caps) -> Caps {
        if self.hides(Feature::DescriptorHeap) {
            caps.descriptor_heap = false;
            // The heap is useless without a shader form that indexes it, so
            // hiding the heap hides the untyped pointers with it.
            caps.shader_untyped_pointers = false;
        }
        if self.hides(Feature::PipelineBinary) {
            caps.pipeline_binary = false;
        }
        if self.hides(Feature::MeshShader) {
            caps.mesh_shader = false;
        }
        if self.hides(Feature::HostImageCopy) {
            caps.host_image_copy = false;
        }
        if self.hides(Feature::GraphicsPipelineLibrary) {
            caps.graphics_pipeline_library = false;
            caps.gpl_fast_linking = false;
            caps.gpl_independent_interpolation_decoration = false;
        }
        if self.hides(Feature::MemoryBudget) {
            caps.extras.memory_budget = false;
        }
        if self.hides(Feature::MemoryPriority) {
            caps.extras.memory_priority = false;
        }
        if self.hides(Feature::PageableDeviceLocalMemory) {
            caps.extras.pageable_device_local_memory = false;
        }
        if self.hides(Feature::DeviceFault) {
            // Both spellings: no report is a fallback of its own, and a masked
            // KHR form must not fall back to the EXT one "by itself".
            caps.extras.device_fault = false;
            caps.extras.device_fault_khr = false;
        }
        caps.ray_tracing = caps.ray_tracing.hide(self);
        caps.extras.ray_query &= caps.ray_tracing.ray_query;
        caps
    }
}

impl fmt::Display for CapsMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

/// A byte a feature name may contain; anything else is malformed rather than
/// an unknown name, so a mistyped separator says so.
fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.'
}

/// Hides what `mask` names on `caps`: the infallible half of [`apply`], for a
/// caller that already holds a parsed mask.
pub fn hide(mask: CapsMask, caps: Caps) -> Caps {
    mask.hide_caps(caps)
}

/// `(mask, caps) -> caps`: the pure entry point (`PLAN.md` §2.1 rule 3).
pub fn apply(mask: &str, caps: Caps) -> Result<Caps, MaskError> {
    Ok(hide(CapsMask::parse(mask)?, caps))
}

#[cfg(test)]
#[path = "caps_tests.rs"]
mod tests;
