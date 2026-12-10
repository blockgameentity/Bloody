//! What a capture says about the world its commands ran in. Everything here
//! is serde data (section `meta.json`); bulk bytes live in named blob sections
//! this refers to.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Meta {
    /// Always [`super::container::VERSION`] when written.
    pub format_version: u32,
    pub frame: u64,
    /// Why this frame: the latch that matched (`frame=N`, `needle=...`, `first`).
    pub trigger: String,
    pub created_unix: u64,
    /// The adapter the capture was taken on.
    pub device: String,
    /// The `VICTORY_*` switches in force while capturing: a replay prints the
    /// differences from its own.
    pub env: BTreeMap<String, String>,
    /// False when anything the frame needs is not in the file (see
    /// `not_captured`): a replay then refuses unless told `--allow-incomplete`.
    pub complete: bool,
    /// Plain-language gaps, each one a reason a replay could be wrong.
    pub not_captured: Vec<String>,
    /// Limits a capture always has and a replay accepts: stated, never a reason
    /// to refuse.
    pub accepted_limits: Vec<String>,
    /// Commands left out because they have no record form, by name.
    pub unsupported_commands: BTreeMap<String, u64>,
    pub submissions: Vec<SubmissionMeta>,
    pub images: Vec<ImageRec>,
    pub views: Vec<ViewRec>,
    pub buffers: Vec<BufferRec>,
    pub pipelines: Vec<PipelineRec>,
    pub memory: Vec<MemRec>,
    /// Set 1 slots that held a view: `(slot, view, image layout)`.
    pub sampled_slots: Vec<(u32, u64, i32)>,
    /// Set 2 slots that held a view: `(slot, view)`.
    pub storage_slots: Vec<(u32, u64)>,
    /// Parameter-ring slices the frame's pushes read.
    pub ring: Vec<RingRec>,
    /// The one pipeline layout every pipeline was made against, and the
    /// descriptor sets it was bound with: `(handle, role)`, role `all:<i>`
    /// (position in the bound set list), `sampled`, `storage` or `parameters`.
    pub layout: u64,
    pub sets: Vec<(u64, String)>,
    /// The image the frame presented, when known.
    pub presented_image: Option<u64>,
    /// The `VICTORY_PTR_CHECK` guard table header the capturing process wrote into ring slot 62
    /// (`capture::slots`); a replay writes its own there.
    #[serde(default)]
    pub pointer_check_table: Option<u64>,
    /// Indirect arguments as the title's memory held them when the submission was made (host-written
    /// transients are overwritten before the capture reads memory): a replay restores them.
    #[serde(default)]
    pub host_args: Vec<HostArgs>,
    /// Title memory the frame's root pointers and table views named, as it was when each
    /// submission was made (`framecap::roots`): a replay writes it back before that submission.
    /// The bytes are in section [`Meta::host_data_section`], each record's at `at`.
    #[serde(default)]
    pub host_data: Vec<HostData>,
    #[serde(default)]
    pub host_data_section: String,
    /// What changed between a submission and the capture's read of memory (one line per kind).
    #[serde(default)]
    pub transients: Vec<String>,
    /// The `VICTORY_PTR_CHECK` table the capturing process had published: merged `(base, span)`
    /// ranges a guarded access must fall in (a replay's own table is built from its own imports).
    #[serde(default)]
    pub pointer_check_ranges: Vec<(u64, u64)>,
    /// The imports that table was merged from: `(device address, length)`, unmerged.
    #[serde(default)]
    pub guard_imports: Vec<(u64, u64)>,
    /// The sum of the raw bytes of every section.
    pub raw_bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SubmissionMeta {
    pub queue_kind: u32,
    /// "graphics" or "compute".
    pub lane: String,
    pub commands: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ImageRec {
    pub handle: u64,
    pub format: i32,
    pub width: u32,
    pub height: u32,
    /// "" or "2d" (the default), "1d" or "3d".
    #[serde(default)]
    pub kind: String,
    /// Depth slices of a 3D image (0 = 1).
    #[serde(default)]
    pub depth: u32,
    pub mips: u32,
    pub layers: u32,
    /// `VkImageUsageFlags`.
    pub usage: u32,
    /// The `VkImageLayout` the title's tracker had it in when read.
    pub layout: i32,
    /// "initial" (read before the captured frame ran) or "final" (read after it).
    pub phase: String,
    pub label: String,
    /// Blob holding the image's bytes, tightly packed mip by mip, when taken.
    pub content: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ViewRec {
    pub handle: u64,
    pub image: u64,
    /// How the view was made: "whole", "depth", "stencil", "cast" (whole range, in `format`), "first:<mip>:<plane>" or "other" (a view whose range is not known: the replay cannot make it).
    pub role: String,
    pub format: i32,
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
    /// `VkImageAspectFlags`.
    pub aspect: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct BufferRec {
    pub handle: u64,
    pub size: u64,
    /// "ring" (root parameter slices), "import" (title memory), "other".
    pub kind: String,
    /// The captured bytes, when taken.
    pub content: Option<String>,
    /// For an import: the title address of byte 0 of the buffer.
    pub guest_base: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct StageRec {
    /// "vertex", "pixel", "compute", ...
    pub stage: String,
    pub hash: String,
    /// Blob with the SPIR-V.
    pub spirv: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PipelineRec {
    pub handle: u64,
    pub compute: bool,
    pub label: String,
    pub topology: u32,
    pub state: String,
    pub stages: Vec<StageRec>,
    /// Attachment formats a graphics pipeline was made for.
    pub color_formats: Vec<i32>,
    pub depth_format: Option<i32>,
}

/// One range of title memory, at the address it had in the capturing process.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct MemRec {
    pub base: u64,
    pub len: u64,
    pub section: String,
    /// The device address the capture's import had: informational. A replay's
    /// imports get their own, which is why memory holding device addresses is
    /// listed in `not_captured` rather than replayed.
    pub device_address: Option<u64>,
    /// The buffer the capture imported this range as, and where in it the range starts.
    pub buffer: u64,
    pub buffer_offset: u64,
}

/// One slice of the parameter ring: `len` bytes at ring byte `offset`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct RingRec {
    pub offset: u64,
    pub len: u64,
    pub section: String,
}

/// The name of the blob section for a SPIR-V module.
pub fn spirv_section(hash: &str) -> String {
    format!("spirv/{hash}.spv")
}

/// The name of the blob section for a memory range.
pub fn memory_section(base: u64) -> String {
    format!("mem/{base:016x}.bin")
}

/// The name of the blob section for a parameter-ring slice.
pub fn ring_section(offset: u64) -> String {
    format!("ring/{offset:08x}.bin")
}

/// One indirect command's argument bytes, read when its submission was made.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct HostArgs {
    /// Submission and command index in `commands.json`.
    pub submission: u32,
    pub command: u32,
    /// The title address the bytes were read at.
    pub title: u64,
    /// Bytes per record (`capture::args::Kind::stride`).
    #[serde(default)]
    pub stride: u32,
    pub bytes: Vec<u8>,
}

/// One span of title memory a submission's root parameters named, kept at submission time.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct HostData {
    /// The stream index in `commands.json` before which the bytes are written back.
    pub submission: u32,
    /// The captured buffer and offset the span lies at (the replay's `Hosts` key).
    pub buffer: u64,
    pub offset: u64,
    /// The title address the bytes were read at.
    pub title: u64,
    pub len: u64,
    /// Where the bytes start in [`Meta::host_data_section`].
    pub at: u64,
}
