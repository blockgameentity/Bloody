//! A render target or UAV texture the title has `Map`ped, copied back into its own memory after
//! the GPU wrote it.
//!
//! On the console the card and the CPU share a texture's memory: the title read-locks its GPU-written
//! exposure value targets, trail map byte grids, and 1k block a frame later with no fence (vodka
//! serves the same read locks of this build with readback buffers, `larp-gpu/src/copyback.rs`). Here
//! the card writes a Vulkan image and `Map` answers with title memory, which holds whatever it held
//! before.
//!
//! `VICTORY_MAP_READBACK=1` (runtime, default off): a submission that writes such a texture (render
//! pass color attachment, clear, copy destination, or compute dispatch while the texture is bound as
//! a UAV) ends with `CopyImageToBuffer` into that memory, ordered before the title's fence like any
//! other write, and drops the glyph-refresh shadow so the copied bytes are not uploaded back.
//!
//! Covered layouts:
//! - 1x1 2D uncompressed textures (one texel is at offset 0 regardless of console tiling).
//! - Small linear/pitched 1D or 2D uncompressed textures (<= `MAX_LINEAR_BYTES`, single mip/layer/
//!   sample) using the console's exact mip-0 pitch and offset from `resource::texture_layout`.
//!
//! Off, the submissions that would copy are only counted (`map_readback.written*`), which shows
//! whether the title writes mapped textures by each path.

use std::sync::Once;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;
use victory_vulkan::copy_memory::ImageToBuffer;
use victory_vulkan::stream::{Command, Stream, handles};

use crate::object::This;

/// Textures remembered at once; 1x1 targets are never evicted by non-1x1 linear textures.
const MOST: usize = 64;
/// Upper bound on linear/pitched mapped texture readbacks (excludes large CPU-written caches such
/// as Scaleform's 2048x2048 glyph atlas).
pub(crate) const MAX_LINEAR_BYTES: u64 = 64 * 1024;

static MAPPED: Mutex<Vec<(usize, bool)>> = Mutex::new(Vec::new());
/// `MAPPED.len()`, so a submission with nothing to do takes no lock.
static HELD: AtomicUsize = AtomicUsize::new(0);
static NOTED: AtomicU64 = AtomicU64::new(0);
static NOTED_LINEAR: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static WRITTEN_RT: AtomicU64 = AtomicU64::new(0);
static WRITTEN_CLEAR: AtomicU64 = AtomicU64::new(0);
static WRITTEN_COPY: AtomicU64 = AtomicU64::new(0);
static WRITTEN_UAV: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static NO_PLACE: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("map_readback.textures", &NOTED),
        ("map_readback.textures_linear", &NOTED_LINEAR),
        ("map_readback.written", &WRITTEN),
        ("map_readback.written_rt", &WRITTEN_RT),
        ("map_readback.written_clear", &WRITTEN_CLEAR),
        ("map_readback.written_copy", &WRITTEN_COPY),
        ("map_readback.written_uav", &WRITTEN_UAV),
        ("map_readback.copied", &COPIED),
        ("map_readback.no_place", &NO_PLACE),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAP_READBACK").is_some_and(|v| v == "1"))
}

/// The shape of a resource, as far as this module reads it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub dimension: u32,
    pub width: u64,
    pub height: u32,
    pub layers: u16,
    pub mips: u16,
    pub samples: u32,
    pub format: u32,
}

/// Copy geometry for a mapped texture readback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopySpec {
    pub extent: (u32, u32),
    /// Buffer row length in texels (`0` when tightly packed).
    pub row_length: u32,
    /// Offset of mip 0 from the texture's title base address.
    pub src_offset: u64,
    /// Minimum bytes required in the destination buffer span for `vkCmdCopyImageToBuffer`.
    pub bytes: u64,
    pub is_one_by_one: bool,
}

/// Kinds of GPU writes observed for a mapped candidate within one submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WriteMask(u8);

impl WriteMask {
    pub const NONE: Self = Self(0);
    pub const RT: Self = Self(1 << 0);
    pub const CLEAR: Self = Self(1 << 1);
    pub const COPY: Self = Self(1 << 2);
    pub const UAV: Self = Self(1 << 3);

    pub(crate) fn any(self) -> bool {
        self.0 != 0
    }

    pub(crate) fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub(crate) fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// The bytes of the one texel of a texture that can be copied back: 2D, 1x1, one mip, one layer,
/// one sample, uncompressed.
pub(crate) fn eligible(shape: Shape) -> Option<u64> {
    const TEXTURE_2D: u32 = 3;
    let one = shape.dimension == TEXTURE_2D
        && shape.width == 1
        && shape.height == 1
        && shape.layers == 1
        && shape.mips <= 1
        && shape.samples <= 1;
    match crate::resource::element(shape.format) {
        Some((bytes, 1)) if one => Some(bytes),
        _ => None,
    }
}

/// Copy geometry for a small linear/pitched 1D or 2D uncompressed texture.
pub(crate) fn eligible_linear(
    shape: Shape,
    pitch_bytes: u64,
    mip0_offset: u64,
    is_linear: bool,
) -> Option<CopySpec> {
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    if !is_linear || shape.layers != 1 || shape.mips > 1 || shape.samples > 1 {
        return None;
    }
    let valid_dim = (shape.dimension == TEXTURE_2D && shape.height >= 1)
        || (shape.dimension == TEXTURE_1D && shape.height == 1);
    if !valid_dim || shape.width == 0 {
        return None;
    }
    let width = u32::try_from(shape.width).ok()?;
    let height = shape.height;
    let (texel_bytes, block_w) = crate::resource::element(shape.format)?;
    if block_w != 1 {
        return None;
    }
    let tight_row = u64::from(width).checked_mul(texel_bytes)?;
    let row_pitch = if pitch_bytes == 0 { tight_row } else { pitch_bytes };
    let rl_texels = victory_vulkan::copy_memory::row_length(row_pitch, texel_bytes, 1, width)?;
    let row_length = if row_pitch == tight_row { 0 } else { rl_texels };
    let bytes = u64::from(height - 1).checked_mul(row_pitch)?.checked_add(tight_row)?;
    if bytes == 0 || bytes > MAX_LINEAR_BYTES || mip0_offset.checked_add(bytes).is_none() {
        return None;
    }
    Some(CopySpec {
        extent: (width, height),
        row_length,
        src_offset: mip0_offset,
        bytes,
        is_one_by_one: width == 1 && height == 1,
    })
}

/// Resolves the readback copy spec for `shape` and its full `ResourceDesc`.
fn copy_spec(shape: Shape, desc: Option<&crate::resource::ResourceDesc>) -> Option<CopySpec> {
    if let Some(bytes) = eligible(shape) {
        return Some(CopySpec {
            extent: (1, 1),
            row_length: 0,
            src_offset: 0,
            bytes,
            is_one_by_one: true,
        });
    }
    let desc = desc?;
    let layout = crate::resource::texture_layout(desc)?;
    let plane = layout.planes.first()?;
    let is_linear = plane.layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    let mip0 = plane.layout.mips.first()?;
    eligible_linear(shape, u64::from(mip0.pitch), mip0.offset, is_linear)
}

/// Inserts `(key, is_one_by_one)` without letting non-1x1 entries evict 1x1 exposure targets.
fn remember(list: &mut Vec<(usize, bool)>, key: usize, is_one_by_one: bool) -> bool {
    if list.iter().any(|&(k, _)| k == key) {
        return false;
    }
    if list.len() == MOST {
        if let Some(evict) = list.iter().position(|&(_, one)| !one) {
            list.remove(evict);
        } else {
            list.remove(0);
        }
    }
    list.push((key, is_one_by_one));
    true
}

/// The title `Map`ped `resource`.
pub(crate) fn note_map(resource: This, shape: Shape) {
    let desc = if eligible(shape).is_none() {
        crate::resource::texture_memory(resource).map(|(_, d)| d)
    } else {
        None
    };
    let Some(spec) = copy_spec(shape, desc.as_ref()) else {
        return;
    };
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let mut mapped = MAPPED.lock();
    let key = resource as usize;
    if !remember(&mut mapped, key, spec.is_one_by_one) {
        return;
    }
    HELD.store(mapped.len(), Relaxed);
    if spec.is_one_by_one {
        if NOTED.fetch_add(1, Relaxed) < 8 {
            tracing::info!(
                resource = format_args!("{key:#x}"),
                ?shape,
                "the title mapped a 1x1 texture"
            );
        }
    } else if NOTED_LINEAR.fetch_add(1, Relaxed) < 8 {
        tracing::info!(
            resource = format_args!("{key:#x}"),
            ?shape,
            ?spec,
            "the title mapped a small linear texture"
        );
    }
}

/// `resource` is released.
pub(crate) fn forget(resource: usize) {
    if HELD.load(Relaxed) == 0 {
        return;
    }
    let mut mapped = MAPPED.lock();
    mapped.retain(|&(k, _)| k != resource);
    HELD.store(mapped.len(), Relaxed);
}

/// A mapped texture that has an image: where it is read from and written to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub key: usize,
    pub image: u64,
    pub format: i32,
    /// The texture's title memory base address.
    pub address: u64,
    /// Offset of mip 0 from `address`.
    pub src_offset: u64,
    pub extent: (u32, u32),
    /// Texels between rows in the destination buffer (`0` for tightly packed).
    pub row_length: u32,
    pub bytes: u64,
    /// Whether this resource was bound as a storage image (UAV) by compute.
    pub uav_written: bool,
}

/// Which candidates some stream writes via render-target attachment, clear, copy destination,
/// or compute dispatch (when the candidate has an active UAV storage bind). One walk over the
/// commands regardless of the number of candidates: this runs on the submitting thread, switch
/// on or off.
fn written_kinds(streams: &[Stream], candidates: &[Candidate]) -> Vec<WriteMask> {
    let mut found = vec![WriteMask::NONE; candidates.len()];
    let mut has_dispatch = false;
    let mark = |found: &mut [WriteMask], target: vk::Image, kind: WriteMask| {
        for (candidate, slot) in candidates.iter().zip(found.iter_mut()) {
            if handles::image(candidate.image) == target {
                slot.insert(kind);
            }
        }
    };
    for command in streams.iter().flat_map(|s| s.commands()) {
        match command {
            Command::BeginTarget { color, depth, .. } => {
                for &(image, _, _) in color {
                    mark(&mut found, image, WriteMask::RT);
                }
                if let Some((image, _, _)) = depth {
                    mark(&mut found, *image, WriteMask::RT);
                }
            }
            Command::ClearTarget { image, .. } | Command::ClearColorImage { image, .. } => {
                mark(&mut found, *image, WriteMask::CLEAR);
            }
            Command::CopyBufferToImage { image, .. } | Command::CopyImage { to: image, .. } => {
                mark(&mut found, *image, WriteMask::COPY);
            }
            Command::CopyImageRegion(region) => {
                mark(&mut found, region.to, WriteMask::COPY);
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                has_dispatch = true;
            }
            _ => {}
        }
    }
    if has_dispatch {
        for (candidate, slot) in candidates.iter().zip(found.iter_mut()) {
            if candidate.uav_written {
                slot.insert(WriteMask::UAV);
            }
        }
    }
    found
}

/// Appends to the last stream one copy per candidate the streams write; `place` answers the
/// `(buffer, offset)` of `bytes` bytes at a title address. Returns the candidates copied.
pub(crate) fn plan(
    streams: &mut [Stream],
    candidates: &[Candidate],
    copy: bool,
    place: impl Fn(u64, u64) -> Option<(u64, u64)>,
) -> Vec<usize> {
    if candidates.is_empty() || streams.is_empty() {
        return Vec::new();
    }
    let mut commands = Vec::new();
    let mut copied = Vec::new();
    for (c, kind) in candidates.iter().zip(written_kinds(streams, candidates)) {
        if !kind.any() {
            continue;
        }
        // Only color images have a single packed plane matching `CopyImageToBuffer` here.
        if victory_vulkan::format::aspect(handles::format(c.format)) != vk::ImageAspectFlags::COLOR {
            continue;
        }
        WRITTEN.fetch_add(1, Relaxed);
        if kind.contains(WriteMask::RT) {
            WRITTEN_RT.fetch_add(1, Relaxed);
        }
        if kind.contains(WriteMask::CLEAR) {
            WRITTEN_CLEAR.fetch_add(1, Relaxed);
        }
        if kind.contains(WriteMask::COPY) {
            WRITTEN_COPY.fetch_add(1, Relaxed);
        }
        if kind.contains(WriteMask::UAV) {
            WRITTEN_UAV.fetch_add(1, Relaxed);
        }
        if !copy {
            continue;
        }
        let target_addr = c.address.saturating_add(c.src_offset);
        let Some((buffer, offset)) = place(target_addr, c.bytes) else {
            NO_PLACE.fetch_add(1, Relaxed);
            continue;
        };
        commands.push(Command::CopyImageToBuffer(
            ImageToBuffer::rect(
                handles::image(c.image),
                handles::format(c.format),
                c.extent,
                handles::buffer(buffer),
                offset,
            )
            .row_length(c.row_length),
        ));
        copied.push(c.key);
    }
    if let Some(last) = streams.last_mut() {
        COPIED.fetch_add(commands.len() as u64, Relaxed);
        for command in commands {
            last.push(command);
        }
    }
    copied
}

/// Run on every submission's streams, after their passes are recorded.
pub(crate) fn append(streams: &mut [Stream]) {
    if HELD.load(Relaxed) == 0 {
        return;
    }
    // Held while the resources are read: a release waits in [`forget`].
    let mapped = MAPPED.lock();
    let candidates: Vec<Candidate> = mapped
        .iter()
        .filter_map(|&(key, _)| {
            let (address, desc) = crate::resource::texture_memory(key as This)?;
            let shape = crate::resource::shape(key as This)?;
            let spec = copy_spec(shape, Some(&desc))?;
            let (image, _, format, ..) = crate::target::handles(key as This)?;
            Some(Candidate {
                key,
                image,
                format,
                address: address as u64,
                src_offset: spec.src_offset,
                extent: spec.extent,
                row_length: spec.row_length,
                bytes: spec.bytes,
                uav_written: crate::hazard::gpu_written(key),
            })
        })
        .collect();
    drop(mapped);
    let copied = plan(streams, &candidates, on(), |address, bytes| {
        crate::phys::vram_tiles_wait::note_view(address, bytes);
        crate::phys::vram_tiles::written::note_range(address, bytes);
        let (buffer, offset, room) = crate::resource::device_span(address)?;
        (room >= bytes).then_some((buffer, offset))
    });
    for key in copied {
        // The image is the newer of the two from here on: an image once made from memory is no
        // longer refreshed from the bytes this copy writes.
        crate::target::gpu_owns_mapped(key);
    }
}

#[cfg(test)]
#[path = "map_readback_tests.rs"]
mod tests;
