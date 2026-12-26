//! A texture the GPU writes and the title's CPU reads through `Map`, served from a readback buffer.
//!
//! On the console the card and the CPU share a texture's memory: the title read-locks its GPU-written
//! exposure targets, trail map byte grids and 1k block a frame later with no fence. Here the card
//! writes a Vulkan image and title memory holds whatever it held before.
//!
//! `VICTORY_MAP_READBACK` (runtime, default on; `=0` = title memory, writes only counted). The rule is
//! vodka's (`larp-gpu/src/copyback.rs`, GPL-3.0):
//! - The first read lock ([`lock`]) of such a texture makes one host-cached buffer, mapped for life.
//! - Every submission that writes the texture (render pass, clear, copy, or compute dispatch while it
//!   is bound as a UAV) ends with a copy into that buffer; one written before the buffer existed is
//!   copied behind the next submission.
//! - A read lock is answered with the buffer. It never waits: the copies land in place in queue
//!   order, so the buffer holds the newest finished one (zeros before the first, as fresh memory).
//! - A lock that may write, a lock at an offset, and anything that is no lock keep title memory. After
//!   a write lock reads do too, until the card writes the texture again.
//!
//! Title memory is never written, so a VRAM tile is not touched and no page fault waits for the card.
//!
//! Covered: 1x1 2D uncompressed textures, and linear 1D/2D ones up to [`MAX_LINEAR_BYTES`] (one mip,
//! layer and sample) with the console's row pitch. The water's CPU views do not come through `Map`:
//! the title takes the texture's address itself, which this module cannot see.

mod lock;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Once};

use ash::vk;
use parking_lot::Mutex;
use victory_vulkan::copy_memory::{ImageToBuffer, Staging};
use victory_vulkan::stream::{Command, Stream, handles};

use crate::object::This;

/// Textures served at once; more keep title memory (`map_readback.full`).
const MOST: usize = 64;
/// Largest linear texture read back. A read lock names it, so a big cache the CPU writes is not one.
pub(crate) const MAX_LINEAR_BYTES: u64 = 4 << 20;

static HELD: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
/// `HELD.len()`, so a submission with nothing to do takes no lock.
static COUNT: AtomicUsize = AtomicUsize::new(0);
static NOTED: AtomicU64 = AtomicU64::new(0);
static NOTED_LINEAR: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static WRITTEN_RT: AtomicU64 = AtomicU64::new(0);
static WRITTEN_CLEAR: AtomicU64 = AtomicU64::new(0);
static WRITTEN_COPY: AtomicU64 = AtomicU64::new(0);
static WRITTEN_UAV: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static MAP_BUFFER: AtomicU64 = AtomicU64::new(0);
static MAP_TITLE: AtomicU64 = AtomicU64::new(0);
static MAP_WRITE: AtomicU64 = AtomicU64::new(0);
static MAP_NO_LOCK: AtomicU64 = AtomicU64::new(0);
static MAP_OFFSET: AtomicU64 = AtomicU64::new(0);
static MAP_SHAPE: AtomicU64 = AtomicU64::new(0);
static FULL: AtomicU64 = AtomicU64::new(0);
static NO_BUFFER: AtomicU64 = AtomicU64::new(0);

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
        // Maps of textures the GPU may write, by answer: the buffer; title memory because the GPU
        // has not written it, the lock may write, it is no lock, it has an offset, or its shape.
        ("map_readback.map_buffer", &MAP_BUFFER),
        ("map_readback.map_title", &MAP_TITLE),
        ("map_readback.map_write", &MAP_WRITE),
        ("map_readback.map_no_lock", &MAP_NO_LOCK),
        ("map_readback.map_offset", &MAP_OFFSET),
        ("map_readback.map_shape", &MAP_SHAPE),
        ("map_readback.full", &FULL),
        ("map_readback.no_buffer", &NO_BUFFER),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAP_READBACK").is_none_or(|v| v != "0"))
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
    /// Minimum bytes required in the destination buffer span for `vkCmdCopyImageToBuffer`.
    pub bytes: u64,
    /// Bytes of one texel.
    pub texel: u64,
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

/// Copy geometry (rows at the console's pitch, mip 0 at the start) for a small linear/pitched 1D or 2D uncompressed texture.
pub(crate) fn eligible_linear(
    shape: Shape,
    pitch_bytes: u64,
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
    if bytes == 0 || bytes > MAX_LINEAR_BYTES {
        return None;
    }
    Some(CopySpec {
        extent: (width, height),
        row_length,
        bytes,
        texel: texel_bytes,
        is_one_by_one: width == 1 && height == 1,
    })
}

/// Resolves the readback copy spec for `shape` and its full `ResourceDesc`.
fn copy_spec(shape: Shape, desc: &crate::resource::ResourceDesc) -> Option<CopySpec> {
    if let Some(bytes) = eligible(shape) {
        return Some(CopySpec {
            extent: (1, 1),
            row_length: 0,
            bytes,
            texel: bytes,
            is_one_by_one: true,
        });
    }
    let layout = crate::resource::texture_layout(desc)?;
    let plane = layout.planes.first()?;
    let is_linear = plane.layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    let mip0 = plane.layout.mips.first()?;
    eligible_linear(shape, u64::from(mip0.pitch), is_linear)
}

/// The buffer of a served texture.
#[derive(Clone)]
struct Buffer {
    raw: u64,
    /// Where the title reads it.
    at: usize,
    _keep: Option<Arc<Staging>>,
}

impl Buffer {
    fn new(device: &victory_vulkan::device::Device, bytes: u64) -> Option<Buffer> {
        let staging = match Staging::new(device, bytes) {
            Ok(staging) => Arc::new(staging),
            Err(error) => {
                tracing::warn!(bytes, error, "no readback buffer for a mapped texture: it keeps title memory");
                return None;
            }
        };
        let at = staging.zeroed()?;
        Some(Buffer { raw: vk::Handle::as_raw(staging.buffer()), at: at.as_ptr() as usize, _keep: Some(staging) })
    }
}

/// A texture the title read-locked.
struct Entry {
    key: usize,
    spec: CopySpec,
    /// `None` with the switch off, or refused by the driver.
    buffer: Option<Buffer>,
    /// The buffer is the answer: a copy is recorded, or the GPU wrote the texture and one is `owed`.
    fresh: bool,
    /// Copy behind the next submission whether or not that one writes the texture.
    owed: bool,
}

/// `Map` of texture `resource` with read range `range` and out pointer `out`: the address to hand the
/// title in place of the texture's memory, if any. Never waits for the card.
pub(crate) fn mapped(resource: This, desc: &crate::resource::ResourceDesc, range: u64, out: u64) -> Option<*mut u8> {
    if !desc.gpu_writable() {
        return None;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let shape = crate::resource::shape(resource)?;
    let key = resource as usize;
    let peek = crate::host_os::read_own_memory;
    let refused = |n: &AtomicU64, why: &str| {
        if n.fetch_add(1, Relaxed) < 8 {
            tracing::info!(resource = format_args!("{key:#x}"), ?shape, why, "a texture Map keeps title memory");
        }
    };
    match lock::mode(key, out, peek) {
        Some(lock::READ) => {}
        Some(mode) => {
            title_writes(&mut HELD.lock(), key);
            refused(&MAP_WRITE, if mode == 2 { "a write lock" } else { "a lock that may write" });
            return None;
        }
        None => {
            refused(&MAP_NO_LOCK, "no lock of this texture");
            return None;
        }
    }
    if lock::begin(range, peek) != 0 {
        refused(&MAP_OFFSET, "a read lock at an offset");
        return None;
    }
    let Some(spec) = copy_spec(shape, desc) else {
        refused(&MAP_SHAPE, "a read lock of a shape not copied back");
        return None;
    };
    let known = HELD.lock().iter().any(|e| e.key == key);
    if !known {
        // Made outside the lock: a submission must not wait for an allocation.
        // One the driver refused is not asked for again: the texture stays with title memory.
        let buffer = if on() { Buffer::new(crate::record::shared_if_open()?.device(), spec.bytes) } else { None };
        if on() && buffer.is_none() {
            NO_BUFFER.fetch_add(1, Relaxed);
        }
        let written = drawn(resource);
        let entry = Entry { key, spec, buffer, fresh: written, owed: written };
        if !remember(&mut HELD.lock(), entry) {
            refused(&FULL, "too many mapped textures");
            return None;
        }
        let n = if spec.is_one_by_one { &NOTED } else { &NOTED_LINEAR };
        if n.fetch_add(1, Relaxed) < 8 {
            tracing::info!(resource = format_args!("{key:#x}"), ?shape, ?spec, "the title read-locks a GPU texture");
        }
    }
    let at = answer(&HELD.lock(), key);
    if at.is_some() { &MAP_BUFFER } else { &MAP_TITLE }.fetch_add(1, Relaxed);
    at.map(|at| at as *mut u8)
}

/// Whether the card has written `resource`'s image, and the image is not a copy of title memory.
fn drawn(resource: This) -> bool {
    crate::target::handles(resource).is_some_and(|(image, ..)| {
        victory_vulkan::target_layout::get(handles::image(image)) != vk::ImageLayout::UNDEFINED
    }) && !crate::target::made_from_memory(resource)
}

/// Where a read of `key` goes, `None` for title memory.
fn answer(held: &[Entry], key: usize) -> Option<usize> {
    let entry = held.iter().find(|e| e.key == key && e.fresh)?;
    Some(entry.buffer.as_ref()?.at)
}

/// The CPU may write `key`: title memory is the newer of the two until the card writes again.
fn title_writes(held: &mut [Entry], key: usize) {
    if let Some(entry) = held.iter_mut().find(|e| e.key == key) {
        (entry.fresh, entry.owed) = (false, false);
    }
}

/// False when there is no room. A texture another thread added first keeps its entry.
fn remember(held: &mut Vec<Entry>, entry: Entry) -> bool {
    if held.iter().any(|e| e.key == entry.key) {
        return true;
    }
    if held.len() >= MOST {
        return false;
    }
    held.push(entry);
    COUNT.store(held.len(), Relaxed);
    true
}

/// `resource` is released: its buffer goes once the submissions that name it are done.
pub(crate) fn forget(resource: usize) {
    if COUNT.load(Relaxed) == 0 {
        return;
    }
    let gone = {
        let mut held = HELD.lock();
        let gone = held.iter().position(|e| e.key == resource).map(|i| held.swap_remove(i));
        COUNT.store(held.len(), Relaxed);
        gone
    };
    if let Some(buffer) = gone.and_then(|e| e.buffer) {
        crate::remap::retire(Box::new(buffer));
    }
}

/// A served texture that has an image: where it is copied from and to.
#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub key: usize,
    pub image: u64,
    pub format: i32,
    pub spec: CopySpec,
    /// The buffer copied into; `None` only counts.
    pub buffer: Option<u64>,
    /// Copied even when these streams do not write it.
    pub owed: bool,
    /// Whether this resource was bound as a storage image (UAV) by compute.
    pub uav_written: bool,
}

/// Which candidates some stream writes via render-target attachment, clear, copy destination,
/// or compute dispatch (when the candidate has an active UAV storage bind). One look at each
/// command that touches an image ([`Stream::index`]) regardless of the number of candidates: this
/// runs on the submitting thread, switch on or off.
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
    let mut look = |command: &Command| {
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
    };
    let mut indexed_dispatch = false;
    for stream in streams {
        match stream.index() {
            Some(index) => {
                index.images().iter().for_each(|&i| look(&stream.commands()[i as usize]));
                indexed_dispatch |= index.dispatches();
            }
            None => stream.commands().iter().for_each(&mut look),
        }
    }
    has_dispatch |= indexed_dispatch;
    if has_dispatch {
        for (candidate, slot) in candidates.iter().zip(found.iter_mut()) {
            if candidate.uav_written {
                slot.insert(WriteMask::UAV);
            }
        }
    }
    found
}

/// Appends to the last stream one copy per candidate that is owed one or that the streams write.
/// Returns the candidates copied.
pub(crate) fn plan(streams: &mut [Stream], candidates: &[Candidate]) -> Vec<usize> {
    if candidates.is_empty() || streams.is_empty() {
        return Vec::new();
    }
    let mut commands = Vec::new();
    let mut copied = Vec::new();
    for (c, kind) in candidates.iter().zip(written_kinds(streams, candidates)) {
        if !kind.any() && !c.owed {
            continue;
        }
        // Only color images have a single packed plane matching `CopyImageToBuffer` here.
        if victory_vulkan::format::aspect(handles::format(c.format)) != vk::ImageAspectFlags::COLOR {
            continue;
        }
        if kind.any() {
            WRITTEN.fetch_add(1, Relaxed);
        }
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
        let Some(buffer) = c.buffer else {
            continue;
        };
        let (image, format) = (handles::image(c.image), handles::format(c.format));
        commands.push(Command::CopyImageToBuffer(
            ImageToBuffer::rect(image, format, c.spec.extent, handles::buffer(buffer), 0)
                .row_length(c.spec.row_length),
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
    if COUNT.load(Relaxed) == 0 {
        return;
    }
    // The buffers are kept alive by the clones until the copies are in the streams; from there a
    // release keeps them until the submission is done ([`forget`]). The title's Maps do not wait for
    // the walk over the commands.
    let held: Vec<(usize, CopySpec, Option<Buffer>, bool)> =
        HELD.lock().iter().map(|e| (e.key, e.spec, e.buffer.clone(), e.owed)).collect();
    let candidates: Vec<Candidate> = held
        .iter()
        .filter_map(|(key, spec, buffer, owed)| {
            let (image, _, format, ..) = crate::target::handles(*key as This)?;
            same_texel(handles::format(format), *spec).then(|| Candidate {
                key: *key,
                image,
                format,
                spec: *spec,
                buffer: buffer.as_ref().map(|b| b.raw),
                owed: *owed,
                uav_written: crate::hazard::gpu_written(*key),
            })
        })
        .collect();
    let copied = plan(streams, &candidates);
    if !copied.is_empty() {
        delivered(&mut HELD.lock(), &copied);
    }
}

/// Whether the image's texels are as wide as the console's (a stand-in format's may not be).
fn same_texel(format: vk::Format, spec: CopySpec) -> bool {
    victory_vulkan::upload::byte_size_3d(format, 1, 1, 1) == Some(spec.texel)
}

fn delivered(held: &mut [Entry], copied: &[usize]) {
    for entry in held.iter_mut().filter(|e| copied.contains(&e.key)) {
        (entry.fresh, entry.owed) = (true, false);
    }
}

#[cfg(test)]
#[path = "map_readback_tests.rs"]
mod tests;
