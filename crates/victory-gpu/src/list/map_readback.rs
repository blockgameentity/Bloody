//! A render target the title has `Map`ped, copied back into its own memory after the GPU drew it.
//!
//! On the console the card and the CPU share a texture's memory: the title read-locks its GPU-written
//! exposure value targets and reads them a frame later with no fence (vodka serves the same read
//! locks of this build with readback buffers, `larp-gpu/src/copyback.rs`). Here the card writes a
//! Vulkan image and `Map` answers with title memory, which holds whatever it held before.
//!
//! `VICTORY_MAP_READBACK=1` (runtime, default off): a submission that renders into such a texture
//! ends with a copy of it into that memory, ordered before the title's fence like any other write.
//! Only 1x1 2D textures: their one texel is at offset 0 whatever the console's tiling, and copying
//! larger ones needs the console's surface layout. Off, the submissions that would copy are only
//! counted (`map_readback.written`), which says whether the title does this at all.

use std::sync::Once;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::copy_memory::ImageToBuffer;
use victory_vulkan::stream::{Command, Stream, handles};

use crate::object::This;

/// Textures remembered at once; the title has two exposure targets and a handful of other 1x1s.
const MOST: usize = 64;

static MAPPED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// `MAPPED.len()`, so a submission with nothing to do takes no lock.
static HELD: AtomicUsize = AtomicUsize::new(0);
static NOTED: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static NO_PLACE: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("map_readback.textures", &NOTED),
        ("map_readback.written", &WRITTEN),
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

/// The title `Map`ped `resource`.
pub(crate) fn note_map(resource: This, shape: Shape) {
    if eligible(shape).is_none() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let mut mapped = MAPPED.lock();
    let key = resource as usize;
    if mapped.contains(&key) {
        return;
    }
    if mapped.len() == MOST {
        mapped.remove(0);
    }
    mapped.push(key);
    HELD.store(mapped.len(), Relaxed);
    if NOTED.fetch_add(1, Relaxed) < 8 {
        tracing::info!(resource = format_args!("{key:#x}"), ?shape, "the title mapped a 1x1 texture");
    }
}

/// `resource` is released.
pub(crate) fn forget(resource: usize) {
    if HELD.load(Relaxed) == 0 {
        return;
    }
    let mut mapped = MAPPED.lock();
    mapped.retain(|&k| k != resource);
    HELD.store(mapped.len(), Relaxed);
}

/// A mapped texture that has an image: where it is read from and written to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub key: usize,
    pub image: u64,
    pub format: i32,
    /// The texture's title memory.
    pub address: u64,
    pub bytes: u64,
}

/// Which candidates some stream opens a pass on as a colour target. One walk over the commands
/// whatever the number of candidates: this runs on the submitting thread, switch on or off.
fn rendered(streams: &[Stream], candidates: &[Candidate]) -> Vec<bool> {
    let mut found = vec![false; candidates.len()];
    for command in streams.iter().flat_map(|s| s.commands()) {
        let Command::BeginTarget { color, .. } = command else { continue };
        for (candidate, found) in candidates.iter().zip(&mut found) {
            let image = handles::image(candidate.image);
            *found |= color.iter().any(|&(i, _, _)| i == image);
        }
    }
    found
}

/// Appends to the last stream one copy per candidate the streams render into; `place` answers the
/// `(buffer, offset)` of `bytes` bytes at a title address. Returns the candidates copied.
pub(crate) fn plan(
    streams: &mut [Stream],
    candidates: &[Candidate],
    copy: bool,
    place: impl Fn(u64, u64) -> Option<(u64, u64)>,
) -> Vec<usize> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut commands = Vec::new();
    let mut copied = Vec::new();
    for (c, drawn) in candidates.iter().zip(rendered(streams, candidates)) {
        if !drawn {
            continue;
        }
        WRITTEN.fetch_add(1, Relaxed);
        if !copy {
            continue;
        }
        let Some((buffer, offset)) = place(c.address, c.bytes) else {
            NO_PLACE.fetch_add(1, Relaxed);
            continue;
        };
        commands.push(Command::CopyImageToBuffer(ImageToBuffer::rect(
            handles::image(c.image),
            handles::format(c.format),
            (1, 1),
            handles::buffer(buffer),
            offset,
        )));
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
        .filter_map(|&key| {
            let (address, _) = crate::resource::texture_memory(key as This)?;
            let bytes = eligible(crate::resource::shape(key as This)?)?;
            let (image, _, format, ..) = crate::target::handles(key as This)?;
            Some(Candidate { key, image, format, address: address as u64, bytes })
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
