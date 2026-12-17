//! P1 step 2: the title's descriptor heap, mirrored index for index.
//!
//! `VK_EXT_descriptor_heap` makes a descriptor heap *memory*: a resource heap
//! is a buffer that `vkWriteResourceDescriptorsEXT` fills and a shader indexes
//! directly, with no `VkDescriptorSet`, no ring and no stamping. G4 answered
//! the questions this module is built on (`gates/g4_heap.rs`, `PLAN.md` §22):
//!
//! - A title heap index `i` is our index `i`, at `i * 32` bytes: the driver
//!   takes `ArrayStrideIdEXT` 32 for every descriptor kind, so the title's own
//!   stride is ours and there is no remap table (§8.2 (a)).
//! - An image descriptor is written from a `VkImageViewCreateInfo`: the
//!   `VkImage` must exist, no `VkImageView` object does.
//! - A buffer descriptor is a device address and a size: no `VkBuffer`.
//! - One heap is `maxResourceHeapSize`, 32 MiB, less a reserved range
//!   (96,768 B): 1,045,552 slots, and the title's 341,410 high-water fits.
//!
//! Everything here is behind `VICTORY_DESC_HEAP`, which is **off**: unset, the
//! descriptor-buffer path and the stamping code are what run, and nothing in
//! this module is touched. A device whose `VK_EXT_descriptor_heap` came back
//! false (or which `VICTORY_CAPS_MASK=descriptor_heap` hid) makes
//! [`Mirror::open`] answer `Ok(None)`: inert, not an error (§2.1 rule 3).
//!
//! What is *not* here: no draw binds the heap, no image is created, and the
//! translator still reads descriptor words from title memory. Those are P1's
//! other steps.

mod mirror;
pub mod pipeline;
pub mod sampler_slots;
pub mod sets;
pub mod views;
mod record;

/// The `VK_EXT_descriptor_heap` entry points for `device`.
///
/// Answers an error when the extension is not enabled, for the same reason
/// `descriptor::buffer::loader` does: the function pointers only resolve on a
/// device that asked for them, and calling one anyway is a null dispatch.
pub fn loader(device: &crate::device::Device) -> Result<ash::ext::descriptor_heap::Device, String> {
    if !device.extensions.descriptor_heap {
        return Err("VK_EXT_descriptor_heap is not enabled on this device".to_owned());
    }
    Ok(ash::ext::descriptor_heap::Device::load(
        device.instance(),
        device.device(),
    ))
}

pub use mirror::Mirror;
pub use record::{ImageWant, Record, Want};

/// The run's mirror heap, when `VICTORY_DESC_HEAP` asked for one and the
/// device has the extension.
///
/// One heap per process because a heap is bound per pass and every recorded
/// command buffer must name the *same* one; a `Mirror` is owned by whoever
/// opens it, and the stream command needs it to outlive each submission.
static MIRROR: parking_lot::Mutex<Option<usize>> = parking_lot::Mutex::new(None);

// The mirror is process-lived. Publish only after both heaps are initialized.
static READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A capability fallback must keep using the ordinary stamp memo.
pub fn ready() -> bool {
    READY.load(std::sync::atomic::Ordering::Acquire)
}

/// Opens the run's mirror, keeping it for the stream to bind. Idempotent: a
/// second call answers whether a heap exists, it does not open another.
///
/// The `Mirror` is leaked behind the `usize`: it lives as long as the process's
/// device, exactly like `PARAMETERS` and `BAND` do, and keeping the pointer as
/// a `usize` is how those statics stay `Send` without an `unsafe impl` (a
/// `Mirror` holds the heap's CPU mapping, a raw pointer).
pub fn open(device: &crate::device::Device) -> Result<bool, String> {
    let mut held = MIRROR.lock();
    if held.is_some() {
        return Ok(true);
    }
    match Mirror::open(device)? {
        Some(mirror) => {
            *held = Some(Box::into_raw(Box::new(mirror)) as usize);
            sampler_slots::init(device);
            READY.store(true, std::sync::atomic::Ordering::Release);
            Ok(true)
        }
        None => Ok(false),
    }
}

/// The run's mirror, when one was opened.
///
/// SAFETY (the caller's): the pointer came from `Box::into_raw` above and is
/// never freed, so the reference outlives every use; callers hold `MIRROR`'s
/// lock while they use it, so no two threads touch the mapping at once.
fn mirror(at: usize) -> &'static Mirror {
    unsafe { &*(at as *const Mirror) }
}

/// The run's heap bind infos (resources, samplers), or `None` with no mirror.
pub fn bind_infos() -> Option<(ash::vk::BindHeapInfoEXT<'static>, ash::vk::BindHeapInfoEXT<'static>)> {
    let held = MIRROR.lock();
    let mirror = mirror((*held)?);
    Some((mirror.bind_info(), mirror.sampler_bind_info()))
}

/// The stream command that binds the run's mirror, or `None` when there is
/// none to bind.
pub fn bind_command() -> Option<crate::stream::Command> {
    let held = MIRROR.lock();
    let mirror = mirror((*held)?);
    Some(crate::stream::Command::BindHeaps(Box::new((
        mirror.bind_info(),
        mirror.sampler_bind_info(),
    ))))
}

/// Runs `body` against the run's mirror, or answers `None` when there is none.
///
/// `&mut` because the writers put descriptors into the heap's mapping; the
/// lock is held for the call, which is what makes that sound.
pub fn with<T>(body: impl FnOnce(&mut Mirror) -> T) -> Option<T> {
    let held = MIRROR.lock();
    let at = (*held)?;
    // SAFETY: the pointer is never freed and the lock is held, so this is the
    // only reference to the mirror for the call's duration.
    Some(body(unsafe { &mut *(at as *mut Mirror) }))
}

/// The title's descriptor stride, and ours: 32 bytes for every kind.
pub const STRIDE: u64 = 32;

/// `maxResourceHeapSize` on this card: one heap is 32 MiB (G4).
pub const MAX_HEAP_BYTES: u64 = 32 * 1024 * 1024;

/// The title's heap: 1,245,184 descriptors of 32 B (`PLAN.md` §8.1).
pub const TITLE_COUNT: u32 = 1_245_184;

/// The highest index the title writes (Q5): what has to fit 1:1.
pub const TITLE_HIGHEST: u32 = 341_410;

/// What `VICTORY_DESC_HEAP` says: the mirror heap only when it asks for it.
///
/// Off unless the value is one of the spellings of "on", so an unset variable
/// — and every typo, and `0`, `off`, `false` — leaves today's path alone.
pub fn on(value: Option<&str>) -> bool {
    let Some(value) = value else {
        return false;
    };
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "yes" | "true" | "heap" | "desc_heap"
    )
}

/// Whether this run asked for the mirror heap (`VICTORY_DESC_HEAP`).
pub fn asked() -> bool {
    on(std::env::var("VICTORY_DESC_HEAP").ok().as_deref())
}

/// [`asked`], read once per process: for per-draw callers (every root publish asked, and
/// `std::env::var` takes the environment's lock and allocates). The switch is a run's, set
/// before it starts; a test that sets it in-process uses [`asked`].
pub fn asked_once() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(asked)
}

/// Whether a mirror should be opened at all: the switch, the extension and the
/// device address the bind info needs.
///
/// The capability half is what `VICTORY_CAPS_MASK=descriptor_heap` takes away,
/// and a `false` here is why the fallback stays untouched.
pub fn worth_asking(switch: bool, extension: bool, addressable: bool) -> bool {
    switch && extension && addressable
}

/// The byte offset of title index `index` in our heap: `i * 32`.
pub fn index_offset(index: u32) -> u64 {
    u64::from(index) * STRIDE
}

/// `x` rounded up to a multiple of `alignment` (0 as 1: a driver that reports
/// no alignment must not divide by zero).
fn align_up(x: u64, alignment: u64) -> u64 {
    let a = alignment.max(1);
    x.div_ceil(a) * a
}

/// A heap's size, its reserved range and what is left for descriptors.
///
/// Pure data, so the 32 MiB accounting of `PLAN.md` §8.2 is a test with no
/// driver: the reserved range sits at the heap's end and both edges are
/// multiples of the driver's `resourceHeapAlignment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The heap's whole size (`maxResourceHeapSize`).
    pub size: u64,
    /// Where the reserved range starts: the end of the user range.
    pub reserved_offset: u64,
    /// How much is reserved, rounded up to the heap alignment.
    pub reserved_size: u64,
    /// The alignment both offsets obey.
    pub alignment: u64,
}

impl Layout {
    /// The layout of a heap of `size` bytes with `reserved` reserved.
    pub fn new(size: u64, reserved: u64, alignment: u64) -> Layout {
        let alignment = alignment.max(1);
        let reserved_size = align_up(reserved, alignment).min(size);
        let reserved_offset = if reserved_size >= size {
            // Nothing left over: every index is refused rather than written
            // into the driver's range.
            0
        } else {
            (size - reserved_size) / alignment * alignment
        };
        Layout {
            size,
            reserved_offset,
            reserved_size,
            alignment,
        }
    }

    /// The bytes a descriptor may occupy: the user range.
    pub fn user_bytes(&self) -> u64 {
        self.reserved_offset
    }

    /// How many 32-byte slots the user range holds.
    pub fn slots(&self) -> u64 {
        self.reserved_offset / STRIDE
    }

    /// The byte offset of `index`, or `None` when it is past the last slot.
    pub fn slot(&self, index: u32) -> Option<u64> {
        (u64::from(index) < self.slots()).then(|| index_offset(index))
    }

    /// Whether the title's high-water index has a slot of its own.
    pub fn holds_title(&self) -> bool {
        self.slot(TITLE_HIGHEST).is_some()
    }
}

#[cfg(test)]
mod tests;
