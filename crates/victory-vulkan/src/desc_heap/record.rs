//! What each heap index currently wants, so P5 can tell a live slot from a
//! stale one without touching the GPU.
//!
//! A resource heap has no descriptor objects to ask: index `i` holds bytes, and
//! whether those bytes still name the texture or buffer a draw is about to use
//! is only knowable if somebody wrote it down. This is the writing down. It is
//! deliberately cheap — no `VkImage`, no `VkImageView`, just the handle and the
//! fields a descriptor made from it depends on — so a title that writes
//! hundreds of thousands of descriptors pays bytes, not objects.

use ash::vk;
use ash::vk::Handle as _;

/// A texture as the record keeps it: the image, and every field of the
/// `VkImageViewCreateInfo` its descriptor was made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageWant {
    /// The `VkImage` handle. No view object exists for a heap descriptor
    /// (G4), so this is the only identity the descriptor has.
    pub image: u64,
    /// `VkImageViewCreateInfo::viewType`.
    pub view_type: i32,
    /// `VkImageViewCreateInfo::format`.
    pub format: i32,
    /// `VkImageViewCreateInfo::subresourceRange::aspectMask`.
    pub aspect: u32,
    /// ... `baseMipLevel`.
    pub mip: u32,
    /// ... `levelCount`.
    pub mip_levels: u32,
    /// ... `baseArrayLayer`.
    pub layer: u32,
    /// ... `layerCount`.
    pub layers: u32,
}

impl ImageWant {
    /// `view` as the record keeps it.
    pub fn of(view: &vk::ImageViewCreateInfo<'_>) -> ImageWant {
        let range = view.subresource_range;
        ImageWant {
            image: view.image.as_raw(),
            view_type: view.view_type.as_raw(),
            format: view.format.as_raw(),
            aspect: range.aspect_mask.as_raw(),
            mip: range.base_mip_level,
            mip_levels: range.level_count,
            layer: range.base_array_layer,
            layers: range.layer_count,
        }
    }
}

/// What one resource-heap index wants: the thing a descriptor there names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Want {
    /// Nothing has been written at this index yet.
    #[default]
    Nothing,
    /// A buffer descriptor standing for `bytes` at the device address
    /// `address` (there is no `VkBuffer` in it).
    Buffer {
        /// The device address the descriptor names.
        address: u64,
        /// How many bytes from it.
        bytes: u64,
    },
    /// An image descriptor made from this view.
    Image(ImageWant),
}

impl Want {
    /// A buffer descriptor's want.
    pub fn buffer(address: u64, bytes: u64) -> Want {
        Want::Buffer { address, bytes }
    }

    /// An image descriptor's want, taken from the create info it was written
    /// from.
    pub fn image(view: &vk::ImageViewCreateInfo<'_>) -> Want {
        Want::Image(ImageWant::of(view))
    }

    /// Whether this index names nothing.
    pub fn is_nothing(self) -> bool {
        self == Want::Nothing
    }
}

/// The want of every index written so far.
///
/// Grown to the highest index written, so an index nobody has reached reads
/// [`Want::Nothing`]. The title's high-water index (341,410) makes this about
/// 8 MiB of CPU memory — the price of a staleness check that needs no GPU
/// read, and a fraction of the title's own descriptor bytes.
#[derive(Debug, Default)]
pub struct Record {
    wants: Vec<Want>,
    changed: u64,
}

impl Record {
    /// An empty record: every index wants nothing.
    pub fn new() -> Record {
        Record::default()
    }

    /// What `index` currently wants.
    pub fn want(&self, index: u32) -> Want {
        self.wants.get(index as usize).copied().unwrap_or_default()
    }

    /// Whether `index` already wants exactly `want`: the staleness check.
    ///
    /// `true` means the bytes at `index` are the descriptor this want
    /// describes, so rewriting them would change nothing.
    pub fn wants(&self, index: u32, want: Want) -> bool {
        self.want(index) == want
    }

    /// Notes that `index` now wants `want`, answering what it wanted before.
    pub fn note(&mut self, index: u32, want: Want) -> Want {
        let at = index as usize;
        if self.wants.len() <= at {
            self.wants.resize(at + 1, Want::Nothing);
        }
        let before = self.wants[at];
        if before != want {
            self.changed += 1;
        }
        self.wants[at] = want;
        before
    }

    /// How many indices have been given a want different from the one they
    /// had: the count a report prints as "slots rewritten".
    pub fn changed(&self) -> u64 {
        self.changed
    }

    /// The highest index written plus one.
    pub fn len(&self) -> usize {
        self.wants.len()
    }

    /// Pre-sizes storage so batched writes up to `len` do not repeatedly reallocate.
    pub(super) fn reserve_to(&mut self, len: usize) {
        if self.wants.len() < len {
            self.wants.reserve(len - self.wants.len());
        }
    }

    /// Whether nothing has been written.
    pub fn is_empty(&self) -> bool {
        self.wants.is_empty()
    }
}
