//! `ash` layout description a real Vulkan descriptor set needs.
//!
//! A console descriptor heap is simply a block of memory the title owns. A
//! descriptor handle is an *address* into that block, so a game is free to
//! read or even write an entry directly — there is no API call in between
//! and no object the driver tracks. That rules out modelling the heap as a
//! `VkDescriptorSet`: engine code would have to go through Vulkan for what
//! was a store instruction, and a written-to entry would be invisible to
//! the driver's descriptor cache.
//!
//! So there are two heaps, and which one a run gets is the device's answer:
//! this module's [`Heap`] is the *layout* — what an entry means, how wide it
//! is, where it sits — as plain data, which is what makes it testable and
//! what the CPU-side fallback needs; [`super::buffer::GpuHeap`] is the same
//! heap living in a `VK_EXT_descriptor_buffer` allocation, whose entries are
//! written straight into the bytes a shader reads and whose handles are that
//! buffer's device address plus [`STRIDE`]. No upload step, no dirty list and
//! no `vkUpdateDescriptorSets` is involved on that path.
//!
//! Nothing here touches a `VkInstance` or `VkDevice`, so the whole module
//! builds and tests on a machine with no Vulkan driver.

use ash::vk;

/// The console's descriptor stride: handles step by 32 bytes.
pub const STRIDE: u64 = 32;

/// One 32-byte console descriptor entry, as eight opaque words.
///
/// The words are kept raw: the title may rewrite any of them directly, so
/// interpreting them is a per-use decision (`Kind::of`) rather than
/// something enforced at construction.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Entry(pub [u32; 8]);

/// Word 0 is the format word, laid out as
/// `bits 0..=7 kind tag, bits 8..=15 format selector, bits 16..=31 zero`.
///
/// The selector is kind-specific (a sampled image's pixel format, a
/// buffer's element index, and so on) and is not interpreted here; only
/// the tag decides the Vulkan descriptor type. Any reserved tag is
/// `Unknown`, which is what a title-written or uninitialised entry looks
/// like.
const KIND_SHIFT: u32 = 0;
const KIND_MASK: u32 = 0xff;

/// The format word of an entry — the only word `Kind::of` reads.
pub fn format_word(entry: &Entry) -> u32 {
    entry.0[0]
}

/// What an entry describes, as far as the GPU is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    SampledImage,
    StorageImage,
    UniformBuffer,
    StorageBuffer,
    InlineUniform,
    Unknown,
}

impl Kind {
    /// Classify an entry from its format word. A zeroed entry is `Unknown`.
    pub fn of(entry: &Entry) -> Kind {
        let tag = (format_word(entry) >> KIND_SHIFT) & KIND_MASK;
        match tag {
            1 => Kind::SampledImage,
            2 => Kind::StorageImage,
            3 => Kind::UniformBuffer,
            4 => Kind::StorageBuffer,
            5 => Kind::InlineUniform,
            _ => Kind::Unknown,
        }
    }

    /// The format word tag that `Kind::of` reports for this kind.
    pub fn tag(self) -> u32 {
        match self {
            Kind::SampledImage => 1,
            Kind::StorageImage => 2,
            Kind::UniformBuffer => 3,
            Kind::StorageBuffer => 4,
            Kind::InlineUniform => 5,
            // 0 is the canonical "nothing", and any other value would make
            // an entry that classifies as something else.
            Kind::Unknown => 0,
        }
    }

    /// The Vulkan descriptor type, or `None` for `Unknown`.
    pub fn descriptor_type(self) -> Option<vk::DescriptorType> {
        Some(match self {
            Kind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
            Kind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
            Kind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
            Kind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
            Kind::InlineUniform => vk::DescriptorType::INLINE_UNIFORM_BLOCK,
            Kind::Unknown => return None,
        })
    }
}

/// Describe one entry as a set-layout binding at `binding`.
///
/// Always one descriptor, always visible to every graphics stage we may run
/// a console shader on. `Unknown` has no descriptor type, so it has no
/// binding either.
pub fn binding(kind: Kind, binding: u32) -> Option<vk::DescriptorSetLayoutBinding<'static>> {
    let descriptor_type = kind.descriptor_type()?;
    Some(vk::DescriptorSetLayoutBinding {
        binding,
        descriptor_type,
        descriptor_count: 1,
        stage_flags: vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::COMPUTE,
        ..Default::default()
    })
}

/// A descriptor heap as layout alone: entries grow on demand up to
/// `capacity`.
///
/// This mirrors the console's heap, where a handle's index is its byte
/// offset over [`STRIDE`]. Growth is lazy so a title that reserves a large
/// heap but uses ten entries costs ten entries. It is what a run reads and
/// writes when a descriptor heap is *not* backed by memory — the fallback a
/// device without `VK_EXT_descriptor_buffer` needs — and what the GPU-side
/// [`super::buffer::GpuHeap`] keeps as its bookkeeping copy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Heap {
    entries: Vec<Entry>,
    capacity: usize,
}

impl Heap {
    /// An empty heap that will never exceed `capacity` entries.
    pub fn new(capacity: usize) -> Heap {
        Heap {
            entries: Vec::new(),
            capacity,
        }
    }

    /// The entry at `index`, or `None` past the end (or past the capacity).
    pub fn get(&self, index: u32) -> Option<&Entry> {
        self.entries.get(usize::try_from(index).ok()?)
    }

    /// Write `entry` at `index`, growing the heap with zeroed entries as
    /// needed. `index` must be below the capacity.
    pub fn set(&mut self, index: u32, entry: Entry) -> Result<(), String> {
        let index = usize::try_from(index)
            .map_err(|_| format!("descriptor index {index} is out of range"))?;
        if index >= self.capacity {
            return Err(format!(
                "descriptor index {index} is past the heap's capacity of {}",
                self.capacity
            ));
        }
        if index >= self.entries.len() {
            self.entries.resize(index + 1, Entry::default());
        }
        self.entries[index] = entry;
        Ok(())
    }

    /// The number of entries that currently exist, which is the used prefix
    /// of the heap, not its limit.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the heap has no entries yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The most entries this heap will ever hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Trims trailing zeroed entries and shrinks spare vector capacity when it
    /// exceeds twice the live prefix (minimum 2,048 entries / 64 KiB).
    /// Returns the host bytes released.
    pub fn reclaim_unused(&mut self) -> usize {
        reclaim_entry_vec(&mut self.entries)
    }
}

/// Reclaims trailing default entries and excessive spare capacity from a
/// descriptor-entry shadow vector. Returns the bytes released.
pub(crate) fn reclaim_entry_vec(entries: &mut Vec<Entry>) -> usize {
    let default = Entry::default();
    let cap_before = entries.capacity();
    while entries.last() == Some(&default) {
        entries.pop();
    }
    const MIN_SHRINK_CAP: usize = (64 << 10) / size_of::<Entry>();
    if cap_before >= MIN_SHRINK_CAP && cap_before > entries.len().saturating_mul(2) {
        entries.shrink_to_fit();
    }
    cap_before.saturating_sub(entries.capacity()) * size_of::<Entry>()
}

/// The handle a title would see for `index`: the heap's base plus the
/// console's 32-byte (see [`STRIDE`]) stride.
///
/// `base` must leave room for the whole heap; no entry index is refused
/// here, since a handle is just an address.
pub fn address_of(base: u64, index: u32) -> u64 {
    base + u64::from(index) * STRIDE
}

/// The index a handle names, or `None` if `address` is below `base` or not
/// on a [`STRIDE`] boundary — i.e. not the address of any entry.
pub fn index_of(base: u64, address: u64) -> Option<u32> {
    let offset = address.checked_sub(base)?;
    if offset % STRIDE != 0 {
        return None;
    }
    u32::try_from(offset / STRIDE).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reclaim_unused_trims_trailing_zeros_and_shrinks_spare_capacity() {
        let mut heap = Heap::new(100_000);
        let nonzero = Entry([1, 2, 3, 4, 5, 6, 7, 8]);
        heap.set(10, nonzero).unwrap();
        heap.set(50_000, Entry::default()).unwrap();
        assert_eq!(heap.len(), 50_001);
        let cap_before = heap.entries.capacity();
        assert!(cap_before >= 50_001);

        let freed = heap.reclaim_unused();
        assert_eq!(heap.len(), 11, "trailing default entries removed");
        assert_eq!(heap.get(10), Some(&nonzero), "live non-zero entry preserved");
        assert!(freed >= 1_000_000, "expected >= 1 MiB freed, got {freed} bytes");
        assert!(heap.entries.capacity() < cap_before);
    }
}
