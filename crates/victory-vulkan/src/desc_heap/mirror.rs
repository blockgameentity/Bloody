//! The heap itself: one host-visible resource heap, one sampler heap, and the
//! writers that put a descriptor at a title index.
//!
//! The shapes are G4's, measured on this card (`gates/g4_heap.rs`): a buffer
//! with `DESCRIPTOR_HEAP_EXT | SHADER_DEVICE_ADDRESS`, memory that is
//! `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`, mapped for the heap's life,
//! and `vkWriteResourceDescriptorsEXT` / `vkWriteSamplerDescriptorsEXT` into
//! the mapping. Nothing here creates an image or a view: a texture descriptor
//! is written from a `VkImageViewCreateInfo` whose `VkImage` the caller owns.
//!
//! # Safety of the import
//!
//! The mapping is written through a raw pointer, and `vkWrite*DescriptorsEXT`
//! is an `unsafe` entry point whose validity depends on the destination being
//! inside a bound heap. [`Mirror::open`] is the only constructor, so the heap
//! it binds (and the layout it computes) is the one the writers use; every
//! destination goes through [`Mirror::resource_dest`], which refuses an index past the
//! last slot rather than writing into the reserved range.

use ash::ext::descriptor_heap as ext;
use ash::vk;

use super::record::{Record, Want};
use super::{Layout, MAX_HEAP_BYTES, STRIDE, TITLE_HIGHEST, asked, worth_asking};
use crate::device::Device;
use crate::vram_ledger::Ledger as _;

/// A `VkHostAddressRangeEXT` over `at` of `size` bytes.
fn range(at: *mut u8, size: u64) -> vk::HostAddressRangeEXT<'static> {
    vk::HostAddressRangeEXT {
        address: at.cast(),
        size: size as usize,
        _marker: std::marker::PhantomData,
    }
}

/// `x` rounded up to a multiple of `alignment` (0 counted as 1).
fn align_up(x: u64, alignment: u64) -> u64 {
    let a = alignment.max(1);
    x.div_ceil(a) * a
}

/// The descriptor sizes the driver reports. G4 measured every kind at 32 B,
/// which is what makes a 1:1 mirror possible; a driver reporting more cannot
/// be mirrored, and [`Mirror::open`] says so rather than overlapping slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    /// `imageDescriptorSize`.
    pub image: u64,
    /// `bufferDescriptorSize`.
    pub buffer: u64,
    /// `samplerDescriptorSize`.
    pub sampler: u64,
}

impl Sizes {
    /// Whether every kind fits one 32-byte slot.
    pub fn fits(&self) -> bool {
        self.image.max(self.buffer).max(self.sampler) <= STRIDE
    }
}

/// The limits of `VkPhysicalDeviceDescriptorHeapPropertiesEXT` this module
/// reads.
#[derive(Clone, Copy, Debug)]
struct Limits {
    sampler_heap_alignment: u64,
    resource_heap_alignment: u64,
    max_sampler_heap: u64,
    max_resource_heap: u64,
    min_sampler_reserved: u64,
    min_resource_reserved: u64,
    sampler_size: u64,
    image_size: u64,
    buffer_size: u64,
}

/// The heap's properties as the adapter reports them.
fn limits(device: &Device) -> Limits {
    let mut p = vk::PhysicalDeviceDescriptorHeapPropertiesEXT::default();
    let mut q = vk::PhysicalDeviceProperties2::default();
    q.p_next = std::ptr::from_mut(&mut p).cast();
    // SAFETY: both are locals that outlive the call, and the extension is
    // enabled (the caller checked `descriptor_heap`).
    unsafe {
        device
            .instance()
            .get_physical_device_properties2(device.physical(), &mut q)
    };
    Limits {
        sampler_heap_alignment: p.sampler_heap_alignment,
        resource_heap_alignment: p.resource_heap_alignment,
        max_sampler_heap: p.max_sampler_heap_size,
        max_resource_heap: p.max_resource_heap_size,
        min_sampler_reserved: p.min_sampler_heap_reserved_range,
        min_resource_reserved: p.min_resource_heap_reserved_range,
        sampler_size: p.sampler_descriptor_size,
        image_size: p.image_descriptor_size,
        buffer_size: p.buffer_descriptor_size,
    }
}

/// One heap: its buffer, its memory, the CPU view of it, and the range the
/// descriptor indices live in.
struct Slab {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    address: u64,
    layout: Layout,
}

impl Slab {
    /// Allocates `size` bytes of host-visible memory over a descriptor-heap
    /// buffer, and places the buffer so its device address is a multiple of
    /// `alignment`.
    fn allocate(device: &Device, size: u64, reserved: u64, alignment: u64) -> Result<Slab, String> {
        let layout = Layout::new(size, reserved, alignment);
        if layout.user_bytes() == 0 {
            return Err(format!(
                "a {size}-byte descriptor heap reserves {reserved} bytes, which leaves no index"
            ));
        }
        let dev = device.device();
        let usage =
            vk::BufferUsageFlags::DESCRIPTOR_HEAP_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let shared = device.compute_sharing_families();
        let mut info = vk::BufferCreateInfo::default()
            .size(layout.size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(ref families) = shared {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }
        // SAFETY: a create info this function owns, on a live device.
        let buffer = unsafe { dev.create_buffer(&info, None) }
            .map_err(|e| format!("vkCreateBuffer({} bytes): {e}", layout.size))?;
        // SAFETY: `buffer` was just created on this device.
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        // The buffer is placed at whichever offset gives an aligned address,
        // so the allocation carries one heap alignment of slack; the offset
        // itself must satisfy the buffer's own alignment.
        let pad = align_up(layout.alignment.min(layout.size), req.alignment);
        let memory_size = align_up(layout.size + pad, req.alignment.max(1));
        // SAFETY: the adapter belongs to this device's instance.
        let all = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(memory_type) =
            crate::resource::memory_type(req.memory_type_bits, &all.memory_types, want).or_else(
                || crate::resource::memory_type(req.memory_type_bits, &all.memory_types, host),
            )
        else {
            // SAFETY: created just above and never bound.
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(format!(
                "no memory type holds a {memory_size}-byte host-visible descriptor heap"
            ));
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(memory_size)
            .memory_type_index(memory_type);
        allocate.p_next = std::ptr::from_mut(&mut flags).cast();
        // SAFETY: the node outlives the call, and the buffer asks for an
        // address so the memory must be allocated with `DEVICE_ADDRESS`.
        let memory = match unsafe { dev.allocate_counted(&allocate) } {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: created above and never bound to memory.
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(format!("vkAllocateMemory({memory_size} bytes): {e}"));
            }
        };
        // Place the buffer at the first offset whose device address the heap
        // alignment accepts. G4 found offset zero aligned on this card; this
        // loop is what makes the module correct on one where it is not.
        let mut placed = None;
        let mut offset = 0;
        while offset <= pad {
            // SAFETY: `memory` is this buffer's, `offset` is inside it, and
            // the offset is a multiple of the requirement's alignment.
            if unsafe { dev.bind_buffer_memory(buffer, memory, offset) }.is_err() {
                break;
            }
            // SAFETY: the buffer is bound and asks for `SHADER_DEVICE_ADDRESS`.
            let address = unsafe {
                dev.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                )
            };
            if address.is_multiple_of(layout.alignment) {
                placed = Some((offset, address));
                break;
            }
            offset += req.alignment.max(1);
        }
        let Some((offset, address)) = placed else {
            // SAFETY: both were allocated above and neither is in use.
            unsafe {
                dev.destroy_buffer(buffer, None);
                dev.free_counted(memory);
            }
            return Err(format!(
                "no bind offset under {pad} bytes gives a device address aligned to {}",
                layout.alignment
            ));
        };
        // SAFETY: host-visible memory, mapped once for the heap's life.
        let mapped =
            match unsafe { dev.map_memory(memory, 0, memory_size, vk::MemoryMapFlags::empty()) } {
                Ok(p) => p.cast::<u8>(),
                Err(e) => {
                    // SAFETY: allocated above and nothing is bound to it in a way
                    // that outlives this function.
                    unsafe {
                        dev.destroy_buffer(buffer, None);
                        dev.free_counted(memory);
                    }
                    return Err(format!("vkMapMemory({memory_size} bytes): {e}"));
                }
            };
        // SAFETY: the mapping is `offset` bytes longer than the heap, which is
        // what the placement above reserved.
        let mapped = unsafe { mapped.add(offset as usize) };
        tracing::debug!(
            size = layout.size,
            reserved = layout.reserved_size,
            slots = layout.slots(),
            address = format_args!("{address:#x}"),
            offset,
            memory_type,
            "a descriptor heap is allocated"
        );
        Ok(Slab {
            buffer,
            memory,
            mapped,
            address,
            layout,
        })
    }

    /// What `vkCmdBindResourceHeapEXT` / `vkCmdBindSamplerHeapEXT` takes.
    fn bind_info(&self) -> vk::BindHeapInfoEXT<'static> {
        vk::BindHeapInfoEXT::default()
            .heap_range(vk::DeviceAddressRangeKHR {
                address: self.address,
                size: self.layout.size,
            })
            .reserved_range_offset(self.layout.reserved_offset)
            .reserved_range_size(self.layout.reserved_size)
    }

    /// Where index `index` sits, or `None` past the last slot.
    fn dest(&self, index: u32, size: u64) -> Option<vk::HostAddressRangeEXT<'static>> {
        let offset = self.layout.slot(index)?;
        // SAFETY: `offset` is inside the user range, which is inside the
        // mapping.
        Some(range(unsafe { self.mapped.add(offset as usize) }, size))
    }

    /// Frees the memory and the buffer. Called from `Drop` only.
    fn release(&mut self, dev: &ash::Device) {
        // SAFETY: this slab owns both, was mapped once, and is released once.
        unsafe {
            dev.unmap_memory(self.memory);
            dev.destroy_buffer(self.buffer, None);
            dev.free_counted(self.memory);
        }
    }
}

/// The mirror heap: the title's descriptor indices, as descriptor bytes.
///
/// `None` from [`open`](Mirror::open) is the answer on a device without
/// `VK_EXT_descriptor_heap`, on a run where `VICTORY_DESC_HEAP` is off, and on
/// one where `VICTORY_CAPS_MASK=descriptor_heap` hid it: today's
/// descriptor-buffer path is then untouched.
pub struct Mirror {
    device: ash::Device,
    api: ext::Device,
    sizes: Sizes,
    resources: Slab,
    samplers: Slab,
    record: Record,
    written: u64,
}

impl Mirror {
    /// The mirror heap, or `None` when this run or this device does not want
    /// one.
    pub fn open(device: &Device) -> Result<Option<Mirror>, String> {
        if !worth_asking(
            asked(),
            device.extensions.descriptor_heap,
            device.extensions.buffer_device_address,
        ) {
            return Ok(None);
        }
        let lim = limits(device);
        let sizes = Sizes {
            image: lim.image_size,
            buffer: lim.buffer_size,
            sampler: lim.sampler_size,
        };
        if !sizes.fits() {
            return Err(format!(
                "a descriptor does not fit 32 bytes here ({sizes:?}): the title's stride is 32, \
                 so the heap cannot be mirrored 1:1"
            ));
        }
        let size = if lim.max_resource_heap == 0 {
            MAX_HEAP_BYTES
        } else {
            lim.max_resource_heap
        };
        if lim.max_sampler_heap == 0 {
            return Err("the adapter reports no sampler heap size".to_owned());
        }
        let resources = Slab::allocate(
            device,
            size,
            lim.min_resource_reserved,
            lim.resource_heap_alignment,
        )?;
        let samplers = match Slab::allocate(
            device,
            lim.max_sampler_heap,
            lim.min_sampler_reserved,
            lim.sampler_heap_alignment,
        ) {
            Ok(samplers) => samplers,
            Err(e) => {
                let mut resources = resources;
                resources.release(device.device());
                return Err(e);
            }
        };
        let api = ext::Device::load(device.instance(), device.device());
        tracing::info!(
            size = resources.layout.size,
            reserved = resources.layout.reserved_size,
            slots = resources.layout.slots(),
            title_highest = TITLE_HIGHEST,
            sampler_slots = samplers.layout.slots(),
            sizes = ?sizes,
            "VICTORY_DESC_HEAP: the title's descriptor heap is mirrored index for index"
        );
        Ok(Some(Mirror {
            device: device.device().clone(),
            api,
            sizes,
            resources,
            samplers,
            record: Record::new(),
            written: 0,
        }))
    }

    /// The resource heap's layout: its size, its reserved range, its slots.
    pub fn layout(&self) -> Layout {
        self.resources.layout
    }

    /// The descriptor sizes the driver reports for this device.
    pub fn sizes(&self) -> Sizes {
        self.sizes
    }

    /// What `vkCmdBindResourceHeapEXT` takes.
    pub fn bind_info(&self) -> vk::BindHeapInfoEXT<'static> {
        self.resources.bind_info()
    }

    /// What `vkCmdBindSamplerHeapEXT` takes.
    pub fn sampler_bind_info(&self) -> vk::BindHeapInfoEXT<'static> {
        self.samplers.bind_info()
    }

    /// The device address of the resource heap's first byte.
    pub fn address(&self) -> u64 {
        self.resources.address
    }

    /// What index `index` currently wants.
    pub fn want(&self, index: u32) -> Want {
        self.record.want(index)
    }

    /// Whether the bytes at `index` already name `want`: P5's staleness check.
    pub fn is_stale(&self, index: u32, want: Want) -> bool {
        !self.record.wants(index, want)
    }

    /// The record of what every index written so far wants.
    pub fn record(&self) -> &Record {
        &self.record
    }

    /// How many descriptors have been written into the heap.
    pub fn written(&self) -> u64 {
        self.written
    }

    /// Notes that `index` now wants `want`, after the bytes were written.
    fn note(&mut self, index: u32, want: Want) {
        self.record.note(index, want);
        self.written += 1;
    }

    /// The resource heap's destination for `index`, or why it has none.
    fn resource_dest(
        &self,
        index: u32,
        size: u64,
    ) -> Result<vk::HostAddressRangeEXT<'static>, String> {
        self.resources.dest(index, size).ok_or_else(|| {
            format!(
                "descriptor heap index {index} is past the last slot ({} slots of {STRIDE} bytes)",
                self.resources.layout.slots()
            )
        })
    }

    /// Writes a storage-buffer descriptor at `index`, for a caller in another
    /// crate that should not need `ash` to name the descriptor type.
    pub fn write_storage_buffer(
        &mut self,
        index: u32,
        address: u64,
        bytes: u64,
    ) -> Result<(), String> {
        self.write_buffer(index, vk::DescriptorType::STORAGE_BUFFER, address, bytes)
    }

    /// Writes a buffer descriptor at `index`: a device address and a size, and
    /// no `VkBuffer` in the descriptor.
    ///
    /// `ty` is the descriptor's kind: G4 proved `STORAGE_BUFFER` (a shader's
    /// `OpBufferPointerEXT`); `UNIFORM_BUFFER` is the other a title heap holds.
    pub fn write_buffer(
        &mut self,
        index: u32,
        ty: vk::DescriptorType,
        address: u64,
        bytes: u64,
    ) -> Result<(), String> {
        let dest = self.resource_dest(index, self.sizes.buffer)?;
        let span = vk::DeviceAddressRangeKHR {
            address,
            size: bytes,
        };
        let mut info = vk::ResourceDescriptorInfoEXT::default().ty(ty);
        info.data = vk::ResourceDescriptorDataEXT {
            p_address_range: &span,
        };
        // SAFETY: `dest` is inside the bound resource heap's user range, and
        // `span` outlives the call.
        unsafe { self.api.write_resource_descriptors(&[info], &[dest]) }
            .map_err(|e| format!("vkWriteResourceDescriptorsEXT(index {index}): {e}"))?;
        self.note(index, Want::buffer(address, bytes));
        Ok(())
    }

    /// Writes a sampled-image descriptor at `index`, from the create info a
    /// `VkImageView` would have been made from: no view object is created.
    pub fn write_image(
        &mut self,
        index: u32,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        self.write_image_as(index, vk::DescriptorType::SAMPLED_IMAGE, view, layout)
    }

    /// [`Mirror::write_image`] for a descriptor of kind `ty` (`SAMPLED_IMAGE` or
    /// `STORAGE_IMAGE`). Change-only: a write naming what the index already
    /// names is skipped.
    pub fn write_image_as(
        &mut self,
        index: u32,
        ty: vk::DescriptorType,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        let want = Want::image(view);
        if self.record.wants(index, want) {
            return Ok(());
        }
        let dest = self.resource_dest(index, self.sizes.image)?;
        let image = vk::ImageDescriptorInfoEXT::default()
            .view(view)
            .layout(layout);
        let mut info =
            vk::ResourceDescriptorInfoEXT::default().ty(ty);
        info.data = vk::ResourceDescriptorDataEXT { p_image: &image };
        // SAFETY: `dest` is inside the bound resource heap's user range, and
        // every pointee outlives the call.
        unsafe { self.api.write_resource_descriptors(&[info], &[dest]) }
            .map_err(|e| format!("vkWriteResourceDescriptorsEXT(index {index}): {e}"))?;
        self.note(index, want);
        Ok(())
    }

    /// Writes `count` consecutive slots starting at `start_index` with the same image view,
    /// batching `vkWriteResourceDescriptorsEXT` in stack chunks (used by Set 1/2 stand-in prefill).
    pub(super) fn write_images_repeat(
        &mut self,
        start_index: u32,
        count: u32,
        ty: vk::DescriptorType,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let end = start_index
            .checked_add(count)
            .ok_or_else(|| format!("descriptor heap range {start_index}+{count} overflows u32"))?;
        if u64::from(end) > self.resources.layout.slots() {
            return Err(format!(
                "descriptor heap range {start_index}..{end} is past the last slot ({} slots of {STRIDE} bytes)",
                self.resources.layout.slots()
            ));
        }
        let want = Want::image(view);
        self.record.reserve_to(end as usize);
        let image = vk::ImageDescriptorInfoEXT::default()
            .view(view)
            .layout(layout);
        let mut proto = vk::ResourceDescriptorInfoEXT::default().ty(ty);
        proto.data = vk::ResourceDescriptorDataEXT { p_image: &image };

        const CHUNK: usize = 256;
        let infos = [proto; CHUNK];
        let mut dests = [range(std::ptr::null_mut(), 0); CHUNK];
        let mut written_indices = [0u32; CHUNK];
        let mut pending = 0usize;
        let size = self.sizes.image;

        for index in start_index..end {
            if self.record.wants(index, want) {
                continue;
            }
            let off = super::index_offset(index) as usize;
            // SAFETY: `index < end <= self.resources.layout.slots()`, so `off + size` is in the user range.
            dests[pending] = range(unsafe { self.resources.mapped.add(off) }, size);
            written_indices[pending] = index;
            pending += 1;
            if pending == CHUNK {
                // SAFETY: all `dests[..pending]` lie inside the user range and `image` outlives the call.
                unsafe { self.api.write_resource_descriptors(&infos[..pending], &dests[..pending]) }
                    .map_err(|e| format!("vkWriteResourceDescriptorsEXT(batch {start_index}..{end}): {e}"))?;
                for &idx in &written_indices[..pending] {
                    self.note(idx, want);
                }
                pending = 0;
            }
        }
        if pending > 0 {
            // SAFETY: all `dests[..pending]` lie inside the user range and `image` outlives the call.
            unsafe { self.api.write_resource_descriptors(&infos[..pending], &dests[..pending]) }
                .map_err(|e| format!("vkWriteResourceDescriptorsEXT(batch {start_index}..{end}): {e}"))?;
            for &idx in &written_indices[..pending] {
                self.note(idx, want);
            }
        }
        Ok(())
    }

    /// Writes a sampler descriptor into the sampler heap: a sampler descriptor
    /// is a `VkSamplerCreateInfo`, not a `VkSampler`.
    pub fn write_sampler(
        &mut self,
        index: u32,
        sampler: &vk::SamplerCreateInfo<'_>,
    ) -> Result<(), String> {
        let dest = self
            .samplers
            .dest(index, self.sizes.sampler)
            .ok_or_else(|| {
                format!(
                    "sampler heap index {index} is past the last slot ({} slots)",
                    self.samplers.layout.slots()
                )
            })?;
        // SAFETY: `dest` is inside the bound sampler heap's user range, and
        // the create info outlives the call.
        unsafe { self.api.write_sampler_descriptors(&[*sampler], &[dest]) }
            .map_err(|e| format!("vkWriteSamplerDescriptorsEXT(index {index}): {e}"))?;
        Ok(())
    }
}

impl Drop for Mirror {
    fn drop(&mut self) {
        self.resources.release(&self.device);
        self.samplers.release(&self.device);
    }
}
