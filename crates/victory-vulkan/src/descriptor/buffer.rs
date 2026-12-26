//! A descriptor heap that *is* memory: `VK_EXT_descriptor_buffer`.
//!
//! A console descriptor heap is a block of memory the title owns, and a
//! descriptor handle is an address into it. `VK_EXT_descriptor_buffer` is the
//! one Vulkan feature that hands back the same shape: a buffer of descriptors
//! the shader addresses by device address. So the heap here is not a
//! `Vec<Entry>` re-uploaded through `vkUpdateDescriptorSets` — it is a
//! `VkBuffer` with `RESOURCE_DESCRIPTOR_BUFFER_EXT`, mapped for the
//! process's life, and [`GpuHeap::set`] writes the title's 32-byte entry
//! straight into the bytes the shader reads. A handle is
//! [`GpuHeap::address_of`], the buffer's device address plus the entry's
//! offset, which is the console's arithmetic unchanged.
//!
//! Two things are deliberately *not* here:
//!
//! - **The typed conversion.** Turning a console entry into, say, a
//!   `VkBufferDescriptorInfoEXT` is a per-`Kind` reading of the eight words
//!   ([`super::Kind`]), and it lands with the root signature that knows which
//!   binding each word belongs to. `vkGetDescriptorEXT` writes one such
//!   descriptor at a heap offset; this module owns the offset, not the
//!   meaning.
//! - **The fallback.** Where the extension is absent the caller gets `Err`
//!   and can use a descriptor set instead; nothing degrades silently here,
//!   because a heap whose addresses do not resolve is a black screen rather
//!   than an error.
//!
//! Nothing in this module needs a driver to be *described*: [`Sizes`] is
//! plain data and the offsets are arithmetic, so the layout is testable on a
//! machine with no Vulkan at all.

use ash::vk;

use super::table::{Entry, STRIDE, address_of, index_of};
use crate::device::Device;
use crate::resource::{Class, memory_type};
use crate::vram_ledger::Ledger as _;

/// The sizes `VK_EXT_descriptor_buffer` reports for the descriptors a console
/// heap can hold.
///
/// The extension is explicit that these are the driver's, not the spec's: an
/// AMD driver's sampled-image descriptor and an NVIDIA's are different
/// lengths, so every offset in a heap is computed from these and never from a
/// constant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    /// One `VkSampler`.
    pub sampler: u64,
    /// One uniform buffer.
    pub uniform_buffer: u64,
    /// One storage buffer.
    pub storage_buffer: u64,
    /// One sampled image.
    pub sampled_image: u64,
    /// One storage image.
    pub storage_image: u64,
    /// One uniform texel buffer.
    pub uniform_texel_buffer: u64,
    /// One storage texel buffer.
    pub storage_texel_buffer: u64,
}

impl Sizes {
    /// The size of one descriptor of `kind`, or `None` for a kind that has no
    /// descriptor in a descriptor buffer.
    ///
    /// An inline uniform block is the second case, and Vulkan says so
    /// explicitly: `VK_EXT_descriptor_buffer` has no descriptor for one, so a
    /// heap entry that classifies as `InlineUniform` cannot be laid out here.
    pub fn of(&self, kind: super::Kind) -> Option<u64> {
        use super::Kind;
        Some(match kind {
            Kind::SampledImage => self.sampled_image,
            Kind::StorageImage => self.storage_image,
            Kind::UniformBuffer => self.uniform_buffer,
            Kind::StorageBuffer => self.storage_buffer,
            Kind::InlineUniform | Kind::Unknown => return None,
        })
    }
}

/// Whether this device can carry a descriptor heap in a buffer.
pub fn supported(device: &Device) -> bool {
    device.extensions.descriptor_buffer
}

/// The descriptor sizes this device reports, or `Err` when the extension is
/// absent.
///
/// A zero size in the answer is a driver saying it has no descriptor of that
/// type; callers treat that as unavailable rather than as a free descriptor.
pub fn sizes(device: &Device) -> Result<Sizes, String> {
    if !supported(device) {
        return Err("VK_EXT_descriptor_buffer is not enabled on this device".to_owned());
    }
    let mut properties = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut query = vk::PhysicalDeviceProperties2 {
        p_next: std::ptr::from_mut(&mut properties).cast::<std::ffi::c_void>(),
        ..Default::default()
    };
    // SAFETY: the adapter belongs to the instance this device came from, and
    // both structs are locals that outlive the call.
    unsafe {
        device
            .instance()
            .get_physical_device_properties2(device.physical(), &mut query)
    };
    // `as u64`: the generated bindings type these as `usize`, the C header
    // says `VkDeviceSize`. Either is a byte count, and every call site wants
    // bytes, so the widening happens here once.
    Ok(Sizes {
        sampler: properties.sampler_descriptor_size as u64,
        uniform_buffer: properties.uniform_buffer_descriptor_size as u64,
        storage_buffer: properties.storage_buffer_descriptor_size as u64,
        sampled_image: properties.sampled_image_descriptor_size as u64,
        storage_image: properties.storage_image_descriptor_size as u64,
        uniform_texel_buffer: properties.uniform_texel_buffer_descriptor_size as u64,
        storage_texel_buffer: properties.storage_texel_buffer_descriptor_size as u64,
    })
}

/// The `VK_EXT_descriptor_buffer` entry points for `device`.
///
/// Loaded per call rather than cached: the table is a handful of
/// `vkGetDeviceProcAddr` lookups, against the cost of a write that follows,
/// and loading it here means no device-wide state to keep in step with the
/// device's lifetime.
pub fn loader(device: &Device) -> Result<ash::ext::descriptor_buffer::Device, String> {
    if !supported(device) {
        return Err("VK_EXT_descriptor_buffer is not enabled on this device".to_owned());
    }
    // `load` resolves every entry point of the extension and is only safe to
    // call when the extension was enabled at device creation, which is what
    // `supported` just checked. It cannot fail on such a device.
    Ok(ash::ext::descriptor_buffer::Device::load(
        device.instance(),
        device.device(),
    ))
}

/// What one heap entry points at, once it is a real Vulkan descriptor.
///
/// This is the typed half the module's header said would land with the root
/// signature that knows what the entry's words mean: a console entry names a
/// *view* of memory, and this is that view in the form
/// `vkGetDescriptorEXT` takes.
#[derive(Clone, Copy, Debug)]
pub enum Target {
    /// A range of a buffer, addressed rather than bound: what the console's
    /// unified memory model makes every buffer view.
    Buffer {
        /// The range's device address.
        address: u64,
        /// How many bytes the shader may read.
        range: u64,
        /// The element format, `UNDEFINED` for a raw buffer.
        format: vk::Format,
    },
    /// An image view, with an optional sampler.
    Image {
        /// The view.
        view: vk::ImageView,
        /// The sampler, when the entry names one: a sampled image with a
        /// sampler is a combined descriptor, and one without is a plain
        /// sampled image.
        sampler: Option<vk::Sampler>,
        /// The layout the image will be in when the shader reads it.
        layout: vk::ImageLayout,
    },
}

/// The Vulkan descriptor type `kind` becomes, or why it has none.
pub fn descriptor_type(kind: super::Kind) -> Result<vk::DescriptorType, String> {
    match kind {
        super::Kind::SampledImage => Ok(vk::DescriptorType::SAMPLED_IMAGE),
        super::Kind::StorageImage => Ok(vk::DescriptorType::STORAGE_IMAGE),
        super::Kind::UniformBuffer => Ok(vk::DescriptorType::UNIFORM_BUFFER),
        super::Kind::StorageBuffer => Ok(vk::DescriptorType::STORAGE_BUFFER),
        super::Kind::InlineUniform | super::Kind::Unknown => Err(format!(
            "{kind:?} has no descriptor in a descriptor buffer: an inline uniform block is \
             data, not a descriptor, and an unknown entry is one a title never wrote"
        )),
    }
}

/// Writes the descriptor for `target` into `out`, which must be exactly
/// [`Sizes::of`]`(kind)` bytes.
///
/// This is the console's entry becoming a Vulkan descriptor: the caller has
/// read the eight words ([`super::Kind`]) and the root signature has said
/// which words are an address, so what is left is `vkGetDescriptorEXT` into
/// the bytes a shader reads. Nothing is uploaded afterwards — the heap *is*
/// the memory the descriptor lives in.
///
/// The image case needs the view to exist already, which is the resource
/// translation's job ([`crate::translate`]); a caller that has the address
/// but no view yet writes a buffer descriptor and fixes it later, which is
/// what the console's own style does.
pub fn write_descriptor(
    device: &Device,
    kind: super::Kind,
    target: Target,
    out: &mut [u8],
) -> Result<(), String> {
    let loader = loader(device)?;
    let sizes = sizes(device)?;
    write_descriptor_with(&loader, sizes, kind, target, out)
}

fn write_descriptor_with(
    loader: &ash::ext::descriptor_buffer::Device,
    sizes: Sizes,
    kind: super::Kind,
    target: Target,
    out: &mut [u8],
) -> Result<(), String> {
    let want = sizes
        .of(kind)
        .ok_or_else(|| format!("{kind:?} has no descriptor in a descriptor buffer"))?;
    if out.len() as u64 != want {
        return Err(format!(
            "{kind:?} descriptors are {want} bytes on this driver, not {}",
            out.len()
        ));
    }
    let address_info;
    let mut info = vk::DescriptorGetInfoEXT::default().ty(descriptor_type(kind)?);
    // SAFETY: the union is written once, and the pointer it holds is to a
    // local that outlives the `get_descriptor` call below. `Default` wrote
    // the union's zero bytes, which every arm here overwrites or ignores.
    unsafe {
        match target {
            Target::Buffer {
                address,
                range,
                format,
            } => {
                address_info = vk::DescriptorAddressInfoEXT::default()
                    .address(address)
                    .range(range)
                    .format(format);
                // A buffer view in a descriptor buffer is an *address range*,
                // and the union field that names one is the descriptor type's
                // own: a uniform buffer and a storage buffer take the same
                // struct, and `DescriptorGetInfoEXT` has a field for each
                // rather than one shared `p_address_info`.
                if kind == super::Kind::UniformBuffer {
                    info.data.p_uniform_buffer = &address_info;
                } else {
                    info.data.p_storage_buffer = &address_info;
                }
            }
            Target::Image {
                view,
                sampler,
                layout,
            } => {
                match (descriptor_type(kind)?, sampler) {
                    (vk::DescriptorType::SAMPLED_IMAGE, Some(sampler)) => {
                        info.ty = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
                        let image = vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .sampler(sampler)
                            .image_layout(layout);
                        info.data.p_combined_image_sampler = &image;
                        // SAFETY: as above; the struct is a local.
                        loader.get_descriptor(&info, out);
                        return Ok(());
                    }
                    (vk::DescriptorType::SAMPLED_IMAGE, None) => {
                        let image = vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(layout);
                        info.data.p_sampled_image = &image;
                        loader.get_descriptor(&info, out);
                        return Ok(());
                    }
                    (vk::DescriptorType::STORAGE_IMAGE, _) => {
                        let image = vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(layout);
                        info.data.p_storage_image = &image;
                        loader.get_descriptor(&info, out);
                        return Ok(());
                    }
                    (other, _) => {
                        return Err(format!("an image view cannot be written as {other:?}"));
                    }
                }
            }
        }
    }
    // SAFETY: `info` was filled above and `out` is exactly one descriptor of
    // the size the driver reported for its type.
    unsafe { loader.get_descriptor(&info, out) };
    Ok(())
}

/// A descriptor buffer: the heap's bytes, plus its device address.
pub struct Buffer {
    device: ash::Device,
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    address: u64,
    size: u64,
    /// The descriptor-buffer usage bits (`RESOURCE_DESCRIPTOR_BUFFER_EXT` and/or
    /// `SAMPLER_DESCRIPTOR_BUFFER_EXT`), without `SHADER_DEVICE_ADDRESS`, for
    /// `VkDescriptorBufferBindingInfoEXT::usage` (`VUID-VkDescriptorBufferBindingInfoEXT-usage-08122/08123`).
    usage: vk::BufferUsageFlags,
    /// The bytes, when the allocation is host-visible. Held so the CPU side
    /// of the heap writes into the same memory the shader reads.
    mapped: *mut u8,
}

// SAFETY: `Buffer` owns its `VkBuffer`/`VkDeviceMemory` and its persistent
// host-coherent mapping; concurrent lock-free writes target disjoint descriptor
// slots (or atomic 32/64-bit stores) and `Buffer` is only dropped once unused.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// Allocates a resource descriptor buffer of `bytes`.
    ///
    /// Requires `VK_EXT_descriptor_buffer` on the device; the caller checks
    /// for it before calling, because only it knows whether it has a
    /// fallback.
    pub fn new(
        device: &ash::Device,
        bytes: u64,
        memory_type: u32,
        host_visible: bool,
    ) -> Result<Buffer, String> {
        Self::new_with_usage_shared(
            device,
            bytes,
            memory_type,
            host_visible,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
            None,
        )
    }

    /// Like [`Buffer::new`], optionally sharing the descriptor buffer across
    /// `queue_families` (`[graphics, compute]`) via `VK_SHARING_MODE_CONCURRENT`.
    pub fn new_shared(
        device: &ash::Device,
        bytes: u64,
        memory_type: u32,
        host_visible: bool,
        queue_families: Option<&[u32]>,
    ) -> Result<Buffer, String> {
        Self::new_with_usage_shared(
            device,
            bytes,
            memory_type,
            host_visible,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
            queue_families,
        )
    }

    /// Allocates a descriptor buffer of `bytes` with explicit descriptor-buffer
    /// `desc_usage` (`RESOURCE_DESCRIPTOR_BUFFER_EXT` and/or
    /// `SAMPLER_DESCRIPTOR_BUFFER_EXT`); `SHADER_DEVICE_ADDRESS` is added
    /// automatically at `vkCreateBuffer` and omitted from
    /// `VkDescriptorBufferBindingInfoEXT::usage`.
    pub fn new_with_usage(
        device: &ash::Device,
        bytes: u64,
        memory_type: u32,
        host_visible: bool,
        desc_usage: vk::BufferUsageFlags,
    ) -> Result<Buffer, String> {
        Self::new_with_usage_shared(device, bytes, memory_type, host_visible, desc_usage, None)
    }

    fn new_with_usage_shared(
        device: &ash::Device,
        bytes: u64,
        memory_type: u32,
        host_visible: bool,
        desc_usage: vk::BufferUsageFlags,
        queue_families: Option<&[u32]>,
    ) -> Result<Buffer, String> {
        let mut create = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(desc_usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(families) = queue_families
            && families.len() > 1
        {
            create = create
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }
        // SAFETY: a plain buffer creation on a valid device.
        let buffer = unsafe { device.create_buffer(&create, None) }
            .map_err(|e| format!("vkCreateBuffer(descriptor): {e}"))?;

        // SAFETY: the buffer was just created.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        Self::finish_alloc(device, buffer, requirements, bytes, memory_type, host_visible, desc_usage)
    }

    /// Allocates a persistently-mapped, host-coherent descriptor buffer on
    /// `device`, selecting a memory type that satisfies the buffer's own
    /// `memory_type_bits` (`VUID-vkBindBufferMemory-memory-01035`). Prefers
    /// `Class::Upload` (ReBAR `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`),
    /// falling back to `HOST_VISIBLE | HOST_COHERENT`.
    pub fn allocate_host_visible(
        device: &Device,
        bytes: u64,
        desc_usage: vk::BufferUsageFlags,
    ) -> Result<Buffer, String> {
        let raw = device.device();
        let shared = device.compute_sharing_families();
        let mut create = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(desc_usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(ref families) = shared {
            create = create
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }
        // SAFETY: a plain buffer creation on a valid device.
        let buffer = unsafe { raw.create_buffer(&create, None) }
            .map_err(|e| format!("vkCreateBuffer(descriptor): {e}"))?;
        // SAFETY: the buffer was just created.
        let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
        // SAFETY: the adapter belongs to `device`'s instance.
        let mem_props = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let fallback =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(index) = memory_type(
            requirements.memory_type_bits,
            &mem_props.memory_types,
            Class::Upload.properties(),
        )
        .or_else(|| {
            memory_type(
                requirements.memory_type_bits,
                &mem_props.memory_types,
                fallback,
            )
        }) else {
            // SAFETY: created above, unbound, owned here.
            unsafe { raw.destroy_buffer(buffer, None) };
            return Err("no host-visible coherent memory type for descriptor buffer".to_owned());
        };
        Self::finish_alloc(raw, buffer, requirements, bytes, index, true, desc_usage)
    }

    fn finish_alloc(
        device: &ash::Device,
        buffer: vk::Buffer,
        requirements: vk::MemoryRequirements,
        bytes: u64,
        memory_type: u32,
        host_visible: bool,
        desc_usage: vk::BufferUsageFlags,
    ) -> Result<Buffer, String> {
        // The buffer carries `SHADER_DEVICE_ADDRESS`, so its memory must be
        // allocated with `DEVICE_ADDRESS` (`VUID-vkBindBufferMemory-
        // bufferDeviceAddress-03339`). `p_next` by hand: this fork's `ash` has
        // no `push_next`.
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        let mut hint = crate::budget::Hint::new(crate::budget::level::CRITICAL);
        allocate.p_next = hint.link(std::ptr::from_mut(&mut flags).cast());
        // SAFETY: the memory type index came from the caller, who resolved
        // it against this adapter's memory types.
        let memory = match unsafe { device.allocate_counted(&allocate) } {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: the buffer exists and this function owns it.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(format!("vkAllocateMemory(descriptor): {e}"));
            }
        };
        // SAFETY: `memory` is ours, `buffer` is its buffer, and the offset is
        // zero over a freshly allocated block.
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: both were created above and are owned here.
            unsafe {
                device.free_counted(memory);
                device.destroy_buffer(buffer, None);
            }
            return Err(format!("vkBindBufferMemory(descriptor): {e}"));
        }

        let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer is bound, and `SHADER_DEVICE_ADDRESS` was asked
        // for in its creation flags.
        let address = unsafe { device.get_buffer_device_address(&address_info) };

        let mut mapped = std::ptr::null_mut();
        if host_visible {
            // SAFETY: the memory is host-visible and not mapped yet.
            match unsafe { device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()) } {
                Ok(pointer) => mapped = pointer.cast(),
                Err(e) => {
                    // SAFETY: as above, in the reverse order of creation.
                    unsafe {
                        device.free_counted(memory);
                        device.destroy_buffer(buffer, None);
                    }
                    return Err(format!("vkMapMemory(descriptor): {e}"));
                }
            }
        }

        Ok(Buffer {
            device: device.clone(),
            memory,
            buffer,
            address,
            size: bytes,
            usage: desc_usage,
            mapped,
        })
    }

    /// The device address a shader reads the heap through.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The heap's size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The descriptor-buffer usage flags (`RESOURCE_DESCRIPTOR_BUFFER_EXT`
    /// and/or `SAMPLER_DESCRIPTOR_BUFFER_EXT`).
    pub fn usage(&self) -> vk::BufferUsageFlags {
        self.usage
    }

    /// The heap's bytes, when the allocation is host-visible.
    pub fn mapped(&self) -> Option<*mut u8> {
        (!self.mapped.is_null()).then_some(self.mapped)
    }

    /// The handle, for the `VkDescriptorBufferBindingInfoEXT` a bind takes.
    pub fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    /// The binding info that puts this buffer in a command buffer's
    /// descriptor-buffer slots.
    pub fn binding(&self) -> vk::DescriptorBufferBindingInfoEXT<'_> {
        vk::DescriptorBufferBindingInfoEXT::default()
            .address(self.address)
            .usage(self.usage)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.mapped.is_null() {
            // SAFETY: mapped by this object, over this memory.
            unsafe { self.device.unmap_memory(self.memory) };
        }
        // SAFETY: both were created by this object; destroy buffer before freeing its memory.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_counted(self.memory);
        }
    }
}

/// A console descriptor heap living in GPU memory.
///
/// The authoritative copy is the mapped buffer itself: a title writes an
/// entry and the shader reads it, with no upload step, no dirty list and no
/// `vkUpdateDescriptorSets` in between. That is what the CPU-side `Vec` in
/// [`super::table::Heap`] was standing in for, and it is why this type keeps
/// only a bookkeeping copy for the entries past the end of a `set`'s range.
///
/// Growth is lazy at the *heap* level (the buffer is allocated at `capacity`)
/// and eager at the *used prefix* level (writing index 100 of a 4-entry heap
/// is refused, exactly as the CPU heap refuses it).
pub struct GpuHeap {
    buffer: Buffer,
    capacity: usize,
    device_handle: vk::Device,
    loader: ash::ext::descriptor_buffer::Device,
    sizes: Sizes,
    /// The entries, as the heap's own bytes.
    ///
    /// Kept for two reasons: a read of an entry the title never wrote is a
    /// zeroed entry rather than uninitialised mapped memory the driver may
    /// have touched, and a caller that hands a heap to code with no device
    /// gets the same `get`/`set` shape as [`super::table::Heap`].
    entries: Vec<Entry>,
}

impl GpuHeap {
    /// A heap of `capacity` console entries on `device`.
    ///
    /// The memory is `Class::Upload`: the title writes it and the GPU reads
    /// it, which is the console's unified model and, on a discrete host, the
    /// host-visible type the extension requires for a heap the CPU owns.
    pub fn new(device: &Device, capacity: usize) -> Result<GpuHeap, String> {
        if capacity == 0 {
            return Err("a descriptor heap needs at least one entry".to_owned());
        }
        if !supported(device) {
            return Err("VK_EXT_descriptor_buffer is not enabled on this device".to_owned());
        }
        let loader = loader(device)?;
        let sizes = sizes(device)?;
        let bytes = (capacity as u64)
            .checked_mul(STRIDE)
            .ok_or_else(|| format!("a heap of {capacity} entries is larger than a u64 of bytes"))?;
        // SAFETY: the adapter belongs to this device's instance and the call
        // only fills an output structure.
        let properties = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let want = Class::Upload.properties();
        let index = memory_type(u32::MAX, &properties.memory_types, want).ok_or_else(|| {
            format!(
                "no memory type has {want:?}, which a descriptor heap needs \
                 (the adapter reports {} types)",
                properties.memory_types.len()
            )
        })?;
        let shared = device.compute_sharing_families();
        let buffer = Buffer::new_shared(
            device.device(),
            bytes,
            index,
            true,
            shared.as_ref().map(|f| f.as_slice()),
        )?;
        if buffer.mapped().is_none() {
            return Err("a descriptor heap's memory must be host-visible".to_owned());
        }
        Ok(GpuHeap {
            buffer,
            capacity,
            device_handle: device.device().handle(),
            loader,
            sizes,
            entries: Vec::new(),
        })
    }

    /// The entry at `index`, or `None` past the used prefix (or the
    /// capacity).
    pub fn get(&self, index: u32) -> Option<&Entry> {
        self.entries.get(usize::try_from(index).ok()?)
    }

    /// Writes `entry` at `index`: straight into the bytes a shader reads.
    ///
    /// `index` must be below the capacity. The write is a store into mapped
    /// memory, so there is no flush to remember and nothing for a submission
    /// to wait on; the barrier a *reader* needs is the same one any title
    /// buffer write needs, and it is the caller's to record.
    pub fn set(&mut self, index: u32, entry: Entry) -> Result<(), String> {
        let at = usize::try_from(index)
            .map_err(|_| format!("descriptor index {index} is out of range"))?;
        if at >= self.capacity {
            return Err(format!(
                "descriptor index {at} is past the heap's capacity of {}",
                self.capacity
            ));
        }
        if at >= self.entries.len() {
            self.entries.resize(at + 1, Entry::default());
        }
        self.entries[at] = entry;
        let Some(base) = self.buffer.mapped() else {
            return Err("the descriptor heap is not mapped".to_owned());
        };
        let bytes = bytemuck::bytes_of(&entry.0);
        debug_assert_eq!(bytes.len(), STRIDE as usize);
        let offset = at as u64 * STRIDE;
        // SAFETY: `offset + STRIDE` is inside the mapped buffer (`at` is
        // below the capacity the buffer was allocated for), and `bytes` is
        // `[u32; 8]` reinterpreted as 32 native-endian bytes (`STRIDE`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                base.add(offset as usize),
                STRIDE as usize,
            );
        }
        Ok(())
    }

    /// The number of entries that currently exist.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing has been written yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The most entries this heap holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The handle a title would see for `index`: the heap's real device
    /// address plus the console's 32-byte stride.
    pub fn address_of(&self, index: u32) -> u64 {
        address_of(self.buffer.address(), index)
    }

    /// The index a handle names, or `None` if it is not an entry of this
    /// heap.
    pub fn index_of(&self, address: u64) -> Option<u32> {
        index_of(self.buffer.address(), address)
    }

    /// The binding info that puts this heap in a command buffer.
    pub fn binding(&self) -> vk::DescriptorBufferBindingInfoEXT<'_> {
        self.buffer.binding()
    }

    /// The buffer behind the heap, for a caller that must record against it.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// The bytes the heap occupies, which is what a layout's size is checked
    /// against.
    pub fn size(&self) -> u64 {
        self.buffer.size()
    }

    /// Writes the descriptor for `target` at `offset` bytes into the heap.
    ///
    /// This is the console's `set` for a heap the shader reads through the
    /// *binding* form rather than by raw handle: the offset comes from the
    /// layout's binding arithmetic (`get_descriptor_set_layout_binding_offset`)
    /// and the bytes written are the driver's descriptors, one after the
    /// other.
    ///
    /// Refuses rather than truncating when the descriptor does not fit, and
    /// reserves the entry in the bookkeeping copy so a later `get` sees the
    /// same shape as the GPU does.
    pub fn write(
        &mut self,
        device: &Device,
        offset: u64,
        kind: super::Kind,
        target: Target,
    ) -> Result<(), String> {
        let same_device = device.device().handle() == self.device_handle;
        let sizes = if same_device {
            self.sizes
        } else {
            sizes(device)?
        };
        let stride = sizes
            .of(kind)
            .ok_or_else(|| format!("{kind:?} has no descriptor in a descriptor buffer"))?;
        let end = offset
            .checked_add(stride)
            .ok_or_else(|| format!("a {kind:?} descriptor at offset {offset} wraps a u64"))?;
        if end > self.buffer.size() {
            return Err(format!(
                "a {kind:?} descriptor at offset {offset} ends at {end}, past the heap's {} bytes",
                self.buffer.size()
            ));
        }
        let Some(base) = self.buffer.mapped() else {
            return Err("the descriptor heap is not mapped".to_owned());
        };
        let fallback_loader = (!same_device).then(|| loader(device)).transpose()?;
        let loader_ref = fallback_loader.as_ref().unwrap_or(&self.loader);
        // SAFETY: `offset..offset + stride` is inside the mapped buffer
        // (checked above), and the slice borrows the driver's bytes for the
        // length of the call.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(base.add(offset as usize), stride as usize) };
        write_descriptor_with(loader_ref, sizes, kind, target, bytes)?;
        // Bookkeeping: entry `offset / STRIDE` now exists, so `get` and
        // `len` describe the same heap the shader reads.
        let index = usize::try_from(offset / STRIDE).unwrap_or(usize::MAX);
        if index < self.capacity && index >= self.entries.len() {
            self.entries.resize(index + 1, Entry::default());
        }
        Ok(())
    }

    /// Where binding `binding` of `layout`'s set 0 sits in this heap, which is
    /// the offset [`write`](Self::write) takes.
    pub fn binding_offset(
        &self,
        device: &Device,
        layout: vk::DescriptorSetLayout,
        binding: u32,
    ) -> Result<u64, String> {
        if device.device().handle() == self.device_handle {
            // SAFETY: the layout belongs to this device (the caller got it from a
            // `pipeline::Layout`), and the call only writes an offset it owns.
            return Ok(unsafe {
                self.loader
                    .get_descriptor_set_layout_binding_offset(layout, binding)
            });
        }
        let loader = loader(device)?;
        // SAFETY: the layout belongs to this device (the caller got it from a
        // `pipeline::Layout`), and the call only writes an offset it owns.
        Ok(unsafe { loader.get_descriptor_set_layout_binding_offset(layout, binding) })
    }
}

impl super::super::command::CommandBuffer<'_> {
    /// Puts `heaps` in this buffer's descriptor-buffer slots, in the order
    /// given.
    ///
    /// The slots are what [`set_descriptor_offsets`] then names by index, so
    /// a console's two heaps (resources and samplers) are slots 0 and 1.
    ///
    /// [`set_descriptor_offsets`]: Self::set_descriptor_offsets
    pub fn bind_descriptor_heaps(&self, heaps: &[&GpuHeap]) -> Result<(), String> {
        if heaps.is_empty() {
            return Ok(());
        }
        let device = self.backend_device();
        let cached = (heaps[0].device_handle == device.device().handle()).then_some(&heaps[0].loader);
        let fallback = cached.is_none().then(|| loader(device)).transpose()?;
        let loader_ref = cached.or(fallback.as_ref()).unwrap();
        let infos: smallvec::SmallVec<[vk::DescriptorBufferBindingInfoEXT<'_>; 4]> =
            heaps.iter().map(|heap| heap.binding()).collect();
        // SAFETY: recording is open, the extension is enabled (the loader
        // refused otherwise), and `infos` borrows for the call.
        unsafe { loader_ref.cmd_bind_descriptor_buffers(self.raw(), &infos) };
        Ok(())
    }

    /// Points the sets from `first_set` at byte offsets inside the bound
    /// descriptor buffers.
    ///
    /// `slots` is the buffer index each set lives in and `offsets` is where
    /// in that buffer the set starts; both are `VK_EXT_descriptor_buffer`'s
    /// own arithmetic, so a caller that laid a heap out with
    /// [`GpuHeap::address_of`] subtracts the heap's base to get one.
    pub fn set_descriptor_offsets(
        &self,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        slots: &[u32],
        offsets: &[u64],
    ) -> Result<(), String> {
        if slots.is_empty() {
            return Ok(());
        }
        if slots.len() != offsets.len() {
            return Err(format!(
                "{} slots need {} offsets, not {}",
                slots.len(),
                slots.len(),
                offsets.len()
            ));
        }
        let device = self.backend_device();
        self.state.borrow_mut().invalidate_desc_sets(point);
        if let Some(state) = super::bound::lookup_layout(layout)
            && state.device_handle() == device.device().handle()
        {
            // SAFETY: recording is open, the sets are declared by `layout`, and
            // both slices borrow for the call.
            unsafe {
                state.loader().cmd_set_descriptor_buffer_offsets(
                    self.raw(),
                    point,
                    layout,
                    first_set,
                    slots,
                    offsets,
                )
            };
            return Ok(());
        }
        let loader = loader(device)?;
        // SAFETY: recording is open, the sets are declared by `layout`, and
        // both slices borrow for the call.
        unsafe {
            loader.cmd_set_descriptor_buffer_offsets(
                self.raw(),
                point,
                layout,
                first_set,
                slots,
                offsets,
            )
        };
        Ok(())
    }
}
