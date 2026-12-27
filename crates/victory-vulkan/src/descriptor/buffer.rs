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

mod gpu_heap;
pub use gpu_heap::GpuHeap;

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
    device: crate::device::DeviceTable,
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
            device: crate::device::DeviceTable::of(&device),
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
