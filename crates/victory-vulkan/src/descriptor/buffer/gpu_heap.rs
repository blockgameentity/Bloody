//! The heap of descriptors in a buffer, and its binds.

use super::*;

/// A console descriptor heap living in GPU memory.
///
/// The authoritative copy is the mapped buffer itself: a title writes an
/// entry and the shader reads it, with no upload step, no dirty list and no
/// `vkUpdateDescriptorSets` in between. That is what the CPU-side `Vec` in
/// [`super::super::table::Heap`] was standing in for, and it is why this type keeps
/// only a bookkeeping copy for the entries past the end of a `set`'s range.
///
/// Growth is lazy at the *heap* level (the buffer is allocated at `capacity`)
/// and eager at the *used prefix* level (writing index 100 of a 4-entry heap
/// is refused, exactly as the CPU heap refuses it).
pub struct GpuHeap {
    pub(super) buffer: Buffer,
    pub(super) capacity: usize,
    pub(super) device_handle: vk::Device,
    pub(super) loader: ash::ext::descriptor_buffer::Device,
    pub(super) sizes: Sizes,
    /// The entries, as the heap's own bytes.
    ///
    /// Kept for two reasons: a read of an entry the title never wrote is a
    /// zeroed entry rather than uninitialised mapped memory the driver may
    /// have touched, and a caller that hands a heap to code with no device
    /// gets the same `get`/`set` shape as [`super::super::table::Heap`].
    pub(super) entries: Vec<Entry>,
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
            if victory_core::pagecache::reclaim_zero() && entry == Entry::default() {
                // Zero entry past the tracked shadow prefix: write straight to
                // the mapped GPU buffer without allocating zero-filled host RAM.
            } else {
                self.entries.resize(at + 1, Entry::default());
                self.entries[at] = entry;
            }
        } else {
            self.entries[at] = entry;
        }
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

    /// Reclaims trailing zero entries and spare capacity from the CPU shadow
    /// vector (`self.entries`). Does not affect the mapped GPU buffer.
    /// Returns the host bytes freed.
    pub fn reclaim_shadow(&mut self) -> usize {
        super::super::table::reclaim_entry_vec(&mut self.entries)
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
        kind: super::super::Kind,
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

impl super::super::super::command::CommandBuffer<'_> {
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
        if let Some(state) = super::super::bound::lookup_layout(layout)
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
