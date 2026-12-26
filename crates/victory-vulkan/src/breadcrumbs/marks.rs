//! The marker buffer of one queue's ring: [`super::WORDS`] words per ring slot, host-visible
//! and coherent, so the words can be read while the GPU is stuck.

use std::ptr::NonNull;
use std::sync::Arc;

use ash::vk;

use super::{Fp, Slot, WORDS, Writer};
use crate::device::Device;
use crate::vram_ledger::Ledger as _;

/// Ring slots one buffer covers (a slot past it records without markers).
pub const SLOTS: usize = 4096;
const BYTES: u64 = (SLOTS * WORDS * 4) as u64;

/// One queue's marker buffer.
pub struct Crumbs {
    device: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    host: NonNull<u32>,
    fp: Fp,
}

// SAFETY: `host` is a mapping that lives as long as the value; every access is a volatile
// read or write of one aligned word, and a slot is armed (written) by the one thread that
// records its list, at a time the GPU no longer writes it.
unsafe impl Send for Crumbs {}
// SAFETY: as above.
unsafe impl Sync for Crumbs {}

impl Crumbs {
    /// The buffer for a queue on `device`, or `None` when breadcrumbs are off, the device has no
    /// `VK_AMD_buffer_marker`, or the buffer cannot be made (each said once in the log).
    pub fn open(device: Arc<Device>, lane: &str) -> Option<Arc<Crumbs>> {
        if !super::enabled() {
            return None;
        }
        if !device.extensions.extras.buffer_marker {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!("VICTORY_BREADCRUMBS: the device has no VK_AMD_buffer_marker; a stuck submission is named by pipeline only")
            });
            return None;
        }
        match Self::make(device, lane) {
            Ok(c) => Some(Arc::new(c)),
            Err(e) => {
                tracing::warn!(%e, lane, "VICTORY_BREADCRUMBS: no marker buffer");
                None
            }
        }
    }

    fn make(device: Arc<Device>, lane: &str) -> Result<Crumbs, String> {
        let raw = device.device();
        let loaded = ash::amd::buffer_marker::Device::load(device.instance(), raw);
        // SAFETY: a live device; the name is a NUL-terminated literal.
        let has_v2 = unsafe {
            (device.instance().fp_v1_0().get_device_proc_addr)(raw.handle(), c"vkCmdWriteBufferMarker2AMD".as_ptr())
        }
        .is_some();
        let fp = if has_v2 && device.extensions.synchronization2 {
            Fp::V2(loaded.fp().cmd_write_buffer_marker2_amd)
        } else {
            Fp::V1(loaded.fp().cmd_write_buffer_marker_amd)
        };
        let info = vk::BufferCreateInfo::default()
            .size(BYTES)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `info` describes one buffer and outlives the call.
        let buffer = unsafe { raw.create_buffer(&info, None) }.map_err(|e| format!("vkCreateBuffer: {e}"))?;
        // SAFETY: `buffer` was made on this device.
        let needs = unsafe { raw.get_buffer_memory_requirements(buffer) };
        // SAFETY: the adapter belongs to the device's instance.
        let props = unsafe { device.instance().get_physical_device_memory_properties(device.physical()) };
        let types = &props.memory_types[..props.memory_type_count as usize];
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // System memory first (a CPU read of it is cheap), then any coherent host-visible type.
        let index = types
            .iter()
            .enumerate()
            .find(|(i, t)| {
                needs.memory_type_bits & (1 << i) != 0
                    && t.property_flags.contains(want)
                    && !t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .map(|(i, _)| i as u32)
            .or_else(|| crate::resource::memory_type(needs.memory_type_bits, types, want));
        let fail = |e: String| {
            // SAFETY: made above, unbound or bound to nothing in use.
            unsafe { raw.destroy_buffer(buffer, None) };
            e
        };
        let index = index.ok_or_else(|| fail("no host-visible coherent memory type".to_owned()))?;
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(index);
        // SAFETY: one allocation of a type the adapter listed.
        let memory = unsafe { raw.allocate_counted(&alloc) }.map_err(|e| fail(format!("vkAllocateMemory: {e}")))?;
        let free = |e: String| {
            // SAFETY: allocated above and not in use.
            unsafe { raw.free_counted(memory) };
            fail(e)
        };
        // SAFETY: `memory` fits `buffer` (its own requirements) and nothing is bound to it.
        unsafe { raw.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| free(format!("vkBindBufferMemory: {e}")))?;
        // SAFETY: host-visible memory, mapped once for the value's life.
        let p = unsafe { raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            .map_err(|e| free(format!("vkMapMemory: {e}")))?;
        let host = NonNull::new(p.cast::<u32>()).ok_or_else(|| free("vkMapMemory gave null".to_owned()))?;
        // SAFETY: `BYTES` mapped bytes.
        unsafe { std::ptr::write_bytes(host.as_ptr(), 0, SLOTS * WORDS) };
        tracing::info!(
            lane,
            slots = SLOTS,
            form = if matches!(fp, Fp::V2(_)) { "vkCmdWriteBufferMarker2AMD" } else { "vkCmdWriteBufferMarkerAMD" },
            memory_type = index,
            "VICTORY_BREADCRUMBS: every tracked command writes a started and a finished marker"
        );
        Ok(Crumbs { device, buffer, memory, host, fp })
    }

    fn word(&self, slot: usize, word: usize) -> *mut u32 {
        debug_assert!(slot < SLOTS && word < WORDS);
        // SAFETY: inside the mapping (callers check `slot < SLOTS`).
        unsafe { self.host.as_ptr().add(slot * WORDS + word) }
    }

    /// Arms `slot` for the submission at `value` (tag written, markers zeroed) and answers the
    /// writer its list records with; `None` past [`SLOTS`]. Only call once the GPU has finished
    /// the slot's previous submission.
    pub fn arm(&self, slot: usize, value: u64) -> Option<Writer> {
        if slot >= SLOTS {
            return None;
        }
        // SAFETY: aligned words inside the mapping; the GPU is done with this slot.
        unsafe {
            for w in 1..WORDS {
                std::ptr::write_volatile(self.word(slot, w), 0);
            }
            std::ptr::write_volatile(self.word(slot, super::TAG), value as u32);
        }
        Some(Writer { fp: self.fp, buffer: self.buffer, offset: (slot * WORDS * 4) as u64, value: value as u32 })
    }

    /// The words of `slot` as the GPU left them (a read of coherent memory, no wait).
    pub fn read(&self, slot: usize) -> Option<Slot> {
        if slot >= SLOTS {
            return None;
        }
        let mut out = [0u32; WORDS];
        for (w, v) in out.iter_mut().enumerate() {
            // SAFETY: an aligned word inside the mapping.
            *v = unsafe { std::ptr::read_volatile(self.word(slot, w)) };
        }
        Some(out)
    }
}

impl Drop for Crumbs {
    fn drop(&mut self) {
        let raw = self.device.device();
        // SAFETY: made by this value on this device; the queue that wrote it is done or gone.
        unsafe {
            raw.unmap_memory(self.memory);
            raw.destroy_buffer(self.buffer, None);
            raw.free_counted(self.memory);
        }
    }
}
