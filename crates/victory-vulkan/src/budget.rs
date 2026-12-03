//! The device-local heap's budget and usage (`VK_EXT_memory_budget`) and the
//! allocation priority hint (`VK_EXT_memory_priority`), `docs/vulkan-1.4.md`
//! step 2.
//!
//! The harness measures VRAM from outside (`vram_proc.rs`); this is what the
//! driver itself says it will let the process have, read on every counter
//! publish so the report prints budget, usage and the peak usage next to it.
//! With `VK_EXT_pageable_device_local_memory` on, a low-priority allocation is
//! what the driver demotes to host memory under pressure instead of failing
//! `vkAllocateMemory`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;

use crate::device::Device;

static SOURCE: Mutex<Option<(ash::Instance, vk::PhysicalDevice)>> = Mutex::new(None);
static BUDGET: AtomicU64 = AtomicU64::new(0);
static USAGE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static PRIORITY: AtomicBool = AtomicBool::new(false);

/// Called once the device exists: remembers where to read the budget from,
/// and whether allocations may carry a priority.
pub fn init(device: &Device) {
    PRIORITY.store(device.extensions.extras.memory_priority, Relaxed);
    if device.extensions.extras.memory_budget {
        *SOURCE.lock() = Some((device.instance().clone(), device.physical()));
    }
}

/// Reads the budget and usage of the device-local heaps, summed.
pub fn refresh() {
    let Some((instance, physical)) = SOURCE.lock().clone() else {
        return;
    };
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default();
    props.p_next = std::ptr::from_mut(&mut budget).cast::<c_void>();
    // SAFETY: a physical device of `instance`, with `VK_EXT_memory_budget`
    // enabled on its device; `budget` is a local that outlives the call.
    unsafe { instance.get_physical_device_memory_properties2(physical, &mut props) };
    let memory = props.memory_properties;
    let (mut b, mut u) = (0u64, 0u64);
    for i in 0..memory.memory_heap_count as usize {
        if memory.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            b += budget.heap_budget[i];
            u += budget.heap_usage[i];
        }
    }
    BUDGET.store(b, Relaxed);
    USAGE.store(u, Relaxed);
    PEAK.fetch_max(u, Relaxed);
}

/// `(name, bytes)` for the counters file: empty when no budget is available.
pub fn fields() -> Vec<(&'static str, u64)> {
    refresh();
    if BUDGET.load(Relaxed) == 0 {
        return Vec::new();
    }
    vec![
        ("budget_device_bytes", BUDGET.load(Relaxed)),
        ("usage_device_bytes", USAGE.load(Relaxed)),
        ("budget_peak_usage_bytes", PEAK.load(Relaxed)),
    ]
}

/// The priorities this backend gives allocations: what the driver keeps
/// resident longest to what it demotes first.
pub mod level {
    /// Render targets, depth, descriptor and parameter buffers: a frame cannot
    /// draw without them.
    pub const CRITICAL: f32 = 1.0;
    /// Textures and the title's heaps: the driver's own default.
    pub const NORMAL: f32 = 0.5;
}

/// A `VkMemoryPriorityAllocateInfoEXT` to chain into a `VkMemoryAllocateInfo`.
/// Chains nothing when the device did not enable the extension.
pub struct Hint(vk::MemoryPriorityAllocateInfoEXT<'static>);

impl Hint {
    pub fn new(priority: f32) -> Hint {
        Hint(vk::MemoryPriorityAllocateInfoEXT::default().priority(priority))
    }

    /// Puts the hint in front of `tail` and answers the new `p_next`; `self`
    /// must stay in place until the allocation returns.
    pub fn link(&mut self, tail: *const c_void) -> *const c_void {
        if !PRIORITY.load(Relaxed) {
            return tail;
        }
        self.0.p_next = tail.cast_mut();
        std::ptr::from_ref(&self.0).cast()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disabled_hint_chains_nothing() {
        let mut hint = Hint::new(level::CRITICAL);
        let tail = std::ptr::null();
        assert_eq!(hint.link(tail), tail);
    }
}
