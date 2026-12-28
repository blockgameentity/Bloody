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

static SOURCE: Mutex<Option<(ash::Instance, vk::PhysicalDevice, bool)>> = Mutex::new(None);
#[derive(Default)]
struct WorkerBudget {
    frame: Option<u64>,
    sample: Option<Sample>,
    reserved: u64,
}

static WORKER: Mutex<WorkerBudget> = Mutex::new(WorkerBudget {
    frame: None,
    sample: None,
    reserved: 0,
});
static SETTINGS: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
static BUDGET: AtomicU64 = AtomicU64::new(0);
static USAGE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static EXACT: AtomicBool = AtomicBool::new(false);
static PRIORITY: AtomicBool = AtomicBool::new(false);

/// What `VICTORY_VRAM_BUDGET_MB` asks for. Unset enables enforcement at the
/// driver's budget; `0`/`off` restores allocation without this P6 check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    pub cap_bytes: Option<u64>,
    pub enforce: bool,
}

/// Parses the setting without reading the process environment. Invalid values
/// preserve the default; a valid cap is never rounded or clamped to a GPU
/// generation's size, and overflowing byte arithmetic cannot wrap to zero.
pub fn settings(value: Option<&str>) -> Settings {
    let Some(text) = value.map(str::trim).filter(|text| !text.is_empty()) else {
        return Settings {
            cap_bytes: None,
            enforce: true,
        };
    };
    if matches!(
        text.to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no"
    ) {
        return Settings::default();
    }
    match text
        .parse::<u64>()
        .ok()
        .and_then(|mb| mb.checked_mul(1024 * 1024))
    {
        Some(0) => Settings::default(),
        Some(bytes) => Settings {
            cap_bytes: Some(bytes),
            enforce: true,
        },
        None => Settings {
            cap_bytes: None,
            enforce: true,
        },
    }
}

/// A sample of all device-local heaps. Without `VK_EXT_memory_budget`, the
/// budget is their heap size and `usage`/`exact` are zero: that fallback must
/// not pretend the whole heap is already occupied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub budget: u64,
    pub usage: u64,
    pub exact: bool,
}

/// Reserves one more allocation against a frame's sample. Unknown usage never
/// refuses an allocation; exact arithmetic refuses overflow rather than
/// wrapping, and `reserved` keeps concurrent workers from sharing one allowance.
fn reserve(sample: Option<Sample>, reserved: &mut u64, bytes: u64) -> bool {
    let Some(sample) = sample.filter(|sample| sample.exact) else {
        return true;
    };
    let fits = sample
        .usage
        .checked_add(*reserved)
        .and_then(|used| used.checked_add(bytes))
        .is_some_and(|total| total <= sample.budget);
    if fits {
        *reserved = reserved.saturating_add(bytes);
    }
    fits
}

/// Whether one more allocation of `bytes` fits, without other reservations.
pub fn admits(sample: Option<Sample>, bytes: u64) -> bool {
    reserve(sample, &mut 0, bytes)
}

/// Called once the device exists: remembers where to read the budget from,
/// and whether allocations may carry a priority.
pub fn init(device: &Device) {
    PRIORITY.store(device.extensions.extras.memory_priority, Relaxed);
    let settings = *SETTINGS.get_or_init(|| {
        let value = std::env::var("VICTORY_VRAM_BUDGET_MB").ok();
        let parsed = settings(value.as_deref());
        if parsed.enforce
            && parsed.cap_bytes.is_none()
            && value.as_deref().is_some_and(|v| !v.trim().is_empty())
        {
            tracing::warn!(
                value,
                "VICTORY_VRAM_BUDGET_MB is invalid; using the device budget"
            );
        }
        parsed
    });
    if let Some(cap) = settings.cap_bytes {
        tracing::info!(mb = cap >> 20, "limiting new textures to this VRAM budget");
    }
    let exact = device.extensions.extras.memory_budget;
    EXACT.store(exact, Relaxed);
    *SOURCE.lock() = Some((device.instance().clone(), device.physical(), exact));
    // Said once at creation, on every host: what the driver lets this process have.
    // Under WDDM (Windows) the budget is the OS's and moves with the other
    // processes on the card (a desktop, a browser), and the OS may demote
    // low-priority device-local memory to host RAM when it shrinks; `refresh` keeps
    // reading it, and `admits_for_frame` admits against the live number.
    {
        // Read, not stored: the cached sample stays unset until the first `refresh`,
        // so admission behaves as it did before this line existed.
        let (budget, usage) = read(device.instance(), device.physical(), exact);
        tracing::info!(
            budget_mb = budget >> 20,
            usage_mb = usage >> 20,
            exact,
            priority = device.extensions.extras.memory_priority,
            wddm = cfg!(windows),
            "device-local memory budget (VK_EXT_memory_budget when exact)"
        );
    }
}

/// Sums device-local heaps, using either the extension's live values or heap
/// sizes. Kept over Vulkan data alone so heap selection is CPU-testable.
fn local_heaps(
    memory: &vk::PhysicalDeviceMemoryProperties,
    budget: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT>,
) -> (u64, u64) {
    let mut total = (0u64, 0u64);
    for i in 0..memory.memory_heap_count as usize {
        if !memory.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            continue;
        }
        let (size, usage) = budget.map_or((memory.memory_heaps[i].size, 0), |b| {
            (b.heap_budget[i], b.heap_usage[i])
        });
        total.0 = total.0.saturating_add(size);
        total.1 = total.1.saturating_add(usage);
    }
    total
}

/// The budget and usage of the device-local heaps, summed, read from the driver now.
fn read(instance: &ash::Instance, physical: vk::PhysicalDevice, exact: bool) -> (u64, u64) {
    if exact {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2 {
            p_next: std::ptr::from_mut(&mut budget).cast::<c_void>(),
            ..Default::default()
        };
        // SAFETY: a physical device of `instance`, with `VK_EXT_memory_budget`
        // enabled on its device; `budget` is a local that outlives the call.
        unsafe { instance.get_physical_device_memory_properties2(physical, &mut props) };
        local_heaps(&props.memory_properties, Some(&budget))
    } else {
        // SAFETY: a physical device belonging to this live instance.
        let props = unsafe { instance.get_physical_device_memory_properties(physical) };
        local_heaps(&props, None)
    }
}

/// Reads the budget and usage of the device-local heaps, summed.
pub fn refresh() {
    let Some((instance, physical, exact)) = SOURCE.lock().clone() else {
        return;
    };
    let (budget, usage) = read(&instance, physical, exact);
    let cap = SETTINGS.get().and_then(|s| s.cap_bytes);
    BUDGET.store(cap.map_or(budget, |cap| budget.min(cap)), Relaxed);
    USAGE.store(usage, Relaxed);
    PEAK.fetch_max(usage, Relaxed);
}

/// Latest cached VRAM budget & usage sample, if `init()` and `refresh()` ran.
pub fn current() -> Option<Sample> {
    let budget = BUDGET.load(Relaxed);
    (budget != 0).then(|| Sample {
        budget,
        usage: USAGE.load(Relaxed),
        exact: EXACT.load(Relaxed),
    })
}

/// Samples at most once per title frame across all texture workers and
/// reserves `bytes` for a new image. No device, no live usage, or enforcement
/// explicitly off all preserve the old allocation path.
pub fn admits_for_frame(frame: u64, bytes: u64) -> bool {
    if !SETTINGS.get().is_some_and(|s| s.enforce) {
        return true;
    }
    let mut worker = WORKER.lock();
    if worker.frame != Some(frame) {
        refresh();
        worker.frame = Some(frame);
        worker.sample = current();
        worker.reserved = 0;
    }
    reserve(worker.sample, &mut worker.reserved, bytes)
}

/// The shared image blocks (`crate::blocks`) beside the driver's usage figure: what they reserve,
/// what images hold of it, and the difference, which no per-image ledger sees.
fn block_fields(stats: crate::blocks::Stats) -> [(&'static str, u64); 13] {
    [
        ("image_block_count", stats.blocks as u64),
        ("image_block_bytes", stats.bytes),
        ("image_block_used_bytes", stats.used),
        ("image_block_slack_bytes", stats.bytes.saturating_sub(stats.used)),
        ("image_block_slab_free_bytes", stats.slab_free),
        ("image_block_hole_bytes", stats.block_holes),
        ("image_block_small_count", stats.small as u64),
        ("image_block_made", stats.made),
        ("image_block_freed", stats.freed),
        ("image_block_needed_bytes", stats.needed),
        ("image_block_rounding_bytes", stats.used.saturating_sub(stats.needed)),
        ("image_block_slabs", stats.slabs as u64),
        ("image_block_slab_images", stats.slab_images),
    ]
}

/// `(name, value)` for the counters file: empty when no budget is available.
pub fn fields() -> Vec<(&'static str, u64)> {
    refresh();
    if BUDGET.load(Relaxed) == 0 {
        return Vec::new();
    }
    let mut fields = vec![
        ("budget_device_bytes", BUDGET.load(Relaxed)),
        ("usage_device_bytes", USAGE.load(Relaxed)),
        ("budget_peak_usage_bytes", PEAK.load(Relaxed)),
        ("budget_usage_exact", u64::from(EXACT.load(Relaxed))),
    ];
    fields.extend(block_fields(crate::blocks::stats()));
    fields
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
    fn block_slack_is_what_is_reserved_and_not_held() {
        let fields = block_fields(crate::blocks::Stats {
            blocks: 2,
            bytes: 512 << 20,
            used: 300 << 20,
            slab_free: 12 << 20,
            block_holes: 200 << 20,
            ..Default::default()
        });
        assert_eq!(fields[0], ("image_block_count", 2));
        assert_eq!(fields[3], ("image_block_slack_bytes", 212 << 20));
        assert_eq!(fields[4], ("image_block_slab_free_bytes", 12 << 20));
        assert_eq!(fields[5], ("image_block_hole_bytes", 200 << 20));
    }

    #[test]
    fn a_disabled_hint_chains_nothing() {
        let mut hint = Hint::new(level::CRITICAL);
        let tail = std::ptr::null();
        assert_eq!(hint.link(tail), tail);
    }

    #[test]
    fn the_setting_defaults_on_and_has_an_exact_cap_and_off_switch() {
        assert_eq!(
            settings(None),
            Settings {
                cap_bytes: None,
                enforce: true
            }
        );
        assert_eq!(settings(Some("  ")), settings(None));
        assert_eq!(settings(Some("1")).cap_bytes, Some(1024 * 1024));
        assert_eq!(settings(Some("2048")).cap_bytes, Some(2048 << 20));
        for off in ["0", "off", "FALSE", " no "] {
            assert_eq!(settings(Some(off)), Settings::default(), "{off}");
        }
        for invalid in ["-1", "1.5", "lots", "18446744073709551615"] {
            assert_eq!(settings(Some(invalid)), settings(None), "{invalid}");
        }
    }

    #[test]
    fn only_exact_usage_enforces_and_the_boundary_cannot_wrap() {
        let exact = |usage| Sample {
            budget: 100,
            usage,
            exact: true,
        };
        assert!(admits(None, u64::MAX));
        assert!(admits(
            Some(Sample {
                budget: 100,
                usage: 100,
                exact: false
            }),
            u64::MAX
        ));
        assert!(admits(Some(exact(0)), 100));
        assert!(!admits(Some(exact(1)), 100));
        assert!(admits(Some(exact(100)), 0));
        assert!(!admits(Some(exact(u64::MAX)), 1));
        let mut reserved = 0;
        assert!(reserve(Some(exact(0)), &mut reserved, 60));
        assert!(reserve(Some(exact(0)), &mut reserved, 40));
        assert!(!reserve(Some(exact(0)), &mut reserved, 1));
        assert_eq!(reserved, 100, "a refused worker reserves nothing");
    }

    #[test]
    fn heap_fallback_has_no_usage_and_nonlocal_heaps_are_excluded() {
        let mut memory = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 3,
            ..Default::default()
        };
        for (i, size, local) in [(0, 100, true), (1, 900, false), (2, 200, true)] {
            memory.memory_heaps[i].size = size;
            if local {
                memory.memory_heaps[i].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
            }
        }
        assert_eq!(local_heaps(&memory, None), (300, 0));
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        budget.heap_budget[0] = 80;
        budget.heap_usage[0] = 70;
        budget.heap_budget[1] = 800;
        budget.heap_usage[1] = 800;
        budget.heap_budget[2] = 150;
        budget.heap_usage[2] = 20;
        assert_eq!(local_heaps(&memory, Some(&budget)), (230, 90));
    }
}
