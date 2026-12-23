//! Lock-sharded 4 MiB scattered-page-table ring for GPU detile.
//!
//! Kept outside the global `RUNNER` mutex so batched detile workers uploading
//! scattered 64 KiB page BDA tables never contend with serial runner state or
//! sleep-poll without a condition variable.

use std::time::Duration;

use ash::vk::Handle as _;
use parking_lot::{Condvar, Mutex};

use super::PAGE_RING_BYTES;
use super::buffers::{BdaBuffer, alloc_bda_buffer};
use crate::device::Device;
use crate::staging::ring::Ring;
use crate::sync::Timeline;

struct PagePool {
    device_raw: u64,
    page: BdaBuffer,
    ring: Ring,
}

static POOL: Mutex<Option<PagePool>> = Mutex::new(None);
static CV: Condvar = Condvar::new();

/// Copies `page_bdas` into the timeline-synchronized 4 MiB BDA ring and
/// returns `(slot_id, slot_bda)`. Waits with the pool lock released when full.
pub(super) fn take_slot(
    device: &Device,
    timeline: &Timeline,
    page_bdas: &[u64],
) -> Result<Option<(u64, u64)>, String> {
    if page_bdas.is_empty() {
        return Ok(None);
    }
    let bytes = std::mem::size_of_val(page_bdas) as u64;
    if bytes > PAGE_RING_BYTES {
        return Err("P5(b) scattered page table exceeds ring capacity".to_owned());
    }
    let raw = device.device().handle().as_raw();
    let mut done = timeline.value().unwrap_or(0);
    for _ in 0..20_000 {
        let wait_on = {
            let mut g = POOL.lock();
            if g.as_ref().is_none_or(|p| p.device_raw != raw) {
                *g = Some(PagePool {
                    device_raw: raw,
                    page: alloc_bda_buffer(device, PAGE_RING_BYTES, "detile page tables")?,
                    ring: Ring::new(PAGE_RING_BYTES),
                });
            }
            let p = g.as_mut().expect("just initialized");
            p.ring.retire(done);
            if let Some(slot) = p.ring.alloc(bytes, 8) {
                // SAFETY: `page.ptr` is persistently mapped for `PAGE_RING_BYTES`
                // and `slot` owns `slot.offset .. slot.offset + bytes` exclusively.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        page_bdas.as_ptr().cast::<u8>(),
                        p.page.ptr.add(slot.offset as usize),
                        bytes as usize,
                    );
                }
                return Ok(Some((slot.id, p.page.bda + slot.offset)));
            }
            match p.ring.oldest_value() {
                Some(v) => Some(v),
                None => {
                    // The oldest slot belongs to a worker that has not sealed yet.
                    CV.wait_for(&mut g, Duration::from_micros(200));
                    None
                }
            }
        };
        if let Some(v) = wait_on {
            timeline.wait(v)?;
            CV.notify_all();
        }
        done = timeline.value().unwrap_or(0);
    }
    Err("P5(b) scattered page table ring stayed full".to_owned())
}

/// Seals a previously taken page-table ring slot with its submitted timeline
/// value (`0` when submission failed/aborted) and wakes any waiting worker.
pub(super) fn seal_slot(slot: Option<(u64, u64)>, value: u64) {
    if let Some((id, _)) = slot {
        if let Some(p) = POOL.lock().as_mut() {
            p.ring.seal(id, value);
        }
        CV.notify_all();
    }
}
