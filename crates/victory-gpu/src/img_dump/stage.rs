//! Where an image dump keeps what the card copied until the files are written.
//!
//! The copies of all of a draw's images are recorded in the stream at once (the images are
//! whatever the draw left), so one buffer holds all of them. p2-hair's was 245 MiB in a
//! 256 MiB host buffer, pooled for the rest of the run, while the process sat at the PSS ceiling.
//! Now, in order of preference:
//!
//! * **device**: a device-memory buffer (`VICTORY_DUMP_VRAM=0` turns it off); the host holds only
//!   one reused window ([`write::window_need`]: the largest image) while the files are written one
//!   image at a time;
//! * **host**: the exact size, rounded to 1 MiB (no power-of-two class), freed when the files are
//!   written, never pooled.
//!
//! Both are measured against the budgets of [`crate::dump_mem`] first and are refused, not
//! grown past them.

use victory_vulkan::copy_memory::Staging;
use victory_vulkan::device::Device;

use crate::dump_mem::{self, Reservation};

const MIB: u64 = 1 << 20;

/// What a job holds, and the budget bytes it holds them under (given back when it is dropped).
pub(super) struct Held {
    pub(super) staging: Staging,
    _host: Reservation,
    /// Set when `staging` is device memory: the window the drain reads through is booked in `_host`.
    device: Option<Reservation>,
}

impl Held {
    /// Whether the images wait in device memory (the host reads them through a window).
    pub(super) fn on_device(&self) -> bool {
        self.device.is_some()
    }
}

/// `VICTORY_DUMP_VRAM` (default on).
fn device_wanted() -> bool {
    std::env::var("VICTORY_DUMP_VRAM").map_or(true, |v| v != "0")
}

/// The host bytes a job of `bytes` staging and a `window` for its drain costs.
pub(super) fn host_cost(bytes: u64, window: u64, on_device: bool) -> u64 {
    if on_device { window.next_multiple_of(MIB) } else { bytes.next_multiple_of(MIB) }
}

/// A staging buffer of `bytes`, whose drain needs a `window` of host memory. `Err` says why
/// nothing was made (budget, PSS headroom, driver); nothing is left reserved then.
pub(super) fn acquire(device: &Device, bytes: u64, window: u64) -> Result<Held, String> {
    if device_wanted() {
        dump_mem::admit(host_cost(bytes, window, true))?;
        if let Some(held) = on_device(device, bytes, window) {
            return Ok(held);
        }
    }
    dump_mem::admit(host_cost(bytes, window, false))?;
    let size = host_cost(bytes, window, false);
    let host = dump_mem::host().reserve(size).map_err(|r| r.to_string())?;
    let staging = Staging::new(device, size).map_err(|why| format!("a host staging buffer of {} MiB was refused: {why}", size / MIB))?;
    Ok(Held { staging, _host: host, device: None })
}

fn on_device(device: &Device, bytes: u64, window: u64) -> Option<Held> {
    let vram = dump_mem::device().reserve(bytes.next_multiple_of(MIB)).ok()?;
    let host = dump_mem::host().reserve(host_cost(bytes, window, true)).ok()?;
    match Staging::new_device(device, bytes.next_multiple_of(MIB)) {
        Ok(staging) => Some(Held { staging, _host: host, device: Some(vram) }),
        Err(why) => {
            tracing::warn!(%why, bytes, "an image dump's device staging was refused: the host is used");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_job_costs_the_host_one_window_and_a_host_job_its_whole_size() {
        let images = 245 * MIB + 5;
        let largest = 29 * MIB + 1_300_000;
        assert_eq!(host_cost(images, largest, true), 31 * MIB);
        assert_eq!(host_cost(images, largest, false), 246 * MIB);
        // Under the default 256 MiB budget the device path leaves room for pass targets too.
        assert!(host_cost(images, largest, true) * 8 <= 256 * MIB);
    }
}
