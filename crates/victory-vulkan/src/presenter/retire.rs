//! Retiring what a present used, without stopping the device
//! (`docs/vulkan-1.4.md` step 4, `VK_EXT_swapchain_maintenance1`).
//!
//! Before: replacing a swapchain waited for the whole queue to go idle
//! (`vkQueueWaitIdle`), which is the title's queue too, and every image's
//! semaphore was trusted to be free because its image came back from an
//! acquire. Now every present carries a fence that signals when *that present*
//! has released its semaphore and image: a resize waits for the presents of the
//! swapchain it retires and nothing else, and a semaphore is reused only after
//! its present says so.
//!
//! The same extension lets a present name a different mode from a set the
//! swapchain was made compatible with, which is [`Presenter::set_present_mode`]:
//! a mode switch with no new swapchain.

use std::time::{Duration, Instant};

use ash::vk;

use super::{Presenter, options};
use crate::swapchain::maintenance::PresentExtras;

/// How long a retiring wait may take before it gives up (a compositor that
/// stopped answering must not freeze the title for good).
const RETIRE_TIMEOUT: u64 = 2_000_000_000;

/// `VICTORY_PRESENT_INPLACE=1`: switch modes with a per-present mode instead of
/// a new swapchain. Off by default: on the NVIDIA 620.73 Wayland driver (against
/// wlroots' sway) a swapchain switched in place froze the queue after the
/// switch to MAILBOX and to FIFO_LATEST_READY (the blit's wait on the acquire
/// semaphore never signalled; `GPU TIMELINE FROZEN`, 5 of 7 runs;
/// `target/loop/ux-s4-sw3-inplace`, `ux-s4-sw4`), though a swapchain *created*
/// in any of those modes ran fine. IMMEDIATE switched without trouble.
#[allow(dead_code)]
fn inplace_switching() -> bool {
    std::env::var_os("VICTORY_PRESENT_INPLACE").is_some_and(|v| v == "1")
}

/// Whether presents carry fences: `VICTORY_PRESENT_FENCES=0` turns them off, and
/// so does a validation layer in force. Under `VK_LAYER_KHRONOS_validation` a
/// windowed title run froze the queue (`GPU TIMELINE FROZEN`) in 4 of 5 runs with
/// fences on (`ux-s4-vuid-fences{1,2}`: one passed, one stalled at 12 s; the
/// compat-mode chain in `object.rs` froze it too), and in 0 of 4 with them off
/// (`ux-s4-vuid-nocompat{1,2}`, `ux-s4-vuid-noext`, `ux-s4-vuid-base`). The
/// cause is not found; the instrument must not be what hangs the run it is
/// measuring, so a validation run presents without fences and waits on the
/// queue to retire a swapchain, as before. Plain runs: no freeze in the fenced
/// runs of 16-28 s.
fn fences_wanted() -> bool {
    static WANTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WANTED.get_or_init(|| {
        let off = std::env::var_os("VICTORY_PRESENT_FENCES").is_some_and(|v| v == "0");
        let validation = ["VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE", "VK_LOADER_LAYERS_FORCE_ENABLE"]
            .iter()
            .any(|name| std::env::var(name).is_ok_and(|v| v.to_uppercase().contains("VALIDATION")));
        if validation && !off {
            tracing::warn!("a validation layer is in force: presents carry no fences (they froze the queue under it)");
        }
        !off && !validation
    })
}

/// What a mode switch cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switch {
    /// Already in that mode.
    Unchanged,
    /// Changed on the next present, with the same swapchain.
    InPlace,
    /// The swapchain was rebuilt for it (no compatible set, or no maintenance).
    Recreated,
}

impl Presenter {
    /// Whether presents carry fences.
    pub fn uses_present_fences(&self) -> bool {
        self.maintenance
    }

    /// One fence per swapchain image, unsignalled (called from `sync`).
    pub(super) fn make_present_fences(&mut self, count: usize) -> Result<(), String> {
        self.fences.clear();
        self.fence_busy.clear();
        if !self.maintenance {
            return Ok(());
        }
        let info = vk::FenceCreateInfo::default();
        for _ in 0..count {
            // SAFETY: plain fence creation on our device.
            let fence = unsafe { self.device.device().create_fence(&info, None) }
                .map_err(|e| format!("vkCreateFence (present): {e}"))?;
            self.fences.push(fence);
            self.fence_busy.push(false);
        }
        Ok(())
    }

    /// Frees the present fences (called from `release`, after they were waited).
    pub(super) fn destroy_present_fences(&mut self) {
        for fence in self.fences.drain(..) {
            // SAFETY: waited for by every caller of `release`.
            unsafe { self.device.device().destroy_fence(fence, None) };
        }
        self.fence_busy.clear();
    }

    /// Waits for image `index`'s last present to have let go of its semaphore:
    /// after this the image's `rendered` semaphore may be signalled again.
    pub(super) fn settle_present_fence(&mut self, index: usize) -> Result<(), String> {
        if !self.fence_busy.get(index).copied().unwrap_or(false) {
            return Ok(());
        }
        let fence = self.fences[index];
        let device = self.device.device();
        // SAFETY: the fence is ours and was submitted with a present.
        match unsafe { device.wait_for_fences(&[fence], true, RETIRE_TIMEOUT) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => {
                tracing::warn!(index, "a present never released its image: carrying on");
            }
            Err(e) => return Err(format!("vkWaitForFences (present): {e}")),
        }
        // SAFETY: signalled or abandoned above, and no present names it now.
        unsafe { device.reset_fences(&[fence]) }
            .map_err(|e| format!("vkResetFences (present): {e}"))?;
        self.fence_busy[index] = false;
        Ok(())
    }

    /// Waits for image `index`'s last present to have let go of its semaphore,
    /// or returns `Ok(false)` immediately when still busy (`VICTORY_PACING_SMOOTH=1`).
    pub(super) fn try_settle_present_fence(&mut self, index: usize) -> Result<bool, String> {
        if !self.fence_busy.get(index).copied().unwrap_or(false) {
            return Ok(true);
        }
        let fence = self.fences[index];
        let device = self.device.device();
        // SAFETY: the fence is ours and was submitted with a present.
        match unsafe { device.get_fence_status(fence) } {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(e) => return Err(format!("vkGetFenceStatus (present): {e}")),
        }
        // SAFETY: signalled above, and no present names it now.
        unsafe { device.reset_fences(&[fence]) }
            .map_err(|e| format!("vkResetFences (present): {e}"))?;
        self.fence_busy[index] = false;
        Ok(true)
    }

    /// Everything the swapchain about to be replaced still has in flight, waited
    /// for: the last submission and every present that has not released its
    /// image. Without present fences that is the whole queue.
    pub(super) fn retire_old(&mut self) -> Result<(), String> {
        // Ensure no background `vkQueuePresentKHR` still references the old swapchain or its semaphores.
        self.smooth.drain();
        let waited = Instant::now();
        if self.maintenance && fences_wanted() {
            let device = self.device.device();
            let mut fences = vec![self.in_flight];
            fences.extend(
                self.fences
                    .iter()
                    .zip(&self.fence_busy)
                    .filter(|(_, busy)| **busy)
                    .map(|(f, _)| *f),
            );
            // SAFETY: all of them are ours.
            match unsafe { device.wait_for_fences(&fences, true, RETIRE_TIMEOUT) } {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) => {
                    tracing::warn!(
                        "the old swapchain's presents did not finish: replacing it anyway"
                    );
                }
                Err(e) => return Err(format!("vkWaitForFences (retire): {e}")),
            }
        } else {
            self.wait_queue()?;
        }
        self.stats.resize_wait(waited.elapsed());
        Ok(())
    }

    /// What a present of image `index` carries: its fence (and marks it busy
    /// once the present is queued) and the mode when one was chosen.
    pub(super) fn present_extras(&self, index: usize) -> PresentExtras {
        let mode = self.mode_wanted.filter(|m| {
            self.swapchain.compatible_modes().len() > 1
                && self.swapchain.compatible_modes().contains(m)
        });
        let fence = self.fences.get(index).copied().filter(|_| fences_wanted());
        PresentExtras {
            fence,
            mode,
            id: None,
        }
    }

    /// Marks image `index`'s fence as submitted with a present.
    pub(super) fn present_queued(&mut self, index: usize) {
        if let Some(busy) = self.fence_busy.get_mut(index) {
            *busy = !self.fences.is_empty() && fences_wanted();
        }
    }

    /// Asks for present mode `mode` from the next present on.
    ///
    /// With swapchain_maintenance1 and a mode the swapchain was made compatible
    /// with, the next present names it and nothing is rebuilt; otherwise the
    /// swapchain is rebuilt for it. A mode the surface does not offer is an
    /// error.
    pub fn set_present_mode(&mut self, mode: vk::PresentModeKHR) -> Result<Switch, String> {
        if self.current_mode() == mode {
            self.mode_wanted = Some(mode);
            return Ok(Switch::Unchanged);
        }
        self.mode_wanted = Some(mode);
        if self.swapchain.compatible_modes().contains(&mode) && self.maintenance {
            self.stats.mode_switches += 1;
            self.stats.mode = format!("{mode:?}");
            return Ok(Switch::InPlace);
        }
        // No shortcut: a swapchain for that mode (it must be one the surface lists).
        let (width, height) = self.size;
        self.rebuild(width, height)?;
        if self.swapchain.present_mode() != mode {
            return Err(format!("the surface does not offer {mode:?}"));
        }
        self.stats.mode_switches += 1;
        self.stats.mode_recreations += 1;
        Ok(Switch::Recreated)
    }

    /// The mode the next present will be shown in.
    pub fn current_mode(&self) -> vk::PresentModeKHR {
        self.mode_wanted
            .filter(|m| self.swapchain.compatible_modes().contains(m))
            .unwrap_or_else(|| self.swapchain.present_mode())
    }

    /// The settings a swapchain of this presenter is made with.
    pub(super) fn swapchain_options(&self) -> crate::swapchain::Options {
        options(
            &self.device,
            self.blit,
            self.mode_wanted,
            self.owned.as_ref().and_then(|s| s.hwnd()),
        )
    }

    /// How long the retiring wait took the longest, for the report.
    pub fn worst_retire(&self) -> Duration {
        Duration::from_secs_f64(self.stats.worst_resize_wait_ms() / 1000.0)
    }
}
