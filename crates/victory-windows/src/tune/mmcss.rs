//! MMCSS: the Multimedia Class Scheduler Service, for the present and render
//! submission threads.
//!
//! Registering a thread for the "Games" task gives it the service's boosted
//! priority band and guarantees it CPU time against other multimedia and
//! background load, which is what keeps a 300 fps submission loop from being
//! preempted mid-frame on a busy desktop. It is per thread and reverts when the
//! guard drops. Switch `VICTORY_MMCSS` (default on).

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Threading::{AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW};

use super::{Status, switch_on};

/// The calling thread is registered with MMCSS until this drops. Not `Send`:
/// MMCSS registration belongs to the thread that made it.
#[derive(Debug)]
pub struct MmcssGuard {
    handle: HANDLE,
    task_index: u32,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl MmcssGuard {
    /// The task index MMCSS assigned (shared by threads on the same task).
    pub fn task_index(&self) -> u32 {
        self.task_index
    }
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        // SAFETY: the handle came from `AvSetMmThreadCharacteristicsW` on this thread.
        unsafe { AvRevertMmThreadCharacteristics(self.handle) };
    }
}

/// Registers the calling thread for `task` (`"Games"`, `"Playback"`,
/// `"Pro Audio"`, ...). `None` in the guard means the switch is off or MMCSS
/// refused (service stopped, task missing); the status says which.
pub fn enter_mmcss(task: &str) -> (Option<MmcssGuard>, Status) {
    const SWITCH: &str = "VICTORY_MMCSS";
    if !switch_on(SWITCH, true) {
        return (None, Status::off("mmcss", SWITCH));
    }
    let wide: Vec<u16> = task.encode_utf16().chain(std::iter::once(0)).collect();
    let mut index = 0u32;
    // SAFETY: `wide` is NUL-terminated; `index` is written by the call.
    let handle = unsafe { AvSetMmThreadCharacteristicsW(wide.as_ptr(), &mut index) };
    if handle.is_null() {
        let err = std::io::Error::last_os_error();
        return (None, Status::done("mmcss", false, format!("task {task:?} refused: {err}")));
    }
    let guard = MmcssGuard { handle, task_index: index, _not_send: std::marker::PhantomData };
    (Some(guard), Status::done("mmcss", true, format!("task {task:?} index {index}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_registers_and_reverts() {
        std::thread::spawn(|| {
            let (g, status) = enter_mmcss("Games");
            let g = g.unwrap_or_else(|| panic!("{status}"));
            assert!(g.task_index() != 0);
            // A thread has one registration at a time: a second is refused...
            let (g2, s2) = enter_mmcss("Games");
            assert!(g2.is_none() && !s2.applied, "{s2}");
            // ...and after reverting, the thread can register again.
            drop(g);
            let (g3, s3) = enter_mmcss("Games");
            assert!(g3.is_some(), "{s3}");
        })
        .join()
        .expect("join");
    }

    #[test]
    fn an_unknown_task_is_reported_not_fatal() {
        std::thread::spawn(|| {
            let (g, status) = enter_mmcss("No Such Victory Task");
            // MMCSS silently maps unknown names to its default task on some builds.
            assert_eq!(status.enabled, true);
            assert_eq!(g.is_some(), status.applied);
        })
        .join()
        .expect("join");
    }
}
