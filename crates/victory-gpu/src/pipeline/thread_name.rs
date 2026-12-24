//! Scoped Linux thread renaming so Vulkan driver worker threads cloned lazily
//! inside background prefetch/warm calls do not inherit the caller's comm name.

/// Temporarily renames the calling thread on Linux and restores its previous
/// name on drop. Any thread created via `clone()` while this guard is held
/// inherits `temp` instead of the caller's original name.
pub(super) struct ScopedThreadName {
    #[cfg(target_os = "linux")]
    prev: [libc::c_char; 16],
    #[cfg(target_os = "linux")]
    restore: bool,
}

impl ScopedThreadName {
    #[inline]
    pub(super) fn enter(temp: &std::ffi::CStr) -> Self {
        #[cfg(target_os = "linux")]
        {
            let mut prev = [0 as libc::c_char; 16];
            // SAFETY: `prev` matches Linux `TASK_COMM_LEN` (16 bytes incl. NUL).
            let got = unsafe {
                libc::pthread_getname_np(libc::pthread_self(), prev.as_mut_ptr(), prev.len())
            };
            prev[15] = 0;
            // SAFETY: `temp` is a valid NUL-terminated C string (callers keep it <= 15 bytes).
            unsafe {
                libc::pthread_setname_np(libc::pthread_self(), temp.as_ptr());
            }
            Self {
                prev,
                restore: got == 0 && prev[0] != 0,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = temp;
            Self {}
        }
    }
}

impl Drop for ScopedThreadName {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.restore {
            // SAFETY: `self.prev` is NUL-terminated (`prev[15] = 0`).
            unsafe {
                libc::pthread_setname_np(libc::pthread_self(), self.prev.as_ptr());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    fn current_name() -> String {
        let mut buf = [0u8; 16];
        // SAFETY: `buf` matches Linux `TASK_COMM_LEN` (16 bytes incl. NUL).
        let rc = unsafe {
            libc::pthread_getname_np(
                libc::pthread_self(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        assert_eq!(rc, 0);
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn scoped_thread_name_sets_and_restores_caller_name() {
        let handle = std::thread::Builder::new()
            .name("orig-pf-name".into())
            .spawn(|| {
                assert_eq!(current_name(), "orig-pf-name");
                {
                    let _guard = ScopedThreadName::enter(c"vk-drv-pf");
                    assert_eq!(current_name(), "vk-drv-pf");
                }
                assert_eq!(current_name(), "orig-pf-name");
            })
            .expect("spawn");
        handle.join().expect("join");
    }
}
