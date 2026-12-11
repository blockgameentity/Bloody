//! Large-page availability: reported, never forced.
//!
//! 2 MiB pages cut TLB misses for the title's big pools, but `MEM_LARGE_PAGES`
//! needs `SeLockMemoryPrivilege` ("Lock pages in memory", not granted to a
//! normal user), commits physical memory up front and cannot be paged or
//! trimmed: against the memory rule (no byte held that is not live). So this
//! only answers "could we", and [`enable_lock_memory_privilege`] exists for a
//! caller that has decided to. Linux counterpart: transparent huge pages.
//!
//! The working set is deliberately not touched either: no
//! `SetProcessWorkingSetSizeEx` here, ever, to pin the title's memory.
//!
//! Switch `VICTORY_LARGE_PAGE_PROBE` (default on) controls the probe only.

use std::mem::size_of;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, LUID};
use windows_sys::Win32::Security::{
    AdjustTokenPrivileges, GetTokenInformation, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_LOCK_MEMORY_NAME, SE_PRIVILEGE_ENABLED,
    TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY, TokenPrivileges,
};
use windows_sys::Win32::System::Memory::GetLargePageMinimum;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

use super::{Status, switch_on};

/// What the host offers for large pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LargePages {
    /// `GetLargePageMinimum` (0 = unsupported), normally 2 MiB.
    pub minimum: usize,
    /// The process token carries `SeLockMemoryPrivilege`.
    pub privilege_held: bool,
    /// ... and it is currently enabled.
    pub privilege_enabled: bool,
}

impl LargePages {
    /// Large pages could be allocated now without further setup.
    pub fn usable(&self) -> bool {
        self.minimum != 0 && self.privilege_held && self.privilege_enabled
    }

    pub fn status(&self) -> Status {
        const SWITCH: &str = "VICTORY_LARGE_PAGE_PROBE";
        if !switch_on(SWITCH, true) {
            return Status::off("large-pages", SWITCH);
        }
        Status::done(
            "large-pages",
            self.usable(),
            format!(
                "minimum {} KiB, SeLockMemoryPrivilege held {} enabled {} (reported only; never used by default)",
                self.minimum / 1024,
                self.privilege_held,
                self.privilege_enabled
            ),
        )
    }
}

fn open_token(access: u32) -> Option<HANDLE> {
    let mut t: HANDLE = std::ptr::null_mut();
    // SAFETY: `t` receives a token handle we close.
    (unsafe { OpenProcessToken(GetCurrentProcess(), access, &mut t) } != 0).then_some(t)
}

fn lock_memory_luid() -> Option<LUID> {
    let mut luid = LUID { LowPart: 0, HighPart: 0 };
    // SAFETY: the constant name is NUL-terminated.
    (unsafe { LookupPrivilegeValueW(std::ptr::null(), SE_LOCK_MEMORY_NAME, &mut luid) } != 0).then_some(luid)
}

/// Reads the token and `GetLargePageMinimum`. Allocates nothing, changes nothing.
pub fn large_pages() -> LargePages {
    // SAFETY: no preconditions.
    let minimum = unsafe { GetLargePageMinimum() };
    let (mut held, mut enabled) = (false, false);
    if let (Some(token), Some(luid)) = (open_token(TOKEN_QUERY), lock_memory_luid()) {
        let mut len = 0u32;
        // SAFETY: sizing call.
        unsafe { GetTokenInformation(token, TokenPrivileges, std::ptr::null_mut(), 0, &mut len) };
        let mut buf = vec![0u64; (len as usize).div_ceil(8).max(1)];
        // SAFETY: `buf` is at least `len` bytes and 8-aligned.
        if unsafe { GetTokenInformation(token, TokenPrivileges, buf.as_mut_ptr().cast(), len, &mut len) } != 0 {
            // SAFETY: the buffer starts with a TOKEN_PRIVILEGES header of `PrivilegeCount` entries.
            let tp = unsafe { &*buf.as_ptr().cast::<TOKEN_PRIVILEGES>() };
            let entries: &[LUID_AND_ATTRIBUTES] =
                unsafe { std::slice::from_raw_parts(tp.Privileges.as_ptr(), tp.PrivilegeCount as usize) };
            if let Some(e) = entries.iter().find(|e| e.Luid.LowPart == luid.LowPart && e.Luid.HighPart == luid.HighPart) {
                held = true;
                enabled = e.Attributes & SE_PRIVILEGE_ENABLED != 0;
            }
        }
        // SAFETY: ours.
        unsafe { CloseHandle(token) };
    }
    LargePages { minimum, privilege_held: held, privilege_enabled: enabled }
}

/// Enables `SeLockMemoryPrivilege` in this process's token when it holds it.
/// Not called by default: a caller that decided on large pages calls it, then
/// allocates with `MEM_LARGE_PAGES`. `Err` says why (usually "not granted").
pub fn enable_lock_memory_privilege() -> Result<(), String> {
    let luid = lock_memory_luid().ok_or("LookupPrivilegeValue failed")?;
    let token = open_token(TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY).ok_or("OpenProcessToken failed")?;
    let tp = TOKEN_PRIVILEGES {
        PrivilegeCount: 1,
        Privileges: [LUID_AND_ATTRIBUTES { Luid: luid, Attributes: SE_PRIVILEGE_ENABLED }],
    };
    // SAFETY: `tp` is a one-entry TOKEN_PRIVILEGES.
    let ok = unsafe { AdjustTokenPrivileges(token, 0, &tp, size_of::<TOKEN_PRIVILEGES>() as u32, std::ptr::null_mut(), std::ptr::null_mut()) };
    // AdjustTokenPrivileges succeeds with ERROR_NOT_ALL_ASSIGNED when the token lacks the privilege.
    let err = std::io::Error::last_os_error();
    // SAFETY: ours.
    unsafe { CloseHandle(token) };
    match (ok != 0, err.raw_os_error()) {
        (true, Some(0)) => Ok(()),
        (true, Some(1300)) => Err("SeLockMemoryPrivilege is not granted to this user (ERROR_NOT_ALL_ASSIGNED)".into()),
        (true, _) => Ok(()),
        (false, _) => Err(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_probe_is_consistent_with_the_enable_call() {
        let before = large_pages();
        assert!(before.minimum == 0 || before.minimum.is_power_of_two(), "{before:?}");
        assert!(before.minimum >= 64 * 1024 || before.minimum == 0);
        let enabled = enable_lock_memory_privilege();
        let after = large_pages();
        // Held means enabling works and sticks; not held means it is refused.
        assert_eq!(enabled.is_ok(), before.privilege_held, "{before:?} -> {enabled:?}");
        if before.privilege_held {
            assert!(after.privilege_enabled);
        } else {
            assert!(!after.privilege_held && !after.usable());
        }
        // The privilege change is on this process's token only; restore nothing: it grants no memory.
        assert!(!after.status().to_string().contains('\n'));
    }
}
