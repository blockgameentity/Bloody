//! Where a host fault was: the shared object it is in, and the faulting
//! thread's host frames. Split out of `signals.rs`, whose handler calls these.

use super::signals::{Line, own_code_offset};

/// Preloads glibc's `libgcc_s` unwind backend on a normal stack at startup so
/// `host_backtrace()` never triggers `_dl_map_object_deps` on a small altstack.
pub(super) fn warm_backtrace() {
    let mut frame = [std::ptr::null_mut::<libc::c_void>(); 1];
    // SAFETY: valid 1-slot buffer on the caller's stack.
    let _ = unsafe { libc::backtrace(frame.as_mut_ptr(), 1) };
}

/// The faulting thread's host frames, each as `object+offset` (`victory+0x…`
/// is ready for `addr2line -e target/debug/victory`): a fault inside a
/// driver names the driver, and only the frames under it name our call.
/// The process is dying, so `backtrace`/`dladdr` not being async-signal-safe
/// costs nothing a missing report would not.
pub(super) fn host_backtrace() {
    use std::fmt::Write;
    let mut frames = [std::ptr::null_mut::<libc::c_void>(); 32];
    // SAFETY: room for `frames.len()` return addresses.
    let n = unsafe { libc::backtrace(frames.as_mut_ptr(), frames.len() as i32) }.max(0) as usize;
    for (i, &pc) in frames[..n].iter().enumerate() {
        let mut line = Line {
            bytes: [0; 256],
            len: 0,
        };
        let pc = pc as u64;
        if let Some(offset) = own_code_offset(pc) {
            let _ = writeln!(line, "VIctory:   #{i:<2} victory+{offset:#x}");
        } else {
            // SAFETY: dladdr reads the loader's link map.
            let mut dl: libc::Dl_info = unsafe { std::mem::zeroed() };
            if unsafe { libc::dladdr(pc as *const libc::c_void, &mut dl) } != 0
                && !dl.dli_fname.is_null()
            {
                let name = unsafe { std::ffi::CStr::from_ptr(dl.dli_fname) }.to_string_lossy();
                let short = name.rsplit('/').next().unwrap_or(&name);
                let _ = writeln!(
                    line,
                    "VIctory:   #{i:<2} {short}+{:#x}",
                    pc.wrapping_sub(dl.dli_fbase as u64)
                );
            } else {
                let _ = writeln!(line, "VIctory:   #{i:<2} {pc:#x}");
            }
        }
        // SAFETY: write(2) of our buffer.
        unsafe { libc::write(2, line.bytes.as_ptr().cast(), line.len) };
    }
}

/// Names the shared object `rip` is in and the offset in it (the Vulkan
/// driver, libc), so a fault inside a driver call is not silent.
pub(super) fn name_shared_object(rip: u64) {
    use std::fmt::Write;
    let mut where_at = Line {
        bytes: [0; 256],
        len: 0,
    };
    // SAFETY: dladdr reads the loader's link map; the process is dying.
    let mut dl: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(rip as *const libc::c_void, &mut dl) } != 0 && !dl.dli_fname.is_null()
    {
        let name = unsafe { std::ffi::CStr::from_ptr(dl.dli_fname) };
        let symbol = if dl.dli_sname.is_null() {
            c"?"
        } else {
            unsafe { std::ffi::CStr::from_ptr(dl.dli_sname) }
        };
        let offset = rip.wrapping_sub(dl.dli_fbase as u64);
        let _ = writeln!(
            where_at,
            "VIctory: in {} at +{offset:#x} (nearest symbol {})",
            name.to_string_lossy(),
            symbol.to_string_lossy()
        );
        // SAFETY: write(2) of our buffer.
        unsafe { libc::write(2, where_at.bytes.as_ptr().cast(), where_at.len) };
    }
}
