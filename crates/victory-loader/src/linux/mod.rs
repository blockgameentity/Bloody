//! The platform under title code on Linux: what the Windows loader and
//! kernel give a title on Windows. See `docs/linux.md`.
//!
//! - [`image`]: mapping PE images, binding imports, entry points.
//! - [`teb`]: each thread's TEB at its GS base, the PEB, last error.
//! - [`thread`]: guest threads.
//! - [`fp_state`]: the floating-point state a guest thread starts in.
//! - [`tls`]: static TLS.
//! - [`seh`]: exception dispatch and unwinding ([`context`] the structures,
//!   [`signals`] faults to exceptions).
//! - [`vm`]: the region table behind `VirtualAlloc` and friends.
//! - [`watch`]: write watching for the GPU side's copies of title memory.
//! - [`watchpoints`]: `VICTORY_WATCH_WRITE` hardware write watchpoints (diagnostics).
//! - `stacks`: `VICTORY_STACKS` (diagnostics builds).

pub(crate) mod asm;
pub mod context;
mod emulate;
pub mod emulate_clzero;
mod emulate_patch;
pub(crate) mod fault_dump;
mod fault_frames;
pub mod fp_state;
pub mod image;
pub mod probes;
pub mod seh;
pub mod signals;
pub mod stacks;
pub mod teb;
pub mod tee;
pub mod thread;
pub mod tls;
/// The x64 unwinder: the function-table registry and `RtlVirtualUnwind`,
/// which is what a title's own stack walk and its `throw` both use.
pub mod unwind;
pub mod vm;
pub mod devtrap;
pub mod vm_range;
pub mod watch;
pub mod watchpoints;

/// The 8 bytes at `address`, or `None` where the load would fault (an unmapped page, a `PROT_NONE`
/// one, a title page the VRAM tiles or the device-memory trap keep protected). A plain `mov` the
/// signal handler recovers *before* any other fault handling (`signals::on_signal` moves a fault at
/// the probe's load to its failure label), so it never enters the title's fault path (no
/// `devtrap` park, no tile demotion), and it takes no `mmap_lock` when the page is present, where
/// `process_vm_readv` takes it for reading on every call and queues behind every `mmap`,
/// `munmap` and `mprotect` writer (`docs/status/mmap-lock-2026-12-20.md`). Needs the signal
/// handler (a title run installs it); an aligned address is read atomically.
#[cfg(target_arch = "x86_64")]
pub fn read_u64_fault_safe(address: u64) -> Option<u64> {
    if !(0x10000..0x0000_8000_0000_0000).contains(&address) {
        return None;
    }
    asm::read64(address)
}

/// Stores the 8 bytes `value` at `address`, false where the store would fault (the probe of
/// [`read_u64_fault_safe`]: recovered before the title's fault path, no `devtrap` park, no tile
/// demotion, and no `mmap_lock` for a present page, where `process_vm_writev` takes it for
/// reading). A page the title protects against writes answers false and is left as it was, as
/// `process_vm_writev` (no `FOLL_FORCE`) does.
#[cfg(target_arch = "x86_64")]
pub fn write_u64_fault_safe(address: u64, value: u64) -> bool {
    if !(0x10000..0x0000_8000_0000_0000).contains(&address) || !address.is_multiple_of(8) {
        return false;
    }
    asm::write64(address, value)
}

/// Copies `len` bytes at `src` to `dst`, false where a load would fault (unmapped, `PROT_NONE`,
/// unmapped while copying); `dst` then holds a prefix at most. The probe of
/// [`read_u64_fault_safe`]: needs the signal handler, takes no lock for present pages.
///
/// # Safety
/// `dst` is writable for `len` bytes and no one else's.
#[cfg(target_arch = "x86_64")]
pub unsafe fn copy_fault_safe(dst: *mut u8, src: u64, len: usize) -> bool {
    if !(0x10000..0x0000_8000_0000_0000).contains(&src) {
        return false;
    }
    // SAFETY: forwarded from the caller.
    unsafe { asm::copy(dst, src, len) }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "copy_tests.rs"]
mod fault_safe_copy_tests;

#[cfg(all(test, target_arch = "x86_64"))]
mod fault_safe_store_tests {
    use super::{read_u64_fault_safe, write_u64_fault_safe};

    const PAGE: usize = 4096;

    /// Three pages: read-write, read-only, `PROT_NONE`.
    fn pages() -> *mut u8 {
        // SAFETY: a fresh private anonymous mapping, protected below within itself.
        unsafe {
            let p = libc::mmap(std::ptr::null_mut(), 3 * PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert_ne!(p, libc::MAP_FAILED);
            assert_eq!(libc::mprotect(p.cast::<u8>().add(PAGE).cast(), PAGE, libc::PROT_READ), 0);
            assert_eq!(libc::mprotect(p.cast::<u8>().add(2 * PAGE).cast(), PAGE, libc::PROT_NONE), 0);
            p.cast()
        }
    }

    #[test]
    fn a_store_lands_on_a_writable_page_and_is_refused_elsewhere() {
        crate::linux::signals::install();
        let base = pages() as u64;
        assert!(write_u64_fault_safe(base + 16, 0x1122_3344_5566_7788));
        assert_eq!(read_u64_fault_safe(base + 16), Some(0x1122_3344_5566_7788));
        assert!(!write_u64_fault_safe(base + PAGE as u64, 1), "read-only");
        assert_eq!(read_u64_fault_safe(base + PAGE as u64), Some(0), "nothing written");
        assert!(!write_u64_fault_safe(base + 2 * PAGE as u64, 1), "PROT_NONE");
        assert!(!write_u64_fault_safe(base + 4, 1), "unaligned is not a store of ours");
        assert!(!write_u64_fault_safe(8, 1), "page zero");
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(base as *mut _, 3 * PAGE) };
    }
}
