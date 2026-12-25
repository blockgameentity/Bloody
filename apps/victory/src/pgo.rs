//! The profile writer of an instrumented build (`cargo xtask build-pgo --stage generate` sets `--cfg victory_pgo`).
//!
//! LLVM's runtime writes the counters when a process exits; the soak ends a load with a signal, so nothing would be
//! written. A thread writes the file every [`EVERY`] instead (each write replaces the last one of this process, at the
//! name `LLVM_PROFILE_FILE` gives, or the build's own directory).

use std::time::Duration;

const EVERY: Duration = Duration::from_secs(20);

unsafe extern "C" {
    fn __llvm_profile_write_file() -> i32;
}

pub(crate) fn start() {
    let _ = std::thread::Builder::new().name("pgo-write".into()).spawn(|| {
        loop {
            std::thread::sleep(EVERY);
            // SAFETY: the profile runtime is linked into every `-Cprofile-generate` build; the call takes no argument.
            let rc = unsafe { __llvm_profile_write_file() };
            tracing::info!(rc, "pgo: the profile was written");
        }
    });
}
