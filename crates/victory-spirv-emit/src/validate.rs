//! Checking a module with `spirv-val`, the Khronos validator.
//!
//! SPIR-V's validator is `spirv-val`, the tool SPIRV-Tools installs, and
//! Vulkan's own rules are the ones it checks. A module we emit is only known to be a
//! module because something outside this repository says so, so the batch
//! (`victory translate --spirv --validate`) and the tests run it.
//!
//! The module is checked in-process through SPIRV-Tools' C API when its
//! shared library loads (`validate_ffi.rs`); without it the tool runs as a
//! subprocess ([`validate_subprocess`]), found at `VICTORY_SPIRV_VAL` if set, else on `PATH`. A
//! machine without it validates nothing rather than failing: the modules are
//! still emitted, and `Victory` logs once that it could not check them.

use std::io::Write;
use std::process::{Command, Stdio};

/// What the validator found in a module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Validity {
    Valid,
    /// The validator's own message, one line per finding.
    Invalid(String),
    /// No `spirv-val` on this machine, so nothing was checked.
    Unavailable,
}

impl Validity {
    /// The finding, if the module is invalid.
    pub fn reason(&self) -> Option<&str> {
        match self {
            Validity::Invalid(why) => Some(why),
            _ => None,
        }
    }
}


/// The SPIR-V version in the module's header (what picks the target env).
fn version_of(spirv: &[u8]) -> u32 {
    spirv
        .get(4..8)
        .map(|b| u32::from_le_bytes(b.try_into().expect("four version bytes")))
        .unwrap_or(victory_spirv::VERSION)
}

/// Validates `spirv` as Vulkan 1.1 / 1.2 / 1.3 takes it, by its version.
///
/// In-process through SPIRV-Tools' C API when the library loads
/// (`validate_ffi`); otherwise by the `spirv-val` subprocess
/// ([`validate_subprocess`]). Both give the same verdict.
pub fn validate(spirv: &[u8]) -> Validity {
    let verdict = crate::validate_ffi::validate(spirv, version_of(spirv))
        .unwrap_or_else(|| validate_subprocess(spirv));
    if let Validity::Invalid(text) = &verdict {
        dump_invalid(spirv, text);
    }
    verdict
}

/// `VICTORY_SPIRV_DUMP=<dir>`: keeps every invalid module and its finding.
fn dump_invalid(spirv: &[u8], text: &str) {
    let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") else {
        return;
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::path::Path::new(&dir);
    let _ = std::fs::write(dir.join(format!("invalid-{n:05}.spv")), spirv);
    if n < 400 {
        let _ = std::fs::write(dir.join(format!("invalid-{n:05}.txt")), text);
    }
}

/// Test hook: the in-process verdict must match the subprocess's (valid or
/// invalid; the texts differ in layout). Skips when the library is absent.
#[cfg(test)]
pub(crate) fn assert_paths_agree(spirv: &[u8], subprocess: &Validity) {
    let Some(inprocess) = crate::validate_ffi::validate(spirv, version_of(spirv)) else {
        return;
    };
    assert_eq!(
        inprocess.reason().is_some(),
        subprocess.reason().is_some(),
        "in-process {inprocess:?} vs subprocess {subprocess:?}"
    );
}

#[cfg(test)]
#[path = "validate_tests.rs"]
mod tests;

/// Runs `spirv-val` over `spirv` as a separate process.
///
/// The module is written to the tool's standard input, so nothing is left
/// on disk and a read-only cache directory still validates.
pub fn validate_subprocess(spirv: &[u8]) -> Validity {
    let tool = std::env::var_os("VICTORY_SPIRV_VAL").unwrap_or_else(|| "spirv-val".into());
    let target = match version_of(spirv) {
        0x0001_0400..=0x0001_0500 => "vulkan1.2",
        0x0001_0600 => "vulkan1.3",
        _ => "vulkan1.1",
    };
    let child = Command::new(&tool)
        .arg("--target-env")
        .arg(target)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        // Not installed: an answer, not a failure.
        Err(_) => return Validity::Unavailable,
    };
    // A module can be over a megabyte, more than a pipe holds, so the write
    // goes on its own thread while this one collects the answer.
    let stdin = child.stdin.take();
    let bytes = spirv.to_vec();
    let writer = std::thread::spawn(move || {
        if let Some(mut stdin) = stdin {
            let _ = stdin.write_all(&bytes);
        }
    });
    let out = child.wait_with_output();
    let _ = writer.join();
    match out {
        Ok(out) if out.status.success() => Validity::Valid,
        Ok(out) => {
            let mut text = String::from_utf8_lossy(&out.stderr).into_owned();
            if text.trim().is_empty() {
                text = String::from_utf8_lossy(&out.stdout).into_owned();
            }
            Validity::Invalid(text.trim().to_owned())
        }
        Err(_) => Validity::Unavailable,
    }
}
