//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`], then
//! the host if [`HostPolicy`] allows that DLL, then `Missing`.
//!
//! # Why the whole crate is `cfg(windows)`
//!
//! An implementation of the *console's* API is not an implementation of the
//! host's: every one of these modules ends in a `windows-sys` call, because the
//! console's API is the Windows one with console behaviour where the two
//! differ. On Linux the same surface is built from `victory-linux` — its
//! region table, its fault dispatch, its mapping — and that crate is where a
//! non-Windows host's platform lives.
//!
//! What is portable stays portable and does not depend on this crate: the
//! shader path (`victory-shaders`, `victory-shader`, `victory-spirv`), the
//! graphics API (`victory-vulkan`), the image (`victory-pe`), the containers
//! (`victory-formats`), and the pre-compiler's CLI (`xtask`). A title's shaders
//! are translated to SPIR-V and drawn through Vulkan on both hosts, so the
//! graphics stack is never behind this gate.

// Hundreds of `pub unsafe extern "win64" fn` ABI export shims implement the
// guest's imported Win32/Xbox C APIs directly; their safety contract is the
// console ABI itself, not repeated `# Safety` boilerplate on every stub.
#![allow(clippy::missing_safety_doc)]

mod host;
mod roles;
#[cfg(windows)]
mod image_watch;
pub use victory_gpu::frames_begun;

/// The host's own implementations of the Windows and C-runtime surface a
/// title imports, for a host that is not Windows: `ucrtbase`'s strings, time
/// and utility, `user32`'s window and message queue, Winsock over Linux
/// sockets, XAudio2, WinHTTP. Registered exactly like `modules`, and only
/// compiled where it applies.
#[cfg(target_os = "linux")]
pub mod linux;
pub mod modules;
mod registry;
pub mod runtime;
/// The console's path model: virtual drives over host folders. Portable, so
/// a `files` layer of either host rewrites title paths the same way, and
/// testable with no host file API at all.
pub mod volumes;

pub use host::HostPolicy;
pub use registry::{HleExport, HleModule, registry};
pub use victory_gpu::console;
/// The title's acceleration-structure builder, watched for sizes answered at
/// its call (`VICTORY_BVH_SIZE_ANSWER`).
#[cfg(any(windows, target_arch = "x86_64"))]
pub use victory_gpu::dxr;
/// DLSS and frame generation (`VICTORY_DLSS`, `VICTORY_FRAMEGEN`).
///
/// Loaded only on Windows, but *named* everywhere: the app's 1440p patch
/// writes a title's renderer from the mode table, which needs no library.
pub use victory_gpu::streamline;

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            // A fault address can only be named if the resolutions are known:
            // "the title asserted after some call" is not actionable, and
            // `addr2line` has nothing to say about an import stub. This is
            // binding time, so it costs one write per import, once.
            if std::env::var_os("VICTORY_IMPORTS").is_some() {
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open("target/imports.txt")
                    .ok();
                if let Some(f) = file.as_mut() {
                    let _ = writeln!(f, "{address:#x} {dll}!{symbol}");
                }
            }
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

// The registry is code-only, so the "Missing" outcome can be checked on any
// host; host pass-through itself needs Windows.
#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    #[test]
    fn console_api_resolves_to_hle() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("XGameRuntime.dll", &name("XGameRuntimeInitialize")),
            Some(Provenance::Hle)
        );
    }

    /// A function nobody implements is reported missing, which is what
    /// `--strict` counts. (`Sleep` is implemented on Linux by
    /// `linux::w32_base` and `WaitForSingleObject` by `linux::w32_synch`, so
    /// the name has to be one no module serves.)
    #[test]
    fn strict_policy_reports_missing() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-1-0.dll", &name("NoSuchFunctionW")),
            None
        );
    }

    /// On a host with no `System32`, the base API sets are *ours*: `Sleep`,
    /// the clock and a critical section are the Linux layer's, not a
    /// pass-through.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_base_api_sets_are_ours_on_linux() {
        let r = HleResolver::new(HostPolicy::none());
        for (dll, symbol) in [
            ("api-ms-win-core-synch-l1-1-0.dll", "Sleep"),
            (
                "api-ms-win-core-sysinfo-l1-1-0.dll",
                "GetSystemTimeAsFileTime",
            ),
            (
                "api-ms-win-core-profile-l1-1-0.dll",
                "QueryPerformanceCounter",
            ),
            (
                "api-ms-win-core-processthreads-l1-1-0.dll",
                "GetCurrentThreadId",
            ),
            ("KERNEL32.dll", "InitializeCriticalSectionEx"),
        ] {
            assert_eq!(
                r.classify(dll, &name(symbol)),
                Some(Provenance::Hle),
                "{dll}!{symbol}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn shared_api_sets_pass_through_to_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-2-0.dll", &name("WaitForSingleObject")),
            Some(Provenance::Host)
        );
        // `Sleep` is ours on Windows: a precise wait (`modules::sleep`).
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-2-0.dll", &name("Sleep")),
            Some(Provenance::Hle)
        );
        // Console-only DLLs never pass through.
        assert_eq!(
            r.classify("xmem.dll", &name("XMemSetAllocationHooks")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn overrides_win_over_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify(
                "api-ms-win-core-libraryloader-l1-2-0.dll",
                &name("GetModuleHandleW")
            ),
            Some(Provenance::Hle)
        );
    }

    // #510: the RPC runtime's GUID calls are ours, so the DLL itself stays
    // outside the host policy (its own `ws2_32` imports would be a network
    // path `modules::net` never sees).
    #[test]
    fn the_rpc_runtime_is_implemented_here() {
        let r = HleResolver::new(HostPolicy::none());
        for call in [
            "UuidCreate",
            "UuidCreateSequential",
            "UuidFromStringA",
            "UuidFromStringW",
            "UuidToStringA",
            "UuidToStringW",
            "RpcStringFreeA",
            "RpcStringFreeW",
        ] {
            assert_eq!(
                r.classify("rpcrt4.dll", &name(call)),
                Some(Provenance::Hle),
                "{call}"
            );
        }
        // A call we do not implement is not passed to the host either.
        assert_eq!(r.classify("rpcrt4.dll", &name("RpcServerRegisterIf")), None);
    }
}
