//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "win64"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `victory census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(windows)]
pub mod apu;
pub mod audio;
pub mod bink;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(windows)]
pub mod dstorage;
// The console's DirectStorage on a host that is not Windows: the factory, and
// a synchronous path for what a queue would do.
#[cfg(not(windows))]
#[path = "dstorage/portable.rs"]
pub mod dstorage;
#[cfg(windows)]
pub mod fidelityfx;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub mod net;
pub mod rpcrt4;
pub mod speech;
pub mod storage;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
// The console's allocator on a host that is not Windows: the same exports over
// `mmap`/`std::alloc`, and the same honesty about physical pages.
#[cfg(not(windows))]
#[path = "xmem/portable.rs"]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    #[cfg(windows)]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(windows)]
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    all.push(rpcrt4::module());
    #[cfg(windows)]
    all.push(xmem::module());
    #[cfg(windows)]
    all.push(xsystem::module());
    // The host's own surface, where the host is not Windows: the C runtime's
    // strings and time, `user32`, Winsock, XAudio2 and WinHTTP, all served by
    // `victory_hle::linux`. Without these a title on Linux binds only the
    // console-specific API and stops at its first `CreateFileW`.
    #[cfg(target_os = "linux")]
    {
        all.push(crate::linux::ucrt_startup::module());
        all.push(crate::linux::w32_base::module());
        all.push(crate::linux::w32_com::module());
        all.push(crate::linux::w32_env::module());
        all.push(crate::linux::w32_file::module());
        all.push(crate::linux::w32_localization::module());
        all.push(crate::linux::w32_threadpool::module());
        all.push(crate::linux::w32_synch::module());
        all.push(crate::linux::w32_registry::module());
        all.push(crate::linux::w32_sysinfo::module());
        all.push(crate::linux::w32_thread::module());
        all.push(crate::linux::audio_out::module());
        all.push(crate::linux::xaudio2::module());
        all.push(crate::linux::xapu::module());
        all.push(crate::linux::media_foundation::module());
        all.push(crate::linux::ucrt_convert::module());
        all.push(crate::linux::ucrt_filesystem::module());
        all.push(crate::linux::ucrt_heap::module());
        all.push(crate::linux::ucrt_locale::module());
        all.push(crate::linux::ucrt_math::module());
        all.push(crate::linux::ucrt_stdio::module());
        all.push(crate::linux::ucrt_string::module());
        all.push(crate::linux::ucrt_time::module());
        all.push(crate::linux::ucrt_utility::module());
        all.push(crate::linux::user32::module());
        all.push(crate::linux::ws2_32::module());
        all.push(crate::linux::winhttp::module());
        // The console's own allocator: a title allocates *everything* through
        // `xmem`, so a run without it cannot get past its first heap.
        all.push(xmem::module());
        // The console's DirectStorage factory: a title opens `xcrdapi.dll`
        // before it reads its first file.
        all.push(dstorage::module());
    }
    all
}

/// `VICTORY_ONLINE=fake`: the title sees a signed-in, connected machine whose
/// every answer is made here (tokens, own host name); nothing leaves it.
/// Unset or `off`: the offline machine.
pub fn online_fake() -> bool {
    static FAKE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAKE.get_or_init(|| std::env::var("VICTORY_ONLINE").is_ok_and(|v| v == "fake"))
}
