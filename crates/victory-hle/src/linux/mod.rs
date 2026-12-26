//! The host's own surface, for a host that is not Windows.
//!
//! A title imports three kinds of DLL, and on Windows two of them are the
//! host's: the API sets Windows and the console share (`api-ms-win-*`,
//! `KERNEL32`, `USER32`, `WS2_32`) are passed through to `System32`
//! (`crate::host::HostPolicy`), and the C runtime is the UCRT the title ships.
//! A Linux run has neither, so those calls have to be *implemented* rather
//! than forwarded — and that is this module.
//!
//! Every submodule ends with `module()`, the same `HleModule` the console's
//! own areas produce, so `crate::registry` serves these and `modules` alike:
//! there is one table and one lookup, and a DLL is answered by whichever of
//! the two implements it. What is deliberately *not* here is anything
//! console-specific (`xmem`, `d3d12_xs`, `xgameruntime`): those live in
//! `modules` and are the same on every host.
//!
//! The conventions are Windows': `extern "win64"` functions, answers as
//! `HRESULT`/`BOOL`/`u32`, last error in the TEB
//! (`victory_loader::linux::teb`), and the title's own path model
//! ([`crate::volumes`]) for anything that names a file.

pub mod audio_config;
mod audio_ctl;
mod audio_device;
mod audio_title_clock;
pub mod audio_mix;
pub mod audio_out;
pub mod combase;
pub mod media_foundation;
pub mod mmdevapi;
mod title_wait;
pub mod ucrt_convert;
pub mod ucrt_filesystem;
pub mod ucrt_heap;
pub mod ucrt_locale;
pub mod ucrt_math;
pub mod ucrt_runtime;
pub mod ucrt_scanf;
pub mod ucrt_startup;
pub mod ucrt_stdio;
pub mod ucrt_string;
pub mod ucrt_time;
pub mod ucrt_utility;
pub mod user32;
pub mod w32_base;
pub mod w32_com;
pub mod w32_env;
pub mod w32_file;
pub mod w32_localization;
pub mod w32_registry;
pub mod w32_synch;
pub mod w32_sysinfo;
pub mod w32_thread;
pub mod w32_threadpool;
pub mod wasapi;
mod wasapi_device;
pub mod wasapi_spatial;
pub mod winhttp;
mod winhttp_fake;
pub mod ws2_32;
pub mod xapu;
pub mod xaudio2;

// Written but not wired: `xaudio2` imports `audio_out`, `combase` and
// `mmdevapi`, which are not in this checkout, so declaring it here would be a
// build that does not build. They are the next piece.
