//! `VICTORY_SPIRV_OPT`: SPIRV-Tools' performance passes (`spirv-opt -O`) over
//! the giant compute modules before the driver sees them. **Off by default.**
//!
//! Why: NVIDIA's compile time grows faster than linearly with module size
//! (warm logs 2026-12-12, cold compiles not served by a driver cache, median per
//! size class under load: 256-512 KiB 1.6 s, 512 KiB-1 MiB 5.7 s, 1-2 MiB
//! 20-70 s), and every compute module over 1 MiB is one big `main`: the
//! `CS_RaytracingResolve_*` family (~200 materials, 1.2-1.7 MiB), cascade
//! shadows and the probe kernels. Their SPIR-V keeps every console register as a
//! `Function` variable (~820 of them), so ~40 % of `main` is `OpLoad`/`OpStore`/
//! `OpBitcast` traffic the driver has to promote itself. `-O` turns that into
//! SSA once, at translation time (the result is what the SPIR-V cache stores):
//! `ped_standard_lod_muv:CS_RaytracingResolve` 1,705,876 -> 1,269,360 bytes
//! (93.3k -> 63.8k instructions), `CS_ShadowRenderTiledCascadesPPPC` 1,177,848 ->
//! 736,704, ~3 s of CPU and ~0.6 GiB per giant. Whether the *driver* compiles
//! the result faster is what the next warm measures (A/B on the switch).
//!
//! Values:
//! * unset / `0`: off;
//! * `1`: compute modules of at least `VICTORY_SPIRV_OPT_MIN_KIB` (1024) KiB;
//! * `all`: every module of every stage (the CPU differentials use it).
//!
//! The passes keep `DontInline` helpers (the pointer guard's) out of line and
//! keep `NoContraction`; they do not reassociate floats. A module the optimizer
//! fails on, or whose output `spirv-val` refuses, is used unoptimized (counted
//! in [`stats`]). In process through SPIRV-Tools' C API (the library
//! `validate_ffi` opens); without it, the `spirv-opt` tool.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::HwStage;

/// `spv_target_env`: Vulkan 1.1 / 1.2 / 1.3 (as `validate_ffi`).
const ENV_VULKAN_1_1: i32 = 18;
const ENV_VULKAN_1_2: i32 = 23;
const ENV_VULKAN_1_3: i32 = 25;

static RUN: AtomicU64 = AtomicU64::new(0);
static KEPT_ORIGINAL: AtomicU64 = AtomicU64::new(0);
static BYTES_IN: AtomicU64 = AtomicU64::new(0);
static BYTES_OUT: AtomicU64 = AtomicU64::new(0);

/// (modules optimized, modules kept as emitted after a failure, bytes in, bytes out).
pub fn stats() -> (u64, u64, u64, u64) {
    let r = |a: &AtomicU64| a.load(Ordering::Relaxed);
    (r(&RUN), r(&KEPT_ORIGINAL), r(&BYTES_IN), r(&BYTES_OUT))
}

/// What `VICTORY_SPIRV_OPT` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Compute modules at least this many bytes.
    Giant(usize),
    All,
}

/// The mode for a value of `VICTORY_SPIRV_OPT` and `VICTORY_SPIRV_OPT_MIN_KIB`.
pub fn mode_of(value: Option<&str>, min_kib: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("all") => Mode::All,
        Some("1") => Mode::Giant(min_kib.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1024) << 10),
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    let v = std::env::var("VICTORY_SPIRV_OPT").ok();
    let k = std::env::var("VICTORY_SPIRV_OPT_MIN_KIB").ok();
    mode_of(v.as_deref(), k.as_deref())
}

/// Whether a module of `stage` and `bytes` is optimized under `mode`.
pub fn wanted(mode: Mode, stage: HwStage, bytes: usize) -> bool {
    match mode {
        Mode::Off => false,
        Mode::All => true,
        Mode::Giant(min) => stage == HwStage::Cs && bytes >= min,
    }
}

/// Optimizes `spirv` in place when this run's switch asks for it.
pub fn apply(stage: HwStage, spirv: &mut Vec<u8>) {
    if !wanted(mode(), stage, spirv.len()) {
        return;
    }
    let before = spirv.len();
    let out = optimize(spirv).filter(|o| crate::validate::validate(o).reason().is_none());
    match out {
        Some(o) => {
            RUN.fetch_add(1, Ordering::Relaxed);
            BYTES_IN.fetch_add(before as u64, Ordering::Relaxed);
            BYTES_OUT.fetch_add(o.len() as u64, Ordering::Relaxed);
            tracing::debug!(?stage, before, after = o.len(), "spirv-opt -O");
            *spirv = o;
        }
        None => {
            KEPT_ORIGINAL.fetch_add(1, Ordering::Relaxed);
            tracing::info!(?stage, before, "spirv-opt -O failed or its output did not validate: the module is used as emitted");
        }
    }
}

/// `spirv-opt -O` of a module, `None` when the optimizer is missing or fails.
pub fn optimize(spirv: &[u8]) -> Option<Vec<u8>> {
    if spirv.is_empty() || spirv.len() % 4 != 0 {
        return None;
    }
    match api() {
        Some(api) => in_process(api, spirv),
        None => subprocess(spirv),
    }
}

#[repr(C)]
struct SpvBinary {
    code: *mut u32,
    word_count: usize,
}

type Create = unsafe extern "C" fn(i32) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type Register = unsafe extern "C" fn(*mut c_void);
type OptionsCreate = unsafe extern "C" fn() -> *mut c_void;
type SetRunValidator = unsafe extern "C" fn(*mut c_void, bool);
type Run = unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut *mut SpvBinary, *const c_void) -> i32;
type BinaryDestroy = unsafe extern "C" fn(*mut SpvBinary);

struct Api {
    create: Create,
    destroy: Destroy,
    performance: Register,
    options_create: OptionsCreate,
    options_destroy: Destroy,
    set_run_validator: SetRunValidator,
    run: Run,
    binary_destroy: BinaryDestroy,
    _library: libloading::Library,
}

fn open(path: &std::path::Path) -> Option<Api> {
    // SAFETY: the symbols have the signatures of `libspirv.h` (SPIRV-Tools
    // 2020+); a missing one rejects the library.
    unsafe {
        let library = libloading::Library::new(path).ok()?;
        Some(Api {
            create: *library.get(b"spvOptimizerCreate\0").ok()?,
            destroy: *library.get(b"spvOptimizerDestroy\0").ok()?,
            performance: *library.get(b"spvOptimizerRegisterPerformancePasses\0").ok()?,
            options_create: *library.get(b"spvOptimizerOptionsCreate\0").ok()?,
            options_destroy: *library.get(b"spvOptimizerOptionsDestroy\0").ok()?,
            set_run_validator: *library.get(b"spvOptimizerOptionsSetRunValidator\0").ok()?,
            run: *library.get(b"spvOptimizerRun\0").ok()?,
            binary_destroy: *library.get(b"spvBinaryDestroy\0").ok()?,
            _library: library,
        })
    }
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        if std::env::var_os("VICTORY_SPIRV_INPROCESS").is_some_and(|v| v == "0") {
            return None;
        }
        crate::validate_ffi::candidates().iter().find_map(|path| open(path))
    })
    .as_ref()
}

fn env_of(spirv: &[u8]) -> i32 {
    match spirv.get(4..8).map(|b| u32::from_le_bytes(b.try_into().expect("four bytes"))) {
        Some(0x0001_0400..=0x0001_0500) => ENV_VULKAN_1_2,
        Some(0x0001_0600) => ENV_VULKAN_1_3,
        _ => ENV_VULKAN_1_1,
    }
}

fn in_process(api: &Api, spirv: &[u8]) -> Option<Vec<u8>> {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().expect("four bytes"))).collect();
    // SAFETY: one optimizer and one options object per call, destroyed here;
    // the input words outlive `run`; the output binary is copied, then destroyed.
    unsafe {
        let optimizer = (api.create)(env_of(spirv));
        if optimizer.is_null() {
            return None;
        }
        (api.performance)(optimizer);
        let options = (api.options_create)();
        // The caller validates the result itself (with the emitter's own target).
        (api.set_run_validator)(options, false);
        let mut binary: *mut SpvBinary = std::ptr::null_mut();
        let result = (api.run)(optimizer, words.as_ptr(), words.len(), &mut binary, options);
        let out = (result == 0 && !binary.is_null() && !(*binary).code.is_null()).then(|| {
            std::slice::from_raw_parts((*binary).code, (*binary).word_count).iter().flat_map(|w| w.to_le_bytes()).collect()
        });
        if !binary.is_null() {
            (api.binary_destroy)(binary);
        }
        (api.options_destroy)(options);
        (api.destroy)(optimizer);
        out
    }
}

fn subprocess(spirv: &[u8]) -> Option<Vec<u8>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("spirv-opt")
        .args(["-O", "--skip-validation", "-", "-o", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdin = child.stdin.take()?;
    let input = spirv.to_vec();
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let out = child.wait_with_output().ok()?;
    writer.join().ok()?.ok()?;
    (out.status.success() && !out.stdout.is_empty() && out.stdout.len() % 4 == 0).then_some(out.stdout)
}

#[cfg(test)]
#[path = "opt_tests.rs"]
mod tests;
