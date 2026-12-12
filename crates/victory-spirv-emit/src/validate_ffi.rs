//! SPIRV-Tools' validator called in-process, so a translation does not fork
//! and exec `spirv-val` (a few ms per module, several per shader on retries).
//!
//! The C API (`spirv-tools/libspirv.h`) is opened at run time with
//! `libloading`, not linked: a machine without `libSPIRV-Tools-shared`, or a
//! Windows build, gets `None` here and `validate` uses the subprocess instead.
//! The library is looked for at `VICTORY_SPIRV_TOOLS_LIB` (a full path), the
//! directory `build.rs` read from `pkg-config`, then the loader's own search
//! path. `VICTORY_SPIRV_INPROCESS=0` turns it off.
//!
//! A context is not shared for mutation across threads, and translation runs
//! on many, so each thread owns its contexts (one per target environment) and
//! one default `ValidatorOptions`, which is what `spirv-val` passes without
//! flags. Nothing here can be poisoned: a thread-local needs no lock.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

use crate::validate::Validity;

/// `spv_target_env` values of the three Vulkan environments in use.
const ENV_VULKAN_1_1: i32 = 18;
const ENV_VULKAN_1_2: i32 = 23;
const ENV_VULKAN_1_3: i32 = 25;

#[repr(C)]
struct Binary {
    code: *const u32,
    word_count: usize,
}

#[repr(C)]
#[allow(dead_code)] // only `index` is read; the layout must be whole
struct Position {
    line: usize,
    column: usize,
    index: usize,
}

#[repr(C)]
#[allow(dead_code)]
struct Diagnostic {
    position: Position,
    error: *const c_char,
    is_text_source: bool,
}

type ContextCreate = unsafe extern "C" fn(i32) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type OptionsCreate = unsafe extern "C" fn() -> *mut c_void;
type ValidateWithOptions =
    unsafe extern "C" fn(*const c_void, *const c_void, *const Binary, *mut *mut Diagnostic) -> i32;
type DiagnosticDestroy = unsafe extern "C" fn(*mut Diagnostic);

/// The entry points, copied out of the library, which stays loaded for good.
struct Api {
    context_create: ContextCreate,
    context_destroy: Destroy,
    options_create: OptionsCreate,
    options_destroy: Destroy,
    validate: ValidateWithOptions,
    diagnostic_destroy: DiagnosticDestroy,
    _library: libloading::Library,
}

pub(crate) fn candidates() -> Vec<std::path::PathBuf> {
    let mut paths = Vec::new();
    if let Some(path) = std::env::var_os("VICTORY_SPIRV_TOOLS_LIB") {
        paths.push(path.into());
    }
    let name = if cfg!(windows) {
        "SPIRV-Tools-shared.dll"
    } else if cfg!(target_os = "macos") {
        "libSPIRV-Tools-shared.dylib"
    } else {
        "libSPIRV-Tools-shared.so"
    };
    if let Some(dir) = option_env!("VICTORY_SPIRV_TOOLS_LIBDIR") {
        paths.push(std::path::Path::new(dir).join(name));
    }
    paths.push(name.into());
    paths
}

fn open(path: &std::path::Path) -> Option<Api> {
    // SAFETY: opening SPIRV-Tools runs its trivial initialisers; the symbols
    // below have the signatures of `libspirv.h`, and a missing one rejects
    // this library.
    unsafe {
        let library = libloading::Library::new(path).ok()?;
        Some(Api {
            context_create: *library.get(b"spvContextCreate\0").ok()?,
            context_destroy: *library.get(b"spvContextDestroy\0").ok()?,
            options_create: *library.get(b"spvValidatorOptionsCreate\0").ok()?,
            options_destroy: *library.get(b"spvValidatorOptionsDestroy\0").ok()?,
            validate: *library.get(b"spvValidateWithOptions\0").ok()?,
            diagnostic_destroy: *library.get(b"spvDiagnosticDestroy\0").ok()?,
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
        candidates().iter().find_map(|path| open(path))
    })
    .as_ref()
}

/// One thread's contexts (Vulkan 1.1 / 1.2 / 1.3) and validator options.
struct Local {
    api: &'static Api,
    contexts: [*mut c_void; 3],
    options: *mut c_void,
}

impl Local {
    fn new(api: &'static Api) -> Option<Self> {
        // SAFETY: plain constructors; null means the library is out of memory.
        let (options, contexts) = unsafe {
            (
                (api.options_create)(),
                [ENV_VULKAN_1_1, ENV_VULKAN_1_2, ENV_VULKAN_1_3].map(|e| (api.context_create)(e)),
            )
        };
        let ok = !options.is_null() && contexts.iter().all(|c| !c.is_null());
        // A partial set is dropped (and destroyed) here.
        let local = Local { api, contexts, options };
        ok.then_some(local)
    }
}

impl Drop for Local {
    fn drop(&mut self) {
        // SAFETY: each handle came from its constructor and is destroyed once
        // (the destroy functions accept null).
        unsafe {
            for c in self.contexts {
                (self.api.context_destroy)(c);
            }
            (self.api.options_destroy)(self.options);
        }
    }
}

thread_local! {
    static LOCAL: RefCell<Option<Local>> = const { RefCell::new(None) };
}

/// Validates `spirv` in this process, as `spirv-val --target-env <target>`
/// would. `None` when the library is not available here.
pub(crate) fn validate(spirv: &[u8], version: u32) -> Option<Validity> {
    let api = api()?;
    if spirv.is_empty() || spirv.len() % 4 != 0 {
        return Some(Validity::Invalid(
            "error: 0: SPIR-V binary's size is not a multiple of four bytes".into(),
        ));
    }
    // The words need 4-byte alignment, which a byte slice does not promise.
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().expect("four bytes")))
        .collect();
    let slot = match version {
        0x0001_0400..=0x0001_0500 => 1,
        0x0001_0600 => 2,
        _ => 0,
    };
    LOCAL.with(|local| {
        let mut local = local.borrow_mut();
        if local.is_none() {
            *local = Local::new(api);
        }
        let local = local.as_ref()?;
        let binary = Binary { code: words.as_ptr(), word_count: words.len() };
        let mut diagnostic: *mut Diagnostic = std::ptr::null_mut();
        // SAFETY: `binary` and the words outlive the call; the handles are
        // this thread's own; the diagnostic is read and destroyed here.
        let result = unsafe {
            (api.validate)(local.contexts[slot], local.options, &binary, &mut diagnostic)
        };
        if result == 0 {
            if !diagnostic.is_null() {
                // SAFETY: made by the library.
                unsafe { (api.diagnostic_destroy)(diagnostic) };
            }
            return Some(Validity::Valid);
        }
        let text = if diagnostic.is_null() {
            format!("error: validation failed ({result})")
        } else {
            // SAFETY: a live diagnostic with a NUL-terminated message.
            unsafe {
                let d = &*diagnostic;
                let message = if d.error.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(d.error).to_string_lossy().into_owned()
                };
                let text = format!("error: {}: {message}", d.position.index);
                (api.diagnostic_destroy)(diagnostic);
                text
            }
        };
        Some(Validity::Invalid(text))
    })
}

/// Whether the library is present (tests that compare the two paths skip
/// when it is not).
pub fn available() -> bool {
    api().is_some()
}
