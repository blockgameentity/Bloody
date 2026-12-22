//! No recording hook reads the environment once warm. `getenv` takes std's env lock (an atomic
//! read-modify-write on a line every thread shares) and scans the whole environment, so one uncached
//! `std::env::var` on a per-call path costs more than the call's own work and no profile names it.
//! The test binary defines `getenv` itself, which wins over libc's for every caller linked into it,
//! and records the names this thread asks for while the hooks run.

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::object::This;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ASKED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// # Safety
/// As libc's: `name` is a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn getenv(name: *const c_char) -> *mut c_char {
    static REAL: AtomicUsize = AtomicUsize::new(0);
    let mut real = REAL.load(Ordering::Relaxed);
    if real == 0 {
        // SAFETY: a lookup of the next definition of a libc symbol.
        real = unsafe { libc::dlsym(libc::RTLD_NEXT, c"getenv".as_ptr()) } as usize;
        REAL.store(real, Ordering::Relaxed);
    }
    if ARMED.try_with(|a| a.replace(false)).unwrap_or(false) {
        // SAFETY: the caller's string.
        let asked = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        let _ = ASKED.try_with(|v| v.borrow_mut().push(asked));
        ARMED.set(true);
    }
    // SAFETY: the symbol is libc's `getenv`, of this signature.
    let real: unsafe extern "C" fn(*const c_char) -> *mut c_char = unsafe { std::mem::transmute(real) };
    // SAFETY: passed through.
    unsafe { real(name) }
}

/// The names `f` asks the environment for on this thread.
fn asked_by(f: impl FnOnce()) -> Vec<String> {
    ASKED.with(|v| v.borrow_mut().clear());
    ARMED.set(true);
    f();
    ARMED.set(false);
    ASKED.with(|v| std::mem::take(&mut *v.borrow_mut()))
}

/// Names another branch already caches (`t3/defer-command-list-work`, `mesh_probe::loop_limit_count`).
const ELSEWHERE: &[&str] = &["VICTORY_LOOP_LIMIT_COUNT"];

#[test]
fn a_warm_recording_hook_reads_no_environment() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let list = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
    let this: This = list.cast_const().cast();
    let compute = crate::pipeline::tests_compute_pipeline(&[0xe1; 64]);
    let graphics = [
        crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], 0xe2),
        crate::pipeline::tests_graphics_pipeline(&["mesh", "pixel"], 0xe3),
    ];
    crate::pipeline::draw_state::edit(this, |d| d.formats = Some(std::sync::Arc::new((vec![97], Some(126)))));
    let _ready = crate::pipeline::vulkan::TestReady::new();
    use crate::list::state;
    let constants = [1u32, 2, 3, 4];
    let hooks = || {
        for p in graphics {
            crate::list::set_pipeline(this, p);
        }
        state::topology(this, 5);
        state::topology(this, 4);
        state::blend_factor(this, &[0.5; 4]);
        state::blend_factor(this, std::ptr::null());
        state::graphics_constants(this, 0, 4, constants.as_ptr(), 0);
        state::root_cbv(this, 1, 0);
        state::root_uav(this, 2, 0);
        crate::list::set_pipeline(this, compute);
        state::compute_constants(this, 0, 4, constants.as_ptr(), 0);
        state::root_uav_c(this, 2, 0);
        state::dispatch(this, 1, 1, 1);
        state::dispatch_mesh(this, 1, 1, 1);
        if let Some(mut l) = crate::list::vulkan(this) {
            l.reset();
        }
    };
    hooks();
    hooks();
    let mut names = asked_by(&hooks);
    names.sort();
    names.dedup();
    names.retain(|n| !ELSEWHERE.contains(&n.as_str()));
    // SAFETY: made by `Box::into_raw` above and used by this thread only.
    drop(unsafe { Box::from_raw(list) });
    assert!(names.is_empty(), "read on a recording path: {names:?}");
}
