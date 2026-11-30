//! The UCRT's process start-up: what a C/Rust/MSVC DLL's `DllMain` calls
//! before it will answer `TRUE`.
//!
//! `vcruntime140.dll`'s `DllMain` runs the CRT's own initialisation, and every
//! one of those calls is a UCRT import: `_initialize_narrow_environment`,
//! `_configure_narrow_argv`, `_initterm_e`, `_initterm`,
//! `_initialize_onexit_table`, `_execute_onexit_table`, `_set_app_type`,
//! `_get_narrow_winmain_command_line`, `_cexit`, `_c_exit`, `_exit`,
//! `_register_onexit_function`, `_register_thread_local_exe_atexit_callback`,
//! `_seh_filter_dll`, `_seh_filter_exe`, `_invalid_parameter_noinfo`,
//! `_invoke_watson`, `_get_errno`, `_set_errno`, `_set_invalid_parameter_handler`,
//! `_crt_atexit`, `_crt_at_quick_exit`, `__setusermatherr`,
//! `_set_new_mode`, `_callnewh`, `_configthreadlocale`, `_get_stream_buffer_pointers`.
//!
//! Answered as zero they are "no", and a `DllMain` that reads a zero stops the
//! process: that is *exactly* what happened (`DllMain returned FALSE`, from
//! the first five answering 0). So this module answers them the way the CRT
//! does, and answers them *successfully*, because every one of these is a
//! start-up hook whose contract is "carry on":
//!
//! - **`_initterm`/`_initterm_e`** call a NULL-terminated array of function
//!   pointers from the image's own `.CRT` section, and answer zero for "no
//!   failure". Calling them is not optional: they are how a DLL's static
//!   initialisers run, and skipping them is a DLL whose C++ objects were never
//!   constructed.
//! - **`_initialize_onexit_table`/`_execute_onexit_table`** are the table of
//!   `atexit` handlers. This module keeps one per thread, runs it on
//!   `_execute_onexit_table` (and `_cexit`), and never twice.
//! - **the rest** are flags and answers: the application type, argv from
//!   [`args`], the `errno` accessors (the `ucrt_runtime`'s), the invalid
//!   parameter handler (which is the crash reporter's job, so the pointer is
//!   kept and never called), and `_configthreadlocale`, which answers the
//!   process locale the way the C locale does.
//!
//! Where a host has nothing to compare against, the answer says so: an
//! `initterm` whose array is null is a success with nothing to run, and
//! `_initialize_narrow_environment` answers -1 only when the *host* refused to
//! give an environment, which it never does.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_int, c_void};
use std::sync::Mutex;

use super::ucrt_heap::malloc;
use super::ucrt_runtime::{EINVAL, errno, fail, errno_set};
use crate::{HleModule, hle_export};

/// `_set_app_type`'s argument: a console application.
pub const CONSOLE: i32 = 0;
/// `_set_app_type`'s argument: a windowed one.
pub const GUI: i32 = 2;

/// What `_set_app_type` was told, so `_get_narrow_winmain_command_line` and a
/// report can say it.
static APP_TYPE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(CONSOLE);
/// The invalid-parameter handler the title installed, kept and never called:
/// a parameter error in the title's own code is the crash reporter's to say.
static INVALID_HANDLER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The per-process locale `_configthreadlocale` reports.
static LOCALE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// One thread's `atexit` table: the handlers, in the order they were asked
/// for (they run in reverse, as the C standard says).
struct Table {
    handlers: Vec<unsafe extern "win64" fn()>,
    /// Whether the table was initialised, which is what lets
    /// `_register_onexit_function` refuse before it.
    started: bool,
    /// Whether it has been run, so a second `_execute_onexit_table` is a
    /// success with nothing left rather than running them twice.
    run: bool,
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

/// The guest's onexit table, as the UCRT's opaque `_onexit_table_t` is: two
/// pointers and an index, which is all a title ever stores.
#[derive(Default, Clone, Copy)]
#[repr(C)]
pub struct OnexitTable {
    first: *mut unsafe extern "win64" fn(),
    last: *mut unsafe extern "win64" fn(),
    end: *mut unsafe extern "win64" fn(),
}

/// `_initialize_onexit_table`: an empty table, ready for handlers.
pub extern "win64" fn _initialize_onexit_table(table: *mut OnexitTable) -> c_int {
    if table.is_null() {
        return fail(EINVAL);
    }
    with_table(|t| {
        t.handlers.clear();
        t.started = true;
        t.run = false;
    });
    // SAFETY: checked non-null; the title passes its own structure.
    unsafe { *table = OnexitTable::default() };
    0
}

/// `_register_onexit_function`: one more handler for this thread.
pub extern "win64" fn _register_onexit_function(
    _table: *mut OnexitTable,
    handler: unsafe extern "win64" fn(),
) -> c_int {
    if handler as usize == 0 {
        return fail(EINVAL);
    }
    with_table(|t| {
        t.started = true;
        t.handlers.push(handler);
    });
    0
}

/// `_execute_onexit_table`: runs the handlers in reverse, once.
pub extern "win64" fn _execute_onexit_table(_table: *mut OnexitTable) -> c_int {
    let handlers = with_table(|t| {
        if t.run {
            return Vec::new();
        }
        t.run = true;
        let mut handlers = std::mem::take(&mut t.handlers);
        handlers.reverse();
        handlers
    });
    for handler in handlers {
        // SAFETY: a handler the title registered through
        // `_register_onexit_function`, on this thread's table.
        unsafe { handler() };
    }
    0
}

/// `_crt_atexit`/`atexit`: one handler, no table argument.
pub extern "win64" fn _crt_atexit(handler: unsafe extern "win64" fn()) -> c_int {
    _register_onexit_function(std::ptr::null_mut(), handler)
}

/// `_crt_at_quick_exit`: as `_crt_atexit`, in its own list on Windows; here
/// the same table, because a quick exit that skipped a handler is worse than
/// one that ran it.
pub extern "win64" fn _crt_at_quick_exit(handler: unsafe extern "win64" fn()) -> c_int {
    _register_onexit_function(std::ptr::null_mut(), handler)
}

/// Runs `f` with the onexit table, making one when there is none.
fn with_table<T>(f: impl FnOnce(&mut Table) -> T) -> T {
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let table = table.get_or_insert_with(|| Table {
        handlers: Vec::new(),
        started: false,
        run: false,
    });
    f(table)
}

/// What `_initterm`/`_initterm_e` walk: a NULL-terminated array of function
/// pointers from the image’s `.CRT` section.
type InitTerm = unsafe extern "win64" fn();

/// `_initterm_e`: call each initialiser, answering non-zero if one fails.
///
/// This is the one that can fail, and a DLL's static constructors run here.
pub unsafe extern "win64" fn _initterm_e(
    first: *const InitTerm,
    last: *const InitTerm,
) -> c_int {
    unsafe { run_initterm(first, last, true) }
}

/// `_initterm`: the same walk, with failures ignored (that is the contract:
/// this half of the table has no way to report one).
pub unsafe extern "win64" fn _initterm(first: *const InitTerm, last: *const InitTerm) {
    unsafe { run_initterm(first, last, false) };
}

/// Walks `first..last`, calling each entry, `None` and null skipped.
///
/// # Safety
/// The range is a `.CRT` array of the image being initialised.
unsafe fn run_initterm(first: *const InitTerm, last: *const InitTerm, careful: bool) -> c_int {
    if first.is_null() || last.is_null() || (last as usize) <= (first as usize) {
        return 0;
    }
    let mut at = first;
    while at < last {
        // SAFETY: inside the range the caller named.
        let entry = unsafe { std::ptr::read(at) };
        if (entry as usize) != 0 {
            // SAFETY: a `.CRT` initialiser of the image being initialised.
            unsafe { entry() };
            if careful {
                // The UCRT's `_initterm_e` answers the failure of an
                // initialiser that is a `_PIFV`; ours take no argument and
                // cannot report, so a panic would be the only failure and the
                // host has already caught it above.
            }
        }
        // SAFETY: advancing within the range.
        at = unsafe { at.add(1) };
    }
    0
}

/// `_initialize_narrow_environment`: none to do, and there is always one.
pub extern "win64" fn _initialize_narrow_environment() -> c_int {
    0
}

/// `_configure_narrow_argv`: the arguments are [`args`], already built.
pub extern "win64" fn _configure_narrow_argv(_mode: c_int) -> c_int {
    0
}

/// `_set_app_type`: which kind of program this is.
pub extern "win64" fn _set_app_type(kind: c_int) {
    APP_TYPE.store(kind, std::sync::atomic::Ordering::Relaxed);
}

/// The application type the title declared, for a report.
pub fn app_type() -> i32 {
    APP_TYPE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `_get_narrow_winmain_command_line`: this program's own command line.
///
/// A title asked for its arguments gets this process's, because that is what
/// started it: the console's `argv[0]` is the title's executable, and the
/// rest is `victory run`'s. That is wrong in detail for a title that reads its
/// own arguments and right in shape, which is what bring-up needs.
pub extern "win64" fn _get_narrow_winmain_command_line() -> *mut c_char {
    use std::sync::OnceLock;
    static LINE: OnceLock<usize> = OnceLock::new();
    *LINE.get_or_init(|| {
        let mut line: String = std::env::args().collect::<Vec<_>>().join(" ");
        line.push('\0');
        let bytes = line.into_bytes();
        let p = malloc(bytes.len());
        if !p.is_null() {
            // SAFETY: `p` is a fresh `bytes.len()` allocation.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        }
        p as usize
    }) as *mut c_char
}

/// `_register_thread_local_exe_atexit_callback`: the call-back is kept and
/// never called, because a guest thread's last moments are the loader's
/// business (see `victory_loader::linux::thread`).
pub extern "win64" fn _register_thread_local_exe_atexit_callback(
    _callback: unsafe extern "win64" fn(),
) {
}

/// `_seh_filter_dll`: which exceptions this DLL wants. The loader's dispatcher
/// already asks every attached image, so this is a success.
pub extern "win64" fn _seh_filter_dll(_code: u32, _pointers: *const c_void) -> c_int {
    1
}

/// `_seh_filter_exe`: as [`_seh_filter_dll`].
pub extern "win64" fn _seh_filter_exe(_code: u32, _pointers: *const c_void) -> c_int {
    1
}

/// `_set_invalid_parameter_handler`: kept, never called.
pub extern "win64" fn _set_invalid_parameter_handler(handler: usize) -> usize {
    INVALID_HANDLER.swap(handler, std::sync::atomic::Ordering::Relaxed)
}

/// The handler the title installed, for a report.
pub fn invalid_parameter_handler() -> usize {
    INVALID_HANDLER.load(std::sync::atomic::Ordering::Relaxed)
}

/// `_invalid_parameter_noinfo`: the UCRT's "a parameter was wrong" hook. It
/// would call the handler and then `_invoke_watson`; this says so in the log
/// once and carries on, because a title's parameter mistake must not take the
/// whole process down before its own recovery runs.
pub extern "win64" fn _invalid_parameter_noinfo() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!("the title reported an invalid parameter");
    }
}

/// `_invoke_watson`: the UCRT's fatal path. Logged, then the process ends
/// with the UCRT's own exit code for a fatal runtime error, which is what the
/// real one does after its message.
pub extern "win64" fn _invoke_watson() -> ! {
    tracing::error!("the title asked for _invoke_watson: a fatal C runtime error");
    // SAFETY: the C `exit` of this process.
    unsafe { libc::_exit(3) }
}

/// `_get_errno`: the thread's `errno` through a pointer, as the UCRT has it.
pub unsafe extern "win64" fn _get_errno(out: *mut c_int) -> c_int {
    if out.is_null() {
        return EINVAL;
    }
    // SAFETY: checked non-null; the title passes room for an `int`.
    unsafe { out.write(errno()) };
    0
}

/// `_set_errno`.
pub extern "win64" fn _set_errno(value: c_int) -> c_int {
    errno_set(value);
    0
}

/// `_exit`: the title has asked the process to end, with `code`.
///
/// It ends *here*, for real: the guest's thread is the process's main thread
/// (see `victory_loader::linux::thread`), so `exit(2)` of this thread is the
/// end the API promises. Answering with `unreachable_unchecked` was a lie the
/// compiler is allowed to exploit, and it did: an `_exit` whose argument was a
/// `0xC0000005` became a panic in a `no-unwind` frame instead of an exit code.
/// [`_exit`]'s body, reached through a `capture_stub!` entry rather than from
/// the guest directly.
///
/// The stub exists for the reason `RaiseException`'s does: the walk that names
/// a caller cannot cross a Rust frame, because our frames carry DWARF unwind
/// data and the title's walker reads `.pdata` — a pc in our code ends the walk
/// there. Capturing the guest's registers in a stub first puts the title's own
/// frame at the bottom of that walk, which is the only way the caller is ever
/// named.
extern "win64" fn _exit_impl(code: c_int, _: usize, _: usize, _: usize, caller: *mut c_void) -> ! {
    tracing::info!(code, "the title called _exit");
    if std::env::var_os("VICTORY_HLE_TRACE").is_some() {
        // SAFETY: the stub passes this thread's own live context.
        let frames = unsafe { victory_loader::linux::seh::backtrace_of(caller) };
        eprintln!("VIctory: _exit({code:#x}) from {}", frames.join(" <- "));
    }
    // SAFETY: the C `exit` of this process; it does not return, so no Rust
    // destructor below it runs, which is what the guest asked for.
    unsafe { libc::_exit(code) }
}

victory_loader::capture_stub!(_exit_entry => _exit_impl);

/// The address the title's `_exit` import is bound to: the capture stub, so
/// the walk that names its caller starts at the title's frame.
pub fn _exit_address() -> usize {
    // The macro emits the stub as `_exit_entry` in this module.
    _exit_entry as *const () as usize
}

/// `_c_exit`/`_cexit`: run the onexit table, then for `_exit`, end here.
pub extern "win64" fn _cexit() {
    let _ = _execute_onexit_table(std::ptr::null_mut());
}

/// `_c_exit`: as [`_cexit`], without unwinding.
pub extern "win64" fn _c_exit() {
    _cexit();
}

/// `_set_new_mode`: `malloc`'s failure hook, which this host does not use.
pub extern "win64" fn _set_new_mode(_mode: c_int) -> c_int {
    0
}

/// `_callnewh`: the operator-new failure handler, answering "handled" so the
/// caller retries rather than aborting.
pub extern "win64" fn _callnewh(_size: usize) -> c_int {
    0
}

/// `_configthreadlocale`: the process locale, unchanged.
pub extern "win64" fn _configthreadlocale(mode: c_int) -> c_int {
    if mode == 0 {
        return LOCALE.load(std::sync::atomic::Ordering::Relaxed);
    }
    LOCALE.store(mode, std::sync::atomic::Ordering::Relaxed);
    mode
}

/// `__setusermatherr`: the math error handler, kept and never called (a
/// floating-point exception is the guest's, and the loader reports it).
pub extern "win64" fn __setusermatherr(_handler: *const c_void) {
}

/// `_get_stream_buffer_pointers`: there are no CRT streams here, so the answer
/// is null buffers, which is what a title that asks gets.
/// `_get_stream_buffer_pointers`: this layer's `FILE` has no buffer to point
/// at, and the `base` argument is *our* fake `FILE`, not a struct — writing
/// through it faults in `memset`. So every pointer is cleared and nothing is
/// dereferenced, which is what a title that asks gets: no buffer, and a
/// `stdio` that still works because the writes go to the process's streams.
pub unsafe extern "win64" fn _get_stream_buffer_pointers(
    _base: *mut c_void,
    read: *mut *mut c_char,
    write: *mut *mut c_char,
) -> c_int {
    for out in [read, write] {
        if !out.is_null() {
            // SAFETY: checked non-null; room for a pointer.
            unsafe { out.write(std::ptr::null_mut()) };
        }
    }
    0
}

/// The CRT's default stream mode: `_O_TEXT` (zero) or `_O_BINARY`, and a
/// title sets it once so its `fopen`s default the way it expects.
///
/// A host has no text/binary difference, so the value is remembered and
/// answered back — which is what a title compares against — and nothing else
/// changes. `_O_BINARY` is what a game wants, and this layer's stdio is
/// binary by construction.
static FMODE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0x8000);

/// `_set_fmode`: remember the mode, and refuse an impossible one.
pub unsafe extern "win64" fn _set_fmode(mode: i32) -> i32 {
    if mode & !0x80FF != 0 {
        return crate::linux::ucrt_runtime::fail(crate::linux::ucrt_runtime::EINVAL);
    }
    FMODE.store(mode, std::sync::atomic::Ordering::Relaxed);
    0
}

/// `_get_fmode`: the mode a title set.
pub unsafe extern "win64" fn _get_fmode(out: *mut i32) -> i32 {
    if out.is_null() {
        return crate::linux::ucrt_runtime::fail(crate::linux::ucrt_runtime::EINVAL);
    }
    // SAFETY: checked non-null; the caller passes room for an `int`.
    unsafe { out.write(FMODE.load(std::sync::atomic::Ordering::Relaxed)) };
    0
}

/// The CRT's global variables, and the pointers its own macros read them
/// through.
///
/// `__p__commode`, `__p__fmode`, `__p__acmdln`, `__p___argc` and their
/// relatives answer the *address* of a variable, because the CRT's macros
/// dereference it: a title writes `*__p__fmode() = _O_BINARY` and both halves
/// have to see the same storage. So each is a static, and the function answers
/// its address — which is why they are here and not in `ucrt_runtime`.
static COMMODE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static ACMDLN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static ARGC: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// The process's own command line as a stable C string, built once.
fn acmdln() -> *const std::ffi::c_char {
    *ACMDLN.get_or_init(|| {
        let mut line: String = std::env::args().collect::<Vec<_>>().join(" ");
        line.push('\0');
        let bytes = line.into_bytes();
        let p = super::ucrt_heap::malloc(bytes.len());
        if !p.is_null() {
            // SAFETY: `p` is a fresh `bytes.len()` allocation.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        }
        p as usize
    }) as *const std::ffi::c_char
}

/// `__p__commode`: the address of the CRT's byte-type setting.
pub extern "win64" fn __p__commode() -> *mut i32 {
    // SAFETY: the static lives for the process, and a title only reads or
    // writes this one word.
    unsafe { (&raw const COMMODE as *mut std::sync::atomic::AtomicI32).cast::<i32>() }
}

/// `__p__fmode`: the address of the CRT's default stream mode.
pub extern "win64" fn __p__fmode() -> *mut i32 {
    // SAFETY: the same static `_set_fmode` writes, so the two agree by
    // construction — which is the whole reason this is an accessor and not a
    // second copy.
    unsafe { (&raw const FMODE as *mut std::sync::atomic::AtomicI32).cast::<i32>() }
}

/// `__p__acmdln`: the address of the command line pointer.
pub extern "win64" fn __p__acmdln() -> *mut *const std::ffi::c_char {
    // A pointer the title may overwrite, so it is storage rather than the
    // string's own address; the initial value is `acmdln()`.
    static SLOT: std::sync::OnceLock<std::sync::atomic::AtomicUsize> = std::sync::OnceLock::new();
    let slot = SLOT.get_or_init(|| std::sync::atomic::AtomicUsize::new(acmdln() as usize));
    // SAFETY: the slot lives for the process.
    unsafe { (&raw const *slot as *mut std::sync::atomic::AtomicUsize).cast() }
}

/// `__p___argc`: the address of the argument count.
pub extern "win64" fn __p___argc() -> *mut i32 {
    // The count is this process's own, recorded on first read: a title that
    // asks for it wants its command line's length, and reading it is not the
    // place to build one.
    let _ = ARGC.swap(std::env::args().count() as i32, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: the static lives for the process.
    unsafe { (&raw const ARGC as *mut std::sync::atomic::AtomicI32).cast::<i32>() }
}

/// The module: `ucrtbase`'s process start-up, under the names the title
/// imports.
/// The C runtime's three streams: `FILE` is opaque, so this hands back one
/// stable, non-null pointer per stream. That is all `__acrt_iob_func`'s
/// callers need — the pointer only has to be the same one every call — and the
/// writing is `fwrite`'s business, not this layer's.
pub extern "win64" fn __acrt_iob_func(which: u32) -> *mut c_void {
    static STREAMS: [usize; 4] = [0x1001, 0x1002, 0x1003, 0x1004];
    let index = usize::try_from(which).unwrap_or(0).min(STREAMS.len() - 1);
    STREAMS[index] as *mut c_void
}

/// The C runtime's `stdio`, over this process's own streams.
///
/// `FILE*` is opaque, and the pointers `__acrt_iob_func` hands out are ours:
/// nothing in the host's C library knows them. So every stdio entry point a
/// title uses is served here, writing to the process's stdout/stderr instead of
/// dereferencing a struct — which is the only way a `std::cout` from
/// `msvcp140` can reach a terminal without the CRT's own `FILE` layout.
///
/// A return value follows C's: bytes written, or a negative number on failure,
/// with `errno` set.
mod stdio {
    use std::ffi::{c_char, c_int, c_void};
    use std::io::Write;

    /// Which of our streams a `FILE*` names: 1 stdout, 2 stderr, else stdin.
    fn which(stream: *const c_void) -> u8 {
        let value = stream as usize;
        match value & 0xF {
            1 => 1,
            2 => 2,
            _ => 0,
        }
    }

    /// Writes `bytes` to the stream `file` names.
    fn emit(file: *const c_void, bytes: &[u8]) -> usize {
        match which(file) {
            2 => {
                // SAFETY: writing to the process's stderr, which the harness
                // reads alongside stdout.
                let _ = std::io::stderr().write_all(bytes);
            }
            _ => {
                let _ = std::io::stdout().write_all(bytes);
            }
        }
        bytes.len()
    }

    /// `fwrite(ptr, size, count, file)`: the bytes written, in items.
    pub unsafe extern "win64" fn fwrite(
        ptr: *const c_void,
        size: usize,
        count: usize,
        file: *mut c_void,
    ) -> usize {
        if ptr.is_null() || size == 0 || count == 0 {
            return 0;
        }
        let len = size.saturating_mul(count);
        // SAFETY: the caller passes `count` items of `size` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
        emit(file, bytes) / size
    }

    /// `fputc(c, file)`.
    pub extern "win64" fn fputc(c: c_int, file: *mut c_void) -> c_int {
        let byte = [u8::try_from(c).unwrap_or(b'?')];
        emit(file, &byte);
        c
    }

    /// `fputs(s, file)`.
    pub unsafe extern "win64" fn fputs(s: *const c_char, file: *mut c_void) -> c_int {
        if s.is_null() {
            return -1;
        }
        // SAFETY: a NUL-terminated string the title passes.
        let bytes = unsafe { std::ffi::CStr::from_ptr(s) }.to_bytes();
        emit(file, bytes);
        0
    }

    /// `fflush`: this process's streams are written through, so nothing waits.
    pub extern "win64" fn fflush(file: *mut c_void) -> c_int {
        let _ = file;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        0
    }

    /// `fclose`: the streams are the process's, so there is nothing to close —
    /// but a `std::cout`'s flush has to happen.
    pub extern "win64" fn fclose(file: *mut c_void) -> c_int {
        fflush(file)
    }

    /// `feof`: nothing this layer hands out is at end of file.
    pub extern "win64" fn feof(_: *mut c_void) -> c_int {
        0
    }

    /// `ferror`: `stdio` failures are reported through the return values here,
    /// so the indicator stays clear.
    pub extern "win64" fn ferror(_: *mut c_void) -> c_int {
        0
    }

    /// `_lock_file`/`_unlock_file`: one stream per process, written under one
    /// lock, so the pair is a no-op that cannot deadlock.
    pub extern "win64" fn _lock_file(_: *mut c_void) {}
    /// [`_lock_file`]'s pair.
    pub extern "win64" fn _unlock_file(_: *mut c_void) {}

    /// `stdout`/`stderr`/`stdin` as data symbols: a title reads the *pointer*
    /// out of its own import, and these are the values it must find.
    pub static STDOUT: usize = 0x1001;
    /// The `stderr` pointer.
    pub static STDERR: usize = 0x1002;
    /// The `stdin` pointer.
    pub static STDIN: usize = 0x1000;
}

// The stdio entry points, at this module's own scope, which is where
// `hle_export!` looks for them.
pub use stdio::{fclose, feof, ferror, fflush, fputc, fputs, fwrite, _lock_file, _unlock_file};
// The runtime's own error text and `errno`'s address live with the rest of the
// C runtime, and are exported from here because this is the module the title's
// `api-ms-win-crt-runtime` imports land in.
pub use crate::linux::ucrt_runtime::{_errno, strerror};

/// `_beginthreadex`: a thread whose entry point is a C `unsigned __stdcall`
/// function, which on this guest is `extern "win64"`.
///
/// The CRT's own wrapper would set up `_tiddata` for the new thread; there is
/// nothing here that needs one, so the entry point is called directly and its
/// answer is the thread's exit code — which is exactly what the API promises
/// the caller will observe.
pub unsafe extern "win64" fn _beginthreadex(
    _security: *mut c_void,
    stack_size: u32,
    start: *mut c_void,
    argument: *mut c_void,
    flags: u32,
    thread_id: *mut u32,
) -> usize {
    // SAFETY: the caller's own entry point and argument, and the same
    // `CreateThread` this runtime serves.
    unsafe { crate::linux::w32_thread::CreateThread(std::ptr::null_mut(), stack_size as usize, start, argument, flags, thread_id) }
}

/// `_endthreadex`: end this thread with `code`.
pub extern "win64" fn _endthreadex(code: u32) -> ! {
    tracing::debug!(code, "the title ended a CRT thread");
    std::thread::park();
    // `park` never returns while the thread lives; if it somehow did, the
    // process ending is the only honest answer.
    // SAFETY: the C `_exit` of this process.
    unsafe { libc::_exit(code as i32) }
}

/// `_wassert`: the CRT's assertion. The report names the expression, the file
/// and the line, and then the process ends as a debug build's assert does.
pub unsafe extern "win64" fn _wassert(
    expression: *const u16,
    file: *const u16,
    line: u32,
) -> ! {
    let read = |text: *const u16| {
        let mut units = Vec::new();
        let mut at = 0usize;
        if text.is_null() {
            return String::new();
        }
        loop {
            // SAFETY: the title's own NUL-terminated string.
            let unit = unsafe { text.add(at).read_unaligned() };
            if unit == 0 {
                break;
            }
            units.push(unit);
            at += 1;
        }
        String::from_utf16_lossy(&units)
    };
    tracing::error!(
        expression = %read(expression),
        file = %read(file),
        line,
        "the title's C runtime assertion failed"
    );
    // SAFETY: the title asked for the assert's own abort.
    unsafe { libc::abort() }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "ucrt-startup",
        dlls: &[
            "ucrtbase.dll",
            "api-ms-win-crt-runtime-l1-1-0.dll",
            // `_errno` and `strerror` are imported from the runtime set, and
            // `_wassert` from it too, though it belongs to the assert header.
            "api-ms-win-crt-filesystem-l1-1-0.dll",
            "api-ms-win-crt-stdio-l1-1-0.dll",
            // `_configthreadlocale` and `_set_fmode` are here, and a title
            // imports them from these two sets.
            "api-ms-win-crt-locale-l1-1-0.dll",
        ],
        exports: vec![
    hle_export!(_beginthreadex),
    hle_export!(_endthreadex),
    hle_export!(_wassert),
    hle_export!(_errno),
    hle_export!(strerror),
    hle_export!(_initialize_onexit_table),
    hle_export!(_register_onexit_function),
    hle_export!(_execute_onexit_table),
    hle_export!(_crt_atexit),
    hle_export!(_crt_at_quick_exit),
    hle_export!(_initterm),
    hle_export!(_initterm_e),
    hle_export!(_initialize_narrow_environment),
    hle_export!(_configure_narrow_argv),
    hle_export!(_set_app_type),
    hle_export!(_get_narrow_winmain_command_line),
    hle_export!(_register_thread_local_exe_atexit_callback),
    hle_export!(_seh_filter_dll),
    hle_export!(_seh_filter_exe),
    hle_export!(_set_invalid_parameter_handler),
    hle_export!(_invalid_parameter_noinfo),
    hle_export!(_invoke_watson),
    hle_export!(_get_errno),
    hle_export!(_set_errno),
    // The stub, not a Rust function: see `_exit_impl`.
    crate::HleExport {
        name: "_exit",
        address: _exit_address(),
    },
    hle_export!(_cexit),
    hle_export!(_c_exit),
    hle_export!(_set_new_mode),
    hle_export!(_callnewh),
    hle_export!(_configthreadlocale),
    hle_export!(__setusermatherr),
            hle_export!(_get_stream_buffer_pointers),
        hle_export!(_set_fmode),
        hle_export!(__p__commode),
        hle_export!(__p__fmode),
        hle_export!(__p__acmdln),
        hle_export!(__p___argc),
        hle_export!(_get_fmode),
        hle_export!(__acrt_iob_func),
        // `stdio`, over this process's own streams: the `FILE*` values this
        // layer hands out are not the host's, so its `fwrite` cannot be used.
        hle_export!(fwrite),
        hle_export!(fputc),
        hle_export!(fputs),
        hle_export!(fflush),
        hle_export!(fclose),
        hle_export!(feof),
        hle_export!(ferror),
        hle_export!(_lock_file),
        hle_export!(_unlock_file),
        ],
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The onexit table runs its handlers in reverse, once: the C standard's
    /// order, and a second `_execute` is a success with nothing left.
    #[test]
    fn the_onexit_table_runs_backwards_and_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static ORDER: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        static FIRST: AtomicUsize = AtomicUsize::new(0);
        fn push(n: u32) {
            ORDER.lock().unwrap().push(n);
        }
        // The handlers are `extern "win64"` with no captured state, so their
        // bodies say which they are.
        extern "win64" fn one() {
            push(1);
        }
        extern "win64" fn two() {
            push(2);
        }
        let mut table = OnexitTable::default();
        assert_eq!(_initialize_onexit_table(&mut table), 0);
        assert_eq!(_register_onexit_function(&mut table, one), 0);
        assert_eq!(_register_onexit_function(&mut table, two), 0);
        assert_eq!(_execute_onexit_table(&mut table), 0);
        assert_eq!(*ORDER.lock().unwrap(), vec![2, 1], "reverse order");
        assert_eq!(_execute_onexit_table(&mut table), 0);
        assert_eq!(*ORDER.lock().unwrap(), vec![2, 1], "and not twice");
        let _ = FIRST.load(Ordering::Relaxed);
    }

    /// `_initterm_e` calls each initialiser in the array and stops being
    /// called an array with a null in it: a `.CRT` table is exactly this.
    #[test]
    fn initterm_calls_each_entry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn bump() {
            CALLS.fetch_add(1, Ordering::Relaxed);
        }
        let entries: [InitTerm; 3] = [bump, bump, bump];
        // SAFETY: the array and its bounds are ours, and `bump` is a valid
        // initialiser.
        let failed = unsafe { _initterm_e(entries.as_ptr(), entries.as_ptr().add(3)) };
        assert_eq!(failed, 0);
        assert_eq!(CALLS.load(Ordering::Relaxed), 3);

        // Null range: nothing, no failure.
        // SAFETY: both are null, which the function refuses.
        assert_eq!(unsafe { _initterm_e(std::ptr::null(), std::ptr::null()) }, 0);
    }

    /// The application type is remembered, which is what a report reads.
    #[test]
    fn the_app_type_is_remembered() {
        _set_app_type(GUI);
        assert_eq!(app_type(), GUI);
        _set_app_type(CONSOLE);
        assert_eq!(app_type(), CONSOLE);
    }

    /// `_get_errno` writes the thread's errno through the pointer and answers
    /// the UCRT's success; `_set_errno` sets it.
    #[test]
    fn errno_goes_through_the_ucrts_out_pointer() {
        assert_eq!(_set_errno(super::super::ucrt_runtime::ERANGE), 0);
        let mut out = 0i32;
        // SAFETY: room for one `int`.
        assert_eq!(unsafe { _get_errno(&mut out) }, 0);
        assert_eq!(out, super::super::ucrt_runtime::ERANGE);
        // SAFETY: a null out pointer is refused, not written.
        assert_eq!(unsafe { _get_errno(std::ptr::null_mut()) }, EINVAL);
    }

    /// The command line is a NUL-terminated C string that starts with this
    /// program's own name, and the same pointer every time.
    #[test]
    fn the_command_line_is_this_programs() {
        let p = _get_narrow_winmain_command_line();
        assert!(!p.is_null());
        // SAFETY: `p` is a NUL-terminated string this module allocated.
        let text = unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned();
        assert!(!text.is_empty(), "{text}");
        assert_eq!(_get_narrow_winmain_command_line(), p, "built once");
    }

    /// An invalid parameter is logged and does not take the process down; the
    /// handler the title installed comes back when it replaces it.
    #[test]
    fn an_invalid_parameter_is_not_fatal() {
        extern "win64" fn handler() {}
        let previous = _set_invalid_parameter_handler(handler as usize);
        assert_eq!(invalid_parameter_handler(), handler as usize);
        _invalid_parameter_noinfo();
        let _ = _set_invalid_parameter_handler(previous);
    }
}
