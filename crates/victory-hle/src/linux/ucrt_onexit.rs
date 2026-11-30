//! The `atexit` table: `_register_onexit_function`, `_execute_onexit_table`
//! and the `_crt_atexit` pair.
//!
//! Split out of `ucrt_startup` because it is the one part of the C runtime's
//! start-up that owns state of its own -- one table per process -- and needs
//! nothing from the rest of the module but `fail`/`EINVAL`. The handlers run
//! in reverse on execute, as the C standard says, and only once.

use std::ffi::c_int;
use std::sync::Mutex;

use crate::linux::ucrt_runtime::{EINVAL, fail};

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
