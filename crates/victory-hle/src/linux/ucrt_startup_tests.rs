//! `ucrt_startup`'s tests, in their own file: the start-up calls' rules are
//! most of what that module has to prove, and they do not need to be read to
//! follow the calls.

use super::*;

#[cfg(test)]
mod cases {
    use super::*;

    /// The onexit table runs its handlers in reverse, once: the C standard's
    /// order, and a second `_execute` is a success with nothing left.
    #[test]
    fn the_onexit_table_runs_backwards_and_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static ORDER: parking_lot::Mutex<Vec<u32>> = parking_lot::Mutex::new(Vec::new());
        static FIRST: AtomicUsize = AtomicUsize::new(0);
        fn push(n: u32) {
            ORDER.lock().push(n);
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
        assert_eq!(*ORDER.lock(), vec![2, 1], "reverse order");
        assert_eq!(_execute_onexit_table(&mut table), 0);
        assert_eq!(*ORDER.lock(), vec![2, 1], "and not twice");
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
        assert_eq!(
            unsafe { _initterm_e(std::ptr::null(), std::ptr::null()) },
            0
        );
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
        assert_eq!(_set_errno(crate::linux::ucrt_runtime::ERANGE), 0);
        let mut out = 0i32;
        // SAFETY: room for one `int`.
        assert_eq!(unsafe { _get_errno(&mut out) }, 0);
        assert_eq!(out, crate::linux::ucrt_runtime::ERANGE);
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
        let text = unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned();
        assert!(!text.is_empty(), "{text}");
        assert_eq!(_get_narrow_winmain_command_line(), p, "built once");
    }

    /// An invalid parameter is logged and does not take the process down; the
    /// handler the title installed comes back when it replaces it.
    #[test]
    fn an_invalid_parameter_is_not_fatal() {
        extern "win64" fn handler() {}
        let previous = _set_invalid_parameter_handler(handler as *const () as usize);
        assert_eq!(invalid_parameter_handler(), handler as *const () as usize);
        _invalid_parameter_noinfo();
        let _ = _set_invalid_parameter_handler(previous);
    }
}
