//! The runtime underneath `ucrtbase`: the error numbers, the buffer-too-small
//! answer, and the two ways a UCRT function says "no".
//!
//! The UCRT's `errno` is per-thread on Windows and per-thread on a host with
//! `__errno_location` too, so it is the *host's* `errno` that is read and
//! written here: a title that asks for `errno` and then calls `strerror` sees
//! numbers the C library underneath understands, which is the only way the
//! two agree.
//!
//! The numbers are the UCRT's, not Linux's: they are written into a title's
//! buffer and compared against title constants, so `EINVAL` is 22 and
//! `EILSEQ` is 42 on both, but `ENOMEM` is 12 on both and the *table* is what
//! this module owns. A host whose numbers differ gets the UCRT's written, and
//! `errno` reads the host's, because a mismatch there would be a strerror
//! returning the wrong text.

/// The console's `EINVAL`: an unusable argument.
pub const EINVAL: i32 = 22;
/// `ERANGE`: the answer does not fit what the caller gave.
pub const ERANGE: i32 = 34;
/// `ENOMEM`: no memory.
pub const ENOMEM: i32 = 12;
/// `EILSEQ`: a byte that is not in the multibyte encoding.
pub const EILSEQ: i32 = 42;
/// `EDOM`: outside the function's domain.
pub const EDOM: i32 = 33;
/// `ENOENT`: no such file or directory.
pub const ENOENT: i32 = 2;

/// What `strncpy_s` and its relatives answer when the destination was too
/// small: they truncate *and* fail, and the code says which.
pub const STRUNCATE: i32 = 80;

/// Sets the thread's `errno` to `code` and answers `code`, which is how every
/// UCRT failure is written: `return fail(EINVAL)`.
pub fn fail(code: i32) -> i32 {
    errno_set(code);
    code
}

/// `invalid(code)`: `errno`, and the error number the function returns.
///
/// The UCRT spells this three ways depending on the function (`EINVAL` for a
/// bad pointer, `ERANGE` for an answer that does not fit, `EILSEQ` for a byte
/// that is not in the encoding), so the code is the caller's and this is the
/// one line they all write.
pub fn invalid(code: i32) -> i32 {
    fail(code)
}

/// The thread's `errno`.
pub fn errno() -> i32 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: this thread's own `errno`, valid for as long as it runs.
        unsafe { *libc::__errno_location() }
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Sets the thread's `errno`.
///
/// Only the UCRT's own failures set it (a title's `errno` read after its own
/// `malloc` is the host's business); this exists for the functions that are
/// *defined* to, such as `strtol` on overflow.
pub fn errno_set(code: i32) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `__errno_location` is this thread's own `errno`, which the
        // libc guarantees to be valid for as long as the thread runs.
        unsafe { *libc::__errno_location() = code };
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = code;
    }
}

/// `strerror`: the C library's own text for an error number.
///
/// The numbers are the *host's* (see this module's note above), so the text is
/// the host's too: a title that prints `errno` and then this sees one library's
/// story, which is the only way the two agree.
pub unsafe extern "win64" fn strerror(code: i32) -> *const u8 {
    // SAFETY: the host's own table; the pointer is to a NUL-terminated string
    // that outlives the call (a `static` in libc, or the "unknown" text).
    unsafe { libc::strerror(code).cast() }
}

/// `_errno`: the address of this thread's `errno`, which a title writes
/// through when it sets one itself.
pub extern "win64" fn _errno() -> *mut i32 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: this thread's own `errno`.
        unsafe { libc::__errno_location() }
    }
    #[cfg(not(target_os = "linux"))]
    {
        static PLACE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
        &PLACE as *const _ as *mut i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers are the UCRT's, because a title compares against its own.
    #[test]
    fn the_numbers_are_the_ucrts() {
        assert_eq!(EINVAL, 22);
        assert_eq!(ERANGE, 34);
        assert_eq!(ENOMEM, 12);
        assert_eq!(EILSEQ, 42);
        assert_eq!(EDOM, 33);
        assert_eq!(STRUNCATE, 80);
    }

    /// A failure answers the code it sets, so a caller writes one line and a
    /// test can assert on the answer.
    #[test]
    fn a_failure_answers_its_code() {
        assert_eq!(fail(EINVAL), EINVAL);
        assert_eq!(invalid(ERANGE), ERANGE);
        assert_eq!(errno(), ERANGE, "and it is set on this thread");
    }
}
