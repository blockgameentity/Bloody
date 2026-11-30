//! `_wassert`: the CRT's assertion, reported and then fatal.
//!
//! Split from `ucrt_startup` because it shares nothing with the start-up
//! calls -- it reads the title's own wide strings and ends the process -- and
//! because it is the one place a failed assert is *reported* rather than
//! propagated.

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
