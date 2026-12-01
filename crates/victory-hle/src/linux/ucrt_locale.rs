//! The C locale's character classes, and nothing else.
//!
//! The UCRT's `isalpha` and friends answer from a per-thread locale, and a
//! title that never calls `setlocale` is in `"C"`: ASCII only, no accented
//! letters, no locale-dependent case folding. That is what this module is,
//! written as tables so that the answer does not depend on the host's
//! `LC_CTYPE` environment variable — a title that ran on a console with the
//! C locale must behave the same on a machine whose `LANG` is something else.
//!
//! `ctype(n)` is the UCRT's one function that answers *all* the classes at
//! once: a bitmask, which is what the CRT's own macros read.

// The UCRT's own `_ctype` bits, which is what a title that reads one reads:
// `_UPPER`, `_LOWER`, `_DIGIT`, `_SPACE`, `_PUNCT`, `_CONTROL`, `_BLANK`,
// `_HEX`, `_ALPHA`. `HEX` and `PUNCT` are *different* bits, which matters
// because a title tests one and means it.

/// Upper-case ASCII letters.
pub const UPPER: u16 = 0x0001;
/// Lower-case ASCII letters.
pub const LOWER: u16 = 0x0002;
/// Decimal digits.
pub const DIGIT: u16 = 0x0004;
/// Whitespace: space, `\t`, `\n`, `\v`, `\f`, `\r`.
pub const SPACE: u16 = 0x0008;
/// Punctuation: printable and not alphanumeric, not space.
pub const PUNCT: u16 = 0x0010;
/// Control characters, `\n` and `\r` included.
pub const CONTROL: u16 = 0x0020;
/// Space and tab, the C locale's two blanks.
pub const BLANK: u16 = 0x0040;
/// Hexadecimal digits: `0`-`9`, `a`-`f` and `A`-`F`.
pub const HEX: u16 = 0x0080;
/// Alphabetic: `UPPER | LOWER`.
pub const ALPHA: u16 = 0x0100;
/// Printable, space included: everything from 0x20 up, not being control.
pub const PRINT: u16 = 0x0200;

/// The CRT's locale lock, as a *thread-local* depth.
///
/// The UCRT holds one lock per thread rather than one per process, and the
/// reason matters: `_lock_locales` is taken around a locale-sensitive call and
/// released at its end, and two threads doing that concurrently must both make
/// progress. A process-wide mutex would serialise every `strftime`, and a
/// process-wide *counter* would let one thread's `_unlock_locales` release a
/// lock another thread is holding — which is why this is a thread-local depth
/// and not an atomic.
thread_local! {
    /// How many times this thread holds the locale lock.
    static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `_lock_locales`: one more hold for this thread.
///
/// Nothing serialises, because nothing has to: the UCRT's contract is that the
/// lock protects *this* thread's locale state, which a title can only reach
/// through these two functions. A title that took the lock and never released
/// it would leak a count, which is what the UCRT does too.
pub extern "win64" fn _lock_locales() {
    HELD.with(|held| held.set(held.get().saturating_add(1)));
}

/// `_unlock_locales`: one fewer hold, stopping at zero so a release without a
/// take cannot wrap.
pub extern "win64" fn _unlock_locales() {
    HELD.with(|held| held.set(held.get().saturating_sub(1)));
}

/// `setlocale`: the C locale, and only it.
///
/// A title asks for `"C"` at start-up and occasionally for `""` (its
/// environment's). This layer is the C locale by construction — see this
/// module's header — so `"C"` and `"POSIX"` succeed and answer `"C"`, `""`
/// answers `"C"` too (this host does not adopt the environment's, because that
/// would make a title's behaviour depend on the machine it runs on), and any
/// other name is refused with a null, which is what `setlocale` does for a
/// locale that does not exist.
pub unsafe extern "win64" fn setlocale(
    category: i32,
    locale: *const std::ffi::c_char,
) -> *mut std::ffi::c_char {
    let _ = category;
    /// `"C"`, NUL-terminated, with a stable address.
    static C_LOCALE: [u8; 2] = [b'C', 0];
    if locale.is_null() {
        // A query answers the current locale, which is `"C"`.
        return C_LOCALE.as_ptr() as *mut std::ffi::c_char;
    }
    // SAFETY: the caller passes a NUL-terminated name.
    let wanted = unsafe { std::ffi::CStr::from_ptr(locale) }.to_bytes();
    match wanted {
        b"C" | b"POSIX" | b"" => C_LOCALE.as_ptr() as *mut std::ffi::c_char,
        _ => std::ptr::null_mut(),
    }
}

/// The CRT's ANSI codepage, which is Windows' 1252 in the C locale.
///
/// The `___lc_*_func` accessors are how the CRT's own internals read the
/// thread's locale, and a title occasionally calls them to find out what it is
/// in. 1252 is the answer `"C"` gives on Windows, and `"C"` is this layer.
pub const CODEPAGE: i32 = 1252;

/// `___lc_codepage_func`: the current code page.
pub extern "win64" fn ___lc_codepage_func() -> i32 {
    CODEPAGE
}

/// `___lc_collate_cp_func`: the collation code page, the same.
pub extern "win64" fn ___lc_collate_cp_func() -> i32 {
    CODEPAGE
}

/// `___lc_handle_func`: the locale's handle, which in the C locale is the
/// process default (`0`).
pub extern "win64" fn ___lc_handle_func() -> usize {
    0
}

/// `___lc_clike_func`: the "C-like" flag, which in the C locale is set.
pub extern "win64" fn ___lc_clike_func() -> i32 {
    1
}

/// `___mb_cur_max_func`: how many bytes the locale's characters take, which for
/// 1252 is one.
pub extern "win64" fn ___mb_cur_max_func() -> i32 {
    1
}

/// `localeconv`: the C locale's number formatting, as the CRT's own structure.
///
/// A title reads this to format a number the way the platform does; the C
/// locale's answers are pointers into static storage, and a title must not
/// write through them.
pub unsafe extern "win64" fn localeconv() -> *mut LocaleConv {
    /// The C locale's structure: a decimal point, no grouping, empty strings
    /// everywhere else.
    static DECIMAL: [std::ffi::c_char; 2] = [b'.' as std::ffi::c_char, 0];
    static EMPTY: [std::ffi::c_char; 1] = [0];
    /// The wide twins, which the UCRT keeps in the same structure.
    static WDECIMAL: [u16; 2] = [b'.' as u16, 0];
    static WEMPTY: [u16; 1] = [0];
    /// `CHAR_MAX` for every field the C locale does not define: the standard's
    /// "not available in this locale", and what the UCRT answers.
    const UNDEFINED: std::ffi::c_char = std::ffi::c_char::MAX;
    static CONV: LocaleConv = LocaleConv {
        decimal_point: DECIMAL.as_ptr(),
        thousands_sep: EMPTY.as_ptr(),
        grouping: EMPTY.as_ptr(),
        int_curr_symbol: EMPTY.as_ptr(),
        currency_symbol: EMPTY.as_ptr(),
        mon_decimal_point: EMPTY.as_ptr(),
        mon_thousands_sep: EMPTY.as_ptr(),
        mon_grouping: EMPTY.as_ptr(),
        positive_sign: EMPTY.as_ptr(),
        negative_sign: EMPTY.as_ptr(),
        int_frac_digits: UNDEFINED,
        frac_digits: UNDEFINED,
        p_cs_precedes: UNDEFINED,
        p_sep_by_space: UNDEFINED,
        n_cs_precedes: UNDEFINED,
        n_sep_by_space: UNDEFINED,
        p_sign_posn: UNDEFINED,
        n_sign_posn: UNDEFINED,
        wdecimal_point: WDECIMAL.as_ptr(),
        wthousands_sep: WEMPTY.as_ptr(),
        wgrouping: WEMPTY.as_ptr(),
        wint_curr_symbol: WEMPTY.as_ptr(),
        wcurrency_symbol: WEMPTY.as_ptr(),
        wmon_decimal_point: WEMPTY.as_ptr(),
        wmon_thousands_sep: WEMPTY.as_ptr(),
        wmon_grouping: WEMPTY.as_ptr(),
        wpositive_sign: WEMPTY.as_ptr(),
        wnegative_sign: WEMPTY.as_ptr(),
    };
    &CONV as *const LocaleConv as *mut LocaleConv
}

/// `lconv`, as a title lays it out.
///
/// The wide tail is not the standard's `lconv` and is not optional: it is the
/// UCRT's, and the C++ runtime reads `_Wgrouping` and the rest straight out of
/// this structure when it builds a `std::locale`. A structure that ends at
/// `n_sign_posn` leaves those reads looking into whatever follows in memory --
/// a `msvcp140.dll` `_wcsdup` of a small integer, in the crash that found this.
#[repr(C)]
pub struct LocaleConv {
    decimal_point: *const std::ffi::c_char,
    thousands_sep: *const std::ffi::c_char,
    grouping: *const std::ffi::c_char,
    int_curr_symbol: *const std::ffi::c_char,
    currency_symbol: *const std::ffi::c_char,
    mon_decimal_point: *const std::ffi::c_char,
    mon_thousands_sep: *const std::ffi::c_char,
    mon_grouping: *const std::ffi::c_char,
    positive_sign: *const std::ffi::c_char,
    negative_sign: *const std::ffi::c_char,
    int_frac_digits: std::ffi::c_char,
    frac_digits: std::ffi::c_char,
    p_cs_precedes: std::ffi::c_char,
    p_sep_by_space: std::ffi::c_char,
    n_cs_precedes: std::ffi::c_char,
    n_sep_by_space: std::ffi::c_char,
    p_sign_posn: std::ffi::c_char,
    n_sign_posn: std::ffi::c_char,
    wdecimal_point: *const u16,
    wthousands_sep: *const u16,
    wgrouping: *const u16,
    wint_curr_symbol: *const u16,
    wcurrency_symbol: *const u16,
    wmon_decimal_point: *const u16,
    wmon_thousands_sep: *const u16,
    wmon_grouping: *const u16,
    wpositive_sign: *const u16,
    wnegative_sign: *const u16,
}

// SAFETY: everything in it is a pointer to static storage that is never
// written, so sharing one is sharing a constant.
unsafe impl Sync for LocaleConv {}

/// The category names the C locale reports: `LC_COLLATE`, `LC_CTYPE`,
/// `LC_MONETARY`, `LC_NUMERIC`, `LC_TIME`.
///
/// `___lc_locale_name_func` answers the array a title reads a category's name
/// out of. Every category is `"C"`, which is this layer.
pub unsafe extern "win64" fn ___lc_locale_name_func() -> *const *const std::ffi::c_char {
    /// `"C"`, NUL-terminated, at a stable address.
    static C_NAME: [std::ffi::c_char; 2] = [b'C' as std::ffi::c_char, 0];
    /// One name per category, in the UCRT's own order. A `Names` and not a bare
    /// array: a static of raw pointers is not `Sync`, and the array is a
    /// constant a title only reads.
    struct Names([*const std::ffi::c_char; 6]);
    // SAFETY: the pointers are into static storage that is never written, so
    // sharing the array is sharing a constant.
    unsafe impl Sync for Names {}
    static NAMES: Names = Names([
        C_NAME.as_ptr(),
        C_NAME.as_ptr(),
        C_NAME.as_ptr(),
        C_NAME.as_ptr(),
        C_NAME.as_ptr(),
        C_NAME.as_ptr(),
    ]);
    NAMES.0.as_ptr()
}

/// The console's `_ctype` table, as the CRT exposes it: 257 entries indexed by
/// `unsigned char` (plus one past the end for `EOF`), each a class bitmask.
///
/// `__pctype_func` hands a title the *pointer*, and a title reads entries out
/// of it directly — `isalpha(c)` compiles to `pctype[c] & _ALPHA` — so the table
/// has to be the real thing and not a function. It is built once, from the same
/// [`ctype`] this module answers calls with, so the two cannot disagree.
fn pctype() -> &'static [u16; 257] {
    static TABLE: std::sync::OnceLock<[u16; 257]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u16; 257];
        for (c, slot) in table.iter_mut().enumerate() {
            // Entry 256 is `EOF`'s, and is in no class.
            *slot = if c < 256 { ctype(c as i32) } else { 0 };
        }
        table
    })
}

/// `__pctype_func`: the pointer a title's `isalpha` reads.
pub extern "win64" fn __pctype_func() -> *const u16 {
    pctype().as_ptr()
}

/// The wide table, which a title's `iswalpha` reads: 65536 entries is what the
/// UCRT has, and this layer's answer is the C locale's, so only ASCII is in a
/// class.
fn pwctype() -> &'static [u16; 65_536] {
    static TABLE: std::sync::OnceLock<[u16; 65_536]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u16; 65_536];
        for (c, slot) in table.iter_mut().enumerate() {
            // The C locale: a character above 0x7F is in no class, which is the
            // same answer `iswalpha` gives.
            *slot = if c < 0x80 { ctype(c as i32) } else { 0 };
        }
        table
    })
}

/// `__pwctype_func`: the wide table's pointer.
pub extern "win64" fn __pwctype_func() -> *const u16 {
    pwctype().as_ptr()
}

/// The module: the C locale, and the lock the CRT takes around it.
pub(crate) fn module() -> crate::HleModule {
    crate::HleModule {
        name: "ucrt-locale",
        dlls: &["api-ms-win-crt-locale-l1-1-0.dll", "ucrtbase.dll"],
        exports: vec![
            crate::hle_export!(_lock_locales),
            crate::hle_export!(_unlock_locales),
            crate::hle_export!(setlocale),
            crate::hle_export!(___lc_codepage_func),
            crate::hle_export!(___lc_collate_cp_func),
            crate::hle_export!(___lc_handle_func),
            crate::hle_export!(___lc_clike_func),
            crate::hle_export!(___mb_cur_max_func),
            crate::hle_export!(localeconv),
            crate::hle_export!(__pctype_func),
            crate::hle_export!(__pwctype_func),
            crate::hle_export!(___lc_locale_name_func),
        ],
    }
}

/// The classes of `c` in the C locale.
///
/// A byte above `0x7F` is in *no* class, which is what `"C"` means: it is not
/// a letter, not a digit and not space, and the multibyte functions are the
/// ones that decode it.
pub fn ctype(c: i32) -> u16 {
    let b = match u8::try_from(c) {
        Ok(b) => b,
        // Negative is EOF, and anything above a byte is not a C character.
        Err(_) => return 0,
    };
    let mut classes = 0;
    if b.is_ascii_lowercase() {
        classes |= LOWER | ALPHA;
    }
    if b.is_ascii_uppercase() {
        classes |= UPPER | ALPHA;
    }
    if b.is_ascii_digit() {
        classes |= DIGIT;
    }
    if b.is_ascii_hexdigit() {
        classes |= HEX;
    }
    if b < 0x20 || b == 0x7f {
        classes |= CONTROL;
    }
    if matches!(b, b' ' | b'\t') {
        classes |= BLANK;
    }
    if matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        classes |= SPACE;
    }
    if (0x20..0x7f).contains(&b) && b != b' ' && !b.is_ascii_alphanumeric() {
        classes |= PUNCT;
    }
    if (0x20..0x7f).contains(&b) {
        classes |= PRINT;
    }
    classes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `lconv` is the UCRT's layout, wide tail included: the C++ runtime reads
    /// the wide pointers by offset, out of a structure it did not lay out.
    #[test]
    fn the_conv_structure_is_the_ucrts() {
        assert_eq!(std::mem::offset_of!(LocaleConv, decimal_point), 0x00);
        assert_eq!(std::mem::offset_of!(LocaleConv, negative_sign), 0x48);
        assert_eq!(std::mem::offset_of!(LocaleConv, int_frac_digits), 0x50);
        assert_eq!(std::mem::offset_of!(LocaleConv, frac_digits), 0x51);
        assert_eq!(std::mem::offset_of!(LocaleConv, p_cs_precedes), 0x52);
        assert_eq!(std::mem::offset_of!(LocaleConv, p_sep_by_space), 0x53);
        assert_eq!(std::mem::offset_of!(LocaleConv, n_cs_precedes), 0x54);
        assert_eq!(std::mem::offset_of!(LocaleConv, n_sep_by_space), 0x55);
        assert_eq!(std::mem::offset_of!(LocaleConv, p_sign_posn), 0x56);
        assert_eq!(std::mem::offset_of!(LocaleConv, n_sign_posn), 0x57);
        assert_eq!(std::mem::offset_of!(LocaleConv, wdecimal_point), 0x58);
        assert_eq!(std::mem::offset_of!(LocaleConv, wgrouping), 0x68);
        assert_eq!(std::mem::offset_of!(LocaleConv, wmon_grouping), 0x90);
        assert_eq!(std::mem::offset_of!(LocaleConv, wnegative_sign), 0xa0);
        assert_eq!(std::mem::size_of::<LocaleConv>(), 0xa8);
    }

    /// Every wide string the structure answers is a NUL-terminated `u16` a
    /// title can `wcsdup`, and the ones the C locale leaves empty are empty.
    #[test]
    fn the_wide_strings_are_readable() {
        // SAFETY: the static structure, with no caller state.
        let conv = unsafe { &*localeconv() };
        for pointer in [
            conv.wdecimal_point,
            conv.wthousands_sep,
            conv.wgrouping,
            conv.wmon_grouping,
            conv.wnegative_sign,
        ] {
            assert!(!pointer.is_null());
            // SAFETY: a static string, NUL-terminated.
            let first = unsafe { *pointer };
            assert!(first == 0 || first == u16::from(b'.'));
        }
        // SAFETY: the field is a static `.` and a NUL.
        let decimal = unsafe { std::slice::from_raw_parts(conv.wdecimal_point, 2) };
        assert_eq!(decimal, [u16::from(b'.'), 0]);
        assert_eq!(conv.int_frac_digits, std::ffi::c_char::MAX);
    }

    /// The classes are the C locale's: ASCII only, and a byte above 0x7F is
    /// in none of them.
    #[test]
    fn the_classes_are_the_c_locales() {
        assert_eq!(ctype(i32::from(b'a')), LOWER | ALPHA | HEX | PRINT);
        // `Z` is a letter and printable, but not a hex digit ('a'-'f' and
        // 'A'-'F' are, and `Z` is past `F`).
        assert_eq!(ctype(i32::from(b'Z')), UPPER | ALPHA | PRINT);
        assert_eq!(ctype(i32::from(b'F')), UPPER | ALPHA | HEX | PRINT);
        assert_eq!(ctype(i32::from(b'7')), DIGIT | HEX | PRINT);
        assert_eq!(ctype(i32::from(b' ')), SPACE | BLANK | PRINT);
        assert_eq!(ctype(i32::from(b'\n')), SPACE | CONTROL);
        assert_eq!(ctype(i32::from(b'!')), PUNCT | PRINT);
        assert_eq!(ctype(i32::from(b'\t')), SPACE | BLANK | CONTROL);
        // A high byte is not a letter here, whatever the host's locale says.
        assert_eq!(ctype(0xE9), 0, "é is not in the C locale");
        assert_eq!(ctype(-1), 0, "EOF is in no class");
        assert_eq!(ctype(0x100), 0);
    }

    /// `isalpha` is the two case bits together, so a caller cannot get one
    /// without the other.
    #[test]
    fn alpha_is_its_own_bit() {
        // `ALPHA` is its own bit in the UCRT's table, not `LOWER | UPPER`: a
        // title tests `_ALPHA` and means the bit, so every letter has it and
        // nothing else does.
        assert_eq!(ALPHA & (LOWER | UPPER), 0, "the bits are distinct");
        for letter in [b'a', b'q', b'Z', b'M'] {
            assert_eq!(ctype(i32::from(letter)) & ALPHA, ALPHA, "{letter}");
        }
        for other in [b'#', b'7', b' ', b'\n'] {
            assert_eq!(ctype(i32::from(other)) & ALPHA, 0, "{other}");
        }
    }
}
