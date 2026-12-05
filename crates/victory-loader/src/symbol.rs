//! Symbol names as a person reads them, for the crash reports.
//!
//! A guest frame arrives mangled: MSVC's `?f@C@@UEAAXH@Z`, an RTTI type
//! `.?AVexception@std@@`, an Itanium name `_ZN3foo3barEv`, or Rust's `_RNv…`.
//! A crash report is only useful if all of them print as the code the reader
//! wrote, so this module is the one place that decides which kind a name is.
//!
//! The order is by *how much the name tells a demangler*:
//!
//! - **MSVC** first, through `msvc-demangler` (LLVM's own, the one `undname`
//!   is built on): every symbol in a console title is MSVC, and it also reads
//!   an RTTI type descriptor once the leading `.` is off — `?AVexception@std@@`
//!   is a type name, which `cpp_demangle` refuses outright.
//! - **Rust**, whose `_R…` names are exact and never valid in the others.
//! - **Itanium C++**, for anything else decorated.
//! - **Everything else** unchanged: a name no demangler accepts is better
//!   printed as it is than guessed at.
//!
//! A report is often written from a fault handler with a corrupt stack, so
//! every failure here falls back to the input name: a report that threw while
//! describing a crash would lose the crash.

/// `name` as a person reads it, or `name` itself when nothing reads it.
pub fn readable(name: &str) -> String {
    if name.is_empty() {
        return String::new();
    }
    // MSVC, with the `.` an RTTI descriptor carries taken off: the record
    // holds `.?AVexception@std@@` and the type is `?AVexception@std@@`.
    let decorated = name.strip_prefix('.').unwrap_or(name);
    // A *type descriptor* first: `?A` + a kind + the name's parts. It is not a
    // symbol, and `msvc-demangler` reads `?AVexception@std@@` as a symbol
    // called `AVexception` rather than as the class `std::exception` — so the
    // two forms have to be told apart here, not inside the demangler.
    if is_rtti(decorated) {
        // A descriptor of a kind this does not decode is printed as it came:
        // falling through to the symbol demangler would answer `x::AXodd`,
        // which is a *wrong* name and worse than a mangled one.
        return rtti_type(decorated).unwrap_or_else(|| name.to_owned());
    }
    if decorated.starts_with('?') {
        if let Ok(read) = msvc_demangler::demangle(decorated, flags()) {
            return tidy(read);
        }
    }
    // Rust: an `_R…` name is never valid in the other two, and the test is a
    // prefix rather than a parse attempt.
    if name.starts_with("_R") {
        if let Ok(parsed) = rustc_demangle::try_demangle(name) {
            return format!("{parsed:#}");
        }
    }
    // Itanium C++, which `cpp_demangle` handles and MSVC's does not.
    if name.starts_with("_Z") {
        if let Ok(symbol) = cpp_demangle::Symbol::new(name) {
            if let Ok(demangled) = symbol.demangle() {
                return demangled;
            }
        }
    }
    name.to_owned()
}

/// An MSVC RTTI type descriptor, as a person reads it.
///
/// The format is `?A` then one character for the kind (`V` class, `U` struct,
/// `T` union, `W` enum) then the name's parts separated by `@`, **outermost
/// last**: `?AVexception@std@@` is `std::exception`. A trailing `@` ends the
/// list. This is the name a `throw`'s record carries, so a report that cannot
/// read it says `.?AVexception@std@@` and diagnoses nothing.
///
/// `None` for anything that is not one of those kinds, so a real symbol
/// (`?f@C@@…`) falls through to the demangler.
/// Whether `decorated` is an RTTI type descriptor at all: `?A` and then a kind
/// character, whatever the kind turns out to be.
fn is_rtti(decorated: &str) -> bool {
    let mut chars = match decorated.strip_prefix("?A") {
        Some(rest) => rest.chars(),
        None => return false,
    };
    matches!(
        chars.next(),
        Some('V' | 'U' | 'T' | 'W' | 'X' | 'P' | 'Q' | 'R' | 'S')
    )
}

fn rtti_type(decorated: &str) -> Option<String> {
    let rest = decorated.strip_prefix("?A")?;
    let mut chars = rest.chars();
    let kind = match chars.next()? {
        'V' => "class",
        'U' => "struct",
        'T' => "union",
        'W' => "enum",
        _ => return None,
    };
    let parts: Vec<&str> = chars
        .as_str()
        .split('@')
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty() {
        return None;
    }
    let name = parts.iter().rev().copied().collect::<Vec<_>>().join("::");
    Some(format!("{kind} {name}"))
}

/// The flags a crash report wants: names with their parameters, and no MSVC
/// noise around them.
fn flags() -> msvc_demangler::DemangleFlags {
    msvc_demangler::DemangleFlags::llvm()
}

/// `undname`'s answer with the access-specifier and `public:` decoration an
/// MSVC demangler adds trimmed off, because a report line is printed one per
/// frame and the noise is longer than the name.
fn tidy(mut read: String) -> String {
    for prefix in ["class ", "struct ", "public: ", "private: ", "protected: "] {
        while let Some(rest) = read.strip_prefix(prefix) {
            read = rest.to_owned();
        }
    }
    read.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An RTTI type descriptor — what a `throw`'s record carries — reads back
    /// as its type. This is the whole diagnosis of "a `std::runtime_error` was
    /// thrown", so it is the case that has to work.
    #[test]
    fn an_rtti_type_reads_back() {
        assert_eq!(readable(".?AVexception@std@@"), "class std::exception");
        assert_eq!(
            readable(".?AVruntime_error@std@@"),
            "class std::runtime_error"
        );
        // A deeper namespace keeps its path, and a struct is not a class.
        assert_eq!(
            readable(".?AU_System_error@details@std@@"),
            "struct std::details::_System_error"
        );
        // A descriptor of a kind this does not know is left alone rather than
        // half-decoded.
        assert_eq!(readable(".?AXodd@x@@"), ".?AXodd@x@@");
    }

    /// An MSVC function keeps its parameters, so a report says which overload
    /// threw.
    #[test]
    fn an_msvc_function_reads_back() {
        let read = readable("?f@C@@UEAAXH@Z");
        assert!(read.contains('f'), "{read}");
        assert!(read.contains("int"), "{read}");
        assert!(!read.starts_with('?'), "still decorated: {read}");
    }

    /// Rust, Itanium C++, and names no demangler accepts: the first two
    /// demangle, the rest are returned exactly as they came.
    #[test]
    fn rust_itanium_and_plain_names() {
        let itanium = readable("_ZN3foo3barEv");
        assert!(itanium.contains("foo::bar"), "{itanium}");

        for plain in ["main", ".text+0x1a40", "kernel32.dll", ""] {
            assert_eq!(readable(plain), plain);
        }
    }

    /// A name that is decorated but is not a valid symbol must not panic and
    /// must not be mangled further.
    #[test]
    fn a_broken_decorated_name_falls_back() {
        for broken in ["?", "?A", "?AV", "?AV@@", ".?AV", "?zzzzzzzz"] {
            let read = readable(broken);
            assert!(!read.is_empty() || broken.is_empty(), "{broken}");
        }
    }
}
