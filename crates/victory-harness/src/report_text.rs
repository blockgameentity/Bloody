//! ANSI stripping and JSON quoting helpers of the report. Moved out of `report.rs`.

pub fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    strip_ansi_into(text, &mut out);
    out
}

/// `strip_ansi` into a buffer that keeps its capacity.
///
/// A soak strips the colour from every line it matches `--stop-on` against, and
/// a 200k-line run is 200k `String`s: one buffer, cleared and reused, is the
/// same text with none of the allocation.
pub fn strip_ansi_into(text: &str, out: &mut String) {
    out.clear();
    if !text.as_bytes().contains(&0x1b) {
        out.push_str(text);
        return;
    }
    out.reserve(text.len());
    // Copied in runs: an escape sequence is ASCII, so a run starts and ends on
    // a char boundary and one `push_str` per run replaces one `push` per char.
    let bytes = text.as_bytes();
    let mut run = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != 0x1b {
            i += 1;
            continue;
        }
        out.push_str(&text[run..i]);
        i += 1;
        if i < bytes.len() && bytes[i] == b'[' {
            i += 1;
            while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                i += 1;
            }
            // The final byte of the sequence, or one past the end of the text.
            i += 1;
        }
        run = i.min(bytes.len());
    }
    out.push_str(&text[run..]);
}

/// Whether `haystack` contains `needle` once escape sequences are taken out,
/// without building the stripped copy.
///
/// The collector asks this of every line the child prints (the `--stop-on`
/// needle, `mapped at`, `frame`) and only the lines that pass are worth a
/// stripped `String`: a 200k-line run is 200k lines and a handful of hits.
pub fn contains_uncoloured(haystack: &str, needle: &str) -> bool {
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    let bytes = haystack.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == n[0] {
            let mut k = 0;
            let mut j = i;
            while j < bytes.len() {
                if bytes[j] == 0x1b {
                    j = skip_escape(bytes, j);
                    continue;
                }
                if bytes[j] != n[k] {
                    break;
                }
                j += 1;
                k += 1;
                if k == n.len() {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// The index just past the escape sequence starting at `at` (which holds the
/// ESC byte): past the sequence's final byte, or past the end of the text.
pub(crate) fn skip_escape(bytes: &[u8], at: usize) -> usize {
    let mut i = at + 1;
    if i < bytes.len() && bytes[i] == b'[' {
        i += 1;
        while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
            i += 1;
        }
        i += 1;
    }
    i.min(bytes.len())
}

pub fn json_quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn json_list(items: &[String]) -> String {
    let quoted: Vec<String> = items.iter().map(|i| json_quoted(i)).collect();
    format!("[{}]", quoted.join(","))
}

pub(crate) fn status_name(status: u32) -> &'static str {
    match status {
        0xC000_0005 => "access violation",
        0xC000_000D => "invalid parameter",
        0xC000_001D => "illegal instruction",
        0xC000_0094 => "integer divide by zero",
        0xC000_00FD => "stack overflow",
        0xC000_013A => "control-C exit",
        0xC000_0409 => "no memory",
        0x8000_0003 => "breakpoint / __debugbreak, which the title turned into _exit",
        0x8000_0004 => "single step",
        _ => "unrecognised status",
    }
}
