use super::*;

/// A formatted buffer as text: up to its NUL, which is what a caller reads.
fn terminated(buffer: &[u8]) -> String {
    let end = buffer
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(buffer.len());
    String::from_utf8_lossy(&buffer[..end]).into_owned()
}

/// Formatting through the public entry point: a buffer, a narrow format,
/// and the arguments in their slots.
fn sprintf(count: usize, specifier: &str, slots: &[u64]) -> (i32, Vec<u8>) {
    let mut format_bytes = specifier.as_bytes().to_vec();
    format_bytes.push(0);
    let mut buffer = vec![0xAAu8; count.max(1)];
    // SAFETY: the format is NUL-terminated and the slots are the
    // arguments in the order the caller passes them.
    let written = unsafe {
        __stdio_common_vsprintf(
            0,
            buffer.as_mut_ptr(),
            count,
            format_bytes.as_ptr().cast(),
            std::ptr::null(),
            slots.as_ptr().cast(),
        )
    };
    (written, buffer)
}

#[test]
fn integers_have_their_width_and_sign() {
    let (written, text) = sprintf(32, "%d|%05d|%+d|%x|%X", &[42, 42, 7, 255, 255]);
    // `42` + `|` + `00042` + `|` + `+7` + `|` + `ff` + `|` + `FF`.
    assert_eq!(written, 17);
    assert_eq!(terminated(&text), "42|00042|+7|ff|FF");
}

#[test]
fn strings_and_precision() {
    let text = b"hello\0";
    let (_, out) = sprintf(
        32,
        "%.2s|%5s|%-5s|",
        &[
            text.as_ptr() as u64,
            text.as_ptr() as u64,
            text.as_ptr() as u64,
        ],
    );
    assert_eq!(terminated(&out), "he|hello|hello|");
}

#[test]
fn a_double_is_passed_in_its_integer_slot() {
    let value = 3.5f64.to_bits();
    let (_, out) = sprintf(32, "%.2f|%e", &[value, value]);
    assert_eq!(terminated(&out), "3.50|3.500000e+00");
}

#[test]
fn a_counted_buffer_is_terminated_and_never_overruns() {
    let (_, out) = sprintf(6, "%s", &[b"abcdefgh\0".as_ptr() as u64]);
    assert_eq!(&out[..], b"abcde\0");
}

#[test]
fn the_standard_streams_are_stable() {
    let first = __acrt_iob_func(1);
    let second = __acrt_iob_func(1);
    assert_eq!(first, second, "stdout is one stream");
    assert!(!first.is_null());
    assert!(__acrt_iob_func(3).is_null(), "there are three");
}
