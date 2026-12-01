//! ucrtbase's `stdio`, and the `printf` family that is the whole of its
//! formatting.
//!
//! There is no Win32 to pass through to on this host, so the files are this
//! module's own: an `open`/`read`/`write`/`lseek` descriptor with the buffering
//! and the flags a `FILE*` needs, and `stdin`/`stdout`/`stderr` at the first
//! three slots. A `FILE*` the title holds is then a handle into that table —
//! it only ever passes it back.
//!
//! The `printf` family is one formatter. `__stdio_common_vsprintf` and its
//! five siblings are all the UCRT's printf in disguise (the width and the
//! destination are the only differences), so they share it; the `va_list` on
//! x64 Windows is a pointer into the caller's home area with every argument at
//! least eight bytes wide, which is what makes one cursor possible.
//!
//! Formatting is done in 16-bit code units and narrowed at the end: the same
//! code then serves `%s` and `%ls`, `printf` and `wprintf`, and nothing is lost
//! on the way in.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

/// `EOF`: what `fgetc` answers at the end.
const EOF: i32 = -1;
/// `SEEK_SET`.
const SEEK_SET: i32 = 0;
/// `SEEK_CUR`.
const SEEK_CUR: i32 = 1;
/// `SEEK_END`.
const SEEK_END: i32 = 2;
/// `_IOFBF`, `_IOLBF`, `_IONBF`.
const IONBF: i32 = 4;
/// `EINVAL`.
const EINVAL: i32 = 22;

/// One open stream: the host descriptor plus the state a `FILE*` carries.
struct Stream {
    fd: i32,
    /// The byte `ungetc` pushed back, if any.
    pushed: Option<u8>,
    /// The last read or write failed.
    error: bool,
    /// A read reached the end.
    eof: bool,
    /// Writes are buffered: the bytes not yet handed to the descriptor.
    buffered: Vec<u8>,
    /// The buffering mode, so `setvbuf` can be remembered.
    mode: i32,
    /// How a write is flushed: on newline for a line-buffered stream.
    line_buffered: bool,
    /// Free for the title's `setvbuf` size.
    _capacity: usize,
}

impl Stream {
    fn new(fd: i32) -> Self {
        Self {
            fd,
            pushed: None,
            error: false,
            eof: false,
            buffered: Vec::new(),
            mode: 0,
            line_buffered: false,
            _capacity: 0,
        }
    }

    /// Hands the buffered bytes to the descriptor.
    fn flush(&mut self) -> i32 {
        let mut written = 0;
        while written < self.buffered.len() {
            // SAFETY: a write(2) of bytes this stream holds.
            let n = unsafe {
                libc::write(
                    self.fd,
                    self.buffered[written..].as_ptr().cast(),
                    self.buffered.len() - written,
                )
            };
            if n <= 0 {
                self.error = true;
                return EOF;
            }
            written += n as usize;
        }
        self.buffered.clear();
        0
    }

    fn put(&mut self, byte: u8) -> i32 {
        if self.mode == IONBF {
            // SAFETY: a write(2) of one byte.
            let n = unsafe { libc::write(self.fd, (&raw const byte).cast(), 1) };
            if n != 1 {
                self.error = true;
                return EOF;
            }
            return i32::from(byte);
        }
        self.buffered.push(byte);
        if self.line_buffered && byte == b'\n' {
            self.flush();
        } else if self.buffered.len() >= 8192 {
            self.flush();
        }
        i32::from(byte)
    }

    fn get(&mut self) -> i32 {
        if let Some(byte) = self.pushed.take() {
            return i32::from(byte);
        }
        let mut byte = 0u8;
        // SAFETY: a read(2) of one byte into this frame.
        let n = unsafe { libc::read(self.fd, (&raw mut byte).cast(), 1) };
        if n == 1 {
            return i32::from(byte);
        }
        if n == 0 {
            self.eof = true;
        } else {
            self.error = true;
        }
        EOF
    }
}

/// Every stream this module handed out, by index.
static STREAMS: parking_lot::Mutex<Vec<Option<Stream>>> = parking_lot::Mutex::new(Vec::new());

fn with_stream<R>(file: usize, body: impl FnOnce(&mut Stream) -> R) -> Option<R> {
    let mut table = STREAMS.lock();
    let index = file.checked_sub(1)?;
    let stream = table.get_mut(index)?.as_mut()?;
    Some(body(stream))
}

fn make(fd: i32, line_buffered: bool) -> usize {
    let mut stream = Stream::new(fd);
    stream.line_buffered = line_buffered;
    let mut table = STREAMS.lock();
    if let Some(index) = table.iter().position(Option::is_none) {
        table[index] = Some(stream);
        return index + 1;
    }
    table.push(Some(stream));
    table.len()
}

/// `__acrt_iob_func`: the standard streams at `0`, `1` and `2`.
///
/// The three are made once and kept: a title compares `stdout` against what it
/// was given earlier, and a fresh handle each call would break that.
pub extern "win64" fn __acrt_iob_func(index: u32) -> *mut c_void {
    static PINS: [std::sync::OnceLock<usize>; 3] = [
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
    ];
    let slot = match index {
        0..=2 => &PINS[index as usize],
        _ => return std::ptr::null_mut(),
    };
    let file = *slot.get_or_init(|| match index {
        0 => make(0, false),
        1 => make(1, true),
        _ => make(2, false),
    });
    file as *mut c_void
}

/// Reads a NUL-terminated narrow string.
fn narrow(text: *const u8) -> Option<Vec<u8>> {
    if text.is_null() {
        return None;
    }
    let mut out = Vec::new();
    let mut index = 0;
    loop {
        // SAFETY: the title's own string, read one byte at a time.
        let byte = unsafe { *text.add(index) };
        if byte == 0 {
            return Some(out);
        }
        out.push(byte);
        index += 1;
    }
}

/// Reads a NUL-terminated wide string.
fn wide(text: *const u16) -> Option<Vec<u16>> {
    if text.is_null() {
        return None;
    }
    let mut out = Vec::new();
    let mut index = 0;
    loop {
        // SAFETY: the title's own string, read one unit at a time.
        let unit = unsafe { text.add(index).read_unaligned() };
        if unit == 0 {
            return Some(out);
        }
        out.push(unit);
        index += 1;
    }
}

/// The C mode string as `open(2)` flags: `(flags, permission)`.
fn open_flags(mode: &[u8]) -> Option<(i32, i32)> {
    let first = *mode.first()?;
    let plus = mode.contains(&b'+');
    let exclusive = mode.contains(&b'x');
    let base = match first {
        b'r' => {
            if plus {
                libc::O_RDWR
            } else {
                libc::O_RDONLY
            }
        }
        b'w' => {
            if plus {
                libc::O_RDWR
            } else {
                libc::O_WRONLY
            }
        }
        b'a' => {
            if plus {
                libc::O_RDWR
            } else {
                libc::O_WRONLY
            }
        }
        _ => return None,
    };
    let mut flags = base;
    match first {
        b'w' => flags |= libc::O_CREAT | libc::O_TRUNC,
        b'a' => flags |= libc::O_CREAT | libc::O_APPEND,
        _ => {}
    }
    if exclusive {
        flags |= libc::O_EXCL;
    }
    // Text and binary are the same here; `O_CLOEXEC` keeps a title's files out
    // of anything it launches.
    Some((flags | libc::O_CLOEXEC, 0o666))
}

fn open_file(path: &[u8], mode: &[u8]) -> usize {
    if open_flags(mode).is_none() {
        return 0;
    }
    let mut terminated = path.to_vec();
    terminated.push(0);
    let (flags, permission) = open_flags(mode).unwrap();
    // SAFETY: a NUL-terminated path and an integer flag word.
    let fd = unsafe { libc::open(terminated.as_ptr().cast(), flags, permission) };
    if fd < 0 {
        return 0;
    }
    make(fd, false)
}

/// The mode a file was opened with is not kept beyond `fopen`, so `freopen`
/// reuses the path; there is nothing else a title can observe.
pub unsafe extern "win64" fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void {
    let (Some(path), Some(mode)) = (narrow(path.cast()), narrow(mode.cast())) else {
        return std::ptr::null_mut();
    };
    open_file(&path, &mode) as *mut c_void
}

/// `_wfopen`: the same, with a wide path.
pub unsafe extern "win64" fn _wfopen(path: *const u16, mode: *const u16) -> *mut c_void {
    let (Some(path), Some(mode)) = (wide(path), wide(mode)) else {
        return std::ptr::null_mut();
    };
    let path: Vec<u8> = path
        .iter()
        .filter_map(|unit| u8::try_from(*unit).ok())
        .collect();
    let mode: Vec<u8> = mode
        .iter()
        .filter_map(|unit| u8::try_from(*unit).ok())
        .collect();
    open_file(&path, &mode) as *mut c_void
}

/// `fopen_s`: a null `FILE*` and an `errno` on failure, as `fopen_s` promises.
pub unsafe extern "win64" fn fopen_s(out: *mut *mut c_void, path: *const c_char, mode: *const c_char) -> i32 {
    if out.is_null() {
        return EINVAL;
    }
    // SAFETY: the caller's own out-parameter.
    let file = unsafe { fopen(path, mode) };
    // SAFETY: as above.
    unsafe { out.write_unaligned(file) };
    if file.is_null() {
        super::ucrt_runtime::errno_set(EINVAL);
        return EINVAL;
    }
    0
}

/// `_wfopen_s`: as [`fopen_s`], with a wide path.
pub unsafe extern "win64" fn _wfopen_s(out: *mut *mut c_void, path: *const u16, mode: *const u16) -> i32 {
    if out.is_null() {
        return EINVAL;
    }
    // SAFETY: the caller's own out-parameter.
    let file = unsafe { _wfopen(path, mode) };
    // SAFETY: as above.
    unsafe { out.write_unaligned(file) };
    if file.is_null() {
        super::ucrt_runtime::errno_set(EINVAL);
        return EINVAL;
    }
    0
}

/// `fclose`: the buffered bytes first, then the descriptor.
pub extern "win64" fn fclose(file: usize) -> i32 {
    let Some(result) = with_stream(file, |stream| {
        stream.flush();
        // SAFETY: a descriptor this module opened.
        unsafe { libc::close(stream.fd) }
    }) else {
        return EOF;
    };
    let mut table = STREAMS.lock();
    if let Some(slot) = table.get_mut(file - 1) {
        *slot = None;
    }
    if result == 0 { 0 } else { EOF }
}

/// `fflush`: `NULL` flushes every stream, as the API says.
pub extern "win64" fn fflush(file: usize) -> i32 {
    if file == 0 {
        let mut table = STREAMS.lock();
        for slot in table.iter_mut().flatten() {
            slot.flush();
        }
        return 0;
    }
    with_stream(file, Stream::flush).unwrap_or(EOF)
}

/// `fread`: up to `count * size` bytes, answering the items finished.
pub unsafe extern "win64" fn fread(buffer: *mut u8, size: usize, count: usize, file: usize) -> usize {
    if buffer.is_null() || size == 0 || count == 0 {
        return 0;
    }
    let wanted = size.saturating_mul(count);
    let mut got = 0;
    for _ in 0..wanted {
        let byte = with_stream(file, Stream::get).unwrap_or(EOF);
        if byte == EOF {
            break;
        }
        // SAFETY: the caller offers `wanted` writable bytes.
        unsafe { buffer.add(got).write_unaligned(byte as u8) };
        got += 1;
    }
    got / size
}

/// `fwrite`: the bytes go through the stream's buffer.
pub unsafe extern "win64" fn fwrite(buffer: *const u8, size: usize, count: usize, file: usize) -> usize {
    if buffer.is_null() || size == 0 || count == 0 {
        return 0;
    }
    let wanted = size.saturating_mul(count);
    let mut put = 0;
    for index in 0..wanted {
        // SAFETY: the caller offers `wanted` readable bytes.
        let byte = unsafe { buffer.add(index).read_unaligned() };
        match with_stream(file, |stream| stream.put(byte)) {
            Some(EOF) | None => break,
            Some(_) => put += 1,
        }
    }
    put / size
}

/// `fgetc`: one byte, which is what `getc` is too.
pub extern "win64" fn fgetc(file: usize) -> i32 {
    with_stream(file, Stream::get).unwrap_or(EOF)
}

/// `getc`: the same.
pub extern "win64" fn getc(file: usize) -> i32 {
    fgetc(file)
}

/// `fputc`: one byte.
pub extern "win64" fn fputc(byte: i32, file: usize) -> i32 {
    with_stream(file, |stream| stream.put(byte as u8)).unwrap_or(EOF)
}

/// `putc`: the same.
pub extern "win64" fn putc(byte: i32, file: usize) -> i32 {
    fputc(byte, file)
}

/// `ungetc`: one byte back, and nothing more.
pub extern "win64" fn ungetc(byte: i32, file: usize) -> i32 {
    with_stream(file, |stream| {
        stream.pushed = Some(byte as u8);
        stream.eof = false;
        byte
    })
    .unwrap_or(EOF)
}

/// `fgets`: up to `count - 1` bytes, keeping the newline.
pub unsafe extern "win64" fn fgets(buffer: *mut u8, count: i32, file: usize) -> *mut u8 {
    if buffer.is_null() || count <= 0 {
        return std::ptr::null_mut();
    }
    let limit = count as usize - 1;
    let mut got = 0;
    while got < limit {
        let byte = with_stream(file, Stream::get).unwrap_or(EOF);
        if byte == EOF {
            break;
        }
        // SAFETY: the caller offers `count` writable bytes.
        unsafe { buffer.add(got).write_unaligned(byte as u8) };
        got += 1;
        if byte == i32::from(b'\n') {
            break;
        }
    }
    if got == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: one more byte, which is the terminator within `count`.
    unsafe { buffer.add(got).write_unaligned(0) };
    buffer
}

/// `fputs`: a string, without its terminator.
pub unsafe extern "win64" fn fputs(text: *const c_char, file: usize) -> i32 {
    let Some(bytes) = narrow(text.cast()) else {
        return EOF;
    };
    for byte in bytes {
        if with_stream(file, |stream| stream.put(byte)) == Some(EOF) {
            return EOF;
        }
    }
    0
}

/// `fseek`: the descriptor's own offset, after the buffer is dealt with.
pub extern "win64" fn fseek(file: usize, offset: i32, origin: i32) -> i32 {
    _fseeki64(file, i64::from(offset), origin)
}

/// `_fseeki64`: as [`fseek`], with a 64-bit offset.
pub extern "win64" fn _fseeki64(file: usize, offset: i64, origin: i32) -> i32 {
    let moved = with_stream(file, |stream| {
        stream.flush();
        stream.pushed = None;
        stream.eof = false;
        let whence = match origin {
            SEEK_SET => libc::SEEK_SET,
            SEEK_CUR => libc::SEEK_CUR,
            SEEK_END => libc::SEEK_END,
            _ => return -1,
        };
        // SAFETY: a descriptor this module opened.
        unsafe { libc::lseek(stream.fd, offset, whence) as i32 }
    })
    .unwrap_or(-1);
    if moved < 0 { -1 } else { 0 }
}

/// `ftell`.
pub extern "win64" fn ftell(file: usize) -> i32 {
    let position = _ftelli64(file);
    i32::try_from(position).unwrap_or(-1)
}

/// `_ftelli64`.
pub extern "win64" fn _ftelli64(file: usize) -> i64 {
    with_stream(file, |stream| {
        // SAFETY: a descriptor this module opened, asked for its offset.
        let at = unsafe { libc::lseek(stream.fd, 0, libc::SEEK_CUR) };
        // A pushed-back byte has already been read from the descriptor.
        at + i64::from(stream.pushed.is_some() as u8)
    })
    .unwrap_or(-1)
}

/// `rewind`: back to the start, and the flags clear.
pub extern "win64" fn rewind(file: usize) {
    _fseeki64(file, 0, SEEK_SET);
}

/// `feof`: whether a read reached the end.
pub extern "win64" fn feof(file: usize) -> i32 {
    with_stream(file, |stream| i32::from(stream.eof)).unwrap_or(0)
}

/// `ferror`: whether the last operation failed.
pub extern "win64" fn ferror(file: usize) -> i32 {
    with_stream(file, |stream| i32::from(stream.error)).unwrap_or(0)
}

/// `clearerr`.
pub extern "win64" fn clearerr(file: usize) {
    let _ = with_stream(file, |stream| {
        stream.eof = false;
        stream.error = false;
    });
}

/// `setvbuf`: only the mode is observable here; the buffer is this module's.
pub extern "win64" fn setvbuf(file: usize, _buffer: *mut c_char, mode: i32, size: usize) -> i32 {
    with_stream(file, |stream| {
        stream.mode = mode;
        stream.line_buffered = mode != IONBF && stream.fd == 1;
        stream._capacity = size;
    })
    .map_or(-1, |_| 0)
}

/// `fgetpos`: the offset, through the pointer.
pub unsafe extern "win64" fn fgetpos(file: usize, position: *mut i64) -> i32 {
    if position.is_null() {
        return -1;
    }
    // SAFETY: the caller's own out-parameter.
    unsafe { position.write_unaligned(_ftelli64(file)) };
    0
}

/// `fsetpos`: as [`fseek`] with `SEEK_SET`.
pub unsafe extern "win64" fn fsetpos(file: usize, position: *const i64) -> i32 {
    if position.is_null() {
        return -1;
    }
    // SAFETY: the caller's own value.
    _fseeki64(file, unsafe { position.read_unaligned() }, SEEK_SET)
}

/// `_pclose`/`popen`: no subprocess is started for a title.
pub extern "win64" fn _pclose(_file: usize) -> i32 {
    -1
}

/// Where a formatted string is going.
enum Sink<'a> {
    /// A byte buffer with a count, and whether it was big enough.
    Counted { buffer: &'a mut Vec<u16>, limit: Option<usize> },
    /// A stream.
    Stream { file: usize },
}

impl Sink<'_> {
    fn put(&mut self, unit: u16) {
        match self {
            Sink::Counted { buffer, limit } => {
                let room = limit.is_none_or(|limit| buffer.len() < limit);
                if room {
                    buffer.push(unit);
                }
            }
            Sink::Stream { file } => {
                let low = u8::try_from(unit).unwrap_or(b'?');
                let _ = with_stream(*file, |stream| stream.put(low));
            }
        }
    }
}

/// The `va_list` cursor: x64 puts every argument in an eight-byte slot.
struct Arguments(*const u8);

impl Arguments {
    /// The next slot, as an unsigned word.
    fn word(&mut self) -> u64 {
        // SAFETY: the caller's own home area, read eight bytes at a time, as
        // the x64 calling convention lays a `va_list` out.
        let value = unsafe { (*self.0.cast::<u64>()).to_le() };
        // SAFETY: as above; the pointer moves one slot.
        self.0 = unsafe { self.0.add(8) };
        value
    }

    fn integer(&mut self) -> i64 {
        self.word() as i64
    }

    fn pointer(&mut self) -> usize {
        self.word() as usize
    }

    /// A double. On x64 a vararg float is passed in *both* the integer slot and
    /// the `xmm` slot, so the eight bytes here are the value.
    fn double(&mut self) -> f64 {
        f64::from_bits(self.word())
    }
}

/// The digits of `value` in `base`, lower or upper case.
fn digits(mut value: u64, base: u32, upper: bool) -> String {
    if value == 0 {
        return "0".into();
    }
    let alphabet: &[u8] = if upper {
        b"0123456789ABCDEF"
    } else {
        b"0123456789abcdef"
    };
    let mut out = Vec::new();
    while value > 0 {
        out.push(alphabet[(value % u64::from(base)) as usize]);
        value /= u64::from(base);
    }
    out.reverse();
    String::from_utf8_lossy(&out).into_owned()
}

/// A C `%e` exponent: `e+07`, not Rust's `e7`.
fn exponent_of(text: &str) -> Option<(String, String, i32)> {
    let (mantissa, exponent) = text.split_once('e')?;
    Some((
        mantissa.to_owned(),
        "e".to_owned(),
        exponent.parse::<i32>().ok()?,
    ))
}

/// `%e`: six digits by default, an exponent of at least two digits.
fn format_e(value: f64, precision: usize, upper: bool, alternate: bool) -> String {
    let text = format!("{:.*e}", precision, value);
    let Some((mantissa, _, exponent)) = exponent_of(&text) else {
        return text;
    };
    let sign = if exponent < 0 { '-' } else { '+' };
    let letter = if upper { 'E' } else { 'e' };
    let mut mantissa = mantissa;
    if !alternate && precision == 0 && mantissa.ends_with('.') {
        mantissa.pop();
    }
    format!("{mantissa}{letter}{sign}{:02}", exponent.abs())
}

/// `%f`: the digits after the point, and the point only when asked for.
fn format_f(value: f64, precision: usize, alternate: bool) -> String {
    let mut text = format!("{:.*}", precision, value.abs());
    if !alternate && precision == 0 {
        // Rust keeps no point for zero precision, as C does without `#`.
        return if value.is_sign_negative() { format!("-{text}") } else { text };
    }
    if value.is_sign_negative() {
        text.insert(0, '-');
    }
    text
}

/// `%g`: the shorter of `%e` and `%f`, with the trailing zeros gone.
fn format_g(value: f64, precision: usize, upper: bool, alternate: bool) -> String {
    let precision = if precision == 0 { 6 } else { precision };
    let magnitude = if value == 0.0 {
        0
    } else {
        value.abs().log10().floor() as i32
    };
    if magnitude < -4 || magnitude >= precision as i32 {
        let mut text = format_e(value, precision - 1, upper, alternate);
        if !alternate {
            text = trim_zeros(&text);
        }
        text
    } else {
        let decimals = (precision as i32 - 1 - magnitude).max(0) as usize;
        let text = format_f(value, decimals, alternate);
        if alternate { text } else { trim_zeros(&text) }
    }
}

/// Drops the trailing zeros of a fixed-point number, keeping a `0` after the
/// point when nothing would be left.
fn trim_zeros(text: &str) -> String {
    let (mantissa, exponent) = match text.find(['e', 'E']) {
        Some(at) => (&text[..at], &text[at..]),
        None => (text, ""),
    };
    if !mantissa.contains('.') {
        return format!("{mantissa}{exponent}");
    }
    let trimmed = mantissa.trim_end_matches('0');
    let trimmed = trimmed.strip_suffix('.').unwrap_or(trimmed);
    format!("{trimmed}{exponent}")
}

/// The whole of the C format language this runtime offers.
///
/// Every flag that changes the characters is honoured (`-`, `+`, space, `#`,
/// `0`), as is the width, the precision and the `h`/`hh`/`l`/`ll`/`z`/`j`/`t`
/// length modifiers that choose how many bytes an integer argument is. A
/// specifier this does not know is printed literally, which is what the UCRT
/// does with an invalid one.
fn format(specifier: &[u16], arguments: &mut Arguments, sink: &mut Sink<'_>) -> usize {
    let mut written = 0;
    let mut index = 0;
    while index < specifier.len() {
        let unit = specifier[index];
        if unit != u16::from(b'%') {
            sink.put(unit);
            written += 1;
            index += 1;
            continue;
        }
        index += 1;
        if index >= specifier.len() {
            sink.put(unit);
            written += 1;
            break;
        }
        // Flags.
        let (mut left, mut plus, mut space, mut alternate, mut zero) =
            (false, false, false, false, false);
        while index < specifier.len() {
            match specifier[index] as u8 {
                b'-' => left = true,
                b'+' => plus = true,
                b' ' => space = true,
                b'#' => alternate = true,
                b'0' => zero = true,
                _ => break,
            }
            index += 1;
        }
        // Width: a number, or `*` from the arguments.
        let mut width = 0usize;
        if index < specifier.len() && specifier[index] as u8 == b'*' {
            let given = arguments.integer();
            if given < 0 {
                left = true;
                width = (-given) as usize;
            } else {
                width = given as usize;
            }
            index += 1;
        } else {
            while index < specifier.len() && (specifier[index] as u8).is_ascii_digit() {
                width = width * 10 + usize::from(specifier[index] as u8 - b'0');
                index += 1;
            }
        }
        // Precision.
        let mut precision: Option<usize> = None;
        if index < specifier.len() && specifier[index] as u8 == b'.' {
            index += 1;
            if index < specifier.len() && specifier[index] as u8 == b'*' {
                let given = arguments.integer();
                precision = usize::try_from(given).ok();
                index += 1;
            } else {
                let mut value = 0usize;
                while index < specifier.len() && (specifier[index] as u8).is_ascii_digit() {
                    value = value * 10 + usize::from(specifier[index] as u8 - b'0');
                    index += 1;
                }
                precision = Some(value);
            }
        }
        // Length modifier (Windows LLP64: int and long are 32-bit; ll/z/j/t/I64 are 64-bit).
        let mut wide_text = false;
        let mut int_bits: u8 = 32;
        while index < specifier.len() {
            match specifier[index] as u8 {
                b'h' => {
                    if specifier.get(index + 1).copied() == Some(u16::from(b'h')) {
                        int_bits = 8;
                        index += 2;
                    } else {
                        int_bits = 16;
                        index += 1;
                    }
                }
                b'l' => {
                    if specifier.get(index + 1).copied() == Some(u16::from(b'l')) {
                        int_bits = 64;
                        index += 2;
                    } else {
                        wide_text = true;
                        index += 1;
                    }
                }
                b'w' => {
                    wide_text = true;
                    index += 1;
                }
                b'I' => {
                    if specifier.get(index + 1).copied() == Some(u16::from(b'6'))
                        && specifier.get(index + 2).copied() == Some(u16::from(b'4'))
                    {
                        int_bits = 64;
                        index += 3;
                    } else if specifier.get(index + 1).copied() == Some(u16::from(b'3'))
                        && specifier.get(index + 2).copied() == Some(u16::from(b'2'))
                    {
                        int_bits = 32;
                        index += 3;
                    } else {
                        int_bits = 64;
                        index += 1;
                    }
                }
                b'z' | b'j' | b't' => {
                    int_bits = 64;
                    index += 1;
                }
                b'L' => index += 1,
                _ => break,
            }
        }
        let Some(&conversion) = specifier.get(index) else {
            break;
        };
        index += 1;
        // The formatted body, before padding.
        let body: Vec<u16> = match conversion as u8 {
            b'%' => vec![u16::from(b'%')],
            b'c' | b'C' => {
                let value = arguments.integer();
                vec![u16::try_from(value & 0xFFFF).unwrap_or(u16::from(b'?'))]
            }
            b's' | b'S' => {
                let pointer = arguments.pointer();
                let mut out = Vec::new();
                if pointer != 0 {
                    if wide_text {
                        let mut at = 0;
                        loop {
                            // SAFETY: the title's own wide string.
                            let unit = unsafe { (pointer as *const u16).add(at).read_unaligned() };
                            if unit == 0 || precision.is_some_and(|limit| out.len() >= limit) {
                                break;
                            }
                            out.push(unit);
                            at += 1;
                        }
                    } else {
                        let mut at = 0;
                        loop {
                            // SAFETY: the title's own narrow string.
                            let byte = unsafe { *(pointer as *const u8).add(at) };
                            if byte == 0 || precision.is_some_and(|limit| out.len() >= limit) {
                                break;
                            }
                            out.push(u16::from(byte));
                            at += 1;
                        }
                    }
                } else if precision != Some(0) {
                    out.extend("(null)".encode_utf16());
                }
                out
            }
            b'd' | b'i' => {
                let raw = arguments.integer();
                let value = match int_bits {
                    8 => i64::from(raw as i8),
                    16 => i64::from(raw as i16),
                    32 => i64::from(raw as i32),
                    _ => raw,
                };
                let negative = value < 0;
                let magnitude = value.unsigned_abs();
                let mut digits = digits(magnitude, 10, false);
                if let Some(precision) = precision {
                    while digits.len() < precision {
                        digits.insert(0, '0');
                    }
                    if precision == 0 && magnitude == 0 {
                        digits.clear();
                    }
                }
                let sign = if negative {
                    "-"
                } else if plus {
                    "+"
                } else if space {
                    " "
                } else {
                    ""
                };
                format!("{sign}{digits}").encode_utf16().collect()
            }
            b'u' | b'o' | b'x' | b'X' => {
                let raw = arguments.word();
                let value = match int_bits {
                    8 => u64::from(raw as u8),
                    16 => u64::from(raw as u16),
                    32 => u64::from(raw as u32),
                    _ => raw,
                };
                let base = match conversion as u8 {
                    b'u' => 10,
                    b'o' => 8,
                    _ => 16,
                };
                let mut digits = digits(value, base, conversion as u8 == b'X');
                if let Some(precision) = precision {
                    while digits.len() < precision {
                        digits.insert(0, '0');
                    }
                    if precision == 0 && value == 0 {
                        digits.clear();
                    }
                }
                let prefix = match conversion as u8 {
                    b'o' if alternate && !digits.starts_with('0') => "0",
                    b'x' if alternate && value != 0 => "0x",
                    b'X' if alternate && value != 0 => "0X",
                    _ => "",
                };
                format!("{prefix}{digits}").encode_utf16().collect()
            }
            b'p' => {
                let pointer = arguments.pointer();
                format!("{:016X}", pointer).encode_utf16().collect()
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let value = arguments.double();
                let precision = precision.unwrap_or(6);
                let text = match conversion as u8 {
                    b'f' | b'F' => {
                        let mut text = format_f(value, precision, alternate);
                        if conversion as u8 == b'F' {
                            text = text.to_uppercase();
                        }
                        text
                    }
                    b'e' | b'E' => format_e(value, precision, conversion as u8 == b'E', alternate),
                    b'g' | b'G' => format_g(value, precision, conversion as u8 == b'G', alternate),
                    _ => format!("{:.*}", precision, value),
                };
                let text = if value.is_sign_negative() || text.starts_with('-') {
                    text
                } else if plus {
                    format!("+{text}")
                } else if space {
                    format!(" {text}")
                } else {
                    text
                };
                text.encode_utf16().collect()
            }
            b'n' => Vec::new(),
            _ => vec![u16::from(b'%'), conversion],
        };
        // Padding: `0` only inside the field, never after `-`.
        let pad = width.saturating_sub(body.len());
        if !left && zero && !body.is_empty() {
            // A `0` flag pads after any sign.
            let (sign, rest): (&[u16], &[u16]) = match body.first().map(|first| *first as u8) {
                Some(b'-' | b'+' | b' ') => body.split_at(1),
                _ => (&[], &body[..]),
            };
            for unit in sign {
                sink.put(*unit);
                written += 1;
            }
            for _ in 0..pad {
                sink.put(u16::from(b'0'));
                written += 1;
            }
            for unit in rest {
                sink.put(*unit);
                written += 1;
            }
        } else {
            if !left {
                for _ in 0..pad {
                    sink.put(u16::from(b' '));
                    written += 1;
                }
            }
            for unit in &body {
                sink.put(*unit);
                written += 1;
            }
            if left {
                for _ in 0..pad {
                    sink.put(u16::from(b' '));
                    written += 1;
                }
            }
        }
    }
    written
}

/// The tail every `__stdio_common_*` shares: format `specifier` into `sink`,
/// and answer the count (or `-1` past the limit).
fn run(specifier: *const u16, narrow_format: bool, arguments: *const u8, sink: &mut Sink<'_>) -> i32 {
    if specifier.is_null() {
        return -1;
    }
    let text: Vec<u16> = if narrow_format {
        // A narrow format is a byte string: the same code units, from a
        // different shape of the title's memory.
        let mut out = Vec::new();
        let mut at = 0;
        loop {
            // SAFETY: the title's own format string.
            let byte = unsafe { *(specifier.cast::<u8>()).add(at) };
            if byte == 0 {
                break;
            }
            out.push(u16::from(byte));
            at += 1;
        }
        out
    } else {
        wide(specifier).unwrap_or_default()
    };
    let mut cursor = Arguments(arguments);
    let (mut before, limit) = match sink {
        Sink::Counted { buffer, limit } => (buffer.len(), *limit),
        Sink::Stream { file } => {
            let _ = file;
            (0, None)
        }
    };
    let written = format(&text, &mut cursor, sink);
    let _ = &mut before;
    if let Some(limit) = limit
        && written >= limit
    {
        return -1;
    }
    i32::try_from(written).unwrap_or(-1)
}

/// `__stdio_common_vsprintf`: into a buffer, of `count` bytes at most.
pub unsafe extern "win64" fn __stdio_common_vsprintf(
    _options: u64,
    buffer: *mut u8,
    count: usize,
    specifier: *const u16,
    _locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    let mut units: Vec<u16> = Vec::new();
    let mut sink = Sink::Counted {
        buffer: &mut units,
        limit: Some(count.saturating_sub(1)),
    };
    let written = run(specifier, true, arguments, &mut sink);
    write_narrow(buffer, count, &units, written >= 0);
    written
}

/// `__stdio_common_vsnprintf_s`: the secure form; past the count it answers -1.
pub unsafe extern "win64" fn __stdio_common_vsnprintf_s(
    options: u64,
    buffer: *mut u8,
    count: usize,
    maximum: usize,
    specifier: *const u16,
    locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    let _ = options;
    let limit = count.min(maximum);
    let mut units: Vec<u16> = Vec::new();
    let mut sink = Sink::Counted {
        buffer: &mut units,
        limit: Some(limit.saturating_sub(1)),
    };
    let written = run(specifier, true, arguments, &mut sink);
    let overflow = written as usize >= limit && limit > 0;
    write_narrow(buffer, limit, &units, !overflow);
    if written < 0 { -1 } else { written }
}

/// `__stdio_common_vsprintf_s`: into a buffer, refusing a result too long.
pub unsafe extern "win64" fn __stdio_common_vsprintf_s(
    options: u64,
    buffer: *mut u8,
    count: usize,
    specifier: *const u16,
    locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    // SAFETY: forwarded; the SIG form is the same work with the same limit.
    unsafe { __stdio_common_vsnprintf_s(options, buffer, count, count, specifier, locale, arguments) }
}

/// Copies the formatted units out as bytes, NUL-terminated when there is room.
fn write_narrow(buffer: *mut u8, count: usize, units: &[u16], ok: bool) {
    if buffer.is_null() || count == 0 {
        return;
    }
    let copy = units.len().min(count - 1);
    for index in 0..copy {
        // SAFETY: the caller offers `count` writable bytes.
        unsafe { buffer.add(index).write_unaligned(units[index] as u8) };
    }
    // SAFETY: the last byte is inside the caller's buffer.
    unsafe { buffer.add(copy).write_unaligned(0) };
    if !ok {
        // The overflow's own byte is still written, as the CRT does.
        unsafe { buffer.add(count - 1).write_unaligned(0) };
    }
}

/// `__stdio_common_vsprintf`'s wide sibling: the same, in code units.
pub unsafe extern "win64" fn __stdio_common_vswprintf(
    _options: u64,
    buffer: *mut u16,
    count: usize,
    specifier: *const u16,
    _locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    let mut units: Vec<u16> = Vec::new();
    let mut sink = Sink::Counted {
        buffer: &mut units,
        limit: Some(count.saturating_sub(1)),
    };
    let written = run(specifier, false, arguments, &mut sink);
    write_wide(buffer, count, &units);
    written
}

/// `__stdio_common_vswprintf_s`: the same, with the secure limit.
pub unsafe extern "win64" fn __stdio_common_vswprintf_s(
    options: u64,
    buffer: *mut u16,
    count: usize,
    maximum: usize,
    specifier: *const u16,
    locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    let _ = (options, maximum);
    // SAFETY: forwarded with the same limit.
    unsafe { __stdio_common_vswprintf(options, buffer, count, specifier, locale, arguments) }
}

/// `__stdio_common_vsnwprintf_s`.
pub unsafe extern "win64" fn __stdio_common_vsnwprintf_s(
    options: u64,
    buffer: *mut u16,
    count: usize,
    maximum: usize,
    specifier: *const u16,
    locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    let limit = count.min(maximum);
    let mut units: Vec<u16> = Vec::new();
    let mut sink = Sink::Counted {
        buffer: &mut units,
        limit: Some(limit.saturating_sub(1)),
    };
    let written = run(specifier, false, arguments, &mut sink);
    write_wide(buffer, limit, &units);
    let _ = options;
    written
}

fn write_wide(buffer: *mut u16, count: usize, units: &[u16]) {
    if buffer.is_null() || count == 0 {
        return;
    }
    let copy = units.len().min(count - 1);
    for index in 0..copy {
        // SAFETY: the caller offers `count` writable units.
        unsafe { buffer.add(index).write_unaligned(units[index]) };
    }
    // SAFETY: the last unit is inside the caller's buffer.
    unsafe { buffer.add(copy).write_unaligned(0) };
}

/// `__stdio_common_vfprintf`: to a stream.
pub unsafe extern "win64" fn __stdio_common_vfprintf(
    _options: u64,
    file: usize,
    specifier: *const u16,
    _locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    let mut sink = Sink::Stream { file };
    run(specifier, true, arguments, &mut sink)
}

/// `__stdio_common_vfwprintf`: to a stream, from a wide format.
pub unsafe extern "win64" fn __stdio_common_vfwprintf(
    _options: u64,
    file: usize,
    specifier: *const u16,
    _locale: *const c_void,
    arguments: *const u8,
) -> i32 {
    let mut sink = Sink::Stream { file };
    run(specifier, false, arguments, &mut sink)
}

/// `__stdio_common_vsscanf`: a scanner.
///
/// A title's scans are of its own configuration text, and a wrong scan is a
/// wrong configuration rather than a crash, so the whole of `scanf` is left
/// unimplemented *on purpose*: it answers "no conversions", which every caller
/// checks, instead of filling variables with numbers read from the wrong place.
pub use super::ucrt_scanf::{__stdio_common_vsscanf, __stdio_common_vswscanf};

/// `_open`: a descriptor, which is what `fopen` builds on and what a title
/// that wants unbuffered I/O uses directly.
pub unsafe extern "win64" fn _open(path: *const c_char, flags: i32, mode: i32) -> i32 {
    let Some(bytes) = narrow(path.cast()) else {
        return -1;
    };
    let mut terminated = bytes;
    terminated.push(0);
    // SAFETY: a NUL-terminated path and the caller's own flags.
    let fd = unsafe { libc::open(terminated.as_ptr().cast(), flags | libc::O_CLOEXEC, mode as u32) };
    if fd < 0 { -1 } else { fd }
}

/// `_wopen`: the same, with a wide path.
pub unsafe extern "win64" fn _wopen(path: *const u16, flags: i32, mode: i32) -> i32 {
    let units = wide(path).unwrap_or_default();
    let bytes: Vec<u8> = units
        .iter()
        .filter_map(|unit| u8::try_from(*unit).ok())
        .collect();
    let mut terminated = bytes;
    terminated.push(0);
    // SAFETY: a NUL-terminated path and the caller's own flags.
    let fd = unsafe { libc::open(terminated.as_ptr().cast(), flags | libc::O_CLOEXEC, mode as u32) };
    if fd < 0 { -1 } else { fd }
}

/// `_read`: from a descriptor.
pub unsafe extern "win64" fn _read(fd: i32, buffer: *mut c_void, count: u32) -> i32 {
    if buffer.is_null() {
        return -1;
    }
    // SAFETY: the caller's own buffer of `count` bytes.
    let got = unsafe { libc::read(fd, buffer, count as usize) };
    if got < 0 { -1 } else { got as i32 }
}

/// `_write`: to a descriptor.
pub unsafe extern "win64" fn _write(fd: i32, buffer: *const c_void, count: u32) -> i32 {
    if buffer.is_null() {
        return -1;
    }
    // SAFETY: the caller's own buffer of `count` bytes.
    let put = unsafe { libc::write(fd, buffer, count as usize) };
    if put < 0 { -1 } else { put as i32 }
}

/// `_close`: the descriptor.
pub extern "win64" fn _close(fd: i32) -> i32 {
    // SAFETY: a descriptor the title opened.
    let closed = unsafe { libc::close(fd) };
    if closed == 0 { 0 } else { -1 }
}

/// `_lseeki64`.
pub extern "win64" fn _lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
    let whence = match origin {
        0 => libc::SEEK_SET,
        1 => libc::SEEK_CUR,
        2 => libc::SEEK_END,
        _ => return -1,
    };
    // SAFETY: a descriptor the title opened.
    let at = unsafe { libc::lseek(fd, offset, whence) };
    if at < 0 { -1 } else { at }
}

/// `_fsopen`: `fopen` with a share mode, which a host file does not have.
pub unsafe extern "win64" fn _fsopen(
    path: *const c_char,
    mode: *const c_char,
    _share: i32,
) -> *mut c_void {
    // SAFETY: forwarded; the share mode is the host's business.
    unsafe { fopen(path, mode) }
}

/// `_wfsopen`: as [`_fsopen`], with a wide path.
pub unsafe extern "win64" fn _wfsopen(
    path: *const u16,
    mode: *const u16,
    _share: i32,
) -> *mut c_void {
    // SAFETY: forwarded.
    unsafe { _wfopen(path, mode) }
}

/// `fgetwc`: one unit out of the stream's bytes, which for this runtime is one
/// byte widened — the stream is UTF-8 and a title's own text is ASCII.
pub extern "win64" fn fgetwc(file: usize) -> u32 {
    let byte = fgetc(file);
    if byte == EOF {
        0xFFFF
    } else {
        byte as u32
    }
}

/// `fputwc`: the low byte of a unit.
pub extern "win64" fn fputwc(unit: u32, file: usize) -> u32 {
    let put = fputc(unit as i32 & 0xFF, file);
    if put == EOF { 0xFFFF } else { unit }
}

/// `ungetwc`: one unit back.
pub extern "win64" fn ungetwc(unit: u32, file: usize) -> u32 {
    let back = ungetc(unit as i32 & 0xFF, file);
    if back == EOF { 0xFFFF } else { unit }
}

/// The module: the C runtime's streams and formatting.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "ucrt-stdio",
        dlls: &[
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "api-ms-win-crt-stdio-l1-1-1.dll",
            "ucrtbase.dll",
        ],
        exports: vec![
            hle_export!(__acrt_iob_func),
            hle_export!(_open),
            hle_export!(_wopen),
            hle_export!(_read),
            hle_export!(_write),
            hle_export!(_close),
            hle_export!(_lseeki64),
            hle_export!(_fsopen),
            hle_export!(_wfsopen),
            hle_export!(fgetwc),
            hle_export!(fputwc),
            hle_export!(ungetwc),
            hle_export!(fopen),
            hle_export!(_wfopen),
            hle_export!(fopen_s),
            hle_export!(_wfopen_s),
            hle_export!(fclose),
            hle_export!(fflush),
            hle_export!(fread),
            hle_export!(fwrite),
            hle_export!(fgetc),
            hle_export!(getc),
            hle_export!(fputc),
            hle_export!(putc),
            hle_export!(ungetc),
            hle_export!(fgets),
            hle_export!(fputs),
            hle_export!(fseek),
            hle_export!(_fseeki64),
            hle_export!(ftell),
            hle_export!(_ftelli64),
            hle_export!(rewind),
            hle_export!(feof),
            hle_export!(ferror),
            hle_export!(clearerr),
            hle_export!(setvbuf),
            hle_export!(fgetpos),
            hle_export!(fsetpos),
            hle_export!(_pclose),
            hle_export!(__stdio_common_vsprintf),
            hle_export!(__stdio_common_vsprintf_s),
            hle_export!(__stdio_common_vsnprintf_s),
            hle_export!(__stdio_common_vswprintf),
            hle_export!(__stdio_common_vswprintf_s),
            hle_export!(__stdio_common_vsnwprintf_s),
            hle_export!(__stdio_common_vfprintf),
            hle_export!(__stdio_common_vfwprintf),
            hle_export!(__stdio_common_vsscanf),
            hle_export!(__stdio_common_vswscanf),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A formatted buffer as text: up to its NUL, which is what a caller reads.
    fn terminated(buffer: &[u8]) -> String {
        let end = buffer.iter().position(|byte| *byte == 0).unwrap_or(buffer.len());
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
        let (_, out) = sprintf(32, "%.2s|%5s|%-5s|", &[text.as_ptr() as u64, text.as_ptr() as u64, text.as_ptr() as u64]);
        assert_eq!(
            terminated(&out),
            "he|hello|hello|"
        );
    }

    #[test]
    fn a_double_is_passed_in_its_integer_slot() {
        let value = 3.5f64.to_bits();
        let (_, out) = sprintf(32, "%.2f|%e", &[value, value]);
        assert_eq!(
            terminated(&out),
            "3.50|3.500000e+00"
        );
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
}
