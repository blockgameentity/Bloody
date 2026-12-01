//! Export names, for crash reports: `module+0x39c5` is an address, while
//! `msvcp140.dll+0x39c5 (in <name>+0x1d)` is a function someone can read.
//!
//! Every image we map has an export directory, and its names are the only
//! symbols a shipping title carries: the build has no PDB here, so the
//! convention the title's own DLLs use for their public functions is the whole
//! symbol table. Reading it once at load and answering "which export is this
//! address inside" turns a stack of `module+rva` lines into something a person
//! can reason about — which is the difference between another disassembly and
//! an answer.
//!
//! Reading is bounded by the image's own size, because a report may be written
//! from a fault handler with a title context: nothing here may fault.

use parking_lot::RwLock;
use std::sync::LazyLock;

static IMAGES: LazyLock<RwLock<Vec<Image>>> = LazyLock::new(|| RwLock::new(Vec::new()));

/// One mapped image's exports, sorted by address.
struct Image {
    /// Where it was mapped, so a later address can be assigned to it.
    base: usize,
    /// Its extent, so an address outside it is somebody else's.
    size: usize,
    /// The exports, as `(address, name)`, ascending: `nearest` binary-searches.
    exports: Vec<(usize, Box<str>)>,
}

/// Reads the export directory of the image mapped at `base` (`size` bytes) and
/// remembers it for `nearest`.
///
/// Called where the image is registered with the unwinder, so an address in a
/// crash report can be named before any title code runs.
pub fn register(base: usize, size: usize) {
    let exports = unsafe { read_exports(base, size) };
    if exports.is_empty() {
        return;
    }
    let mut images = IMAGES.write();
    images.retain(|i| i.base != base);
    images.push(Image {
        base,
        size,
        exports,
    });
}

/// Forgets an image before its memory goes away.
pub fn forget(base: usize) {
    IMAGES.write().retain(|i| i.base != base);
}

/// The export `address` is inside, as its readable name and the distance from
/// its entry, when it is close enough that the two are plausibly one function.
///
/// Returns `None` for an address before every export, and for one further than
/// [`SPAN`] past an export's start: a `module+rva` that is honestly an offset
/// is better than a function name that is a lie.
pub fn nearest(address: usize) -> Option<(String, usize)> {
    nearest_within(address, SPAN)
}

/// The threshold `nearest` uses, exposed so a caller that also has a function
/// table can decide which of the two answers is the better one.
pub const SPAN: usize = 0x4000;

/// `nearest`, with the threshold named: `None` past `span` bytes from the
/// export's start.
pub fn nearest_within(address: usize, span: usize) -> Option<(String, usize)> {
    let images = IMAGES.try_read()?;
    let image = images
        .iter()
        .find(|i| (i.base..i.base.saturating_add(i.size)).contains(&address))?;
    let at = image
        .exports
        .partition_point(|(start, _)| *start <= address);
    if at == 0 {
        return None;
    }
    // The name is *not* demangled here.
    //
    // `nearest` is called from `locate`, which runs while a crash is being
    // reported -- on the faulting thread, with the title's stack half gone.
    // Demangling is a recursive-descent parser over whatever bytes the export
    // table happens to hold, and one malformed name took the report's own
    // stack out below the point where a report can be written (`Formatter::
    // width`, 0xc00000fd). A decorated name printed as it is costs a reader
    // one line of squinting; a demangler that overflows costs the report.
    let (start, name) = &image.exports[at - 1];
    let delta = address - start;
    (delta <= span).then(|| (name.to_string(), delta))
}

/// `base`'s export directory, as `(address, name)`, ascending by address.
///
/// # Safety
/// `base` is a mapped PE image of at least `size` readable bytes, and its
/// headers are the ones it was mapped with.
unsafe fn read_exports(base: usize, size: usize) -> Vec<(usize, Box<str>)> {
    // A reader that answers 0 outside the image, so a malformed directory is a
    // short list and not a fault: this runs while a crash is being reported.
    let word = |at: usize| -> usize {
        if at + 8 > size {
            return 0;
        }
        // SAFETY: inside the image, which the caller mapped.
        unsafe { std::ptr::read_unaligned((base + at) as *const u64) as usize }
    };
    let dword = |at: usize| -> u32 { (word(at) & 0xffff_ffff) as u32 };
    let nt = word(0x3c) & 0xffff_ffff;
    if word(0).wrapping_sub(0x5a4d) & 0xffff != 0 || nt + 0x18 + 0x88 > size {
        return Vec::new();
    }
    // IMAGE_OPTIONAL_HEADER64's first data directory: the export table's RVA
    // and size, at +112 from the optional header.
    let table = nt + 0x18 + 112;
    let rva = dword(table) as usize;
    if rva == 0 || rva + 40 > size {
        return Vec::new();
    }
    let count = dword(rva + 24) as usize; // NumberOfNames
    let functions = dword(rva + 28) as usize; // AddressOfFunctions
    let names = dword(rva + 32) as usize; // AddressOfNames
    let ordinals = dword(rva + 36) as usize; // AddressOfNameOrdinals
    if count == 0 || count > 1 << 16 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // Each entry is an RVA (a dword), not a word: the tables are counted
        // in 32-bit RVAs and reading a word would walk two at a time.
        let entry = |table: usize| dword(table + i * 4) as usize;
        let name_rva = entry(names);
        let function = functions + entry(ordinals) * 4;
        let function_rva = dword(function) as usize;
        if name_rva == 0 || name_rva >= size || function_rva == 0 {
            continue;
        }
        // The bytes are bounded to the image, and decoded *lossily*: an export
        // name that is not UTF-8 is still a name, and `from_utf8_unchecked`
        // here handed invalid `&str` to the demangler and to `format!`, which
        // walked off the end of the slice in `char_count` and faulted in our
        // own code -- the report's own attempt to name a frame, killing the
        // process before it could print.
        let name = unsafe {
            let at = (base + name_rva) as *const u8;
            let mut len = 0;
            while name_rva + len < size && *at.add(len) != 0 && len < 512 {
                len += 1;
            }
            String::from_utf8_lossy(std::slice::from_raw_parts(at, len))
        };
        out.push((base + function_rva, Box::from(name.as_ref())));
    }
    out.sort_by_key(|(address, _)| *address);
    out
}
