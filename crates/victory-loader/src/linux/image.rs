//! Mapping PE32+ images ourselves, as the Windows loader would: at the
//! preferred base or relocated on a 64 KiB boundary, section by section,
//! with each section's protection and the image's static TLS. Imports are
//! bound separately ([`LoadedImage::bind_imports`]).

use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr::NonNull;

use rustix::mm::{MapFlags, MprotectFlags, ProtFlags};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use anyhow::{Context, Result, bail, ensure};
use victory_pe::layout::{self, dir};
use victory_pe::{ImageInfo, ImportSymbol};

use super::{seh, teb, thread, tls, vm};
use crate::thunks::{ImportSite, ThunkBlock, TraceSite, UnimplementedPolicy};
use crate::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, Provenance, Resolution};

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_WRITE: u32 = 0x8000_0000;
const SCN_MEM_READ: u32 = 0x4000_0000;
/// The Windows allocation granularity: every image base is a multiple.
const GRANULE: usize = 0x1_0000;
/// `PAGE_EXECUTE_WRITECOPY`: what `VirtualQuery` reports as an image's
/// allocation protection.
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;

/// A title image mapped into this process. A clone names the same mapping
/// (no reference of its own): unload one copy only.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    base: usize,
    path: PathBuf,
    info: ImageInfo,
    tls_index: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingImport {
    pub dll: String,
    pub symbol: String,
}

/// Outcome of [`LoadedImage::bind_imports`].
#[derive(Debug, Default, Clone)]
pub struct BindReport {
    pub hle: usize,
    pub host: usize,
    pub title: usize,
    pub missing: Vec<MissingImport>,
}

/// Imports that capture or unwind the guest call stack directly (`capture_stub!`,
/// `setjmp`/`longjmp`, exception handlers). Wrapping them in a call-based trace
/// trampoline pushes a host return address with no `.pdata`, breaking SEH and
/// C++ exception unwinding.
fn is_stack_sensitive(symbol: &victory_pe::ImportSymbol) -> bool {
    let victory_pe::ImportSymbol::Name { name, .. } = symbol else {
        return false;
    };
    matches!(
        name.as_str(),
        "RaiseException"
            | "RaiseFailFastException"
            | "RtlUnwind"
            | "RtlUnwindEx"
            | "RtlCaptureContext"
            | "_CxxThrowException"
            | "longjmp"
            | "_setjmp"
            | "setjmp"
            | "__C_specific_handler"
            | "__CxxFrameHandler3"
            | "__CxxFrameHandler4"
            | "__GSHandlerCheck"
            | "__GSHandlerCheck_SEH"
            | "__GSHandlerCheck_EH4"
    )
}

/// `VICTORY_TRACE_CALLS=dll:<part>[,<part>...]`: only imports of DLLs whose
/// name contains one of the parts (any case) are traced. A title idling in a
/// menu fills the 4096-call ring with `QueryPerformanceCounter` and maths in
/// well under a second; the platform calls a stuck screen is waiting on
/// (`xgameruntime`, `xuser` ...) are what is worth keeping.
fn in_traced_dlls(dll: &str) -> bool {
    static PARTS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let parts = PARTS.get_or_init(|| {
        std::env::var("VICTORY_TRACE_CALLS")
            .ok()
            .and_then(|v| v.strip_prefix("dll:").map(str::to_owned))
            .map(|v| {
                v.split(',')
                    .map(|p| p.trim().to_ascii_lowercase())
                    .filter(|p| !p.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    let dll = dll.to_ascii_lowercase();
    parts.is_empty() || parts.iter().any(|p| dll.contains(p.as_str()))
}

/// Ultra-hot CRT, math, clock, lock, and TLS imports that fire millions of
/// times during boot and gameplay, drowning the 4096-entry call trace ring
/// while bouncing the global `NEXT` counter across all guest cores. Left
/// untraced unless `VICTORY_TRACE_CALLS=all`.
fn is_hot_noise(dll: &str, symbol: &victory_pe::ImportSymbol) -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ALL.get_or_init(|| std::env::var("VICTORY_TRACE_CALLS").is_ok_and(|v| v == "all")) {
        return false;
    }
    if dll.len() >= 20 && dll[..20].eq_ignore_ascii_case("api-ms-win-crt-math-") {
        return true;
    }
    let victory_pe::ImportSymbol::Name { name, .. } = symbol else {
        return false;
    };
    matches!(
        name.as_str(),
        "EnterCriticalSection"
            | "LeaveCriticalSection"
            | "TryEnterCriticalSection"
            | "AcquireSRWLockExclusive"
            | "AcquireSRWLockShared"
            | "ReleaseSRWLockExclusive"
            | "ReleaseSRWLockShared"
            | "TlsGetValue"
            | "TlsSetValue"
            | "FlsGetValue"
            | "FlsSetValue"
            | "GetCurrentThreadId"
            | "GetCurrentProcessId"
            | "GetCurrentProcessorNumber"
            | "GetLastError"
            | "SetLastError"
            | "QueryPerformanceCounter"
            | "QueryPerformanceFrequency"
            | "GetTickCount64"
            | "GetSystemTimeAsFileTime"
            | "GetSystemTimePreciseAsFileTime"
            | "SwitchToThread"
            | "EncodePointer"
            | "DecodePointer"
            | "IsDebuggerPresent"
            | "IsProcessorFeaturePresent"
            | "malloc"
            | "free"
            | "calloc"
            | "realloc"
            | "_msize"
            | "_aligned_malloc"
            | "_aligned_free"
            | "HeapAlloc"
            | "HeapFree"
            | "HeapReAlloc"
            | "HeapSize"
            | "memcpy"
            | "memmove"
            | "memset"
            | "memcmp"
            | "memchr"
            | "strlen"
            | "strnlen"
            | "wcslen"
            | "wcsnlen"
            | "strcmp"
            | "strncmp"
            | "_stricmp"
            | "_strnicmp"
            | "wcscmp"
            | "wcsncmp"
            | "strchr"
            | "strrchr"
            | "strstr"
            | "atoi"
            | "atol"
            | "atoll"
            | "strtol"
            | "strtoll"
            | "strtoul"
            | "strtoull"
            | "strtod"
            | "strtof"
            | "qsort"
            | "bsearch"
            | "tolower"
            | "toupper"
            | "isspace"
            | "isdigit"
            | "isalpha"
            | "isalnum"
    )
}

fn page_size() -> usize {
    // `rustix::param::page_size` is a cached read of the same value
    // `sysconf(_SC_PAGESIZE)` reports, without the call or the `unsafe`.
    rustix::param::page_size()
}

/// `size` bytes of fresh read-write memory at `at` exactly, or (`None`)
/// wherever the kernel likes on a 64 KiB boundary.
fn map(at: Option<usize>, size: usize) -> Option<usize> {
    let prot = ProtFlags::READ | ProtFlags::WRITE;
    let Some(at) = at else {
        // 64 KiB more, then the ends are cut off.
        // SAFETY: a fresh anonymous mapping; no existing memory is touched.
        let p = unsafe {
            rustix::mm::mmap_anonymous(
                std::ptr::null_mut(),
                size + GRANULE,
                prot,
                MapFlags::PRIVATE,
            )
        }
        .ok()?;
        let raw = p as usize;
        let base = raw.next_multiple_of(GRANULE);
        if base != raw {
            // SAFETY: `p` is our mapping, `base - raw` bytes at its start.
            unsafe { rustix::mm::munmap(p, base - raw).ok()? };
        }
        // SAFETY: `base + size` is inside our mapping, and the tail is
        // `raw + GRANULE - base` bytes from it.
        unsafe { rustix::mm::munmap((base + size) as *mut c_void, raw + GRANULE - base).ok()? };
        return Some(base);
    };
    // NOREPLACE never touches an existing mapping, so a taken address is a
    // refusal rather than a silent move.
    // SAFETY: FIXED_NOREPLACE never touches an existing mapping, so a taken
    // address is a refusal rather than a silent move.
    let p = unsafe {
        rustix::mm::mmap_anonymous(
            at as *mut c_void,
            size,
            prot,
            MapFlags::PRIVATE | MapFlags::FIXED_NOREPLACE,
        )
    }
    .ok()?;
    if p as usize == at {
        return Some(at);
    }
    // A kernel before 4.17 takes the address as a hint; that is not the
    // placement the loader needs, so give it back.
    // SAFETY: `p` is our fresh mapping.
    unsafe { rustix::mm::munmap(p, size).ok()? };
    None
}

/// Maps `original` (a PE32+ file read from `path`): copies its headers and
/// sections, relocates it if its preferred base is taken, gives it static
/// TLS and its sections' protections, and makes it known to the region
/// table and the exception dispatcher. Runs no title code.
pub fn load(original: &[u8], path: &Path) -> Result<LoadedImage> {
    let info = ImageInfo::parse(original)?;
    load_with(original, info, path)
}

/// Maps a [`crate::PreparedImage`]: the *patched* bytes, with the info of the
/// image they came from.
///
/// The two are not the same and both are needed. Prepared bytes carry the
/// title patches and have their entry point zeroed — that is what makes the
/// Windows loader treat the copy as a DLL it can map and call — so parsing the
/// info from them loses the entry point, and a Linux run then has nothing to
/// call. The original's info is the truth about the image; the patched bytes
/// are what runs.
pub fn load_prepared(prepared: &crate::PreparedImage, path: &Path) -> Result<LoadedImage> {
    load_with(&prepared.bytes, prepared.info.clone(), path)
}

/// Maps a file read-only so large executables are not copied into a `Vec` first.
pub fn map_file(path: &Path) -> Result<memmap2::Mmap> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: read-only mapping of a title executable that nothing modifies while running.
    unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))
}

/// [`load`] with the info given rather than parsed, which is what
/// [`load_prepared`] needs.
pub fn load_with(original: &[u8], info: ImageInfo, path: &Path) -> Result<LoadedImage> {
    load_with_patches(original, info, path, &[])
}

/// Maps `original` directly into memory and applies `patches` (`(rva, expect, write)`)
/// in-place before setting final section protections, avoiding the extra full-image
/// copy and Windows-only PE header rewrites of [`crate::prepare`].
pub fn load_with_patches(
    original: &[u8],
    info: ImageInfo,
    path: &Path,
    patches: &[(u32, Vec<u8>, Vec<u8>)],
) -> Result<LoadedImage> {
    let size = (info.size_of_image as usize).next_multiple_of(page_size());
    let opt = layout::optional_header_offset(original).context("no optional header")?;
    let headers = layout::read_u32(original, opt + 60).context("no SizeOfHeaders")? as usize;
    ensure!(
        headers <= size && headers <= original.len(),
        "headers do not fit the image"
    );
    let preferred = usize::try_from(info.image_base)?;
    let base = match map(Some(preferred), size) {
        Some(base) => base,
        None if info.has_relocations => map(None, size).context("mmap for the image failed")?,
        None => bail!("preferred base {preferred:#x} is taken and the image has no relocations"),
    };
    let unmap = || {
        // SAFETY: our mapping, not yet handed out.
        if let Some(p) = NonNull::new(base as *mut c_void) {
            // SAFETY: `p` is the mapping's start and `size` its length.
            unsafe { rustix::mm::munmap(p.cast().as_ptr(), size) }.ok();
        };
    };
    let mapped = (|| {
        // SAFETY: the mapping is `size` bytes, read-write and ours.
        let image = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, size) };
        image[..headers].copy_from_slice(&original[..headers]);
        for s in &info.sections {
            let len = match s.virtual_size {
                0 => s.file_size,
                vs => vs.min(s.file_size),
            } as usize;
            let (from, to) = (s.file_offset as usize, s.rva as usize);
            let data = original.get(from..from + len).with_context(|| {
                format!(
                    "section {} runs past the file",
                    s.name.trim_end_matches('\0')
                )
            })?;
            image
                .get_mut(to..to + len)
                .with_context(|| {
                    format!(
                        "section {} runs past the image",
                        s.name.trim_end_matches('\0')
                    )
                })?
                .copy_from_slice(data);
        }
        if base != preferred {
            relocate(image, original, base.wrapping_sub(preferred) as u64)?;
        }
        for (rva, old, new) in patches {
            ensure!(
                old.len() == new.len() && !new.is_empty(),
                "a title patch's old and new bytes differ in length"
            );
            let at = *rva as usize;
            ensure!(
                image.get(at..at + old.len()) == Some(old.as_slice()),
                "a title patch's expected bytes are not there (another build?)"
            );
        }
        for (rva, _, new) in patches {
            let at = *rva as usize;
            image[at..at + new.len()].copy_from_slice(new);
        }
        Ok(())
    })();
    if let Err(e) = mapped {
        unmap();
        return Err(e);
    }
    let tls_index = match &info.tls {
        // SAFETY: mapped and relocated just now; no title code runs yet.
        Some(t) => match unsafe { tls::add(base, t.directory_rva, !info.is_dll()) } {
            Ok(index) => Some(index),
            Err(e) => {
                unmap();
                return Err(e);
            }
        },
        None => None,
    };
    let loaded = LoadedImage {
        base,
        path: path.to_owned(),
        info,
        tls_index,
    };
    vm::adopt(base, size, PAGE_EXECUTE_WRITECOPY);
    loaded.protect(headers);
    seh::register_image(base, size);
    if let Some(file) = path.file_name() {
        seh::name_image(base, &file.to_string_lossy());
    }
    // The exe: `GetModuleHandle(NULL)` and new threads' default stack.
    if !loaded.info.is_dll() {
        teb::set_image_base(base);
        thread::set_default_stack(usize::try_from(loaded.info.stack_reserve).unwrap_or(usize::MAX));
    }
    tracing::info!(
        base = format_args!("{base:#x}"),
        preferred = format_args!("{preferred:#x}"),
        tls_index = ?loaded.tls_index,
        path = %loaded.path.display(),
        "image mapped"
    );
    thread::mapped(&loaded);
    Ok(loaded)
}

/// Reads and maps the image at `path` (see [`load`]).
///
/// The file is *mapped* rather than read: a title's main image is tens of
/// megabytes, and `load` only ever looks at it, so `fs::read` would copy the
/// whole thing through a `Vec` for nothing. A read-only mapping is the same
/// bytes at the same cost as the page cache already paid, and the file
/// cannot change under us because a title's image is not something the
/// title rewrites.
pub fn load_file(path: &Path) -> Result<LoadedImage> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: the mapping is read-only, and a title's image file is not
    // modified while it is running — the same assumption `fs::read` makes
    // about the contents it copies.
    let original = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("mapping {}", path.display()))?;
    load(&original, path).with_context(|| format!("loading {}", path.display()))
}

/// Applies the base relocations of `original` to `image`, mapped `delta`
/// bytes from its preferred base.
fn relocate(image: &mut [u8], original: &[u8], delta: u64) -> Result<()> {
    const ABSOLUTE: u16 = 0;
    const HIGHLOW: u16 = 3;
    const DIR64: u16 = 10;
    // What the table actually writes. A 64-bit image may name HIGHLOW for
    // every one of its entries (a console title does), and then the field at
    // the target is a 32-bit delta rather than a pointer: reading it as eight
    // bytes takes the neighbouring dword with it and writes both back.
    let declared = ImageInfo::parse(original)
        .ok()
        .and_then(|info| info.relocation_type);
    let at = layout::data_directory_offset(original, dir::BASERELOC).context("no relocations")?;
    let rva = layout::read_u32(original, at).context("no relocations")? as usize;
    let len = layout::read_u32(original, at + 4).context("no relocations")? as usize;
    let table = image
        .get(rva..rva + len)
        .context("relocation table outside the image")?
        .to_vec();
    let mut at = 0;
    while at + 8 <= table.len() {
        let page = u32::from_le_bytes(table[at..at + 4].try_into()?) as usize;
        let block = u32::from_le_bytes(table[at + 4..at + 8].try_into()?) as usize;
        ensure!(
            block >= 8 && at + block <= table.len(),
            "bad relocation block at {at:#x}"
        );
        for entry in table[at + 8..at + block].as_chunks::<2>().0 {
            let entry = u16::from_le_bytes([entry[0], entry[1]]);
            let target = page + usize::from(entry & 0xFFF);
            let named = entry >> 12;
            if named == ABSOLUTE {
                continue;
            }
            let (kind, width) = match (named, declared) {
                // The table's own type wins over the entry's, which is
                // padding-of-the-same-width when the two disagree little.
                (_, Some(declared)) if declared == DIR64 => (DIR64, 8),
                (_, Some(declared)) if declared == HIGHLOW => (HIGHLOW, 4),
                (DIR64, _) => (DIR64, 8),
                (HIGHLOW, _) => (HIGHLOW, 4),
                (other, _) => bail!("unsupported relocation type {other}"),
            };
            let field = image
                .get_mut(target..target + width)
                .context("relocation outside the image")?;
            if kind == DIR64 {
                let v = u64::from_le_bytes(field[..8].try_into()?).wrapping_add(delta);
                field.copy_from_slice(&v.to_le_bytes());
            } else {
                let v = u32::from_le_bytes(field[..4].try_into()?).wrapping_add(delta as u32);
                field.copy_from_slice(&v.to_le_bytes());
            }
        }
        at += block;
    }
    Ok(())
}

/// What `VirtualQuery` reports for a section, as on Windows: writable
/// image pages are copy-on-write until written.
fn windows_protection(characteristics: u32) -> u32 {
    match (
        characteristics & SCN_MEM_EXECUTE != 0,
        characteristics & SCN_MEM_WRITE != 0,
    ) {
        (true, true) => PAGE_EXECUTE_WRITECOPY,
        (true, false) => 0x20,  // PAGE_EXECUTE_READ
        (false, true) => 0x08,  // PAGE_WRITECOPY
        (false, false) => 0x02, // PAGE_READONLY
    }
}

fn native_protection(characteristics: u32) -> ProtFlags {
    let mut prot = ProtFlags::READ;
    if characteristics & SCN_MEM_WRITE != 0 {
        prot |= ProtFlags::WRITE;
    }
    if characteristics & SCN_MEM_EXECUTE != 0 {
        prot |= ProtFlags::EXEC;
    }
    prot
}

/// Maps the DLLs the title ships in `title_dir` that `main` imports,
/// directly or through each other, in initialisation order (dependencies
/// first). Only DLL names `wanted` accepts are considered, so DLLs the host
/// or our runtime provide stay with them. File names are matched without
/// regard to case. Imports are not bound. `_cache_dir` is unused on Linux
/// (Windows writes prepared copies there).
pub fn load_title_dlls(
    main: &ImageInfo,
    title_dir: &Path,
    _cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    map_imports(main, title_dir, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

/// Maps the DLL `name` from `title_dir` like [`load_title_dlls`] does, with
/// the title DLLs it imports (dependencies first, `name` last); empty if
/// `wanted` refuses it or the folder has no such file. For DLLs a title
/// loads itself; `wanted` must refuse those already mapped.
pub fn load_title_dll(
    name: &str,
    title_dir: &Path,
    _cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    map_dll(name, title_dir, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

fn map_imports(
    info: &ImageInfo,
    dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        map_dll(&module.dll, dir, wanted, seen, loaded)?;
    }
    Ok(())
}

fn map_dll(
    name: &str,
    dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    let name = name.to_ascii_lowercase();
    if !seen.insert(name.clone()) || !wanted(&name) {
        return Ok(());
    }
    let Some(path) = find_file(dir, &name) else {
        return Ok(());
    };
    let image = load_file(&path)?;
    map_imports(&image.info, dir, wanted, seen, loaded)?;
    loaded.push((name, image));
    Ok(())
}

/// The file in `dir` called `name`, whatever its case, as on Windows.
pub fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    let exact = dir.join(name);
    if exact.is_file() {
        return Some(exact);
    }
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .find(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(name))
        })
        .map(|e| e.path())
        .filter(|p| p.is_file())
}

/// The export `name` of the PE image mapped at `base`, read from its
/// export directory in memory (`GetProcAddress` on a module handle); a
/// forwarder is `None`.
///
/// # Safety
/// `base` is the base of a mapped PE32+ image.
pub unsafe fn export_at(base: usize, name: &str) -> Option<usize> {
    // SAFETY: the caller's image; every offset read is one the PE format
    // puts inside its headers or its export directory.
    unsafe {
        let at = |rva: usize| base + rva;
        let u32_at = |a: usize| (a as *const u32).read_unaligned() as usize;
        let nt = at(u32_at(at(0x3c)));
        // OptionalHeader at +0x18, DataDirectory[0] at +0x70 of it.
        let (dir, dir_size) = (u32_at(nt + 0x88), u32_at(nt + 0x8c));
        if dir == 0 {
            return None;
        }
        let names = u32_at(at(dir + 0x18));
        let (functions, name_rvas, ordinals) = (
            u32_at(at(dir + 0x1c)),
            u32_at(at(dir + 0x20)),
            u32_at(at(dir + 0x24)),
        );
        let i = (0..names).find(|&i| {
            let s = std::ffi::CStr::from_ptr(at(u32_at(at(name_rvas + 4 * i))) as *const _);
            s.to_bytes() == name.as_bytes()
        })?;
        let ordinal = (at(ordinals + 2 * i) as *const u16).read_unaligned() as usize;
        let rva = u32_at(at(functions + 4 * ordinal));
        (rva != 0 && !(dir..dir + dir_size).contains(&rva)).then(|| at(rva))
    }
}

/// Resolves through `inner`, then through the exports of the title's DLLs.
pub struct WithTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [(String, LoadedImage)],
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        self.dlls
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol(symbol))
            .map_or(Resolution::Missing, |address| Resolution::Found {
                address,
                provenance: Provenance::Title,
            })
    }
}

impl LoadedImage {
    pub fn base(&self) -> usize {
        self.base
    }

    /// Parsed from the original image (imports, entry point, TLS callbacks).
    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// The image's static TLS index, if it has a TLS directory.
    pub fn tls_index(&self) -> Option<u32> {
        self.tls_index
    }

    /// Address of an export of the image, if it has one by that name.
    pub fn export(&self, name: &str) -> Option<usize> {
        let e = self
            .info
            .exports
            .iter()
            .find(|e| e.name.as_deref() == Some(name))?;
        // ponytail: forwarded exports resolve to nothing; follow `e.forward` if a title DLL has one we need.
        Some(self.base + e.rva? as usize)
    }

    /// Address of an export, by name or ordinal.
    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        match symbol {
            ImportSymbol::Name { name, .. } => self.export(name),
            ImportSymbol::Ordinal(o) => self
                .info
                .exports
                .iter()
                .find(|e| e.ordinal == *o)
                .and_then(|e| Some(self.base + e.rva? as usize)),
        }
    }

    /// Fills every IAT slot of the image.
    ///
    /// Each import goes to `resolver`; whatever it cannot resolve gets an
    /// unimplemented-import stub that behaves according to `policy`.
    pub fn bind_imports(
        &self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut report = BindReport::default();
        let mut slots: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut unresolved: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        // Tracing: when asked for, every HLE import is bound through a stub
        // that records the call before jumping to the export. That is the only
        // way to see which of hundreds of imports the title was inside when it
        // stopped -- a bound import is otherwise a raw address, and four boot
        // diagnoses were guesses at the disassembly because of it.
        // The critical-path recorder (`VICTORY_CRIT_PATH`) wraps imports too: every one (the hot CRT, lock, allocator and clock
        // imports the call trace leaves alone included) unless `VICTORY_CRIT_HLE=cold|0`. Decided here, on an ordinary stack.
        let crit_mode = victory_core::critpath::hle_mode();
        if crit_mode != victory_core::critpath::HleMode::Off {
            victory_core::critpath::register_image(self.base as u64, u64::from(self.info.size_of_image), &crate::trace_crit::image_file_name(&self.path));
        }
        // `Sleep(0)` spin loops (the title's fence wait): the recorder names them, `VICTORY_FENCE_SPIN_PARK` parks them. Read once, here.
        let spin_hook = victory_core::critpath::park::decide() || victory_core::critpath::on();
        let mut trace_block = if crate::thunks::tracing() || crit_mode != victory_core::critpath::HleMode::Off || spin_hook {
            Some(ThunkBlock::new_for_trace(4096)?)
        } else {
            None
        };
        let mut override_block: Option<ThunkBlock> = None;
        // Delay-load slots are bound eagerly too, so the title's own
        // delay-load helper never runs.
        for module in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &module.entries {
                let sym_name = entry.symbol.to_string();
                if let Some(ret_val) = crate::thunks::hle_ret_override(&module.dll, &sym_name) {
                    let block = match override_block.as_mut() {
                        Some(b) => b,
                        None => override_block.insert(ThunkBlock::new(64)?),
                    };
                    let stub = block.emit_ret_const(ret_val)?;
                    println!(
                        "hle override   {}!{} -> {ret_val:#x} (VICTORY_HLE_RET)",
                        module.dll, sym_name
                    );
                    report.hle += 1;
                    slots.push((entry.iat_slot_rva, stub));
                    continue;
                }
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            Provenance::Host => report.host += 1,
                            Provenance::Title => report.title += 1,
                        }
                        let hot = is_hot_noise(&module.dll, &entry.symbol);
                        let ring = crate::thunks::tracing() && !hot && in_traced_dlls(&module.dll);
                        let crit = match crit_mode {
                            victory_core::critpath::HleMode::Off => false,
                            victory_core::critpath::HleMode::Cold => !hot,
                            victory_core::critpath::HleMode::All => true,
                        };
                        let spin = spin_hook && crate::trace_crit::SpinImport::of(&entry.symbol.to_string()) != crate::trace_crit::SpinImport::None;
                        let address = match trace_block.as_mut() {
                            Some(block)
                                if provenance == Provenance::Hle
                                    && !is_stack_sensitive(&entry.symbol)
                                    && (ring || crit || spin) =>
                            {
                                let name: &'static str = Box::leak(
                                    format!("{}!{}", module.dll, entry.symbol).into_boxed_str(),
                                );
                                let mut site = TraceSite::new(name, address);
                                site.ring = ring;
                                site.quiet = crate::trace_quiet::of(name);
                                if crit {
                                    site.record_for_critpath();
                                }
                                if spin {
                                    site.watch_spins();
                                }
                                let site: &'static TraceSite = Box::leak(Box::new(site));
                                block.emit_trace(site)?
                            }
                            _ => address,
                        };
                        slots.push((entry.iat_slot_rva, address));
                    }
                    Resolution::Missing => {
                        unresolved.push((entry.iat_slot_rva, &module.dll, &entry.symbol));
                    }
                }
            }
        }

        if !unresolved.is_empty() {
            let mut block = ThunkBlock::new(unresolved.len())?;
            for (slot, dll, symbol) in unresolved {
                let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
                    dll: dll.to_owned(),
                    symbol: symbol.to_string(),
                    policy,
                    calls: AtomicU64::new(0),
                }));
                slots.push((slot, block.emit(site)?));
                report.missing.push(MissingImport {
                    dll: site.dll.clone(),
                    symbol: site.symbol.clone(),
                });
            }
            block.seal()?;
        }

        if let Some(block) = override_block {
            block.seal()?;
        }
        if let Some(block) = trace_block {
            block.seal()?;
        }
        self.write_slots(&slots)?;
        tracing::info!(
            hle = report.hle,
            host = report.host,
            missing = report.missing.len(),
            "imports bound"
        );
        Ok(report)
    }

    /// The protection of the section holding `rva` (headers: read-only).
    ///
    /// A range past the last section that *contains* `rva` is the image's
    /// zero-filled tail, which is not a section at all: it is mapped
    /// read-write, because that is where a title puts objects it makes at
    /// run time (its own image's `.data` extent ends before its
    /// `SizeOfImage`). Reporting the last section's protection for it would
    /// claim read-only or execute-only over memory the title writes.
    fn protection_at(&self, rva: usize) -> ProtFlags {
        self.info
            .sections
            .iter()
            .rev()
            .find(|s| {
                let len = match s.virtual_size {
                    0 => s.file_size,
                    vs => vs,
                } as usize;
                rva >= s.rva as usize && rva < s.rva as usize + len
            })
            .map_or(ProtFlags::READ | ProtFlags::WRITE, |s| {
                native_protection(s.characteristics)
            })
    }

    /// Headers read-only, then each section's own protection, also as the
    /// region table records it. A page two sections share takes the later
    /// one's.
    fn protect(&self, headers: usize) {
        let page = page_size();
        let set = |rva: usize, len: usize, characteristics: u32| {
            let prot = native_protection(characteristics);
            let start = (self.base + rva) & !(page - 1);
            let end = (self.base + rva + len).next_multiple_of(page);
            vm::adopt(start, end - start, windows_protection(characteristics));
            // `rustix` reports the errno through `io::Error` and takes the
            // range as a pointer, so the `unsafe` is the same one call and
            // the failure message no longer reads `last_os_error`.
            let Some(p) = NonNull::new(start as *mut c_void) else {
                return;
            };
            let mprot = MprotectFlags::from_bits_truncate(prot.bits());
            if prot == ProtFlags::READ | ProtFlags::EXEC {
                super::emulate_patch::note_code(start, end);
            }
            // SAFETY: [start, end) is inside our mapping of the image.
            if let Err(e) = unsafe { rustix::mm::mprotect(p.cast().as_ptr(), end - start, mprot) } {
                tracing::warn!(rva, len, "mprotect of an image range failed: {e}");
            }
        };
        set(0, headers, SCN_MEM_READ);
        let size = self.info.size_of_image as usize;
        for s in &self.info.sections {
            let rva = s.rva as usize;
            let len = match s.virtual_size {
                0 => s.file_size,
                vs => vs,
            } as usize;
            if rva < size && len != 0 {
                set(rva, len.min(size - rva), s.characteristics);
            }
        }
        // `SizeOfImage` can end past the last section: what is left is the
        // zero-filled tail. No section covers it, so without this it keeps
        // whatever the mapping started with rather than the read-write a
        // title expects of image bytes it makes up at run time. It is data,
        // not code: read and write.
        let mut end_of_sections = 0usize;
        for s in &self.info.sections {
            let len = match s.virtual_size {
                0 => s.file_size,
                vs => vs,
            } as usize;
            end_of_sections = end_of_sections.max(s.rva as usize + len);
        }
        if end_of_sections < size {
            set(
                end_of_sections,
                size - end_of_sections,
                SCN_MEM_READ | SCN_MEM_WRITE,
            );
        }
    }

    /// Makes each slot's page writable just long enough to write it: import
    /// tables sit in sections of differing protection.
    fn write_slots(&self, slots: &[(u32, usize)]) -> Result<()> {
        let page = page_size();
        for &(rva, address) in slots {
            ensure!(
                rva as usize + 8 <= self.info.size_of_image as usize,
                "IAT slot {rva:#x} outside the image"
            );
            let slot = (self.base + rva as usize) as *mut u64;
            let start = slot as usize & !(page - 1);
            let len = (slot as usize + 8).next_multiple_of(page) - start;
            let old = self.protection_at(start - self.base);
            let Some(p) = NonNull::new(start as *mut c_void) else {
                bail!("IAT slot {rva:#x} at a null address");
            };
            let writable = MprotectFlags::from_bits_truncate((old | ProtFlags::WRITE).bits());
            // SAFETY: pages of our image mapping, inside it by construction.
            unsafe { rustix::mm::mprotect(p.cast().as_ptr(), len, writable) }
                .with_context(|| format!("mprotect(IAT slot {rva:#x})"))?;
            // SAFETY: inside the image, now writable; the PE format aligns slots.
            unsafe { slot.write_volatile(address as u64) };
            let restore = MprotectFlags::from_bits_truncate(old.bits());
            // SAFETY: restoring the protection this function just changed,
            // over the same range it changed it in.
            unsafe { rustix::mm::mprotect(p.cast().as_ptr(), len, restore) }
                .with_context(|| format!("restoring the protection of IAT slot {rva:#x}"))?;
        }
        Ok(())
    }

    /// Calls the image's TLS callbacks with `reason` (e.g. `DLL_PROCESS_ATTACH`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first, and the calling thread
    /// attached (a guest thread, or `attach_current`).
    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, std::ptr::null_mut()) }
    }

    /// # Safety
    /// See [`Self::run_tls_callbacks`].
    unsafe fn tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else { return };
        for &rva in &tls.callback_rvas {
            type TlsCallback = unsafe extern "win64" fn(usize, u32, *mut c_void);
            // SAFETY: the RVA came from the image's own TLS directory.
            let callback: TlsCallback = unsafe { std::mem::transmute(self.base + rva as usize) };
            // TLS callbacks run before the entry point and are where a title
            // sets up the structures its entry needs. One that runs and does
            // nothing, or does not run at all, is invisible in every other
            // diagnostic, so the pair is logged: a boot that fails in the
            // first milliseconds should be able to say whether they happened.
            if std::env::var_os("VICTORY_TLS_TRACE").is_some() {
                tracing::warn!(
                    rva = format_args!("{rva:#x}"),
                    reason,
                    "TLS callback entering"
                );
            }
            // SAFETY: the caller guarantees imports are bound.
            unsafe { callback(self.base, reason, reserved) };
            if std::env::var_os("VICTORY_TLS_TRACE").is_some() {
                tracing::warn!(
                    rva = format_args!("{rva:#x}"),
                    reason,
                    "TLS callback returned"
                );
            }
        }
    }

    /// Initialises a DLL as the Windows loader would: its TLS callbacks,
    /// then `DllMain(DLL_PROCESS_ATTACH)`. From then on it hears of every
    /// thread start and end on guest threads.
    ///
    /// # Safety
    /// Runs title code on the calling thread, which must be attached.
    /// Imports must be bound first, and the DLLs this one depends on
    /// attached.
    pub unsafe fn attach(&self) -> Result<()> {
        // SAFETY: forwarded from the caller.
        if unsafe { self.notify(DLL_PROCESS_ATTACH, true, std::ptr::null_mut()) } == Some(0) {
            bail!("DllMain returned FALSE");
        }
        thread::attached(self.base);
        Ok(())
    }

    /// `DLL_PROCESS_DETACH` as `FreeLibrary` sends it (TLS callbacks, then
    /// `DllMain`); the image hears of no more threads.
    ///
    /// # Safety
    /// Runs title code. The image must have been attached (or its attach
    /// failed), and no other thread may be using it.
    pub unsafe fn detach(&self) {
        thread::detached(self.base);
        // SAFETY: forwarded from the caller.
        unsafe { self.notify(DLL_PROCESS_DETACH, true, std::ptr::null_mut()) };
    }

    /// Runs the image's TLS callbacks with `reason`, then, if `dll_main` and
    /// the image is a DLL with an entry point, its `DllMain`, whose result
    /// is returned. `reserved` is the entry points' third argument.
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub(crate) unsafe fn notify(
        &self,
        reason: u32,
        dll_main: bool,
        reserved: *mut c_void,
    ) -> Option<i32> {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, reserved) };
        if !dll_main || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        type DllMain = unsafe extern "win64" fn(usize, u32, *mut c_void) -> i32;
        // SAFETY: the entry RVA came from the original image header.
        let main: DllMain =
            unsafe { std::mem::transmute(self.base + self.info.entry_rva as usize) };
        // SAFETY: forwarded from the caller.
        Some(unsafe { main(self.base, reason, reserved) })
    }

    /// Starts the title: on a new guest thread with the stack size from the
    /// image header, attaches `dlls` in order (see [`Self::attach`]), runs
    /// the image's TLS callbacks (`DLL_PROCESS_ATTACH`), then its entry
    /// point. Returns the thread so the caller can join it; its result is
    /// the entry point's, or the code given to `ExitThread`.
    ///
    /// # Safety
    /// Runs title code. Imports of the image and of `dlls` must be bound.
    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("image has no entry point");
        }
        let stack = usize::try_from(self.info.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(1 << 20);
        thread::builder(stack)
            .name("title-main".into())
            .spawn(move || {
                let mut failed = None;
                let code = thread::run_guest(
                    || {},
                    || {
                        for (name, dll) in &dlls {
                            // SAFETY: forwarded from the caller of `spawn_main`.
                            if let Err(e) = unsafe { dll.attach() } {
                                failed = Some(e.context(format!("attaching {name}")));
                                return 0;
                            }
                        }
                        // SAFETY: forwarded from the caller of `spawn_main`.
                        unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                        thread::attached(self.base);
                        type Entry = unsafe extern "win64" fn(*mut c_void) -> u32;
                        // SAFETY: the entry RVA came from the original image header.
                        let entry: Entry = unsafe {
                            std::mem::transmute(self.base + self.info.entry_rva as usize)
                        };
                        // SAFETY: forwarded from the caller of `spawn_main`.
                        unsafe { entry(std::ptr::null_mut()) }
                    },
                );
                failed.map_or(Ok(code), Err)
            })
            .context("spawning title main thread")
    }

    /// Unmaps the image.
    ///
    /// # Safety
    /// No title code may be running or run later, and no pointer into the
    /// image may be used afterwards.
    pub unsafe fn unload(self) {
        thread::unmapped(self.base);
        seh::unregister_image(self.base);
        vm::forget(self.base);
        if let Some(index) = self.tls_index {
            tls::remove(index);
        }
        let size = (self.info.size_of_image as usize).next_multiple_of(page_size());
        // SAFETY: guaranteed by the caller.
        if let Some(p) = NonNull::new(self.base as *mut c_void) {
            // SAFETY: `p` is the mapping's start and `size` its length.
            unsafe { rustix::mm::munmap(p.cast().as_ptr(), size) }.ok();
        };
    }
}

#[cfg(test)]
mod hot_noise_tests {
    use super::*;
    use victory_pe::ImportSymbol;

    fn sym(name: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: name.to_owned(),
        }
    }

    #[test]
    fn hot_noise_filters_crt_math_and_clocks_but_keeps_sync_and_io() {
        assert!(is_hot_noise("api-ms-win-crt-math-l1-1-0.dll", &sym("exp2f")));
        assert!(is_hot_noise("API-MS-WIN-CRT-MATH-L1-1-0.DLL", &sym("fmodf")));
        assert!(is_hot_noise("api-ms-win-core-profile-l1-1-0.dll", &sym("QueryPerformanceCounter")));
        assert!(is_hot_noise("kernel32.dll", &sym("GetTickCount64")));
        assert!(!is_hot_noise("api-ms-win-core-synch-l1-1-0.dll", &sym("WaitForSingleObject")));
        assert!(!is_hot_noise("api-ms-win-core-synch-l1-1-0.dll", &sym("SetEvent")));
        assert!(!is_hot_noise("api-ms-win-core-file-l1-1-0.dll", &sym("ReadFile")));
    }
}
