//! A short-lived snapshot of `/proc/self/maps`.
//!
//! `resource::readable_end` asks "how far is this address readable" for every
//! texture a descriptor stamps, and a title process has tens of thousands of
//! mappings: re-reading and parsing the file per question cost seconds per
//! publish once the title streamed (the render thread's frames fell from
//! ~500/s to ~10/s). The rows are kept for [`TTL`]; a question the snapshot
//! cannot answer is asked again on a fresh one.
//!
//! **Title memory the XMem allocator mapped is not asked here at all**: the
//! allocator registers a [`Probe`] ([`set_title_memory_readable`]) that answers
//! from its own books (its arenas, minus the ranges it or the title made
//! inaccessible), in one ordered lookup and no file read. Only addresses the
//! probe does not know (`Probe::Unknown`: the host heap, the loader's images,
//! thread stacks) fall through to the file. `VICTORY_READABLE_PROBE=0` ignores
//! the probe; `VICTORY_READABLE_PROBE=check` asks both, answers as the file
//! does and counts where they differ ([`counts`]).

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant};

/// What the title memory manager says about one address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// Readable from the address up to (not including) this one.
    Readable(u64),
    /// In memory it manages, and not readable.
    Unreadable,
    /// Not memory it manages: ask the host.
    Unknown,
}

static PROBE: OnceLock<fn(u64) -> Probe> = OnceLock::new();

/// Registers the title memory manager's answer (the first registration
/// stays).
pub fn set_title_memory_readable(probe: fn(u64) -> Probe) {
    let _ = PROBE.set(probe);
}

/// Registers snapshot providers for the Blood Eytzinger `readable_end` path
/// (`VICTORY_BLOOD_RANGE_SCAN=1`).
pub fn set_title_memory_readable_snapshots(
    maps_gen: fn() -> u64,
    maps_snap: fn() -> (u64, Vec<(u64, u64)>),
    holes_gen: fn() -> u64,
    holes_snap: fn() -> (u64, Vec<(u64, u64)>),
) {
    crate::resource::range_blood::set_readable_snapshot_providers(maps_gen, maps_snap, holes_gen, holes_snap);
}

/// Questions answered by the probe, by the file, and (in `check` mode) the
/// probe against the file: it saw less readable memory (harmless: a texture
/// is made on a later bind), more (a bug: a host read there would fault),
/// said unreadable where the file said readable, or the reverse.
static ASKED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Questions the probe answered (slot 0 of `ASKED`, kept per thread: every `readable_end` of five job threads adds one).
static PROBED: crate::sharded::Sharded = crate::sharded::Sharded::new();
/// Questions that fell through to the host mapping lookup (slot 1 of `ASKED`, kept per thread).
static FILE_ASKED: crate::sharded::Sharded = crate::sharded::Sharded::new();
const NAMES: [&str; 6] = ["probe", "file", "check_shorter", "check_longer", "check_probe_no", "check_probe_yes"];

/// `(name, count)` of the counters above.
pub(crate) fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    NAMES.iter().zip(&ASKED).enumerate().map(|(i, (n, a))| {
        let v = match i {
            0 => PROBED.get(),
            1 => FILE_ASKED.get(),
            _ => a.load(Relaxed),
        };
        (*n, v)
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    On,
    Off,
    Check,
}

#[cold]
fn init_mode(slot: &AtomicU8) -> Mode {
    let (code, m) = match std::env::var("VICTORY_READABLE_PROBE").as_deref() {
        Ok("0") => (2, Mode::Off),
        Ok("check") => (3, Mode::Check),
        _ => (1, Mode::On),
    };
    slot.store(code, Relaxed);
    m
}

#[inline]
fn mode() -> Mode {
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Relaxed) {
        1 => Mode::On,
        2 => Mode::Off,
        3 => Mode::Check,
        _ => init_mode(&MODE),
    }
}

/// How long a snapshot answers "readable"; an unmap inside it is the same
/// race the file read always had, only wider.
#[cfg_attr(windows, allow(dead_code))]
const TTL: Duration = Duration::from_millis(20);

/// `(start, end, readable)` per mapping, in address order.
type Rows = Vec<(u64, u64, bool)>;

#[cfg_attr(windows, allow(dead_code))]
struct MapSnapshot {
    at: Option<Instant>,
    rows: Box<[(u64, u64, bool)]>,
}

#[cfg_attr(windows, allow(dead_code))]
static SNAP: LazyLock<ArcSwap<MapSnapshot>> = LazyLock::new(|| {
    ArcSwap::from_pointee(MapSnapshot { at: None, rows: Box::new([]) })
});
#[cfg_attr(windows, allow(dead_code))]
static SNAP_REFRESH: Mutex<()> = Mutex::new(());
#[cfg_attr(windows, allow(dead_code))]
static LAST_MAPS_BYTES: AtomicUsize = AtomicUsize::new(256 * 1024);

/// Parses a slice of ASCII hex digits up to `delim`, returning `(value, next_index)`.
#[cfg_attr(windows, allow(dead_code))]
#[inline]
fn parse_hex_until(bytes: &[u8], mut i: usize, delim: u8) -> Option<(u64, usize)> {
    let start = i;
    let mut val = 0u64;
    while i < bytes.len() {
        let b = bytes[i];
        if b == delim {
            return (i > start).then_some((val, i + 1));
        }
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u64,
            b'a'..=b'f' => (b - b'a' + 10) as u64,
            b'A'..=b'F' => (b - b'A' + 10) as u64,
            _ => return None,
        };
        val = val.checked_mul(16)?.checked_add(digit)?;
        i += 1;
    }
    None
}

/// Parses the text of `/proc/self/maps`; lines that do not parse are skipped.
/// Adjacent rows with identical readability are merged so [`end_in`] stays O(log n)
/// with no linear forward walk across fragmented mappings.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn parse(text: &str) -> Rows {
    let mut rows: Rows = Vec::with_capacity((text.len() / 64).max(16));
    for line in text.as_bytes().split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        let Some((lo, i)) = parse_hex_until(line, 0, b'-') else { continue };
        let Some((hi, i)) = parse_hex_until(line, i, b' ') else { continue };
        let Some(&perm0) = line.get(i) else { continue };
        if hi <= lo {
            continue;
        }
        let readable = perm0 == b'r';
        if let Some(last) = rows.last_mut()
            && last.1 == lo
            && last.2 == readable
        {
            last.1 = hi;
            continue;
        }
        rows.push((lo, hi, readable));
    }
    rows
}

/// Where the readable memory at `address` ends: the end of its mapping,
/// extended over adjacent readable ones. `None` when it is not readable.
#[cfg_attr(windows, allow(dead_code))]
#[inline]
pub(crate) fn end_in(rows: &[(u64, u64, bool)], address: u64) -> Option<u64> {
    let at = rows.partition_point(|r| r.1 <= address);
    let &(lo, hi, readable) = rows.get(at)?;
    if address < lo || !readable {
        return None;
    }
    let mut end = hi;
    for &(lo, hi, readable) in &rows[at + 1..] {
        if lo != end || !readable {
            break;
        }
        end = hi;
    }
    Some(end)
}

/// Fixed-size lock-free seqlock cache of positive readable extents `[lo, hi)` returned
/// by `procmap::readable_range_live`, avoiding repeated `PROCMAP_QUERY` ioctls (which
/// acquire `mmap_read_lock` and stall behind `mmap`/`mprotect` writers across 36k+ VMAs).
/// Zero heap allocation and zero `PT_TLS`.
#[cfg_attr(windows, allow(dead_code))]
const EXTENT_CACHE_SLOTS: usize = 16;

#[cfg_attr(windows, allow(dead_code))]
#[repr(C, align(64))]
struct ExtentSlot {
    seq: AtomicU64,
    lo: AtomicU64,
    hi: AtomicU64,
    expires_ns: AtomicU64,
}

#[cfg_attr(windows, allow(dead_code))]
impl ExtentSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            lo: AtomicU64::new(0),
            hi: AtomicU64::new(0),
            expires_ns: AtomicU64::new(0),
        }
    }
}

#[cfg_attr(windows, allow(dead_code))]
struct ExtentCache {
    slots: [ExtentSlot; EXTENT_CACHE_SLOTS],
    next: AtomicUsize,
}

#[cfg_attr(windows, allow(dead_code))]
impl ExtentCache {
    const fn new() -> Self {
        Self {
            slots: [const { ExtentSlot::new() }; EXTENT_CACHE_SLOTS],
            next: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn get(&self, address: u64, now_ns: impl FnOnce() -> u64) -> Option<u64> {
        let mut cached_now: Option<u64> = None;
        let mut now_fn = Some(now_ns);
        for slot in &self.slots {
            let s1 = slot.seq.load(Acquire);
            if s1 == 0 || s1 & 1 != 0 {
                continue;
            }
            let lo = slot.lo.load(Relaxed);
            let hi = slot.hi.load(Relaxed);
            if address < lo || address >= hi {
                continue;
            }
            let exp = slot.expires_ns.load(Relaxed);
            std::sync::atomic::fence(Acquire);
            let s2 = slot.seq.load(Relaxed);
            if s1 == s2 && lo <= address && address < hi {
                let now = match cached_now {
                    Some(n) => n,
                    None => {
                        let n = now_fn.take().map_or(0, |f| f());
                        cached_now = Some(n);
                        n
                    }
                };
                if now < exp {
                    return Some(hi);
                }
            }
        }
        None
    }

    fn put(&self, lo: u64, hi: u64, expires_ns: u64) {
        if hi <= lo {
            return;
        }
        // Reuse an existing slot covering the exact same range if present.
        let mut idx = None;
        for (i, slot) in self.slots.iter().enumerate() {
            let s1 = slot.seq.load(Acquire);
            if s1 != 0 && s1 & 1 == 0 && slot.lo.load(Relaxed) == lo && slot.hi.load(Relaxed) == hi {
                idx = Some(i);
                break;
            }
        }
        let i = idx.unwrap_or_else(|| self.next.fetch_add(1, Relaxed) & (EXTENT_CACHE_SLOTS - 1));
        let slot = &self.slots[i];
        let s = slot.seq.load(Relaxed);
        if s & 1 != 0 {
            return;
        }
        if slot.seq.compare_exchange(s, s.wrapping_add(1), Acquire, Relaxed).is_err() {
            return;
        }
        std::sync::atomic::fence(Release);
        slot.lo.store(lo, Relaxed);
        slot.hi.store(hi, Relaxed);
        slot.expires_ns.store(expires_ns, Relaxed);
        slot.seq.store(s.wrapping_add(2), Release);
    }
}

#[cfg(unix)]
static EXTENT_CACHE: ExtentCache = ExtentCache::new();

#[cfg(unix)]
#[inline]
fn now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[cfg(unix)]
#[inline]
fn cache_ttl_ns() -> u64 {
    static NS: AtomicU64 = AtomicU64::new(u64::MAX);
    let v = NS.load(Relaxed);
    if v != u64::MAX {
        return v;
    }
    let ms = std::env::var("VICTORY_READABLE_CACHE_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(TTL.as_millis() as u64);
    let ns = ms.saturating_mul(1_000_000);
    NS.store(ns, Relaxed);
    ns
}

/// [`end_in`] over the live mappings, from a snapshot at most [`TTL`] old, ending where a protected
/// view of a VRAM pool chunk's window ends (`phys::vram::readable_cap`: a span import must not reach
/// into memory whose bytes are in VRAM).
pub(crate) fn readable_end(address: u64) -> Option<u64> {
    crate::phys::vram::readable_cap(address, readable_end_raw(address))
}

/// [`readable_end`] without the cut at pages whose bytes are in video memory: where the CPU may go on reading
/// and writing. Such a page is protected; the fault of the first access brings it home, as the title's own does.
pub(crate) fn mapped_end(address: u64) -> Option<u64> {
    readable_end_raw(address)
}

/// Generations `(maps_gen, holes_gen)` when `readable_end_raw` is purely governed by them.
#[inline]
pub(crate) fn readable_gens() -> Option<(u64, u64)> {
    if mode() != Mode::On {
        return None;
    }
    crate::resource::range_blood::readable_gens()
}

fn readable_end_raw(address: u64) -> Option<u64> {
    let m = mode();
    let probe = match m {
        Mode::Off => Probe::Unknown,
        _ => match crate::resource::range_blood::probe_readable(address) {
            Some(p) => p,
            None => PROBE.get().map_or(Probe::Unknown, |ask| ask(address)),
        },
    };
    if probe == Probe::Unknown {
        return file_end(address);
    }
    if m == Mode::On {
        PROBED.add(1);
        return match probe {
            Probe::Readable(end) => Some(end),
            _ => None,
        };
    }
    // `check`: the file's answer is the answer; the probe is only compared.
    let file = file_end(address);
    let slot = match (probe, file) {
        (Probe::Readable(end), Some(f)) if end < f => 2,
        (Probe::Readable(end), Some(f)) if end > f => 3,
        (Probe::Unreadable, Some(_)) => 4,
        (Probe::Readable(_), None) => 5,
        _ => 0,
    };
    if slot == 0 {
        PROBED.add(1);
    } else {
        ASKED[slot].fetch_add(1, Relaxed);
    }
    file
}

/// [`readable_end`] from `VirtualQuery`: the OS answers one address in a single
/// call (no file, no snapshot, no parse), region by region; adjacent committed
/// readable regions are walked until one is not.
#[cfg(windows)]
fn file_end(address: u64) -> Option<u64> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    const READABLE: u32 = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    FILE_ASKED.add(1);
    let mut at = address;
    let mut end = None;
    // A bound on the walk: a fragmented range of tiny regions is not worth
    // answering exactly; stopping early only reports less readable memory.
    for _ in 0..4096 {
        // SAFETY: `VirtualQuery` reads no memory of ours; it fills `info`.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as usize as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.State != MEM_COMMIT || info.Protect & PAGE_NOACCESS != 0 || info.Protect & PAGE_GUARD != 0 || info.Protect & READABLE == 0 {
            break;
        }
        let next = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
        if next <= at {
            break;
        }
        at = next;
        end = Some(next);
    }
    end
}

/// [`readable_end`] from `PROCMAP_QUERY` (with a lock-free positive extent cache)
/// or an RCU `ArcSwap` snapshot of `/proc/self/maps`.
#[cfg(unix)]
fn file_end(address: u64) -> Option<u64> {
    FILE_ASKED.add(1);
    if procmap_on() {
        let ttl_ns = cache_ttl_ns();
        if ttl_ns > 0
            && let Some(end) = EXTENT_CACHE.get(address, now_ns)
        {
            return Some(end);
        }
        // One kernel lookup, no snapshot, no lock (`procmap`); an old kernel falls through.
        if let Ok(answer) = crate::procmap::readable_range_live(address) {
            if ttl_ns > 0
                && let Some((lo, hi)) = answer
            {
                EXTENT_CACHE.put(lo, hi, now_ns().saturating_add(ttl_ns));
            }
            return answer.map(|(_, hi)| hi);
        }
    }
    let snap = SNAP.load();
    let stale = snap.at.is_none_or(|at| at.elapsed() > TTL);
    let mut fresh = false;
    let found = if stale {
        drop(snap);
        let refreshed = refresh_snap(false);
        fresh = true;
        end_in(&refreshed.rows, address)
    } else {
        let f = end_in(&snap.rows, address);
        drop(snap);
        f
    };
    if found.is_none() && !fresh {
        let refreshed = refresh_snap(true);
        return end_in(&refreshed.rows, address);
    }
    found
}

/// `VICTORY_READABLE_PROCMAP=0` reads the `/proc/self/maps` snapshot again (the old path).
#[cfg(unix)]
fn procmap_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("VICTORY_READABLE_PROCMAP").map_or(true, |v| v != "0");
            ON.store(if on { 1 } else { 2 }, Relaxed);
            on
        }
    }
}

#[cfg_attr(windows, allow(dead_code))]
fn read_proc_maps() -> Option<String> {
    use std::io::Read;
    let mut file = std::fs::File::open("/proc/self/maps").ok()?;
    let cap = LAST_MAPS_BYTES.load(Relaxed).max(64 * 1024);
    let mut text = String::with_capacity(cap);
    file.read_to_string(&mut text).ok()?;
    LAST_MAPS_BYTES.store(text.len().saturating_add(4096), Relaxed);
    Some(text)
}

#[cfg_attr(windows, allow(dead_code))]
#[cold]
fn refresh_snap(force: bool) -> std::sync::Arc<MapSnapshot> {
    let _guard = SNAP_REFRESH.lock();
    let current = SNAP.load_full();
    if !force && current.at.is_some_and(|at| at.elapsed() <= TTL) {
        return current;
    }
    if let Some(text) = read_proc_maps() {
        let next = std::sync::Arc::new(MapSnapshot {
            at: Some(Instant::now()),
            rows: parse(&text).into_boxed_slice(),
        });
        SNAP.store(std::sync::Arc::clone(&next));
        return next;
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Maps `n` pages and gives every other page a different protection, so the process has
    /// `n` adjacent-but-separate VMAs; returns the base. Leaked on purpose (the test process ends).
    #[cfg(target_os = "linux")]
    fn striped(n: usize, none_every: usize) -> u64 {
        const PAGE: usize = 4096;
        // SAFETY: an anonymous private mapping of `n` pages, then `mprotect` of single pages inside it.
        unsafe {
            let base = libc::mmap(
                std::ptr::null_mut(),
                n * PAGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(base, libc::MAP_FAILED);
            for i in (1..n).step_by(2) {
                let prot = if none_every != 0 && (i / 2) % none_every == 0 { libc::PROT_NONE } else { libc::PROT_READ };
                assert_eq!(libc::mprotect(base.cast::<u8>().add(i * PAGE).cast(), PAGE, prot), 0);
            }
            base as u64
        }
    }

    /// `PROCMAP_QUERY` and the parsed file agree on every page of a mapping striped with `rw`, `r` and
    /// `---` pages (the extents differ only in which VMAs a kernel merges, never in the answer).
    #[test]
    #[cfg(target_os = "linux")]
    fn procmap_agrees_with_the_file_page_by_page() {
        let _serial = crate::test_serial::lock();
        if crate::procmap::readable_end_live(0x1000).is_err() {
            eprintln!("no PROCMAP_QUERY on this kernel: nothing to compare");
            return;
        }
        let base = striped(64, 3);
        let rows = parse(&std::fs::read_to_string("/proc/self/maps").unwrap());
        for page in 0..66u64 {
            let at = base + page * 4096 + 17;
            assert_eq!(
                crate::procmap::readable_end_live(at).unwrap(),
                end_in(&rows, at),
                "page {page} of the striped mapping"
            );
        }
        // Past the end of every mapping and the null page are unreadable too.
        assert_eq!(crate::procmap::readable_end_live(0).unwrap(), None);
        assert_eq!(crate::procmap::readable_end_live(0x0000_7fff_ffff_f000 + 0x10_0000_0000).unwrap(), None);
    }

    /// Cost per question with a loaded title's 27k mappings: the snapshot refresh (read + parse the
    /// file, paid once per 20 ms and by every question that misses) against one `PROCMAP_QUERY`.
    /// `cargo nextest run -p victory-gpu --run-ignored all procmap_costs --no-capture`.
    #[test]
    #[ignore = "timing"]
    #[cfg(target_os = "linux")]
    fn procmap_costs() {
        let _serial = crate::test_serial::lock();
        let base = striped(54_000, 1);
        let t = Instant::now();
        let mut lines = 0;
        for _ in 0..20 {
            lines = parse(&std::fs::read_to_string("/proc/self/maps").unwrap()).len();
        }
        let snapshot = t.elapsed() / 20;
        let t = Instant::now();
        let mut hits = 0u64;
        for i in 0..200_000u64 {
            hits += u64::from(crate::procmap::readable_end_live(base + (i % 27_000) * 8192).unwrap().is_some());
        }
        let query = t.elapsed() / 200_000;
        let cache = ExtentCache::new();
        cache.put(base, base + 54_000 * 4096, u64::MAX);
        let t = Instant::now();
        let mut chits = 0u64;
        for i in 0..200_000u64 {
            chits += u64::from(cache.get(base + (i % 27_000) * 8192, || 0).is_some());
        }
        let cached = t.elapsed() / 200_000;
        eprintln!(
            "maps merged rows {lines}: snapshot refresh {snapshot:?}, PROCMAP_QUERY {query:?} ({hits} hits), ExtentCache {cached:?} ({chits} hits)"
        );
    }

    #[test]
    fn adjacent_readable_mappings_extend_and_others_stop() {
        let _serial = crate::test_serial::lock();
        let rows = parse(
            "1000-2000 r--p 0 00:00 0 \n2000-3000 rw-p 0 00:00 0 [heap]\n3000-4000 ---p 0 00:00 0 \n4000-5000 ---p 0 00:00 0 \n5000-6000 r--p 0 00:00 0 \nbadline\n\n7000-7000 r--p 0 00:00 0 \n",
        );
        assert_eq!(rows, vec![(0x1000, 0x3000, true), (0x3000, 0x5000, false), (0x5000, 0x6000, true)]);
        assert_eq!(end_in(&rows, 0x1800), Some(0x3000));
        assert_eq!(end_in(&rows, 0x2000), Some(0x3000));
        assert_eq!(end_in(&rows, 0x3800), None);
        assert_eq!(end_in(&rows, 0x4800), None);
        assert_eq!(end_in(&rows, 0x5000), Some(0x6000));
        assert_eq!(end_in(&rows, 0x7000), None);
    }

    #[test]
    fn extent_cache_hits_expires_and_stays_consistent_under_contention() {
        let cache = ExtentCache::new();
        assert_eq!(cache.get(0x1500, || 10), None);
        cache.put(0x1000, 0x4000, 100);
        assert_eq!(cache.get(0x1000, || 50), Some(0x4000));
        assert_eq!(cache.get(0x3fff, || 50), Some(0x4000));
        assert_eq!(cache.get(0x4000, || 50), None);
        assert_eq!(cache.get(0x1500, || 100), None, "expired at deadline");
        // Updating the same range refreshes expiry in place.
        cache.put(0x1000, 0x4000, 200);
        assert_eq!(cache.get(0x1500, || 150), Some(0x4000));

        // Concurrent readers and writers must never observe torn (lo, hi) pairs.
        let cache = std::sync::Arc::new(ExtentCache::new());
        let mut handles = Vec::new();
        for tid in 0..4u64 {
            let cache = std::sync::Arc::clone(&cache);
            handles.push(std::thread::spawn(move || {
                for i in 0..20_000u64 {
                    let base = ((tid * 64 + (i % 32)) + 1) << 20;
                    cache.put(base, base + 0x10_0000, u64::MAX);
                }
            }));
        }
        let reader_cache = std::sync::Arc::clone(&cache);
        let reader = std::thread::spawn(move || {
            for i in 0..50_000u64 {
                let base = ((i % 256) + 1) << 20;
                if let Some(hi) = reader_cache.get(base + 0x1000, || 0) {
                    assert_eq!(hi, base + 0x10_0000, "torn extent observed");
                }
            }
        });
        reader.join().unwrap();
        for h in handles {
            h.join().unwrap();
        }
    }
}
