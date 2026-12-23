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

use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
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
const NAMES: [&str; 6] = ["probe", "file", "check_shorter", "check_longer", "check_probe_no", "check_probe_yes"];

/// `(name, count)` of the counters above.
pub(crate) fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    NAMES.iter().zip(&ASKED).enumerate().map(|(i, (n, a))| (*n, if i == 0 { PROBED.get() } else { a.load(Relaxed) }))
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    On,
    Off,
    Check,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_READABLE_PROBE").as_deref() {
        Ok("0") => Mode::Off,
        Ok("check") => Mode::Check,
        _ => Mode::On,
    })
}

/// How long a snapshot answers "readable"; an unmap inside it is the same
/// race the file read always had, only wider.
#[cfg_attr(windows, allow(dead_code))]
const TTL: Duration = Duration::from_millis(20);

/// `(start, end, readable)` per mapping, in address order.
type Rows = Vec<(u64, u64, bool)>;

#[cfg_attr(windows, allow(dead_code))]
static SNAP: Mutex<(Option<Instant>, Rows)> = Mutex::new((None, Vec::new()));

/// Parses the text of `/proc/self/maps`; lines that do not parse are skipped.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn parse(text: &str) -> Rows {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split(' ');
            let (range, perms) = (fields.next()?, fields.next()?);
            let (lo, hi) = range.split_once('-')?;
            Some((
                u64::from_str_radix(lo, 16).ok()?,
                u64::from_str_radix(hi, 16).ok()?,
                perms.starts_with('r'),
            ))
        })
        .collect()
}

/// Where the readable memory at `address` ends: the end of its mapping,
/// extended over adjacent readable ones. `None` when it is not readable.
#[cfg_attr(windows, allow(dead_code))]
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

/// [`end_in`] over the live mappings, from a snapshot at most [`TTL`] old, ending where a protected
/// view of a VRAM pool chunk's window ends (`phys::vram::readable_cap`: a span import must not reach
/// into memory whose bytes are in VRAM).
pub(crate) fn readable_end(address: u64) -> Option<u64> {
    crate::phys::vram::readable_cap(address, readable_end_raw(address))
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
    let probe = match mode() {
        Mode::Off => Probe::Unknown,
        _ => match crate::resource::range_blood::probe_readable(address) {
            Some(p) => p,
            None => PROBE.get().map_or(Probe::Unknown, |ask| ask(address)),
        },
    };
    if probe == Probe::Unknown {
        return file_end(address);
    }
    if mode() == Mode::On {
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
    ASKED[slot].fetch_add(1, Relaxed);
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
    ASKED[1].fetch_add(1, Relaxed);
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

/// [`readable_end`] from the file.
#[cfg(unix)]
fn file_end(address: u64) -> Option<u64> {
    ASKED[1].fetch_add(1, Relaxed);
    if procmap_on() {
        // One kernel lookup, no snapshot, no lock (`procmap`); an old kernel falls through.
        if let Ok(answer) = crate::procmap::readable_end_live(address) {
            return answer;
        }
    }
    let mut snap = SNAP.lock();
    let mut fresh = false;
    if snap.0.is_none_or(|at| at.elapsed() > TTL) {
        refresh(&mut snap);
        fresh = true;
    }
    let found = end_in(&snap.1, address);
    if found.is_none() && !fresh {
        refresh(&mut snap);
        return end_in(&snap.1, address);
    }
    found
}

/// `VICTORY_READABLE_PROCMAP=0` reads the `/proc/self/maps` snapshot again (the old path).
#[cfg(unix)]
fn procmap_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_READABLE_PROCMAP").map_or(true, |v| v != "0"))
}

#[cfg_attr(windows, allow(dead_code))]
fn refresh(snap: &mut (Option<Instant>, Rows)) {
    if let Ok(text) = std::fs::read_to_string("/proc/self/maps") {
        *snap = (Some(Instant::now()), parse(&text));
    }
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
        eprintln!("maps lines {lines}: snapshot refresh {snapshot:?}, PROCMAP_QUERY {query:?} per question ({hits} hits)");
    }

    #[test]
    fn adjacent_readable_mappings_extend_and_others_stop() {
        let _serial = crate::test_serial::lock();
        let rows = parse(
            "1000-2000 r--p 0 00:00 0 \n2000-3000 rw-p 0 00:00 0 [heap]\n3000-4000 ---p 0 00:00 0 \n5000-6000 r--p 0 00:00 0 \n",
        );
        assert_eq!(end_in(&rows, 0x1800), Some(0x3000));
        assert_eq!(end_in(&rows, 0x2000), Some(0x3000));
        assert_eq!(end_in(&rows, 0x3800), None);
        assert_eq!(end_in(&rows, 0x4800), None);
        assert_eq!(end_in(&rows, 0x5000), Some(0x6000));
        assert_eq!(end_in(&rows, 0x7000), None);
    }
}
