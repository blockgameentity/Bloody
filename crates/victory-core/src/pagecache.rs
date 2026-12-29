//! Page cache and the cgroup's memory charge (`VICTORY_DROP_READ_CACHE`).
//!
//! `b15` (2026-12-13): the driver refused creates with `VK_ERROR_UNKNOWN` ("storms") while the run's
//! cgroup (`victory-heavy.slice`) sat at 23.9-24.5 of 24.6 GiB and the process's PSS was ~19.7 GiB.
//! The rest of a cgroup's `memory.current` is file page cache (read-once data: the pipeline binary
//! store, SPIR-V `.zst` entries, DirectStorage pack reads), kernel memory and the driver's own
//! allocations. Clean cache is reclaimable, but at `memory.max` the kernel reclaims synchronously and
//! a driver allocation that cannot wait fails. So read-once data is dropped from the cache once it is
//! in its destination (the title's memory or the driver already hold the bytes: no byte held twice)
//! and the cgroup's state is sampled (`cgroup.*` counters) so the next run shows the split.
//!
//! * [`drop_file`] / [`drop_range`]: `POSIX_FADV_DONTNEED` (clean pages only; dirty ones stay).
//! * [`drop_range_pressed`]: the same, only while the cgroup has less than
//!   `VICTORY_DROP_HEADROOM_MIB` (6144) free, or (when `VICTORY_DROP_HOST_AVAIL_MIB`
//!   is non-zero) while the host's `MemAvailable` is below that threshold, so an
//!   unpressed run keeps its cache.
//!   `VICTORY_DROP_SKIPPED` (on, `=0` = old) remembers what was kept and drops it when memory gets short (`skipped.rs`).
//! * [`drop_file_later`]: [`drop_file`] of a file the caller is done with. `VICTORY_DROP_BATCH=1` (off) hands it,
//!   and every [`drop_range_pressed`], to one `cache-drop` thread that merges and advises them (`batch.rs`).
//! * [`start_writeback_range`]: initiates async writeback (`sync_file_range`) for a
//!   write-once trace file so a later [`drop_range`] can actually free the pages.
//! * [`reclaim`]: asks the kernel to reclaim from the own cgroup (`memory.reclaim`, `swappiness=0`);
//!   best effort, needs the file to be writable.
//! * [`fields`]: `cgroup.*` (current, max, anon, file, file_mapped, shmem, kernel, headroom) and
//!   `pagecache.*` (drops, bytes advised, reclaims).
//!
//! `VICTORY_DROP_READ_CACHE=0` turns every drop, writeback hint, and reclaim off (the old behaviour).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

mod batch;
mod reclaim_zero;
mod skipped;

pub use reclaim_zero::{parse_reclaim_zero, reclaim_zero};

static DROPS: AtomicU64 = AtomicU64::new(0);
static DROP_BYTES: AtomicU64 = AtomicU64::new(0);
static PRESSED_SKIPS: AtomicU64 = AtomicU64::new(0);
static RECLAIMS: AtomicU64 = AtomicU64::new(0);
static RECLAIM_FAILS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_DROP_READ_CACHE=0` = nothing is dropped or reclaimed.
#[inline]
pub fn enabled() -> bool {
    use std::sync::atomic::AtomicU8;
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => enabled_init(&STATE),
    }
}

#[cold]
fn enabled_init(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_DROP_READ_CACHE").is_ok_and(|v| v.trim() == "0");
    state.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Headroom below which [`drop_range_pressed`] drops: `VICTORY_DROP_HEADROOM_MIB` (6144, or 8192 under `VICTORY_RECLAIM_ZERO`).
fn pressed_below() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let default = if reclaim_zero() { reclaim_zero::DEFAULT_HEADROOM_MIB } else { 6144 };
        std::env::var("VICTORY_DROP_HEADROOM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default) << 20
    })
}

/// Host `MemAvailable` below which [`drop_range_pressed`] also drops:
/// `VICTORY_DROP_HOST_AVAIL_MIB` (default `0` = disabled, exact old cgroup-only path; `12288` under `VICTORY_RECLAIM_ZERO`).
fn host_avail_below() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let default = if reclaim_zero() { reclaim_zero::DEFAULT_HOST_AVAIL_MIB } else { 0 };
        std::env::var("VICTORY_DROP_HOST_AVAIL_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default) << 20
    })
}

/// `MemAvailable` in bytes from `/proc/meminfo` text.
pub fn parse_meminfo_available_bytes(text: &str) -> Option<u64> {
    let line = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kib << 10)
}

/// A cgroup's memory numbers in bytes (`u64::MAX` limit = none).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Memcg {
    pub current: u64,
    pub max: u64,
    pub anon: u64,
    pub file: u64,
    pub file_mapped: u64,
    pub shmem: u64,
    pub kernel: u64,
    /// Parts of `kernel`: compressed swap still in RAM (`zswapped` = the bytes it stands for), page tables, slab, vmalloc.
    pub zswap: u64,
    pub zswapped: u64,
    pub pagetables: u64,
    pub slab: u64,
    pub vmalloc: u64,
}

impl Memcg {
    /// Bytes left before `memory.max` (`u64::MAX` with no limit).
    pub fn headroom(&self) -> u64 {
        if self.max == u64::MAX { u64::MAX } else { self.max.saturating_sub(self.current) }
    }
}

/// `memory.max` text: a number, or `max` for none.
pub fn parse_max(text: &str) -> u64 {
    text.trim().parse().unwrap_or(u64::MAX)
}

/// Fills the stat fields from `memory.stat` text.
pub fn parse_stat(text: &str, into: &mut Memcg) {
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(k), Some(v)) = (it.next(), it.next().and_then(|v| v.parse::<u64>().ok())) else { continue };
        match k {
            "anon" => into.anon = v,
            "file" => into.file = v,
            "file_mapped" => into.file_mapped = v,
            "shmem" => into.shmem = v,
            "kernel" => into.kernel = v,
            "zswap" => into.zswap = v,
            "zswapped" => into.zswapped = v,
            "pagetables" => into.pagetables = v,
            "slab" => into.slab = v,
            "vmalloc" => into.vmalloc = v,
            _ => {}
        }
    }
}

/// The directory of the nearest cgroup level (own, then parents) that has a `memory.max` limit.
#[cfg(target_os = "linux")]
fn limited_dir() -> Option<std::path::PathBuf> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        const ROOT: &str = "/sys/fs/cgroup";
        let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
        let path = own.lines().find_map(|l| l.strip_prefix("0::"))?;
        let mut dir = std::path::Path::new(ROOT).join(path.trim().trim_start_matches('/'));
        while dir.starts_with(ROOT) && dir != std::path::Path::new(ROOT) {
            let max = std::fs::read_to_string(dir.join("memory.max")).ok().map_or(u64::MAX, |t| parse_max(&t));
            if max != u64::MAX {
                return Some(dir);
            }
            if !dir.pop() {
                break;
            }
        }
        None
    })
    .clone()
}

/// The limited cgroup level's memory state now (`None` off Linux or with no limited level).
pub fn memcg() -> Option<Memcg> {
    #[cfg(target_os = "linux")]
    {
        let dir = limited_dir()?;
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
        let mut m = Memcg {
            current: read("memory.current")?.trim().parse().ok()?,
            max: parse_max(&read("memory.max")?),
            ..Memcg::default()
        };
        if let Some(t) = read("memory.stat") {
            parse_stat(&t, &mut m);
        }
        Some(m)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// What the kernel says about stalls in the limited cgroup level: microseconds some / all of its tasks were stalled
/// on memory (`memory.pressure` totals) and how often `memory.max` was about to be crossed (`memory.events`).
/// Cumulative since the cgroup began; [`psi_delta`] is the part since [`psi_baseline`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Psi {
    pub some_us: u64,
    pub full_us: u64,
    pub max_events: u64,
}

/// `total=<us>` of the `some` / `full` lines of a `memory.pressure` text.
pub fn parse_pressure(text: &str) -> (u64, u64) {
    let total = |line: &str| line.split_whitespace().find_map(|w| w.strip_prefix("total=")).and_then(|v| v.parse().ok()).unwrap_or(0);
    let (mut some, mut full) = (0, 0);
    for line in text.lines() {
        match line.split_whitespace().next() {
            Some("some") => some = total(line),
            Some("full") => full = total(line),
            _ => {}
        }
    }
    (some, full)
}

/// The `max` count of a `memory.events` text.
pub fn parse_events_max(text: &str) -> u64 {
    text.lines().find_map(|l| l.strip_prefix("max ")).and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// The limited level's pressure totals now (`None` off Linux, with no limited level or without PSI).
pub fn psi() -> Option<Psi> {
    #[cfg(target_os = "linux")]
    {
        let dir = limited_dir()?;
        let (some_us, full_us) = parse_pressure(&std::fs::read_to_string(dir.join("memory.pressure")).ok()?);
        let max_events = std::fs::read_to_string(dir.join("memory.events")).ok().map_or(0, |t| parse_events_max(&t));
        Some(Psi { some_us, full_us, max_events })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

static PSI_BASE: OnceLock<Option<Psi>> = OnceLock::new();

/// Notes the totals now as the start of this run (the first call wins).
pub fn psi_baseline() {
    PSI_BASE.get_or_init(psi);
}

/// Pressure since [`psi_baseline`] (the first call to either takes the baseline: then zeros).
pub fn psi_delta() -> Option<Psi> {
    let base = (*PSI_BASE.get_or_init(psi))?;
    let now = psi()?;
    Some(Psi {
        some_us: now.some_us.saturating_sub(base.some_us),
        full_us: now.full_us.saturating_sub(base.full_us),
        max_events: now.max_events.saturating_sub(base.max_events),
    })
}

/// Headroom of the limited level in KiB, or `None` (no level, or no limit: not worth a number).
pub fn memcg_headroom_kb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let dir = limited_dir()?;
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
        let max = parse_max(&read("memory.max")?);
        let current: u64 = read("memory.current")?.trim().parse().ok()?;
        (max != u64::MAX).then(|| max.saturating_sub(current) >> 10)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Headroom, read at most every 100 ms.
fn headroom_cached() -> Option<u64> {
    static LAST: parking_lot::Mutex<Option<(Instant, u64)>> = parking_lot::Mutex::new(None);
    let mut last = LAST.lock();
    if let Some((at, h)) = *last
        && at.elapsed() < Duration::from_millis(100)
    {
        return Some(h);
    }
    let h = memcg()?.headroom();
    *last = Some((Instant::now(), h));
    Some(h)
}

/// Host `MemAvailable` in bytes, read at most every 100 ms (`None` off Linux).
fn host_avail_cached() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        static LAST: parking_lot::Mutex<Option<(Instant, u64)>> = parking_lot::Mutex::new(None);
        let mut last = LAST.lock();
        if let Some((at, a)) = *last
            && at.elapsed() < Duration::from_millis(100)
        {
            return Some(a);
        }
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let a = parse_meminfo_available_bytes(&text)?;
        *last = Some((Instant::now(), a));
        Some(a)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Whether [`drop_range_pressed`] should advise `POSIX_FADV_DONTNEED`.
pub fn should_drop_pressed(
    cg_headroom: Option<u64>,
    cg_below: u64,
    host_avail: Option<u64>,
    host_below: u64,
) -> bool {
    cg_headroom.is_some_and(|h| h < cg_below)
        || (host_below > 0 && host_avail.is_some_and(|a| a < host_below))
}

/// Whether memory is short now, by the limits [`drop_range_pressed`] goes by.
fn pressed_now() -> bool {
    let host_below = host_avail_below();
    let host_avail = if host_below > 0 { host_avail_cached() } else { None };
    should_drop_pressed(headroom_cached(), pressed_below(), host_avail, host_below)
}

/// Initiates non-blocking async writeback of `[offset, offset + len)` so a later
/// [`drop_range`] can actually free dirty write-once trace pages.
pub fn start_writeback_range(file: &std::fs::File, offset: u64, len: u64) {
    if !enabled() || len == 0 {
        return;
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        use std::os::fd::AsRawFd as _;
        // SAFETY: advisory async writeback hint on an open descriptor this function borrows.
        unsafe {
            libc::sync_file_range(
                file.as_raw_fd(),
                offset as libc::off64_t,
                len as libc::off64_t,
                libc::SYNC_FILE_RANGE_WRITE,
            );
        }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let _ = (file, offset, len);
}

/// Drops `[offset, offset + len)` of `file` from the page cache (len 0 = to the end).
pub fn drop_range(file: &std::fs::File, offset: u64, len: u64) {
    if !enabled() {
        return;
    }
    #[cfg(all(unix, target_env = "gnu"))]
    {
        use std::os::fd::AsRawFd as _;
        // SAFETY: advisory call on an open descriptor this function borrows.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), offset as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED) };
        DROPS.fetch_add(1, Relaxed);
        DROP_BYTES.fetch_add(len, Relaxed);
    }
    #[cfg(not(all(unix, target_env = "gnu")))]
    let _ = (file, offset, len);
}

/// Drops the whole file from the page cache.
pub fn drop_file(file: &std::fs::File) {
    drop_range(file, 0, 0);
}

/// [`drop_file`] for a file whose `len` bytes were just read and that the caller needs no more. With
/// `VICTORY_DROP_BATCH=1` the `cache-drop` thread owns it until its drop; when that queue is full the file is
/// closed with its pages left in the cache (`pagecache.batch.full_skips`), never dropped on this thread.
pub fn drop_file_later(file: std::fs::File, len: u64) {
    match batch::queue() {
        Some(q) => {
            q.offer(0, len, move || Ok(file));
        }
        None => drop_file(&file),
    }
}

/// [`drop_range`] while the cgroup is within `VICTORY_DROP_HEADROOM_MIB` of its limit,
/// or (when `VICTORY_DROP_HOST_AVAIL_MIB` > 0) while host `MemAvailable` is below it. With `VICTORY_DROP_BATCH=1`
/// the drop is queued under a descriptor of its own, so `file` may be closed at once; `len` 0 then drops nothing.
pub fn drop_range_pressed(file: &std::fs::File, offset: u64, len: u64) {
    if !enabled() {
        return;
    }
    if pressed_now() {
        match batch::queue() {
            Some(q) => {
                q.offer(offset, len, || file.try_clone());
            }
            None => drop_range(file, offset, len),
        }
    } else {
        PRESSED_SKIPS.fetch_add(1, Relaxed);
        if let Some(book) = skipped::book() {
            book.note(file, offset, len);
        }
    }
}

/// Asks the kernel to reclaim `bytes` from the limited cgroup (`memory.reclaim`, no swapping). Returns
/// whether the kernel took the request. Rate limited to one per 500 ms across threads.
pub fn reclaim(bytes: u64) -> bool {
    if !enabled() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        static LAST: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
        {
            let mut last = LAST.lock();
            if last.is_some_and(|t| t.elapsed() < Duration::from_millis(500)) {
                return false;
            }
            *last = Some(Instant::now());
        }
        let Some(dir) = limited_dir() else { return false };
        let ok = std::fs::write(dir.join("memory.reclaim"), format!("{bytes} swappiness=0")).is_ok();
        if ok { RECLAIMS.fetch_add(1, Relaxed) } else { RECLAIM_FAILS.fetch_add(1, Relaxed) };
        ok
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = bytes;
        false
    }
}

/// Counters for the dump.
pub fn fields() -> Vec<(String, u64)> {
    let mut out = vec![
        ("pagecache.drops".to_owned(), DROPS.load(Relaxed)),
        ("pagecache.drop_bytes".to_owned(), DROP_BYTES.load(Relaxed)),
        ("pagecache.pressed_skips".to_owned(), PRESSED_SKIPS.load(Relaxed)),
        ("pagecache.reclaims".to_owned(), RECLAIMS.load(Relaxed)),
        ("pagecache.reclaim_fails".to_owned(), RECLAIM_FAILS.load(Relaxed)),
    ];
    batch::fields(&mut out);
    skipped::fields(&mut out);
    reclaim_zero::fields(&mut out);
    if let Some(m) = memcg() {
        let h = if m.max == u64::MAX { 0 } else { m.headroom() };
        for (k, v) in [
            ("current", m.current),
            ("max", if m.max == u64::MAX { 0 } else { m.max }),
            ("headroom", h),
            ("anon", m.anon),
            ("file", m.file),
            ("file_mapped", m.file_mapped),
            ("shmem", m.shmem),
            ("kernel", m.kernel),
            ("zswap", m.zswap),
            ("zswapped", m.zswapped),
            ("pagetables", m.pagetables),
            ("slab", m.slab),
            ("vmalloc", m.vmalloc),
        ] {
            out.push((format!("cgroup.{k}_kb"), v >> 10));
        }
    }
    // Memory-stall time of the run: how long the kernel's reclaim held tasks of this cgroup (`full` = all of them).
    if let Some(p) = psi_delta() {
        out.push(("cgroup.psi_some_us".to_owned(), p.some_us));
        out.push(("cgroup.psi_full_us".to_owned(), p.full_us));
        out.push(("cgroup.max_events".to_owned(), p.max_events));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_and_limit_parse() {
        let mut m = Memcg::default();
        parse_stat("anon 10\nfile 20\nfile_mapped 5\nshmem 7\nkernel 3\nslab 9\n", &mut m);
        assert_eq!((m.anon, m.file, m.file_mapped, m.shmem, m.kernel), (10, 20, 5, 7, 3));
        assert_eq!(parse_max("max\n"), u64::MAX);
        assert_eq!(parse_max("1024\n"), 1024);
    }

    #[test]
    fn pressure_and_events_parse() {
        let text = "some avg10=0.00 avg60=0.11 avg300=0.38 total=111633028\nfull avg10=0.00 avg60=0.11 avg300=0.38 total=106003345\n";
        assert_eq!(parse_pressure(text), (111_633_028, 106_003_345));
        assert_eq!(parse_pressure(""), (0, 0));
        assert_eq!(parse_events_max("low 1\nhigh 0\nmax 239389\noom 0\n"), 239_389);
        assert_eq!(parse_events_max("low 1\n"), 0);
    }

    #[test]
    fn the_baseline_is_taken_once_and_deltas_never_go_negative() {
        psi_baseline();
        psi_baseline();
        // The delta is what the cumulative totals gained since the baseline: never more than they are.
        if let (Some(d), Some(now)) = (psi_delta(), psi()) {
            assert!(d.some_us <= now.some_us && d.full_us <= now.full_us && d.max_events <= now.max_events);
        }
    }

    #[test]
    fn headroom_is_limit_minus_current() {
        let m = Memcg { current: 90, max: 100, ..Memcg::default() };
        assert_eq!(m.headroom(), 10);
        assert_eq!(Memcg { current: 5, max: u64::MAX, ..Memcg::default() }.headroom(), u64::MAX);
    }

    #[cfg(all(unix, target_env = "gnu"))]
    #[test]
    fn dropping_a_file_is_counted_and_harmless() {
        let f = tempfile::tempfile().unwrap();
        let before = DROPS.load(Relaxed);
        drop_file(&f);
        assert!(DROPS.load(Relaxed) > before || !enabled());
    }

    #[test]
    fn meminfo_available_and_pressed_policy() {
        let txt = "MemTotal:       32645120 kB\nMemAvailable:   12345678 kB\n";
        assert_eq!(parse_meminfo_available_bytes(txt), Some(12_345_678 << 10));
        assert_eq!(parse_meminfo_available_bytes("MemTotal: 100 kB\n"), None);

        // Host threshold 0 preserves exact old cgroup-only behavior.
        assert!(!should_drop_pressed(Some(10), 5, Some(1), 0));
        assert!(should_drop_pressed(Some(4), 5, Some(100), 0));
        assert!(!should_drop_pressed(None, 5, Some(1), 0));

        // Non-zero host threshold drops when host MemAvailable is below it even with cgroup headroom.
        assert!(should_drop_pressed(Some(10), 5, Some(3), 4));
        assert!(should_drop_pressed(None, 5, Some(3), 4));
        assert!(!should_drop_pressed(Some(10), 5, Some(4), 4));
        assert!(!should_drop_pressed(Some(10), 5, None, 4));
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn start_writeback_on_temp_file_is_harmless() {
        use std::io::Write as _;
        let mut f = tempfile::tempfile().unwrap();
        f.write_all(&[0x5au8; 8192]).unwrap();
        f.flush().unwrap();
        start_writeback_range(&f, 0, 8192);
        start_writeback_range(&f, 0, 0);
    }
}
