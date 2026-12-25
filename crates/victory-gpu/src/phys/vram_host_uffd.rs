//! Write-protecting read-only title pages with synchronous `userfaultfd` write-protect mode
//! (`VICTORY_VRAM_TILES_UFFD_WP=1`, opt-in where the kernel has it, Linux 5.19+ on shared memfd;
//! default off until live A/B verifies NVIDIA pinned-page and `dstorage` interaction; `=0` = `mprotect`).
//!
//! **Why.** `MADV_GUARD_INSTALL` (`vram_host_guard.rs`) already handles `PROT_NONE` under
//! `mmap_read_lock` with zero VMA splits. In `w258`, the remaining `mprotect(PROT_READ)` and
//! `mprotect(PROT_READ | PROT_WRITE)` calls (48,818 `protect_calls`, 9.04 s wall / 0.98 s CPU;
//! 17,016 `demote_open`, 8.28 s) still took `mmap_write_lock` and split VMAs from 25.7k to 48.7k.
//!
//! `UFFDIO_WRITEPROTECT` sets `_PAGE_UFFD_WP` in the PTE under `mmap_read_lock` and leaves the VMA
//! intact: reads run at full speed, and any user-mode write blocks in the kernel until our
//! `uffd-wp-svc-*` worker answers via `crate::phys::vram::on_fault` and clears WP (or wakes for retry).
//!
//! **Exact VMA registration.** `UFFDIO_REGISTER` takes `mmap_write_lock`, so calling it per 64 KiB
//! tile would split VMAs like `mprotect`. Instead we query the enclosing VMA via `PROCMAP_QUERY`
//! (`uffd_wp::vma_bounds`) and register the entire VMA once. If a later `MAP_FIXED` remap replaces
//! part of a registered range, `UFFDIO_WRITEPROTECT` returns `ENOENT`; we invalidate that interval
//! in [`REGISTERED`], re-register the new VMA, and retry once.
//!
//! **Linux 7.3.9 guard interaction.** Never call `MADV_GUARD_INSTALL` on a PTE that currently holds
//! `_PAGE_UFFD_WP` (hangs indefinitely). `vram_host::reprotect` routes `WP -> PROT_NONE` through
//! `mprotect(PROT_NONE)` then [`clear_marked`], and `GUARD -> PROT_READ` through `mprotect(PROT_READ)`
//! then `guard::lift`. Both have zero write window.
//!
//! **Pinned pages (NVIDIA driver / `VK_EXT_external_memory_host`).** `import_host_memory` calls
//! `demote_overlapping` before `MADV_POPULATE_WRITE` and `vkAllocateMemory`, so pages are open RW
//! when pinned. On `MAP_SHARED` memfd, `UFFDIO_WRITEPROTECT` never triggers CoW or changes the PFN,
//! so any already-pinned physical page remains coherently pinned. Kernel writes (`read()`,
//! `process_vm_writev`) under `UFFD_USER_MODE_ONLY` return `-EFAULT`, matching `PROT_READ`.

use std::collections::{BTreeMap, VecDeque};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashSet;
use victory_devmem::GRANULE;
use victory_devmem::park::Fault;

use crate::devmem::orphan::{self, uffd_wp};

static REGISTERED: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
/// Granules that may currently carry `_PAGE_UFFD_WP`. Entered before every protect, left when a
/// whole-granule clear covers them (exact sibling of `guard::MARKED`).
static WP_GRANULES: Mutex<Option<FxHashSet<u64>>> = Mutex::new(None);

static FAULT_QUEUE: Mutex<VecDeque<u64>> = Mutex::new(VecDeque::new());
static FAULT_CV: Condvar = Condvar::new();

static REGISTERED_VMAS: AtomicU64 = AtomicU64::new(0);
static REGISTER_FAILS: AtomicU64 = AtomicU64::new(0);
static WP_SET: AtomicU64 = AtomicU64::new(0);
static WP_CLEAR: AtomicU64 = AtomicU64::new(0);
static FAULTS: AtomicU64 = AtomicU64::new(0);
static FAULTS_ORPHAN: AtomicU64 = AtomicU64::new(0);
static WAKE_RETRIES: AtomicU64 = AtomicU64::new(0);
static RETRY_ENOENT: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
type FaultHook = fn(u64) -> Option<bool>;
#[cfg(test)]
static TEST_HOOK: Mutex<Option<FaultHook>> = Mutex::new(None);

/// Opt-in (`VICTORY_VRAM_TILES_UFFD_WP=1|on|true`), only when this kernel supports shared-memfd
/// synchronous `userfaultfd` write-protect. `=0|off|false` or unset = off (old `mprotect` path).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("VICTORY_VRAM_TILES_UFFD_WP")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
        if !asked {
            return false;
        }
        let ok = uffd_wp::supported();
        if ok {
            start_workers();
        }
        tracing::info!(on = ok, "vram_tiles: userfaultfd write-protect for read-only tiles");
        ok
    })
}

fn start_workers() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let Some(fd) = uffd_wp::fd() else { return };
        let workers = crate::devmem::svc::servers().max(1);
        for i in 0..workers {
            let name = if i == 0 { "uffd-wp-svc".to_owned() } else { format!("uffd-wp-svc-{i}") };
            let _ = std::thread::Builder::new().name(name).spawn(move || worker_loop(i));
        }
        let _ = std::thread::Builder::new().name("uffd-wp-poll".into()).spawn(move || poll_loop(fd));
    });
}

fn poll_loop(fd: i32) {
    let mut msgs = [uffd_wp::Msg::default(); 64];
    loop {
        if !uffd_wp::poll_fd(fd, 50) {
            continue;
        }
        loop {
            let n = uffd_wp::read_msgs(fd, &mut msgs);
            if n == 0 {
                break;
            }
            let mut pushed = 0usize;
            {
                let mut q = FAULT_QUEUE.lock();
                for msg in &msgs[..n] {
                    if msg.event == uffd_wp::UFFD_EVENT_PAGEFAULT
                        && (msg.flags & uffd_wp::UFFD_PAGEFAULT_FLAG_WP) != 0
                    {
                        q.push_back(msg.address);
                        pushed += 1;
                    }
                }
            }
            if pushed > 0 {
                FAULTS.fetch_add(pushed as u64, Relaxed);
                if pushed == 1 {
                    FAULT_CV.notify_one();
                } else {
                    FAULT_CV.notify_all();
                }
            }
            if n < msgs.len() {
                break;
            }
        }
    }
}

fn worker_loop(index: usize) {
    crate::devmem::svc::enter(index);
    loop {
        let addr = {
            let mut q = FAULT_QUEUE.lock();
            while q.is_empty() {
                FAULT_CV.wait(&mut q);
            }
            q.pop_front().unwrap()
        };
        let page = addr & !(uffd_wp::PAGE - 1);
        let f = Fault { rip: 0, rsp: 0, write: true, tid: 0 };
        let answer = {
            #[cfg(test)]
            if let Some(hook) = *TEST_HOOK.lock() {
                hook(addr)
            } else {
                crate::devmem::svc::answered(addr, false, f, || crate::phys::vram::on_fault(addr, false, f))
            }
            #[cfg(not(test))]
            crate::devmem::svc::answered(addr, false, f, || crate::phys::vram::on_fault(addr, false, f))
        };
        match answer {
            Some(true) => {
                // If `on_fault` chose to retry (e.g. `stale_retry`) without opening the page,
                // wake the kernel waiter so it retries the store instead of sleeping forever.
                if is_granule_wp(page) {
                    WAKE_RETRIES.fetch_add(1, Relaxed);
                    uffd_wp::wake(page, uffd_wp::PAGE);
                }
            }
            _ => {
                // Unowned / already demoted / orphan: clear WP so the faulting thread can never hang.
                FAULTS_ORPHAN.fetch_add(1, Relaxed);
                uffd_wp::clear(page, uffd_wp::PAGE);
            }
        }
    }
}

fn insert_interval(map: &mut BTreeMap<u64, u64>, s: u64, e: u64) {
    if e <= s {
        return;
    }
    let (mut ns, mut ne) = (s, e);
    if let Some((&ps, &pe)) = map.range(..=s).next_back()
        && pe >= s
    {
        ns = ps;
        ne = ne.max(pe);
        map.remove(&ps);
    }
    while let Some((&fs, &fe)) = map.range(ns..=ne).next() {
        ne = ne.max(fe);
        map.remove(&fs);
    }
    map.insert(ns, ne);
}

fn subtract_interval(map: &mut BTreeMap<u64, u64>, lo: u64, hi: u64) {
    if hi <= lo {
        return;
    }
    let hits: Vec<(u64, u64)> = map
        .range(..hi)
        .filter(|&(_, &e)| e > lo)
        .map(|(&s, &e)| (s, e))
        .collect();
    for (s, e) in hits {
        map.remove(&s);
        if s < lo {
            map.insert(s, lo);
        }
        if e > hi {
            map.insert(hi, e);
        }
    }
}

fn covered_until(lo: u64) -> Option<u64> {
    let map = REGISTERED.lock();
    map.range(..=lo).next_back().and_then(|(_, &e)| (e > lo).then_some(e))
}

fn ensure_registered(a: u64, l: u64) -> Result<(), std::io::Error> {
    let end = a.saturating_add(l);
    let mut cursor = a;
    while cursor < end {
        if let Some(cov_end) = covered_until(cursor) {
            cursor = cov_end;
            continue;
        }
        let Some((vma_start, vma_end, flags)) = uffd_wp::vma_bounds(cursor) else {
            REGISTER_FAILS.fetch_add(1, Relaxed);
            return Err(std::io::Error::from_raw_os_error(libc::ENOENT));
        };
        if (flags & uffd_wp::VMA_SHARED) == 0 {
            REGISTER_FAILS.fetch_add(1, Relaxed);
            return Err(std::io::Error::from_raw_os_error(libc::EINVAL));
        }
        let reg_len = vma_end - vma_start;
        if let Err(e) = uffd_wp::register(vma_start, reg_len) {
            REGISTER_FAILS.fetch_add(1, Relaxed);
            return Err(e);
        }
        REGISTERED_VMAS.fetch_add(1, Relaxed);
        insert_interval(&mut REGISTERED.lock(), vma_start, vma_end);
        cursor = vma_end;
    }
    Ok(())
}

fn granules(a: u64, l: u64) -> impl Iterator<Item = u64> {
    (a / GRANULE..(a + l).div_ceil(GRANULE)).map(|g| g * GRANULE)
}

fn each_whole(ranges: &[(u64, u64)], mut f: impl FnMut(u64, bool)) {
    for &(a, l) in ranges {
        super::each_granule(&[(a, l)], |g| f(g, g >= a && g + GRANULE <= a + l));
    }
}

fn is_granule_wp(addr: u64) -> bool {
    let g = addr & !(GRANULE - 1);
    WP_GRANULES.lock().as_ref().is_some_and(|s| s.contains(&g))
}

/// True if any granule overlapping `ranges` may currently have `_PAGE_UFFD_WP` set.
pub(super) fn has_wp(ranges: &[(u64, u64)]) -> bool {
    let set = WP_GRANULES.lock();
    let Some(s) = set.as_ref().filter(|s| !s.is_empty()) else { return false };
    ranges.iter().any(|&(a, l)| granules(a, l).any(|g| s.contains(&g)))
}

/// Write-protects `ranges` (`PROT_READ` equivalent) using `UFFDIO_WRITEPROTECT` under
/// `mmap_read_lock` with zero VMA splits. On error, leaves no partial WP behind on the failing range
/// and increments `fallbacks` so the caller falls back to `mprotect(PROT_READ)`.
pub(super) fn protect_read(ranges: &[(u64, u64)]) -> Result<(), String> {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileProtect);
    for &(a, l) in ranges {
        if l == 0 {
            continue;
        }
        if let Err(e) = ensure_registered(a, l) {
            FALLBACKS.fetch_add(1, Relaxed);
            return Err(format!("uffd_wp register {a:#x}+{l:#x}: {e}"));
        }
        orphan::note_range(a, l);
        // Record in WP_GRANULES before installing so any opener/rearm finds it even on partial failure.
        WP_GRANULES.lock().get_or_insert_default().extend(granules(a, l));
        let mut res = uffd_wp::protect(a, l);
        if let Err(ref e) = res
            && e.raw_os_error() == Some(libc::ENOENT)
        {
            // A `MAP_FIXED` remap replaced a VMA inside our cached interval: re-register and retry once.
            RETRY_ENOENT.fetch_add(1, Relaxed);
            subtract_interval(&mut REGISTERED.lock(), a, a.saturating_add(l));
            if ensure_registered(a, l).is_ok() {
                res = uffd_wp::protect(a, l);
            }
        }
        if let Err(e) = res {
            uffd_wp::clear(a, l);
            FALLBACKS.fetch_add(1, Relaxed);
            return Err(format!("uffd_wp protect {a:#x}+{l:#x}: {e}"));
        }
        WP_SET.fetch_add(1, Relaxed);
    }
    Ok(())
}

/// Clears `_PAGE_UFFD_WP` on any marked parts of `ranges`, forgetting whole covered granules.
/// Also wakes any thread blocked on a WP fault in those pages.
pub(super) fn clear_marked(ranges: &[(u64, u64)]) {
    let parts = take_marked(ranges);
    for (a, l) in parts {
        uffd_wp::clear(a, l);
        WP_CLEAR.fetch_add(1, Relaxed);
    }
}

/// Forgets WP bookkeeping for unmapped/replaced ranges without issuing any ioctl.
pub(super) fn forget(ranges: &[(u64, u64)]) {
    let _ = take_marked(ranges);
    let mut reg = REGISTERED.lock();
    for &(a, l) in ranges {
        subtract_interval(&mut reg, a, a.saturating_add(l));
    }
}

/// Drops WP granule tracking after an opener already cleared the kernel PTE bit (e.g. `orphan::open_rw`).
pub(super) fn forget_marked(ranges: &[(u64, u64)]) {
    if on() {
        let _ = take_marked(ranges);
    }
}

/// Closes `ranges` to `PROT_NONE` without ever calling `MADV_GUARD_INSTALL` on an active WP page
/// (Linux 7.3.9 hang). Any granule overlapping `WP_GRANULES` takes `mprotect(PROT_NONE)` then WP clear.
pub(super) fn close_none_safe(ranges: &[(u64, u64)], rearm: bool) -> Result<(), String> {
    if !on() || !has_wp(ranges) {
        return super::guard::close(ranges, rearm);
    }
    let (wp_ranges, clean_ranges) = split_by_granule(ranges, |g| has_wp(&[(g, GRANULE)]));
    if !clean_ranges.is_empty() {
        super::guard::close(&clean_ranges, rearm)?;
    }
    if !wp_ranges.is_empty() {
        super::guard::note_closed(&wp_ranges);
        crate::devmem::backing::protect(&wp_ranges, true)?;
        clear_marked(&wp_ranges);
    }
    Ok(())
}

/// Applies `PROT_READ` preferring `UFFDIO_WRITEPROTECT` on non-guarded granules and falling back to
/// `mprotect(PROT_READ)` for guarded granules or any range where `uffd_wp` fails.
pub(super) fn reprotect_read_mixed(target: &[(u64, u64)]) -> Result<(), String> {
    let guard_on = super::guard::on();
    let (guarded, clean) = if guard_on {
        split_by_granule(target, |g| super::guard::has_guarded(&[(g, GRANULE)]))
    } else {
        (Vec::new(), target.to_vec())
    };
    let mut mprotect_todo = guarded;
    if !clean.is_empty() {
        match protect_read(&clean) {
            Ok(()) => {
                if guard_on {
                    super::guard::note_open_if_unknown(&clean);
                }
            }
            Err(_) => mprotect_todo.extend_from_slice(&clean),
        }
    }
    if mprotect_todo.is_empty() {
        return Ok(());
    }
    if guard_on {
        super::guard::note_closed(&mprotect_todo);
    }
    for &(a, l) in &mprotect_todo {
        orphan::note_range(a, l);
        // SAFETY: protected title views of a VRAM chunk; a protection change only.
        if unsafe { libc::mprotect(a as *mut _, l as usize, libc::PROT_READ) } != 0 {
            return Err(format!("mprotect {a:#x}+{l:#x}: {}", std::io::Error::last_os_error()));
        }
    }
    if guard_on {
        super::guard::lift(&mprotect_todo);
    }
    Ok(())
}

/// Splits `ranges` into `(matching, non_matching)` coalesced spans by granule predicate.
fn split_by_granule(ranges: &[(u64, u64)], mut pred: impl FnMut(u64) -> bool) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let (mut yes, mut no): (Vec<(u64, u64)>, Vec<(u64, u64)>) = (Vec::new(), Vec::new());
    for &(a, l) in ranges {
        if l == 0 {
            continue;
        }
        let end = a.saturating_add(l);
        let mut g = (a / GRANULE) * GRANULE;
        while g < end {
            let lo = g.max(a);
            let hi = (g + GRANULE).min(end);
            let out = if pred(g) { &mut yes } else { &mut no };
            match out.last_mut() {
                Some(r) if r.0 + r.1 == lo => r.1 += hi - lo,
                _ => out.push((lo, hi - lo)),
            }
            g += GRANULE;
        }
    }
    (yes, no)
}

fn take_marked(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut wp = WP_GRANULES.lock();
    let Some(set) = wp.as_mut().filter(|s| !s.is_empty()) else { return out };
    each_whole(ranges, |g, whole| {
        if if whole { set.remove(&g) } else { set.contains(&g) } {
            match out.last_mut() {
                Some(r) if r.0 + r.1 == g => r.1 += GRANULE,
                _ => out.push((g, GRANULE)),
            }
        }
    });
    clip(&out, ranges)
}

fn clip(spans: &[(u64, u64)], ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(spans.len());
    for &(a, l) in spans {
        for &(b, m) in ranges {
            let (lo, hi) = (a.max(b), (a + l).min(b + m));
            if lo < hi {
                out.push((lo, hi - lo));
            }
        }
    }
    out
}

pub(in crate::phys) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("registered_vmas", &REGISTERED_VMAS),
        ("register_fails", &REGISTER_FAILS),
        ("wp_set", &WP_SET),
        ("wp_clear", &WP_CLEAR),
        ("faults", &FAULTS),
        ("faults_orphan", &FAULTS_ORPHAN),
        ("wake_retries", &WAKE_RETRIES),
        ("retry_enoent", &RETRY_ENOENT),
        ("fallbacks", &FALLBACKS),
    ] {
        out.push((format!("vram_tiles.uffd_wp.{name}"), v.load(Relaxed)));
    }
    out.push(("vram_tiles.uffd_wp.on".into(), u64::from(on())));
}

#[cfg(test)]
#[path = "vram_host_uffd_tests.rs"]
mod tests;
