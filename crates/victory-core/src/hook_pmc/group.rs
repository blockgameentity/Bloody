//! One thread's counter group (`perf_event_open` on itself, user mode only) and its reading.
//!
//! Fast path: `rdpmc` through each event's mmap page, about 25 cycles an event; on-CPU time is the page's
//! `time_enabled` carried on by the TSC. A page whose `index` is 0 has no counter now (an E core, or multiplexed away):
//! no reading. Where the kernel does not allow `rdpmc`, one `read()` of the whole group.

use std::io;
use std::ptr::{null_mut, read_volatile};
use std::sync::atomic::{Ordering::SeqCst, compiler_fence};

use super::events::{CODES, Delta, EVENTS, FIELDS, Reading, attr_of, between, counter_value, list_holds, median, tsc_ns};

const PMU: &str = "/sys/bus/event_source/devices/cpu_core";
const IOC_ENABLE: u64 = 0x2400;
const IOC_FLAG_GROUP: u64 = 1;
/// `PERF_FORMAT_TOTAL_TIME_ENABLED | _TOTAL_TIME_RUNNING | _GROUP`.
const READ_FORMAT: u64 = 1 | 2 | 8;
/// `disabled`, `exclude_kernel`, `exclude_hv`.
const FLAGS: u64 = 1 | 1 << 5 | 1 << 6;
const CAP_RDPMC: u64 = 1 << 2;
const CAP_TIME: u64 = 1 << 3;

/// `perf_event_attr`, its first published size.
#[repr(C)]
#[derive(Default)]
struct Attr {
    kind: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup: u32,
    bp_type: u32,
    config1: u64,
}
const _: () = assert!(size_of::<Attr>() == 64);

/// The head of `perf_event_mmap_page`.
#[repr(C)]
struct Page {
    _version: u32,
    _compat: u32,
    lock: u32,
    index: u32,
    offset: i64,
    enabled: u64,
    running: u64,
    caps: u64,
    width: u16,
    shift: u16,
    mult: u32,
    time_offset: u64,
}

/// Why there is no group.
#[derive(Debug)]
pub enum Refused {
    /// The thread is on an E core now: ask again later.
    Later,
    Never(String),
}

pub struct Group {
    fds: [i32; EVENTS],
    pages: [*mut Page; EVENTS],
    n: usize,
    rdpmc: bool,
    mult: u32,
    shift: u16,
    /// What two readings in a row differ by.
    pub cost: Delta,
}

impl Group {
    /// The largest group of [`CODES`] that counts on this thread, at most `most` events.
    pub fn open(most: usize, allow_rdpmc: bool) -> Result<Group, Refused> {
        let sys = |f: &str| std::fs::read_to_string(format!("{PMU}/{f}")).map_err(|e| Refused::Never(format!("no hybrid Intel P-core PMU ({f}: {e})")));
        let pmu: u32 = sys("type")?.trim().parse().map_err(|e| Refused::Never(format!("PMU type: {e}")))?;
        let cpus = sys("cpus")?;
        let name = std::fs::read_to_string(format!("{PMU}/caps/pmu_name")).unwrap_or_default();
        if !matches!(name.trim(), "alderlake_hybrid" | "raptorlake_hybrid" | "") {
            return Err(Refused::Never(format!("the event codes are not checked for {}", name.trim())));
        }
        // SAFETY: no arguments.
        let on_p = || list_holds(&cpus, unsafe { libc::sched_getcpu() } as u32);
        let mut why = String::new();
        for n in (3..=most.min(EVENTS)).rev() {
            let mut g = match Group::open_n(n, pmu, allow_rdpmc) {
                Ok(g) => g,
                Err(e) => {
                    why = format!("{n} events: {e}");
                    continue;
                }
            };
            for _ in 0..20 {
                let before = on_p();
                let counted = g.calibrate();
                if counted {
                    return Ok(g);
                }
                if !before || !on_p() {
                    return Err(Refused::Later);
                }
            }
            why = format!("{n} events do not count together");
        }
        Err(Refused::Never(why))
    }

    fn open_n(n: usize, pmu: u32, allow_rdpmc: bool) -> io::Result<Group> {
        let mut g = Group { fds: [-1; EVENTS], pages: [null_mut(); EVENTS], n: 0, rdpmc: allow_rdpmc, mult: 0, shift: 0, cost: [0; FIELDS] };
        for code in &CODES[..n] {
            let (kind, config) = attr_of(*code, pmu);
            let attr = Attr { kind, config, size: 64, read_format: READ_FORMAT, flags: if g.n == 0 { FLAGS } else { FLAGS & !1 }, ..Attr::default() };
            // SAFETY: `attr` is a valid attribute block of the size it names; pid 0 is this thread; 8 is `FD_CLOEXEC`.
            let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, &raw const attr, 0, -1, g.fds[0], 8u64) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            g.fds[g.n] = fd as i32;
            // SAFETY: a fresh read-only mapping of the event's own first page.
            let page = unsafe { libc::mmap(null_mut(), 4096, libc::PROT_READ, libc::MAP_SHARED, fd as i32, 0) };
            if page == libc::MAP_FAILED {
                g.rdpmc = false;
            } else {
                g.pages[g.n] = page.cast();
            }
            g.n += 1;
        }
        // SAFETY: an ioctl without memory arguments on our own descriptor.
        if unsafe { libc::ioctl(g.fds[0], IOC_ENABLE as _, IOC_FLAG_GROUP) } != 0 {
            return Err(io::Error::last_os_error());
        }
        if g.rdpmc {
            let p = g.pages[0];
            // SAFETY: every page is mapped while `rdpmc` is still set.
            let caps = unsafe { read_volatile(&raw const (*p).caps) };
            g.rdpmc = caps & CAP_RDPMC != 0 && caps & CAP_TIME != 0;
            // SAFETY: as above; the two do not change after boot.
            (g.mult, g.shift) = unsafe { (read_volatile(&raw const (*p).mult), read_volatile(&raw const (*p).shift)) };
        }
        Ok(g)
    }

    /// Measures the cost of a reading; false when the group is not counting.
    fn calibrate(&mut self) -> bool {
        let mut deltas = Vec::with_capacity(256);
        for _ in 0..256 {
            if let (Some(a), Some(b)) = (self.read(), self.read())
                && b.v[2] > a.v[2]
                && let Some(d) = between(&a, &b)
            {
                deltas.push(d);
            }
        }
        self.cost = median(&deltas);
        deltas.len() >= 128
    }

    pub fn events(&self) -> usize {
        self.n
    }

    pub fn uses_rdpmc(&self) -> bool {
        self.rdpmc
    }

    #[inline]
    pub fn read(&self) -> Option<Reading> {
        if self.rdpmc { self.read_fast() } else { self.read_slow() }
    }

    #[inline]
    fn read_fast(&self) -> Option<Reading> {
        use std::arch::x86_64::{_mm_lfence, _rdtsc};
        let mut r = Reading::default();
        // SAFETY: `rdpmc` is set only when every page is mapped and the kernel allows the instruction; the pages live as
        // long as `self`. The fences keep the measured code's loads out of the reading, and the reading out of it.
        unsafe {
            _mm_lfence();
            let lead = self.pages[0];
            loop {
                let lock = read_volatile(&raw const (*lead).lock);
                compiler_fence(SeqCst);
                let (enabled, running) = (read_volatile(&raw const (*lead).enabled), read_volatile(&raw const (*lead).running));
                let base = read_volatile(&raw const (*lead).time_offset);
                r.v[0] = tsc_ns(_rdtsc(), self.mult, self.shift);
                compiler_fence(SeqCst);
                if read_volatile(&raw const (*lead).lock) == lock {
                    r.v[1] = enabled.wrapping_add(base).wrapping_add(r.v[0]);
                    r.idle_ns = enabled.wrapping_sub(running);
                    break;
                }
            }
            for (slot, &p) in r.v[2..].iter_mut().zip(&self.pages[..self.n]) {
                loop {
                    let lock = read_volatile(&raw const (*p).lock);
                    compiler_fence(SeqCst);
                    let index = read_volatile(&raw const (*p).index);
                    if index == 0 {
                        return None;
                    }
                    let offset = read_volatile(&raw const (*p).offset);
                    let width = read_volatile(&raw const (*p).width);
                    let raw = rdpmc(index - 1);
                    compiler_fence(SeqCst);
                    if read_volatile(&raw const (*p).lock) == lock {
                        *slot = counter_value(offset, raw, u32::from(width));
                        break;
                    }
                }
            }
            _mm_lfence();
        }
        Some(r)
    }

    fn read_slow(&self) -> Option<Reading> {
        // The count, time enabled, time running, one value an event.
        let mut buf = [0u64; 3 + EVENTS];
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: both calls write only into the buffers given, of the sizes given.
        let got = unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts);
            libc::read(self.fds[0], buf.as_mut_ptr().cast(), size_of_val(&buf))
        };
        if got != ((3 + self.n) * 8) as isize {
            return None;
        }
        let mut r = Reading { idle_ns: buf[1].wrapping_sub(buf[2]), ..Reading::default() };
        r.v[0] = ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64;
        r.v[1] = buf[1];
        r.v[2..].copy_from_slice(&buf[3..]);
        Some(r)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        for i in 0..self.n {
            // SAFETY: our own mapping and descriptor, let go once.
            unsafe {
                if !self.pages[i].is_null() {
                    libc::munmap(self.pages[i].cast(), 4096);
                }
                libc::close(self.fds[i]);
            }
        }
    }
}

/// SAFETY: the kernel must allow `rdpmc` to this process (`cap_user_rdpmc`) and `counter` be one it named.
#[inline]
unsafe fn rdpmc(counter: u32) -> u64 {
    let (lo, hi): (u32, u32);
    // SAFETY: the caller's; the instruction touches no memory.
    unsafe { std::arch::asm!("rdpmc", in("ecx") counter, out("eax") lo, out("edx") hi, options(nostack, nomem, preserves_flags)) };
    u64::from(hi) << 32 | u64::from(lo)
}

/// TSC ticks a second, to turn `ref_cycles` into time.
pub fn tsc_hz() -> u64 {
    static HZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HZ.get_or_init(|| {
        // SAFETY: only reads a counter.
        let tsc = || unsafe { std::arch::x86_64::_rdtsc() };
        let (t, a) = (std::time::Instant::now(), tsc());
        std::thread::sleep(std::time::Duration::from_millis(20));
        let b = tsc();
        ((b - a) as f64 / t.elapsed().as_secs_f64()) as u64
    })
}
