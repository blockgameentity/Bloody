//! A live convoy on this machine: one thread populates a big fresh memfd mapping (`MADV_POPULATE_WRITE`: the address-space
//! lock held for read for tens of milliseconds, tagged `prefault`), a writer `mprotect`s another mapping in a loop (queues
//! for the write side behind it) and a reader `process_vm_readv`s its own memory (queues behind the writer). The census must
//! name the populate thread as the holder and the other two as waiters.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::sampler::{Config, Handle, spawn};
use super::{Op, enter, file, force_on};

const POPULATE_MIB: usize = 256;

fn memfd_map(mib: usize) -> *mut libc::c_void {
    // SAFETY: a fresh anonymous file mapped shared; sized before the map.
    unsafe {
        let fd = libc::memfd_create(c"census-convoy".as_ptr(), 0);
        assert!(fd >= 0, "memfd_create");
        assert_eq!(libc::ftruncate(fd, (mib << 20) as i64), 0);
        let p = libc::mmap(std::ptr::null_mut(), mib << 20, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        assert_ne!(p, libc::MAP_FAILED);
        libc::close(fd);
        p
    }
}

struct Run {
    census: file::Census,
}

fn convoy(path: &std::path::Path, populates: usize, piggyback: bool) -> Run {
    force_on();
    let handle: Handle = spawn(Config { path: path.to_owned(), detect: Duration::from_millis(1), sample: Duration::from_micros(500), raw: true, piggyback }).expect("sampler");
    let done = Arc::new(AtomicBool::new(false));
    let scratch = unsafe { libc::mmap(std::ptr::null_mut(), 1 << 20, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as usize;
    assert_ne!(scratch, libc::MAP_FAILED as usize);
    let writer = {
        let done = done.clone();
        std::thread::Builder::new()
            .name("cv-writer".into())
            .spawn(move || {
                let mut i = 0usize;
                while !done.load(Relaxed) {
                    // SAFETY: protection flips on the thread's own scratch pages.
                    unsafe { libc::mprotect((scratch + (i % 64) * 4096) as *mut _, 4096, if i % 2 == 0 { libc::PROT_READ } else { libc::PROT_READ | libc::PROT_WRITE }) };
                    i += 1;
                }
            })
            .unwrap()
    };
    let reader = {
        let done = done.clone();
        std::thread::Builder::new()
            .name("cv-reader".into())
            .spawn(move || {
                let mut word = [0u8; 8];
                while !done.load(Relaxed) {
                    let _tag = enter(Op::ProcessVm);
                    let local = libc::iovec { iov_base: word.as_mut_ptr().cast(), iov_len: 8 };
                    let remote = libc::iovec { iov_base: scratch as *mut libc::c_void, iov_len: 8 };
                    // SAFETY: reads 8 bytes of our own scratch page into `word`.
                    unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
                }
            })
            .unwrap()
    };
    let populate = std::thread::Builder::new()
        .name("cv-populate".into())
        .spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            for _ in 0..populates {
                let p = memfd_map(POPULATE_MIB);
                {
                    let _tag = enter(Op::Prefault);
                    // SAFETY: populating the fresh mapping made above.
                    let r = unsafe { libc::madvise(p, POPULATE_MIB << 20, libc::MADV_POPULATE_WRITE) };
                    assert_eq!(r, 0, "MADV_POPULATE_WRITE: {}", std::io::Error::last_os_error());
                }
                // SAFETY: unmapping what this iteration mapped.
                unsafe { libc::munmap(p, POPULATE_MIB << 20) };
                std::thread::sleep(Duration::from_millis(20));
            }
        })
        .unwrap();
    populate.join().unwrap();
    std::thread::sleep(Duration::from_millis(30));
    done.store(true, Relaxed);
    writer.join().unwrap();
    reader.join().unwrap();
    handle.stop();
    Run { census: file::parse(&std::fs::read_to_string(path).unwrap()) }
}

#[test]
fn the_census_names_the_populate_thread_as_the_holder_of_a_live_convoy() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("census.txt");
    let t = Instant::now();
    let run = convoy(&path, 4, false);
    let c = &run.census;
    let text = std::fs::read_to_string(&path).unwrap();
    eprintln!("convoy took {:?}: {} episodes, stats {:?}", t.elapsed(), c.episodes.len(), c.stats);
    assert!(!c.episodes.is_empty(), "no episode: the populate never made the others queue\n{}", text.lines().take(20).collect::<Vec<_>>().join("\n"));
    let mut holder_us = 0u64;
    let mut waited = false;
    for e in &c.episodes {
        eprintln!("episode {} {} ms waiters {:?} holders {:?}", e.id, e.us() / 1000, e.waiters.iter().map(|w| (&w.name, &w.wchan, w.us / 1000)).collect::<Vec<_>>(), e.by_holder());
        waited |= e.waiters.iter().any(|w| w.name == "cv-writer" || w.name == "cv-reader");
        holder_us += e.holders.iter().filter(|h| h.name == "cv-populate" && h.kind == "prefault").map(|h| h.end_us - h.begin_us).sum::<u64>();
    }
    assert!(waited, "the writer or reader was never seen queued");
    assert!(holder_us >= 10_000, "the populate thread held for {holder_us} us in the census");
    // It is the biggest holder of the run (a writer that just got the lock is one for a sample or two, at most).
    let total = |name: &str| -> u64 { c.episodes.iter().flat_map(|e| &e.holders).filter(|h| h.name == name).map(|h| h.end_us - h.begin_us).sum() };
    assert!(total("cv-populate") > total("cv-writer") && total("cv-populate") > total("cv-reader"), "populate {} writer {} reader {}", total("cv-populate"), total("cv-writer"), total("cv-reader"));
    assert!(text.contains("\nT ep="), "raw mode writes the samples");
}

/// Returns once `count` threads of this process whose names start with `prefix` are asleep.
fn wait_until_all_sleep(prefix: &str, count: usize) {
    let asleep = || {
        let tasks = std::fs::read_dir("/proc/self/task").unwrap().filter_map(Result::ok);
        tasks.filter_map(|t| std::fs::read_to_string(t.path().join("stat")).ok()).filter(|s| super::parse::parse_name(s).starts_with(prefix) && super::parse::parse_state(s) == Some(b'S')).count()
    };
    while asleep() < count {
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// CPU time spent so far by the sampler thread of this process (`sum_exec_runtime`).
fn census_cpu_us() -> u64 {
    let tasks = std::fs::read_dir("/proc/self/task").unwrap();
    let census = tasks.filter_map(Result::ok).map(|t| t.path()).find(|p| std::fs::read_to_string(p.join("comm")).is_ok_and(|c| c.trim() == "mmap-census"));
    let stat = std::fs::read_to_string(census.expect("sampler thread").join("schedstat")).unwrap();
    stat.split_whitespace().next().unwrap().parse::<u64>().unwrap() / 1000
}

/// With sixty parked threads and nothing queued the detector is one `wchan` read per thread every 5 ms.
#[test]
fn an_idle_detector_with_many_threads_costs_a_few_percent_of_a_core_at_most() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("idle.txt");
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let rx = Arc::new(parking_lot::Mutex::new(rx));
    let parked: Vec<_> = (0..60)
        .map(|i| {
            let rx = rx.clone();
            std::thread::Builder::new().name(format!("idle-{i}")).spawn(move || { let _ = rx.lock().recv(); }).unwrap()
        })
        .collect();
    // Parked for real before the census starts: a thread still being set up takes the address-space lock.
    wait_until_all_sleep("idle-", 60);
    let h = spawn(Config { path: path.clone(), detect: Duration::from_millis(5), sample: Duration::from_millis(1), raw: false, piggyback: false }).unwrap();
    let t = Instant::now();
    std::thread::sleep(Duration::from_millis(1000));
    let cpu_us = census_cpu_us();
    let wall = t.elapsed();
    h.stop();
    drop(tx);
    parked.into_iter().for_each(|p| p.join().unwrap());
    let c = file::parse(&std::fs::read_to_string(&path).unwrap());
    eprintln!("idle detector: {} scans in {wall:?}, {} us busy = {:.1} us a scan, {:.2} % of one core", c.stats.detects, c.stats.busy_us, c.stats.busy_us as f64 / c.stats.detects.max(1) as f64, c.stats.busy_us as f64 / wall.as_micros() as f64 * 100.0);
    assert!(c.stats.detects >= 50, "{:?}", c.stats);
    assert!(c.stats.ticks == 0 && c.episodes.is_empty(), "nothing was waiting: {:?}\n{}", c.stats, std::fs::read_to_string(&path).unwrap());
    // CPU time, not `busy_us`: that is wall time and holds every preemption of a nice-19 thread on a loaded machine.
    assert!(cpu_us < 100_000, "{cpu_us} us of CPU: {:?}", c.stats);
}

/// Triggered by pokes, as the recorder's kernel-wait sampler does: no scan of our own, same holder named.
#[test]
fn a_piggybacking_census_starts_its_episodes_on_the_recorders_pokes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("piggy.txt");
    let stop = Arc::new(AtomicBool::new(false));
    let poker = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                super::poke();
                std::thread::sleep(Duration::from_millis(3));
            }
        })
    };
    force_on();
    let run = convoy(&path, 4, true);
    stop.store(true, Relaxed);
    poker.join().unwrap();
    let c = &run.census;
    assert_eq!(c.stats.detects, 0, "a piggybacking sampler never scans: {:?}", c.stats);
    assert!(!c.episodes.is_empty(), "{:?}", c.stats);
    let held: u64 = c.episodes.iter().flat_map(|e| &e.holders).filter(|h| h.name == "cv-populate").map(|h| h.end_us - h.begin_us).sum();
    assert!(held >= 5_000, "held {held} us: {:?}", c.episodes.iter().map(|e| e.by_holder()).collect::<Vec<_>>());
}
