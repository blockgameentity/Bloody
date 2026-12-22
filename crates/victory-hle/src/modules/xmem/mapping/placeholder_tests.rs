//! Placeholder tests: the title's carving (split, replace, release back, coalesce) never leaves
//! its range unmapped, not even for a moment another thread could use; replaced pieces are real
//! read-write memory, physical views in them stay right, and the books follow every step.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use parking_lot::RwLock;

use super::super::super::{
    MEM_COMMIT, MEM_RESERVE, MemoryBasicInformation, PAGE_READWRITE, XMemAllocatePhysicalPages,
    XMemMapPhysicalPages, XMemVirtualAlloc, XMemVirtualFree, XMemVirtualQuery, readable,
};
use super::*;

const MEM_RELEASE: u32 = 0x8000;
const PRESERVE: u32 = MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER;
const COALESCE: u32 = MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS;
/// The title's replace (`+0x1e8658d`): reserve, replace, 64 KiB physical pages.
const REPLACE: u32 = 0x2040_6000;
/// 64 KiB, a physical page and the granularity.
const K64: usize = 64 << 10;

/// A placeholder of `len` bytes, as the title asks for one (`+0x1e86489`).
fn placeholder(len: usize) -> usize {
    // SAFETY: a fresh reservation, released by the test.
    let at = unsafe {
        XMemVirtualAlloc(std::ptr::null_mut(), len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 7, PAGE_NOACCESS)
    } as usize;
    assert_ne!(at, 0, "a placeholder");
    at
}

fn free(at: usize, size: usize, kind: u32) -> i32 {
    // SAFETY: the tests free only their own ranges.
    unsafe { XMemVirtualFree(at as *mut c_void, size, kind) }
}

/// The title's replace of `[at, at + size)` (`0x1404`: read-write and GPU bits).
fn replace_at(at: usize, size: usize) -> usize {
    // SAFETY: a range of the test's own placeholder.
    unsafe { XMemVirtualAlloc(at as *mut c_void, size, REPLACE, 0x27, 0x1404) as usize }
}

/// Whether every page of `[at, at + len)` is mapped (`mincore` fails on an unmapped one).
fn mapped(at: usize, len: usize) -> bool {
    let mut v = vec![0u8; len.div_ceil(4096)];
    // SAFETY: a page-aligned range and room for one byte per page.
    unsafe { libc::mincore(at as *mut c_void, len, v.as_mut_ptr()) == 0 }
}

/// The `/proc/self/maps` permissions of the mapping holding `at` (`---p`, `rw-p`, `rw-s`).
fn perms(at: usize) -> String {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    for line in maps.lines() {
        let mut f = line.split_whitespace();
        let (range, p) = (f.next().unwrap(), f.next().unwrap());
        let (a, b) = range.split_once('-').unwrap();
        let (a, b) = (usize::from_str_radix(a, 16).unwrap(), usize::from_str_radix(b, 16).unwrap());
        if (a..b).contains(&at) {
            return p.to_owned();
        }
    }
    "unmapped".to_owned()
}

/// The books' entries inside `[at, at + len)`: base offset, size and state.
fn books(at: usize, len: usize) -> Vec<(usize, usize, State)> {
    MAPPINGS.read().range(at..at + len).map(|(&b, m)| (b - at, m.size, m.state)).collect()
}

fn query_state(at: usize) -> (usize, usize, u32) {
    let mut info = std::mem::MaybeUninit::<MemoryBasicInformation>::uninit();
    // SAFETY: room for the structure.
    let n = unsafe { XMemVirtualQuery(at as *const c_void, info.as_mut_ptr(), size_of::<MemoryBasicInformation>()) };
    assert_ne!(n, 0);
    // SAFETY: written by the query.
    let info = unsafe { info.assume_init() };
    (info.base_address as usize, info.region_size, info.state)
}

/// The title's carving step by step: four splits, each piece replaced, the rest a placeholder.
/// The range is one mapping the whole time, pieces are read-write, the rest `PROT_NONE`, and the
/// books, the query and the readable probe agree.
#[test]
fn the_titles_carving_keeps_the_range_mapped_and_the_books_right() {
    let sizes = [3 * K64, 2 * K64, 5 * K64, K64];
    let rest = 4 * K64;
    let total = sizes.iter().sum::<usize>() + rest;
    let base = placeholder(total);
    assert_eq!(perms(base), "---p");
    assert_eq!(books(base, total), vec![(0, total, State::Placeholder)]);
    let mut at = base;
    for &size in &sizes {
        assert_eq!(free(at, size, PRESERVE), 1);
        assert!(mapped(base, total), "a split leaves the range mapped");
        assert_eq!(perms(at), "---p");
        at += size;
    }
    let pieces: Vec<(usize, usize, State)> = sizes
        .iter()
        .scan(0, |o, &s| {
            *o += s;
            Some((*o - s, s, State::Placeholder))
        })
        .chain([(total - rest, rest, State::Placeholder)])
        .collect();
    assert_eq!(books(base, total), pieces);
    let mut at = base;
    for (i, &size) in sizes.iter().enumerate() {
        assert_eq!(replace_at(at, size), at, "replace piece {i}");
        assert!(mapped(base, total));
        assert_eq!(perms(at), "rw-p");
        // SAFETY: the piece is read-write now.
        unsafe {
            std::ptr::write_bytes(at as *mut u8, 0x40 + i as u8, size);
            assert_eq!(((at + size - 1) as *const u8).read_volatile(), 0x40 + i as u8);
        }
        assert_eq!(query_state(at), (at, size, MEM_COMMIT));
        assert!(matches!(readable::probe(at as u64), victory_gpu::ReadableProbe::Readable(_)));
        at += size;
    }
    let rest_at = base + total - rest;
    assert_eq!(perms(rest_at), "---p", "the rest stays a placeholder");
    assert_eq!(query_state(rest_at), (rest_at, rest, MEM_RESERVE));
    assert_eq!(readable::probe(rest_at as u64), victory_gpu::ReadableProbe::Unreadable);
    let replaced: Vec<State> = books(base, total).iter().map(|e| e.2).collect();
    assert_eq!(replaced, [[State::Replaced; 4].as_slice(), &[State::Placeholder]].concat());
    // The title's teardown (`+0x2473140`): every piece released on its own.
    let mut at = base;
    for &size in &sizes {
        assert_eq!(free(at, 0, MEM_RELEASE), 1);
        at += size;
    }
    assert_eq!(free(rest_at, 0, MEM_RELEASE), 1);
    assert!(books(base, total).is_empty());
    assert!(!mapped(base, total), "a plain release gives the address space back");
}

/// While other threads keep asking the host for memory *inside* the range (`MAP_FIXED_NOREPLACE`,
/// what any `mmap` that lands there does), the title's split, replace, release back to a
/// placeholder and coalesce never give them a page: before this change the split unmapped the
/// whole reservation until the replaces mapped it again.
#[test]
fn no_other_mapping_lands_in_a_placeholder_while_it_is_carved() {
    const PIECES: usize = 4;
    const PIECE: usize = 2 * K64;
    let total = PIECES * PIECE + PIECE;
    let range: Arc<RwLock<Option<(usize, usize)>>> = Arc::new(RwLock::new(None));
    let (stop, stolen, probes) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let hammers: Vec<_> = (0..4)
        .map(|t| {
            let (range, stop, stolen, probes) = (range.clone(), stop.clone(), stolen.clone(), probes.clone());
            std::thread::spawn(move || {
                let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(t + 1);
                while !stop.load(Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let guard = range.read();
                    let Some((lo, len)) = *guard else {
                        drop(guard);
                        std::thread::yield_now();
                        continue;
                    };
                    let at = lo + (x as usize % (len / 4096)) * 4096;
                    // SAFETY: a request that refuses to replace anything; a success is unmapped.
                    let p = unsafe {
                        libc::mmap(
                            at as *mut c_void,
                            4096,
                            libc::PROT_READ,
                            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                            -1,
                            0,
                        )
                    };
                    probes.fetch_add(1, Relaxed);
                    if p != libc::MAP_FAILED {
                        stolen.fetch_add(1, Relaxed);
                        // SAFETY: the page just mapped.
                        unsafe { libc::munmap(p, 4096) };
                    }
                }
            })
        })
        .collect();
    // On a busy machine the other threads hardly run: more rounds until they probed enough.
    let give_up = std::time::Instant::now() + std::time::Duration::from_secs(60);
    for round in 0.. {
        if round >= 300 && (probes.load(Relaxed) > 1000 || std::time::Instant::now() > give_up) {
            break;
        }
        let base = placeholder(total);
        *range.write() = Some((base, total));
        for i in 0..PIECES {
            assert_eq!(free(base + i * PIECE, PIECE, PRESERVE), 1, "round {round} split {i}");
        }
        for i in 0..PIECES {
            assert_eq!(replace_at(base + i * PIECE, PIECE), base + i * PIECE, "round {round} replace {i}");
        }
        // Two pieces back to placeholders and merged with the rest, then replaced as one.
        let back = base + 2 * PIECE;
        assert_eq!(free(back, 0, PRESERVE), 1);
        assert_eq!(free(back + PIECE, PIECE, PRESERVE), 1);
        assert_eq!(free(back, total - 2 * PIECE, COALESCE), 1);
        assert_eq!(books(back, total - 2 * PIECE), vec![(0, total - 2 * PIECE, State::Placeholder)]);
        assert_eq!(replace_at(back, total - 2 * PIECE), back);
        assert!(mapped(base, total), "round {round}");
        *range.write() = None;
        for at in [base, base + PIECE, back] {
            assert_eq!(free(at, 0, MEM_RELEASE), 1);
        }
    }
    stop.store(true, Relaxed);
    for h in hammers {
        h.join().unwrap();
    }
    assert!(probes.load(Relaxed) > 1000, "the other threads probed ({})", probes.load(Relaxed));
    assert_eq!(stolen.load(Relaxed), 0, "pages of a placeholder another mapping took");
}

/// Physical pages shown in a replaced piece: an alias in another piece shows the same bytes; the
/// piece released back to a placeholder leaves the books and is `PROT_NONE`, the bytes stay in the
/// backing (the alias still reads them), and the piece replaced again reads zero.
#[test]
fn views_of_physical_pages_follow_the_pieces() {
    let mut count = 2usize;
    let mut numbers = [0usize; 2];
    assert_eq!(XMemAllocatePhysicalPages(0, &mut count, numbers.as_mut_ptr()), 1);
    let piece = 2 * K64;
    let base = placeholder(3 * piece);
    let (a, b) = (base, base + piece);
    assert_eq!(free(a, piece, PRESERVE), 1);
    assert_eq!(free(b, piece, PRESERVE), 1);
    for at in [a, b] {
        assert_eq!(replace_at(at, piece), at);
        // SAFETY: a replaced piece of ours and two page numbers just allocated.
        assert_eq!(unsafe { XMemMapPhysicalPages(at as *mut c_void, 2, numbers.as_ptr()) } as usize, at);
        assert_eq!(perms(at), "rw-s");
    }
    // SAFETY: both pieces show the same two physical pages, read-write.
    unsafe {
        std::ptr::write_bytes(a as *mut u8, 0x5a, piece);
        assert_eq!(((b + K64 + 7) as *const u8).read_volatile(), 0x5a, "the alias shows the write");
    }
    assert!(alias::slices_for(a, piece).is_some());
    assert_eq!(free(a, 0, PRESERVE), 1, "back to a placeholder");
    assert!(alias::slices_for(a, piece).is_none(), "the books forgot the view");
    assert!(alias::slices_for(b, piece).is_some());
    assert_eq!(perms(a), "---p");
    assert!(mapped(base, 3 * piece));
    assert_eq!(readable::probe(a as u64), victory_gpu::ReadableProbe::Unreadable);
    // SAFETY: the alias is still a view of the pages.
    assert_eq!(unsafe { ((b + 3) as *const u8).read_volatile() }, 0x5a, "the backing kept its bytes");
    assert_eq!(replace_at(a, piece), a);
    // SAFETY: replaced again: plain fresh memory.
    assert_eq!(unsafe { ((a + 3) as *const u8).read_volatile() }, 0, "a fresh reservation reads zero");
    for at in [a, b, base + 2 * piece] {
        assert_eq!(free(at, 0, MEM_RELEASE), 1);
    }
}

/// What Windows refuses is refused, and leaves everything as it was: a split of a plain
/// reservation or past its placeholder, a replace across two placeholders, a coalesce over a
/// replaced piece or from inside a placeholder, a commit or decommit in a placeholder.
#[test]
fn refusals_leave_the_range_and_the_books_alone() {
    // SAFETY: a plain reservation, released below.
    let plain = unsafe { XMemVirtualAlloc(std::ptr::null_mut(), 4 * K64, MEM_RESERVE, 0, PAGE_READWRITE) } as usize;
    assert_eq!(free(plain, K64, PRESERVE), 0, "not a placeholder");
    assert_eq!(books(plain, 4 * K64), vec![(0, 4 * K64, State::Plain)]);
    assert_eq!(free(plain, 0, MEM_RELEASE), 1);

    let base = placeholder(4 * K64);
    let before = books(base, 4 * K64);
    assert_eq!(free(base + K64, 4 * K64, PRESERVE), 0, "past the placeholder");
    assert_eq!(free(base + 100, K64, PRESERVE), 0, "not page aligned");
    assert_eq!(free(base, 0, PRESERVE), 0, "a split needs a size");
    assert_eq!(books(base, 4 * K64), before);
    assert_eq!(free(base, K64, PRESERVE), 1);
    assert_eq!(replace_at(base, 2 * K64), 0, "across two placeholders");
    assert_eq!(perms(base + K64), "---p");
    assert_eq!(free(base + K64, K64, COALESCE), 0, "a coalesce that ends inside a placeholder");
    assert_eq!(replace_at(base, K64), base);
    assert_eq!(free(base, 2 * K64, COALESCE), 0, "a replaced piece is not a placeholder");
    assert_eq!(free(base + K64, 0, PRESERVE), 0, "a split needs a size");
    // SAFETY: a commit inside our placeholder: refused (null), nothing mapped over it.
    let commit = unsafe { XMemVirtualAlloc((base + 2 * K64) as *mut c_void, K64, MEM_COMMIT, 0, PAGE_READWRITE) };
    assert!(commit.is_null(), "a commit in a placeholder");
    assert_eq!(perms(base + 2 * K64), "---p");
    // SAFETY: a decommit inside our placeholder: nothing to take back.
    assert_eq!(unsafe { XMemVirtualFree((base + 2 * K64) as *mut c_void, K64, 0x4000) }, 1);
    assert_eq!(perms(base + 2 * K64), "---p");
    assert_eq!(
        books(base, 4 * K64),
        vec![(0, K64, State::Replaced), (K64, 3 * K64, State::Placeholder)]
    );
    assert!(mapped(base, 4 * K64));
    assert_eq!(free(base, 0, MEM_RELEASE), 1);
    assert_eq!(free(base + K64, 0, MEM_RELEASE), 1);
}
