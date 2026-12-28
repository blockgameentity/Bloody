use super::*;

/// kB of `[start, end)` that 2 MiB entries map, from `smaps`.
fn huge_kb(start: usize, end: usize) -> u64 {
    let text = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let (mut inside, mut kb) = (false, 0);
    for line in text.lines() {
        let first = line.split_whitespace().next().unwrap_or("");
        if let Some((a, b)) = first.split_once('-')
            && let (Ok(a), Ok(b)) = (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16))
        {
            inside = a < end && b > start;
        } else if inside && ["AnonHugePages:", "ShmemPmdMapped:"].contains(&first) {
            kb += line.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        }
    }
    kb
}

#[test]
fn only_whole_blocks_are_named() {
    assert_eq!(blocks_inside(1, 3 * BLOCK + 5), BLOCK..3 * BLOCK);
    assert_eq!(blocks_inside(BLOCK, 2 * BLOCK), BLOCK..2 * BLOCK);
    assert!(blocks_inside(BLOCK + 1, 2 * BLOCK + 9).is_empty());
    assert!(blocks_inside(5, 9).is_empty());
}

#[test]
fn an_array_is_zero_aligned_and_keeps_its_contents_when_collapsed() {
    // SAFETY: atomics are valid as zero bytes.
    let a = unsafe { map_zeroed::<AtomicU64>(3 * BLOCK / 8 + 7) }.expect("a mapping");
    assert_eq!(a.as_ptr() as usize % BLOCK, 0);
    assert!(a.iter().all(|v| v.load(Relaxed) == 0));
    for (i, v) in a.iter().enumerate() {
        v.store(i as u64 * 3, Relaxed);
    }
    let start = a.as_ptr() as usize;
    // SAFETY: the array's own mapping. Whether the host has a block to give does not matter here.
    let refused = unsafe { collapse(blocks_inside(start, start + size_of_val(a))) };
    assert!(refused.len() <= 3);
    assert!(a.iter().enumerate().all(|(i, v)| v.load(Relaxed) == i as u64 * 3));
    // SAFETY: as above.
    assert!(unsafe { map_zeroed::<AtomicU64>(100) }.is_none(), "small arrays stay with the allocator");
}

/// Sizes of what one memo hit reads (`nm` of the release binary, w360's counters).
const MEMO: usize = 2 << 20;
const FREES: usize = 1 << 20;
const DIRTY: usize = 2 << 20;
const EPOCHS: usize = 1 << 20;
const RECENT: usize = 5 << 20;
const OURS: usize = MEMO + FREES + DIRTY + EPOCHS + RECENT;
/// The title's resource heap, which also holds its root tables.
const TITLE: usize = 38 << 20;

struct Side {
    name: &'static str,
    ours: usize,
    title: usize,
    each: Vec<f64>,
}

/// Aligned memory: anonymous for our tables, a memfd for the title's.
/// 2 MiB pages from byte `huge` on.
fn map(len: usize, title: bool, huge: Option<usize>) -> usize {
    // SAFETY: fresh mappings of this test, all in bounds.
    unsafe {
        let p = libc::mmap(std::ptr::null_mut(), len + BLOCK, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        assert_ne!(p, libc::MAP_FAILED);
        let at = (p as usize).next_multiple_of(BLOCK);
        let (fd, flags) = if title {
            let fd = libc::memfd_create(c"bench".as_ptr(), 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            (fd, libc::MAP_SHARED)
        } else {
            (-1, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS)
        };
        let q = libc::mmap(at as *mut _, len, libc::PROT_READ | libc::PROT_WRITE, flags | libc::MAP_FIXED, fd, 0);
        assert_eq!(q as usize, at);
        libc::madvise(q, len, libc::MADV_NOHUGEPAGE);
        if let Some(from) = huge {
            libc::madvise((at + from) as *mut _, len - from, libc::MADV_HUGEPAGE);
        }
        for i in (0..len).step_by(8) {
            ((at + i) as *mut u64).write((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7);
        }
        if let Some(from) = huge {
            let refused = retry(collapse(blocks_inside(at + from, at + len)), 20, std::time::Duration::from_millis(250));
            println!("{} MiB, title {title}: {} blocks refused, last errno {}", len >> 20, refused.len(), last_errno());
        }
        at
    }
}

fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 29)
}

/// A table of 8 slots: its entry in the recent array, then a slot's bytes and the chain of dependent loads of a memo hit.
/// The bytes are read only, so every side runs the same addresses.
#[inline(never)]
fn table(s: &Side, seed: u64, records: u64) -> u64 {
    let load = |base: usize, len: usize, h: u64| {
        // SAFETY: a 64-byte line inside `[base, base + len)`.
        unsafe { ((base + (h as usize % (len / 64)) * 64) as *const u64).read_volatile() }
    };
    let (memo, frees, dirty) = (s.ours, s.ours + MEMO, s.ours + MEMO + FREES);
    let (epochs, recent) = (dirty + DIRTY, dirty + DIRTY + EPOCHS);
    let at = s.title + (mix(seed) as usize % (TITLE / 256 - 1)) * 256;
    let mut acc = load(recent, RECENT, mix(seed ^ 77));
    for i in 0..8u64 {
        // SAFETY: a slot of the table, inside the title's memory.
        let slot = unsafe { ((at + i as usize * 32) as *const u64).read_volatile() };
        // The record a slot copies: one of `records`, chosen by the seed; the last term keeps the dependency.
        let r = mix(mix(seed * 8 + i) % records) + (std::hint::black_box(slot) ^ slot);
        let a = load(memo, MEMO, r);
        let b = load(frees, FREES, mix(r + 1) ^ (std::hint::black_box(a) ^ a));
        let c = load(dirty, DIRTY, mix(r + 2) ^ (std::hint::black_box(b) ^ b));
        let d = load(epochs, EPOCHS, mix(r + 3) ^ (std::hint::black_box(c) ^ c));
        acc = acc.wrapping_add(d);
    }
    acc
}

/// ns a slot of the same look-ups in the same layout on 4 KiB pages, with our tables on 2 MiB pages, and with the
/// title's heap there too. `COLD_MIB` of other 4 KiB memory is read between two tables. Needs ~260 MiB, ~10 s on a quiet machine.
/// `cargo-slot nextest run --release -p victory-core --lib bench_huge --run-ignored only --no-capture`
#[test]
#[ignore = "a bench: run it alone"]
fn bench_huge_tables() {
    let mut sides: Vec<Side> = [
        ("4 KiB", None, None),
        // What the switch covers today: the per-thread memo (the first 2 MiB) stays on small pages.
        ("less memo", Some(MEMO), None),
        ("less memo + title", Some(MEMO), Some(0)),
        ("ours", Some(0), None),
    ]
        .into_iter()
        .map(|(name, o, t)| Side { name, ours: map(OURS, false, o), title: map(TITLE, true, t), each: Vec::new() })
        .collect();
    for s in &sides {
        println!(
            "{:20} huge: ours {} of {} MiB, title {} of {} MiB",
            s.name, huge_kb(s.ours, s.ours + OURS) >> 10, OURS >> 20, huge_kb(s.title, s.title + TITLE) >> 10, TITLE >> 20
        );
    }
    const COLD: usize = 64 << 20;
    let cold = map(COLD, false, None);
    let n_sides = sides.len();
    let mut acc = 0u64;
    for records in [2_000u64, 30_000] {
        // KiB of other memory read between two tables, a line a page (`pages`) or every line.
        for (kib, step) in [(0usize, 64usize), (256, 64), (4096, 64), (16384, 4096 + 64)] {
            let rounds = if kib == 0 { 30_000 } else { (5_000_000 / (kib * 64 / step + 200)).clamp(600, 20_000) };
            for s in &mut sides {
                s.each.clear();
            }
            let mut c = 0usize;
            for round in 0..rounds as u64 {
                for k in 0..sides.len() {
                    // Every side meets the same seeds; the order turns, so none always follows the same one.
                    let s = &mut sides[(k + round as usize) % n_sides];
                    let mut n = 0;
                    while n < kib << 10 {
                        // SAFETY: inside the cold mapping.
                        acc = acc.wrapping_add(unsafe { ((cold + c) as *const u64).read_volatile() });
                        c = ((c + step) % (COLD - 64)) & !63;
                        n += step;
                    }
                    let t = std::time::Instant::now();
                    acc = acc.wrapping_add(table(s, round + 1, records));
                    s.each.push(t.elapsed().as_nanos() as f64 / 8.0);
                }
            }
            print!("records {records:6} cold {kib:5} KiB step {step:4}:");
            for s in &mut sides {
                s.each.sort_by(f64::total_cmp);
                let n = s.each.len();
                let kept = &s.each[..n * 95 / 100];
                print!("  {} {:.0} (p50 {:.0})", s.name, kept.iter().sum::<f64>() / kept.len() as f64, s.each[n / 2]);
            }
            println!(" ns/slot");
        }
    }
    std::hint::black_box(acc);
}
