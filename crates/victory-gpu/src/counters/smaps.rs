//! `/proc/self/smaps` attributed to the title's cache classes.
//!
//! A mapping's PSS goes to the class of the title reservation it lies in
//! (split by bytes where one mapping spans two), and by what backs it: the XMem
//! physical-page memfd, anonymous memory, or (for memory outside every
//! reservation) the allocator's own heaps and files.

use std::collections::BTreeMap;

use super::memory::{CLASS_NAMES, CLASSES, Class};

/// One mapping of `smaps`, sizes in kB.
#[derive(Debug, PartialEq, Eq)]
pub struct Vma {
    pub start: u64,
    pub end: u64,
    pub path: String,
    pub rss: u64,
    pub pss: u64,
    /// Bytes (kB) mapped by 2 MiB entries: `AnonHugePages`, `ShmemPmdMapped`, `FilePmdMapped`.
    pub huge: u64,
    /// Swapped out (kB): not in `rss` or `pss`.
    pub swap: u64,
    /// `rw` permissions (a glibc heap's used part).
    pub writable: bool,
    /// `---` permissions (the reserved rest of a glibc heap).
    pub inaccessible: bool,
}

/// Parses the text of `smaps`; unreadable lines are skipped.
pub fn parse(text: &str) -> Vec<Vma> {
    let mut out: Vec<Vma> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(first) = fields.next() else { continue };
        if let Some((lo, hi)) = first.split_once('-')
            && let (Ok(start), Ok(end)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16))
            && let Some(perms) = fields.next().filter(|perms| perms.len() == 4)
        {
            let writable = perms.starts_with("rw");
            let inaccessible = perms.starts_with("---");
            // offset, device, inode, then the path (which may be absent).
            let path = fields.skip(3).collect::<Vec<_>>().join(" ");
            out.push(Vma { start, end, path, rss: 0, pss: 0, huge: 0, swap: 0, writable, inaccessible });
        } else if let Some(vma) = out.last_mut() {
            let kb = |f: &mut std::str::SplitWhitespace| f.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            match first {
                "Rss:" => vma.rss = kb(&mut fields),
                "Swap:" => vma.swap = kb(&mut fields),
                "Pss:" => vma.pss = kb(&mut fields),
                "AnonHugePages:" | "ShmemPmdMapped:" | "FilePmdMapped:" => vma.huge += kb(&mut fields),
                _ => {}
            }
        }
    }
    out
}

/// What backs a mapping, as a short name.
pub(super) fn backing(path: &str) -> &'static str {
    if path.starts_with("/memfd:victory-xmem") {
        "memfd_xmem"
    } else if path.starts_with("/memfd:") {
        "memfd_other"
    } else if path == "[heap]" {
        "heap"
    } else if path.contains("mimalloc") {
        "mimalloc"
    } else if path.starts_with('/') {
        "file"
    } else if path.is_empty() || path.starts_with('[') {
        "anon"
    } else {
        "named"
    }
}

/// glibc's non-main heaps are `HEAP_MAX_SIZE` (64 MiB) aligned and at most that big.
const ARENA: u64 = 64 << 20;

/// Bytes of `v` that are a glibc heap's used part: a writable anonymous
/// mapping holding the start of a 64 MiB-aligned heap whose end is either its
/// own end (a full heap) or the end of the `---` anonymous reservation right
/// after it (a heap not grown to 64 MiB yet). A mapping that merged with an
/// anonymous neighbour below the heap gives only the heap's part.
pub fn arena_part(v: &Vma, next: Option<&Vma>) -> u64 {
    if !v.writable || backing(&v.path) != "anon" {
        return 0;
    }
    let heap_end = if v.end.is_multiple_of(ARENA) && v.end - v.start >= ARENA {
        v.end
    } else if let Some(n) = next
        && n.start == v.end
        && n.inaccessible
        && n.path.is_empty()
        && n.end.is_multiple_of(ARENA)
        && n.end - n.start < ARENA
    {
        n.end
    } else {
        return 0;
    };
    let base = heap_end - ARENA;
    if base < v.start || base >= v.end {
        return 0;
    }
    v.end - base
}

/// How many glibc heaps (`arena_part` > 0) the mappings hold.
pub fn arena_heaps(vmas: &[Vma]) -> u64 {
    vmas.iter().enumerate().filter(|&(i, v)| arena_part(v, vmas.get(i + 1)) > 0).count() as u64
}

/// Count and PSS (kB) of the anonymous mappings outside every title reservation
/// (`other.anon`), by mapping size: `lt1m`, `1m_8m`, `8m_32m`, `ge32m`. Says whether
/// the 4 GiB is a few big heaps or hundreds of driver/allocator chunks.
pub fn other_anon_histogram(vmas: &[Vma], overlap: impl Fn(u64, u64) -> [u64; CLASSES]) -> BTreeMap<&'static str, (u64, u64)> {
    let mut out: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for (start, end, pss) in other_anon_vmas(vmas, overlap) {
        let mib = (end - start) >> 20;
        let bucket = match mib {
            0 => "lt1m",
            1..=7 => "1m_8m",
            8..=31 => "8m_32m",
            _ => "ge32m",
        };
        let e = out.entry(bucket).or_default();
        e.0 += 1;
        e.1 += pss;
    }
    out
}

/// The mappings [`other_anon_histogram`] counts, as `(start, end, pss_kb)`: anonymous, outside every
/// title reservation, resident, not a glibc heap.
pub fn other_anon_vmas(vmas: &[Vma], overlap: impl Fn(u64, u64) -> [u64; CLASSES]) -> Vec<(u64, u64, u64)> {
    vmas.iter()
        .enumerate()
        .filter(|&(i, v)| backing(&v.path) == "anon" && v.pss != 0 && overlap(v.start, v.end)[3] != 0 && arena_part(v, vmas.get(i + 1)) == 0)
        .map(|(_, v)| (v.start, v.end, v.pss))
        .collect()
}

const TOP_FILES: usize = 6;

fn insert_top(top: &mut Vec<(u64, usize)>, pss: u64, idx: usize) {
    if top.len() == TOP_FILES && pss <= top[TOP_FILES - 1].0 {
        return;
    }
    let pos = top.partition_point(|&(p, _)| p > pss);
    top.insert(pos, (pss, idx));
    if top.len() > TOP_FILES {
        top.pop();
    }
}

fn format_top_files(vmas: &[Vma], top: &[(u64, usize)]) -> Vec<String> {
    top.iter()
        .map(|&(_, i)| {
            let v = &vmas[i];
            format!("{}({}MiB/{}MiB)", v.path, v.pss >> 10, (v.end - v.start) >> 20)
        })
        .collect()
}

/// kB on 2 MiB entries by `"<class>.<backing>"` (the class that holds most of the mapping), and for the parts named in
/// `spans` (`(name, start, end)`) the kB on 2 MiB entries and resident of the mappings that start in or run into them.
pub fn huge_by(
    vmas: &[Vma],
    overlap: impl Fn(u64, u64) -> [u64; CLASSES],
    spans: &[(&str, u64, u64)],
) -> BTreeMap<String, u64> {
    let mut out: BTreeMap<String, u64> = BTreeMap::new();
    for &(name, start, end) in spans {
        let of = |pick: fn(&Vma) -> u64| vmas.iter().filter(|v| v.start < end && v.end > start).map(pick).sum::<u64>();
        out.insert(format!("huge.{name}_kb"), of(|v| v.huge));
        out.insert(format!("huge.{name}_rss_kb"), of(|v| v.rss));
    }
    for v in vmas.iter().filter(|v| v.huge != 0) {
        let bytes = overlap(v.start, v.end);
        let class = (0..CLASSES).max_by_key(|&c| bytes[c]).unwrap_or(0);
        *out.entry(format!("huge.{}.{}_kb", CLASS_NAMES[class], backing(&v.path))).or_default() += v.huge;
    }
    out
}

/// Swapped-out kB by `"<class>.<backing>"`, as [`attribute`] names them (a glibc heap counts as `other.anon`).
pub fn swapped(vmas: &[Vma], overlap: impl Fn(u64, u64) -> [u64; CLASSES]) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for v in vmas.iter().filter(|v| v.swap > 0) {
        let bytes = overlap(v.start, v.end);
        let total: u64 = bytes.iter().sum::<u64>().max(1);
        for (c, &b) in bytes.iter().enumerate().filter(|&(_, &b)| b > 0) {
            *out.entry(format!("{}.{}", CLASS_NAMES[c], backing(&v.path))).or_default() += v.swap * b / total;
        }
    }
    out
}

/// `(rss_kb, pss_kb)` by `"<class>.<backing>"`. `overlap` says how many bytes
/// of a range lie in each class (the registry's, injected so a test can stand
/// in for it).
pub fn attribute(vmas: &[Vma], overlap: impl Fn(u64, u64) -> [u64; CLASSES]) -> BTreeMap<String, (u64, u64)> {
    let mut out: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut big_anon: Vec<(u64, u64, u64)> = Vec::new();
    let mut top_files: Vec<(u64, usize)> = Vec::with_capacity(TOP_FILES);
    let mut file_pss: u64 = 0;
    let mut file_vma_count: usize = 0;
    for (i, v) in vmas.iter().enumerate() {
        if v.rss == 0 && v.pss == 0 {
            continue;
        }
        let bytes = overlap(v.start, v.end);
        let total: u64 = bytes.iter().sum::<u64>().max(1);
        let back = backing(&v.path);
        if back == "anon" && v.pss > 4096 && bytes[3] > 0 {
            big_anon.push((v.pss, v.start, v.end));
        } else if back == "file" && v.pss > 0 {
            file_pss += v.pss;
            file_vma_count += 1;
            insert_top(&mut top_files, v.pss, i);
        }
        // A glibc heap outside every title reservation: its part goes to `other.arena`.
        let arena = if bytes[3] == total { arena_part(v, vmas.get(i + 1)) } else { 0 };
        if arena > 0 {
            let len = (v.end - v.start).max(1);
            let e = out.entry("other.arena".to_owned()).or_default();
            e.0 += v.rss * arena / len;
            e.1 += v.pss * arena / len;
            let e = out.entry("other.anon".to_owned()).or_default();
            e.0 += v.rss - v.rss * arena / len;
            e.1 += v.pss - v.pss * arena / len;
            continue;
        }
        for (c, &b) in bytes.iter().enumerate() {
            if b == 0 {
                continue;
            }
            let e = out.entry(format!("{}.{back}", CLASS_NAMES[c])).or_default();
            // Apportioned by bytes: exact when a mapping lies in one class.
            e.0 += v.rss * b / total;
            e.1 += v.pss * b / total;
        }
    }
    if out.get("other.anon").is_some_and(|&(_, pss)| pss > (1 << 20)) {
        big_anon.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let top: Vec<String> = big_anon
            .iter()
            .take(6)
            .map(|&(pss, s, e)| format!("{s:#x}..{e:#x}({}MiB/{}MiB)", pss >> 10, (e - s) >> 20))
            .collect();
        tracing::info!(
            other_anon_mib = out["other.anon"].1 >> 10,
            ucrt_heap_mib = victory_core::arena::ucrt_live_bytes() >> 20,
            vma_count = big_anon.len(),
            top = %top.join(", "),
            "smaps: top other.anon VMAs"
        );
    }
    if !top_files.is_empty() {
        tracing::info!(
            file_mib = file_pss >> 10,
            vma_count = file_vma_count,
            top = %format_top_files(vmas, &top_files).join(", "),
            "smaps: top file VMAs"
        );
    }
    let _ = Class::Other;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "\
7f0000000000-7f0000100000 rw-s 00000000 00:01 55 /memfd:victory-xmem (deleted)
Size:               1024 kB
Rss:                 512 kB
Pss:                 256 kB
ShmemPmdMapped:      2048 kB
7f0000100000-7f0000200000 rw-p 00000000 00:00 0
Size:               1024 kB
Rss:                 100 kB
Pss:                 100 kB
7f0000200000-7f0000300000 rw-p 00000000 00:00 0 [heap]
Rss:                  40 kB
Pss:                  40 kB
Swap:                 24 kB
SwapPss:              24 kB
7f0000300000-7f0000400000 r-xp 00000000 08:01 7 /usr/lib/libc.so.6
Rss:                  10 kB
Pss:                  10 kB
";

    #[test]
    fn the_text_parses_into_mappings_with_their_sizes() {
        let _serial = crate::test_serial::lock();
        let v = parse(TEXT);
        assert_eq!(v.len(), 4);
        assert_eq!(v[0].path, "/memfd:victory-xmem (deleted)");
        assert_eq!((v[0].rss, v[0].pss), (512, 256));
        assert_eq!((v[0].huge, v[1].huge), (2048, 0));
        assert_eq!(v[1].path, "");
        assert_eq!(v[2].path, "[heap]");
        assert_eq!(v[3].start, 0x7f00_0030_0000);
    }

    #[test]
    fn huge_pages_are_told_by_class_and_by_named_span() {
        let _serial = crate::test_serial::lock();
        let v = parse(TEXT);
        let got = huge_by(&v, |_, _| [0, 0, 1, 0], &[("a", 0x7f00_0000_0000, 0x7f00_0010_0000), ("b", 0x7f00_0010_0000, 0x7f00_0010_1000)]);
        assert_eq!(got["huge.cached.memfd_xmem_kb"], 2048);
        assert_eq!((got["huge.a_kb"], got["huge.a_rss_kb"]), (2048, 512));
        assert_eq!((got["huge.b_kb"], got["huge.b_rss_kb"]), (0, 100));
        assert_eq!(got.len(), 5, "{got:?}");
    }

    #[test]
    fn other_anon_is_bucketed_by_mapping_size() {
        let _serial = crate::test_serial::lock();
        let v = parse(TEXT);
        let got = other_anon_histogram(&v, |_, _| [0, 0, 0, 1]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got["1m_8m"], (1, 100));
    }

    #[test]
    fn pss_goes_to_the_class_and_backing_split_by_bytes() {
        let _serial = crate::test_serial::lock();
        let v = parse(TEXT);
        // The first mapping: three quarters write-combined, one quarter cached;
        // the second all cached; the rest outside every reservation.
        let overlap = |s: u64, _e: u64| match s {
            0x7f00_0000_0000 => [0xc0000, 0, 0x40000, 0],
            0x7f00_0010_0000 => [0, 0, 0x100000, 0],
            _ => [0, 0, 0, 0x100000],
        };
        let got = attribute(&v, overlap);
        assert_eq!(got["wc.memfd_xmem"], (384, 192));
        assert_eq!(got["cached.memfd_xmem"], (128, 64));
        assert_eq!(got["cached.anon"], (100, 100));
        assert_eq!(got["other.heap"], (40, 40));
        assert_eq!(got["other.file"], (10, 10));
        let swap = swapped(&v, overlap);
        assert_eq!((swap.len(), swap["other.heap"]), (1, 24), "swap is counted apart from PSS");
    }

    /// The shapes of `b11`'s largest `other.anon` mappings: a full 64 MiB heap
    /// merged with 3.6 MiB of anonymous memory below it, a heap grown to 16 MiB
    /// with its `---` reservation after it, and a plain 100 MiB mapping that
    /// happens to cross a 64 MiB boundary (not a heap).
    #[test]
    fn glibc_heaps_are_told_apart_from_other_anonymous_memory() {
        let _serial = crate::test_serial::lock();
        let text = "\
7c1b47c5b000-7c1b4c000000 rw-p 00000000 00:00 0
Rss:               68192 kB
Pss:               68192 kB
7c1b50000000-7c1b51000000 rw-p 00000000 00:00 0
Rss:               16384 kB
Pss:               16384 kB
7c1b51000000-7c1b54000000 ---p 00000000 00:00 0
Rss:                   0 kB
Pss:                   0 kB
7c1b60800000-7c1b66c00000 rw-p 00000000 00:00 0
Rss:              102400 kB
Pss:              102400 kB
";
        let v = parse(text);
        assert!(v[0].writable && v[2].inaccessible && !v[2].writable);
        assert_eq!(arena_part(&v[0], v.get(1)), 64 << 20);
        assert_eq!(arena_part(&v[1], v.get(2)), 16 << 20);
        assert_eq!(arena_part(&v[2], v.get(3)), 0);
        assert_eq!(arena_part(&v[3], None), 0, "a big mapping across a boundary is not a heap");
        assert_eq!(arena_heaps(&v), 2);
        let got = attribute(&v, |_, _| [0, 0, 0, 1]);
        // 64 MiB of the first mapping's 68192 kB, all of the second.
        let first = 68192 * (64 << 20) / (0x7c1b4c000000u64 - 0x7c1b47c5b000);
        assert_eq!(got["other.arena"], (first + 16384, first + 16384));
        assert_eq!(got["other.anon"], (68192 - first + 102400, 68192 - first + 102400));
    }

    #[test]
    fn top_six_file_vmas_are_kept_in_descending_pss_order() {
        let _serial = crate::test_serial::lock();
        let specs = [
            ("/usr/lib/a.so", 10_240u64, 16u64 << 20),
            ("/cache/b.bin", 512_000, 512 << 20),
            ("/memfd:victory-xmem", 999_999, 1024 << 20),
            ("/usr/lib/c.so", 2_048, 4 << 20),
            ("/cache/d.bin", 128_000, 256 << 20),
            ("/usr/lib/e.so", 64_000, 64 << 20),
            ("/cache/f.bin", 256_000, 256 << 20),
            ("/usr/lib/g.so", 32_000, 32 << 20),
            ("/cache/h.bin", 1_024_000, 1024 << 20),
            ("/usr/lib/i.so", 1_024, 2 << 20),
        ];
        let vmas: Vec<Vma> = specs
            .iter()
            .enumerate()
            .map(|(i, &(path, pss, size))| Vma {
                start: (i as u64 + 1) << 32,
                end: ((i as u64 + 1) << 32) + size,
                path: path.to_owned(),
                rss: pss,
                pss,
                huge: 0,
                swap: 0,
                writable: false,
                inaccessible: false,
            })
            .collect();
        let mut top = Vec::with_capacity(TOP_FILES);
        let mut file_pss = 0;
        let mut file_count = 0;
        for (i, v) in vmas.iter().enumerate() {
            if backing(&v.path) == "file" && v.pss > 0 {
                file_pss += v.pss;
                file_count += 1;
                insert_top(&mut top, v.pss, i);
            }
        }
        assert_eq!(file_count, 9);
        assert_eq!(file_pss, 10_240 + 512_000 + 2_048 + 128_000 + 64_000 + 256_000 + 32_000 + 1_024_000 + 1_024);
        let formatted = format_top_files(&vmas, &top);
        assert_eq!(
            formatted,
            vec![
                "/cache/h.bin(1000MiB/1024MiB)",
                "/cache/b.bin(500MiB/512MiB)",
                "/cache/f.bin(250MiB/256MiB)",
                "/cache/d.bin(125MiB/256MiB)",
                "/usr/lib/e.so(62MiB/64MiB)",
                "/usr/lib/g.so(31MiB/32MiB)",
            ]
        );
        let got = attribute(&vmas, |_, _| [0, 0, 0, 1]);
        assert_eq!(got["other.file"], (file_pss, file_pss));
    }
}
