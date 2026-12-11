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
}

/// Parses the text of `smaps`; unreadable lines are skipped.
pub fn parse(text: &str) -> Vec<Vma> {
    let mut out: Vec<Vma> = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(first) = fields.next() else { continue };
        if let Some((lo, hi)) = first.split_once('-')
            && let (Ok(start), Ok(end)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16))
            && fields.next().is_some_and(|perms| perms.len() == 4)
        {
            // offset, device, inode, then the path (which may be absent).
            let path = fields.skip(3).collect::<Vec<_>>().join(" ");
            out.push(Vma { start, end, path, rss: 0, pss: 0 });
        } else if let Some(vma) = out.last_mut() {
            let kb = |f: &mut std::str::SplitWhitespace| f.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            match first {
                "Rss:" => vma.rss = kb(&mut fields),
                "Pss:" => vma.pss = kb(&mut fields),
                _ => {}
            }
        }
    }
    out
}

/// What backs a mapping, as a short name.
fn backing(path: &str) -> &'static str {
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

/// `(rss_kb, pss_kb)` by `"<class>.<backing>"`. `overlap` says how many bytes
/// of a range lie in each class (the registry's, injected so a test can stand
/// in for it).
pub fn attribute(vmas: &[Vma], overlap: impl Fn(u64, u64) -> [u64; CLASSES]) -> BTreeMap<String, (u64, u64)> {
    let mut out: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for v in vmas {
        if v.rss == 0 && v.pss == 0 {
            continue;
        }
        let bytes = overlap(v.start, v.end);
        let total: u64 = bytes.iter().sum::<u64>().max(1);
        let back = backing(&v.path);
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
        let mut big: Vec<(u64, u64, u64)> = vmas
            .iter()
            .filter(|v| backing(&v.path) == "anon" && v.pss > 4096 && overlap(v.start, v.end)[3] > 0)
            .map(|v| (v.pss, v.start, v.end))
            .collect();
        big.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let top: Vec<String> = big
            .iter()
            .take(6)
            .map(|&(pss, s, e)| format!("{s:#x}..{e:#x}({}MiB/{}MiB)", pss >> 10, (e - s) >> 20))
            .collect();
        tracing::info!(
            other_anon_mib = out["other.anon"].1 >> 10,
            ucrt_heap_mib = victory_core::arena::ucrt_live_bytes() >> 20,
            vma_count = big.len(),
            top = %top.join(", "),
            "smaps: top other.anon VMAs"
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
7f0000100000-7f0000200000 rw-p 00000000 00:00 0
Size:               1024 kB
Rss:                 100 kB
Pss:                 100 kB
7f0000200000-7f0000300000 rw-p 00000000 00:00 0 [heap]
Rss:                  40 kB
Pss:                  40 kB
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
        assert_eq!(v[1].path, "");
        assert_eq!(v[2].path, "[heap]");
        assert_eq!(v[3].start, 0x7f00_0030_0000);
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
    }
}
