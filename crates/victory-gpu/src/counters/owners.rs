//! Who owns the host memory, at each smaps sample (`smaps.t<N>.{malloc,anon_sig,anon_top,own,chunks}.*`).
//!
//! w103..w112 died at the 20 GiB PSS ceiling with the same split: memfd 10.4 GiB (the imported chunks),
//! `other.anon` 5.0 GiB in 500-700 mappings of 1-32 MiB that no Rust allocation owns (mimalloc names its own),
//! mimalloc 1.6-2.5 GiB. The smaps classes cannot say what the 1-32 MiB mappings hold, nor how the
//! memfd grows against the objects we make, so each sample also records:
//!
//! * `malloc.*`: glibc `mallinfo2` (`hblks`/`hblkhd` = live mmapped malloc chunks: if they equal the 1-32 MiB
//!   mappings, the owner is a library's `malloc`, not the driver's own `mmap`; `fordblks` = free bytes
//!   glibc keeps in its arenas);
//! * `anon_sig.<class>.{n,pss_kb}`: the same mappings (>= 1 MiB) grouped by their first bytes (SPIR-V,
//!   zstd, ELF, zero, other) and `anon_top.<i>.{addr,mib,pss_kb,head}` the biggest eight, `head` being the first
//!   eight bytes as a little-endian number;
//! * `own.<counter>`: the counters of our own holders (imports, chunks, tiles, pipelines, dstorage writes...) at
//!   the sample's moment, so the growth of each class can be set against them;
//! * `chunks.*`: the imported chunks' residency (`phys::census`; `VICTORY_PHYS_ZERO_CENSUS=1` adds the zero pages).
//!
//! Read only; nothing here changes what the title or the recorder does.

use std::collections::BTreeMap;

/// Counters copied into every sample as `own.<name>`.
const OWN: &[&str] = &[
    "import.live",
    "import.live_bytes",
    "import.made_bytes",
    "phys.pinned_bytes",
    "phys.chunks_made",
    "phys.chunk_forced_commit_bytes",
    "phys.vram.bytes_live",
    "vram_tiles.live_tiles",
    "vram_tiles.slab_bytes",
    "vram_tiles.upload_bytes",
    "vram_tiles.readback_bytes",
    "image.live_bytes",
    "image.made_bytes",
    "tex.made.cached.bytes",
    "tex.made.wc.bytes",
    "write.dstorage.cached.bytes",
    "write.dstorage.wc.bytes",
    "write.dstorage.other.bytes",
    "devmem.anon_memfd.live_bytes",
    "stamp_fill.span_bytes",
    "pipeline_binary.hits",
    "pipeline_binary.bytes_read",
    "pipeline_binary.import_us",
    "pipeline_binary.shared_reused_bytes",
    "store_prefetch.imported",
    "pagecache.drop_bytes",
    "cgroup.current_kb",
    "cgroup.anon_kb",
    "cgroup.shmem_kb",
    "cgroup.file_kb",
    "cgroup.kernel_kb",
    "cgroup.zswap_kb",
    "cgroup.zswapped_kb",
    "cgroup.pagetables_kb",
    "cgroup.slab_kb",
    "cgroup.vmalloc_kb",
];

/// Counters of the live pipelines (`pipelines.live.*`, `pipelines.made.*`, `pipelines.destroyed.*`,
/// `pipelines.superseded.*`) are copied into every sample whole: driver host memory (`malloc.hblkhd`)
/// is set against how many pipelines of each kind are alive and how many binary bytes they came from.
const LIVE_PREFIX: &str = "pipelines.";

/// What the first bytes of a mapping look like.
pub(crate) fn head_class(head: &[u8; 16]) -> &'static str {
    if head.iter().all(|b| *b == 0) {
        "zero"
    } else if head[..4] == [0x03, 0x02, 0x23, 0x07] || head[..4] == [0x07, 0x23, 0x02, 0x03] {
        "spirv"
    } else if head[..4] == [0x28, 0xb5, 0x2f, 0xfd] {
        "zstd"
    } else if head[..4] == [0x7f, b'E', b'L', b'F'] {
        "elf"
    } else if head[..8].iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        "text"
    } else {
        "other"
    }
}

/// The `n` biggest of `(start, end, pss_kb)` by PSS, biggest first.
pub(crate) fn top_by_pss(vmas: &[(u64, u64, u64)], n: usize) -> Vec<(u64, u64, u64)> {
    let mut v = vmas.to_vec();
    v.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v
}

/// The first 16 bytes at `addr`, read through `/proc/self/mem` (an error, never a fault, for a bad address).
#[cfg(unix)]
fn read_head(mem: &std::fs::File, addr: u64) -> Option<[u8; 16]> {
    use std::os::unix::fs::FileExt;
    let mut b = [0u8; 16];
    mem.read_exact_at(&mut b, addr).ok()?;
    Some(b)
}

/// All the owner fields of the sample at second `t`. `vmas` are `smaps::other_anon_vmas`.
pub(super) fn fields(t: u64, vmas: &[(u64, u64, u64)], counters: &[(String, u64)]) -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = Vec::new();
    let began = std::time::Instant::now();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: plain query of the process's malloc state.
        let m = unsafe { libc::mallinfo2() };
        for (name, v) in [
            ("arena", m.arena),
            ("ordblks", m.ordblks),
            ("uordblks", m.uordblks),
            ("fordblks", m.fordblks),
            ("hblks", m.hblks),
            ("hblkhd", m.hblkhd),
            ("keepcost", m.keepcost),
        ] {
            out.push((format!("smaps.t{t}.malloc.{name}"), v as u64));
        }
    }
    #[cfg(unix)]
    if let Ok(mem) = std::fs::File::open("/proc/self/mem") {
        let big: Vec<(u64, u64, u64)> = vmas.iter().copied().filter(|&(s, e, _)| e - s >= 1 << 20).collect();
        let mut by: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
        for &(s, _, pss) in &big {
            let class = read_head(&mem, s).map_or("unreadable", |h| head_class(&h));
            let e = by.entry(class).or_default();
            e.0 += 1;
            e.1 += pss;
        }
        for (class, (n, kb)) in by {
            out.push((format!("smaps.t{t}.anon_sig.{class}.n"), n));
            out.push((format!("smaps.t{t}.anon_sig.{class}.pss_kb"), kb));
        }
        for (i, (s, e, pss)) in top_by_pss(&big, 8).into_iter().enumerate() {
            out.push((format!("smaps.t{t}.anon_top.{i}.addr"), s));
            out.push((format!("smaps.t{t}.anon_top.{i}.mib"), (e - s) >> 20));
            out.push((format!("smaps.t{t}.anon_top.{i}.pss_kb"), pss));
            let head = read_head(&mem, s).map_or(0, |h| u64::from_le_bytes(h[..8].try_into().unwrap_or([0; 8])));
            out.push((format!("smaps.t{t}.anon_top.{i}.head"), head));
        }
    }
    for (name, v) in counters {
        if OWN.contains(&name.as_str()) || name.starts_with(LIVE_PREFIX) {
            out.push((format!("smaps.t{t}.own.{name}"), *v));
        }
    }
    let mut uses = crate::phys::census_use::Table::default();
    let c = crate::phys::census::census(crate::phys::census::zero_scan_requested(), &mut uses);
    if crate::phys::census_use::on() {
        out.extend(uses.fields().into_iter().map(|(name, v)| (format!("smaps.t{t}.chunks.{name}"), v)));
    }
    for (name, v) in [
        ("count", c.chunks),
        ("bytes", c.bytes),
        ("resident", c.resident),
        ("zero", c.zero),
        ("zero_granules", c.zero_granules),
        ("mapped", c.split.mapped),
        ("unmapped", c.split.unmapped),
        ("unmapped_resident", c.split.unmapped_resident),
        ("unmapped_zero", c.split.unmapped_zero),
    ] {
        out.push((format!("smaps.t{t}.chunks.{name}"), v));
    }
    out.push((format!("smaps.t{t}.owners_ms"), began.elapsed().as_millis() as u64));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(b: &[u8]) -> [u8; 16] {
        let mut h = [0u8; 16];
        h[..b.len()].copy_from_slice(b);
        h
    }

    #[test]
    fn the_first_bytes_name_the_content() {
        assert_eq!(head_class(&[0; 16]), "zero");
        assert_eq!(head_class(&head(&[0x03, 0x02, 0x23, 0x07, 1])), "spirv");
        assert_eq!(head_class(&head(&[0x28, 0xb5, 0x2f, 0xfd, 1])), "zstd");
        assert_eq!(head_class(&head(&[0x7f, b'E', b'L', b'F', 2])), "elf");
        assert_eq!(head_class(&head(b"VKPB1234abcd")), "text");
        assert_eq!(head_class(&head(&[0x90, 0x11, 0xfe, 0x00, 0x42, 0x13, 0x80, 0x01])), "other");
    }

    #[test]
    fn the_top_is_by_pss_with_ties_by_address() {
        let v = [(0x3000, 0x4000, 10), (0x1000, 0x2000, 30), (0x5000, 0x6000, 30), (0x7000, 0x8000, 5)];
        let top = top_by_pss(&v, 3);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![0x1000, 0x5000, 0x3000]);
        assert_eq!(top_by_pss(&v, 0), vec![]);
    }

    #[cfg(unix)]
    #[test]
    fn a_real_mapping_is_read_through_proc_self_mem_and_a_bad_address_is_none() {
        let buf: Vec<u8> = [&[0x28u8, 0xb5, 0x2f, 0xfd][..], &[7u8; 60][..]].concat();
        let mem = std::fs::File::open("/proc/self/mem").unwrap();
        let h = read_head(&mem, buf.as_ptr() as u64).unwrap();
        assert_eq!(head_class(&h), "zstd");
        assert!(read_head(&mem, 8).is_none());
    }

    #[test]
    fn the_sample_names_only_listed_counters_and_one_set_of_chunk_fields() {
        let _serial = crate::test_serial::lock();
        let counters = vec![("import.live_bytes".to_owned(), 5), ("t.stamp.count".to_owned(), 9)];
        let f = fields(20, &[], &counters);
        let get = |k: &str| f.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
        assert_eq!(get("smaps.t20.own.import.live_bytes"), Some(5));
        assert_eq!(get("smaps.t20.own.t.stamp.count"), None);
        let live = vec![("pipelines.live.compute".to_owned(), 7)];
        let l = fields(21, &[], &live);
        assert_eq!(l.iter().find(|(n, _)| n == "smaps.t21.own.pipelines.live.compute").map(|(_, v)| *v), Some(7));
        assert_eq!(get("smaps.t20.chunks.count"), Some(0));
        assert!(get("smaps.t20.owners_ms").is_some());
    }
}
