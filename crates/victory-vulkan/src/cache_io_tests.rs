//! `cache_io`: both ways give the same file and payload, and the mapped way
//! holds no heap copy and leaves no page cache behind (measured on this process's
//! `smaps_rollup` and on the file's `mincore`).

use super::*;

/// A payload the "driver" writes from nothing (no source buffer of its own).
fn pattern(i: usize) -> u8 {
    (i.wrapping_mul(31) ^ (i >> 12)) as u8
}

fn fill_pattern(buf: &mut [u8], n: usize) -> usize {
    for (i, b) in buf[..n].iter_mut().enumerate() {
        *b = pattern(i);
    }
    n
}

#[test]
fn both_ways_write_and_read_the_same_file() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    for mapped in [true, false] {
        let tmp = dir.path().join(format!("pipeline.cache.{mapped}.new"));
        let n = 300_001;
        let (stamp, written) = write_file(&tmp, 0x42, mapped, || Ok(n), |buf| Ok(Fill::Done(fill_pattern(buf, n))))
            .expect("written")
            .expect("non-empty");
        assert_eq!(written, n);
        assert_eq!(stamp.len, (HEADER + n) as u64, "the file is header + payload, no reserved tail");
        let raw = fs::read(&tmp).expect("read back");
        assert_eq!(&raw[..HEADER], &header(0x42, n as u64));
        for read_mapped in [true, false] {
            let (fp, body, _) = read_checked(&tmp, Some(0x42), read_mapped).expect("our file");
            assert_eq!(fp, 0x42);
            assert_eq!(body.is_mapped(), read_mapped);
            assert_eq!(body.len(), n);
            assert!(body.bytes().iter().enumerate().all(|(i, &b)| b == pattern(i)), "payload intact");
        }
    }
}

#[test]
fn a_cache_that_grows_while_written_is_sized_again() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    for mapped in [true, false] {
        let tmp = dir.path().join("pipeline.cache.grow.new");
        let mut sizes = [1000usize, 5000].into_iter();
        let mut now = 0;
        let mut asked = 0;
        let got = write_file(
            &tmp,
            7,
            mapped,
            || {
                now = sizes.next().unwrap_or(now);
                Ok(now)
            },
            |buf| {
                asked += 1;
                // The first buffer is too small for what the cache holds by then.
                if buf.len() < 5000 { Ok(Fill::Grew) } else { Ok(Fill::Done(fill_pattern(buf, 4321))) }
            },
        )
        .expect("written")
        .expect("non-empty");
        assert_eq!((got.1, asked), (4321, 2));
        let (_, body, _) = read_checked(&tmp, Some(7), mapped).expect("our file");
        assert_eq!(body.len(), 4321, "trimmed to what was written");
    }
}

#[test]
fn an_empty_cache_writes_no_file() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let tmp = dir.path().join("pipeline.cache.empty.new");
    for mapped in [true, false] {
        assert!(write_file(&tmp, 1, mapped, || Ok(0), |_| unreachable!()).expect("no error").is_none());
        assert!(!tmp.exists());
    }
}

/// `Anonymous:` of this process, in bytes.
#[cfg(target_os = "linux")]
fn anon() -> u64 {
    let text = fs::read_to_string("/proc/self/smaps_rollup").expect("smaps_rollup");
    let kb = text
        .lines()
        .find_map(|l| l.strip_prefix("Anonymous:"))
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
        .expect("an Anonymous line");
    kb << 10
}

/// Bytes of `path` in the page cache (`mincore` over a fresh mapping).
#[cfg(target_os = "linux")]
fn cached(path: &Path) -> u64 {
    let file = fs::File::open(path).expect("open");
    let len = file.metadata().expect("stat").len() as usize;
    // SAFETY: a read-only mapping of a file nobody changes during the test.
    let map = unsafe { memmap2::Mmap::map(&file) }.expect("map");
    let pages = len.div_ceil(4096);
    let mut vec = vec![0u8; pages];
    // SAFETY: `vec` has one byte per page of the mapping.
    let r = unsafe { libc::mincore(map.as_ptr() as *mut _, len, vec.as_mut_ptr()) };
    assert_eq!(r, 0, "mincore");
    vec.iter().filter(|&&b| b & 1 != 0).count() as u64 * 4096
}

/// The footprint harness: a 256 MiB cache written and read back both ways.
/// Heap: +256 MiB anonymous while the payload is held, and the file stays in the
/// page cache. Mapped: no anonymous growth, and no page cache left after the
/// write or after the read is dropped. (Scale: the real files are 2.1 GB and 2.8 GB.)
#[cfg(target_os = "linux")]
pub(crate) static RSS_TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[cfg(target_os = "linux")]
#[test]
fn the_mapped_way_holds_no_heap_copy_and_drops_the_page_cache() {
    let _rss_guard = RSS_TEST_LOCK.lock();
    const N: usize = 256 << 20;
    const SLACK: u64 = 24 << 20;
    let dir = tempfile::tempdir().expect("a temporary directory");
    let mut report = Vec::new();
    for mapped in [false, true] {
        let tmp = dir.path().join(format!("pipeline.cache.{mapped}"));
        let before = anon();
        let mut peak = 0;
        write_file(&tmp, 9, mapped, || Ok(N), |buf| {
            let n = fill_pattern(buf, N);
            peak = anon();
            Ok(Fill::Done(n))
        })
        .expect("written")
        .expect("non-empty");
        let write_anon = peak.saturating_sub(before);
        let write_cached = cached(&tmp);
        let before = anon();
        let (_, body, _) = read_checked(&tmp, Some(9), mapped).expect("our file");
        assert_eq!(body.bytes()[N - 1], pattern(N - 1));
        let read_anon = anon().saturating_sub(before);
        drop(body);
        let read_cached = cached(&tmp);
        report.push(format!(
            "{}: write +{} MiB anon, {} MiB cached after; read +{} MiB anon, {} MiB cached after",
            if mapped { "mapped" } else { "heap" },
            write_anon >> 20,
            write_cached >> 20,
            read_anon >> 20,
            read_cached >> 20
        ));
        if mapped {
            assert!(write_anon < SLACK, "mapped write grew anon by {write_anon}");
            assert!(read_anon < SLACK, "mapped read grew anon by {read_anon}");
            assert!(write_cached < SLACK, "mapped write left {write_cached} bytes cached");
            assert!(read_cached < SLACK, "mapped read left {read_cached} bytes cached");
        } else {
            assert!(write_anon >= N as u64 - SLACK, "heap write is a heap copy ({write_anon})");
            assert!(read_anon >= N as u64 - SLACK, "heap read is a heap copy ({read_anon})");
        }
        let _ = fs::remove_file(&tmp);
    }
    eprintln!("cache_io footprint, 256 MiB payload:\n  {}", report.join("\n  "));
}
