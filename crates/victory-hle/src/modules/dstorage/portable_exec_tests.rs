//! Tests of `portable_exec` (split out for the line cap).

use super::*;
#[cfg(target_os = "linux")]
use victory_formats::bcpack::{self, Tables};

fn deflate(bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len() + 1024];
    let config = zlib_rs::DeflateConfig::default();
    let (done, rc) = zlib_rs::compress_slice(&mut out, bytes, config);
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let n = done.len();
    out.truncate(n);
    out
}

fn memory_read(source: &[u8], destination: &mut [u8], options: u64) -> Request {
    Request {
        options: options | MEMORY_SOURCE,
        destination: destination.as_mut_ptr().cast(),
        page_offset: 0,
        destination_size: destination.len() as u32,
        source: source.as_ptr().cast(),
        offset: 0,
        source_size: source.len() as u32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

/// Many compressed reads at once land, each in its own destination, the
/// same as one at a time -- and a bad one fails alone, in its place.
#[test]
fn parallel_reads_inflate_into_their_own_destinations() {
    let plain: Vec<Vec<u8>> = (0..64u32)
        .map(|i| {
            (0..65536u32)
                .map(|b| (b.wrapping_mul(i + 1) >> 3) as u8)
                .collect()
        })
        .collect();
    let packed: Vec<Vec<u8>> = plain.iter().map(|p| deflate(p)).collect();
    let mut outs: Vec<Vec<u8>> = plain.iter().map(|p| vec![0u8; p.len()]).collect();
    let garbage = [0xffu8; 32];
    let mut bad_out = vec![0u8; 1024];
    let mut reads: Vec<Request> = packed
        .iter()
        .zip(outs.iter_mut())
        .map(|(s, d)| memory_read(s, d, ZLIB))
        .collect();
    reads.insert(10, memory_read(&garbage, &mut bad_out, ZLIB));
    let results = execute_all(&reads);
    assert_eq!(results.len(), 65);
    assert_eq!(results[10], Err(INVALID_DATA));
    assert!(
        results
            .iter()
            .enumerate()
            .all(|(i, r)| i == 10 || r.is_ok())
    );
    assert!(
        outs.iter().zip(&plain).all(|(o, p)| o == p),
        "every chunk inflated in place"
    );
}

/// A plain copy is read straight into its destination, the whole source.
#[test]
fn a_plain_read_copies_the_source() {
    let source: Vec<u8> = (0..300u32).map(|b| b as u8).collect();
    let mut out = vec![0u8; 512];
    assert_eq!(
        execute_all(&[memory_read(&source, &mut out, 0)]),
        vec![Ok(())]
    );
    assert_eq!(&out[..300], &source[..]);
    assert!(out[300..].iter().all(|&b| b == 0));
}

#[cfg(target_os = "linux")]
const PAGE: usize = 64 * 1024;

#[cfg(target_os = "linux")]
struct PageGuard(Vec<usize>);

#[cfg(target_os = "linux")]
impl PageGuard {
    fn allocate(n: usize) -> Self {
        let mut pages = vec![0usize; n];
        let mut count = n;
        assert_eq!(
            crate::modules::xmem::XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr(),),
            1
        );
        Self(pages)
    }
}

#[cfg(target_os = "linux")]
impl Drop for PageGuard {
    fn drop(&mut self) {
        assert_eq!(
            crate::modules::xmem::XMemFreePhysicalPages(self.0.len(), self.0.as_ptr()),
            1
        );
    }
}

#[cfg(target_os = "linux")]
fn page_read(source: &[u8], pages: &mut [usize], len: usize, options: u64) -> Request {
    let mut out = Vec::new();
    let mut request = memory_read(source, &mut out, options | PAGE_DESTINATION);
    request.destination = pages.as_mut_ptr().cast();
    request.destination_size = len as u32;
    request.page_offset = PAGE as u64 - 37;
    request
}

#[cfg(target_os = "linux")]
fn page_bytes(pages: &[usize], offset: usize, len: usize) -> Vec<u8> {
    crate::modules::xmem::page_window(pages, offset, len)
        .expect("test pages map")
        .bytes()
        .to_vec()
}

#[cfg(target_os = "linux")]
fn dstorage_writes() -> (u64, u64) {
    let mut fields = Vec::new();
    victory_gpu::counters::memory::fields(&mut fields);
    fields
        .into_iter()
        .fold((0, 0), |(calls, bytes), (name, value)| {
            if name.starts_with("write.dstorage.") && name.ends_with(".count") {
                (calls + value, bytes)
            } else if name.starts_with("write.dstorage.") && name.ends_with(".bytes") {
                (calls, bytes + value)
            } else {
                (calls, bytes)
            }
        })
}

#[cfg(target_os = "linux")]
#[test]
fn zlib_decodes_sequentially_into_scattered_pages_without_touching_guards() {
    let plain: Vec<u8> = (0..PAGE + 113usize).map(|i| (i * 29) as u8).collect();
    let packed = deflate(&plain);
    let first = PageGuard::allocate(1);
    let last = PageGuard::allocate(2);
    // Separate allocations, out of order: this cannot be one pre-existing map.
    let mut list = vec![last.0[1], first.0[0], last.0[0]];
    let offset = PAGE - 37;
    let before = page_bytes(&list, 0, 3 * PAGE);
    let writes_before = dstorage_writes();
    let request = page_read(&packed, &mut list, plain.len(), ZLIB);

    assert_eq!(execute_read_inner(&request, None), Ok(()));
    assert_eq!(page_bytes(&list, offset, plain.len()), plain);
    let after = page_bytes(&list, 0, 3 * PAGE);
    assert_eq!(&after[..offset], &before[..offset], "leading guard");
    assert_eq!(
        &after[offset + plain.len()..],
        &before[offset + plain.len()..],
        "trailing guard"
    );
    let writes_after = dstorage_writes();
    assert_eq!(
        (
            writes_after.0 - writes_before.0,
            writes_after.1 - writes_before.1
        ),
        (1, plain.len() as u64),
        "the direct mapping retains DirectStorage write provenance"
    );

    let empty = deflate(&[]);
    let request = page_read(&empty, &mut list, 0, ZLIB);
    assert_eq!(
        execute_read_inner(&request, None),
        Ok(()),
        "valid empty stream needs no output mapping"
    );
    assert_eq!(dstorage_writes(), writes_after, "no empty write event");
}

#[cfg(target_os = "linux")]
fn install_test_tables() {
    TEST_TABLES.get_or_init(|| {
        let mut raw = Vec::new();
        for model in 0..128 {
            let group = model / 16;
            for bucket in 0..9 {
                let frequency: u16 = if bucket < group + 2 {
                    1 << (15 - group)
                } else {
                    0
                };
                raw.extend_from_slice(&frequency.to_le_bytes());
            }
        }
        raw.extend([0; 256 + 64 + 256]);
        raw.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
        raw.resize(bcpack::TABLES_SIZE, 0);
        Tables::parse(&raw).expect("focused BCPack tables")
    });
}

// Two BC4 blocks from the format decoder's test encoder.
#[cfg(target_os = "linux")]
const BC4_STREAM: [u8; 88] = [
    0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
    0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
    0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
];

#[cfg(target_os = "linux")]
#[test]
fn bcpack_and_zlib_then_bcpack_decode_into_the_actual_pages() {
    install_test_tables();
    let mut expected = [0u8; 16];
    unpack_bcpack(&BC4_STREAM, 4, &mut expected).unwrap();
    let pages = PageGuard::allocate(1);
    let mut list = vec![pages.0[0]];

    for chained in [false, true] {
        let (source, options) = if chained {
            (deflate(&BC4_STREAM), ZLIB | (4 << 1))
        } else {
            (BC4_STREAM.to_vec(), 4 << 1)
        };
        let mut request = page_read(&source, &mut list, expected.len(), options);
        request.intermediate_size = BC4_STREAM.len() as u32;
        assert_eq!(execute_read_inner(&request, None), Ok(()), "chained: {chained}");
        assert_eq!(page_bytes(&list, PAGE - 37, expected.len()), expected);
    }

    let request = page_read(&[], &mut list, 0, 4 << 1);
    assert_eq!(
        execute_read_inner(&request, None),
        Err(INVALID_DATA),
        "empty BCPack remains invalid"
    );
}

#[test]
fn scratch_shrinks_only_above_one_mib_threshold() {
    let mut normal = Vec::with_capacity(512 << 10);
    shrink_scratch(&mut normal);
    assert_eq!(normal.capacity(), 512 << 10);

    let mut spike = Vec::with_capacity(8 << 20);
    spike.resize(8 << 20, 1);
    shrink_scratch(&mut spike);
    let expected = if super::super::fast_v2::enabled() {
        2 << 20
    } else {
        256 << 10
    };
    assert_eq!(spike.capacity(), expected);
}

#[test]
fn reusable_inflater_recovers_after_corrupt_stream_and_reads_varied_sizes() {
    let small: Vec<u8> = (0..137u32).map(|i| (i * 7) as u8).collect();
    let big: Vec<u8> = (0..65536u32).map(|i| ((i * 19) >> 2) as u8).collect();
    let small_z = deflate(&small);
    let big_z = deflate(&big);

    let mut out = vec![0u8; 65536];
    assert_eq!(inflate_zlib(&small_z, &mut out[..small.len()]), Ok(small.len()));
    assert_eq!(&out[..small.len()], &small[..]);

    // Corrupt input must fail cleanly and leave the thread-local inflater usable.
    assert_eq!(inflate_zlib(&[0xde, 0xad, 0xbe, 0xef], &mut out[..64]), Err(INVALID_DATA));

    assert_eq!(inflate_zlib(&big_z, &mut out), Ok(big.len()));
    assert_eq!(&out[..], &big[..]);
}

#[test]
fn read_exact_at_vec_reads_exact_range_and_detects_eof() {
    use std::io::Write;
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    let payload: Vec<u8> = (0..16384u32).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
    tmp.write_all(&payload).expect("write");
    tmp.flush().expect("flush");
    let file = DStorageFile {
        file: tmp.reopen().expect("reopen"),
        path: "exact.bin".to_owned(),
        direct: None,
    };
    let got = spans::read_exact_at_vec(&file, 1234, 4096).expect("read exact");
    assert_eq!(got, &payload[1234..1234 + 4096]);
    assert!(spans::read_exact_at_vec(&file, 16000, 1024).is_err());
}
