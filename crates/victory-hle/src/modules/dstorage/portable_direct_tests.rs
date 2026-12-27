//! Tests for `O_DIRECT` reads in the portable DirectStorage pipe.

use std::io::Write;

use super::super::exec::spans::{SpanBuf, read_exact_at_vec};
use super::*;

fn make_temp_file(len: usize) -> (tempfile::NamedTempFile, Vec<u8>, DStorageFile) {
    let mut data = Vec::with_capacity(len);
    let mut s = 0x517c_c1b7_2722_0a95u64;
    for i in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        data.push(((s >> 24) as u8).wrapping_add(i as u8));
    }
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    tmp.write_all(&data).expect("write");
    tmp.flush().expect("flush");
    let buffered = tmp.reopen().expect("reopen");
    let direct = DirectFile::open(tmp.path(), &buffered);
    let dfile = DStorageFile {
        file: buffered,
        path: tmp.path().to_string_lossy().into_owned(),
        direct,
    };
    (tmp, data, dfile)
}

#[test]
fn align_window_rounds_outward_to_4k() {
    assert_eq!(align_window(0, 1), Some((0, 0, 4096)));
    assert_eq!(align_window(0, 4096), Some((0, 0, 4096)));
    assert_eq!(align_window(17, 100), Some((0, 17, 4096)));
    assert_eq!(align_window(4095, 2), Some((0, 4095, 8192)));
    assert_eq!(align_window(4096, 8192), Some((4096, 0, 8192)));
    assert_eq!(align_window(u64::MAX, 1), None);
}

#[test]
fn aligned_buf_stays_4k_aligned_across_grow_and_shrink() {
    let mut b = AlignedBuf::new();
    for size in [1usize, 4096, 4097, 256 << 10, 2 << 20, 128 << 10] {
        b.prepare(size);
        assert_eq!(b.ptr_addr() % ALIGN, 0, "size={size}");
        assert!(b.cap() >= size);
    }
    b.shrink_if_large();
    assert_eq!(b.ptr_addr() % ALIGN, 0);
    assert!(b.cap() <= (256 << 10));
}

#[test]
fn direct_and_buffered_match_byte_for_byte_across_offsets_lengths_and_eof() {
    // Non-multiple of 4096 so unaligned file tails are exercised too.
    let file_len = (512 << 10) + 1379;
    let (_tmp, expected, dfile) = make_temp_file(file_len);
    let mut abuf = AlignedBuf::new();

    let (d_reads0, d_bytes0, f_reads0, f_bytes0) = totals();
    let mut saw_direct = 0u64;
    let mut saw_fallback = 0u64;

    // Fixed edge cases: aligned/unaligned starts, crossing 4 KiB, exact tail, and 1 byte before EOF.
    let mut cases: Vec<(u64, usize)> = vec![
        (0, 1),
        (0, 4096),
        (0, 4097),
        (1, 4095),
        (1, 4096),
        (4095, 2),
        (4095, 8194),
        (4096, 65536),
        (512, 16384),
        ((file_len & !4095) as u64, file_len & 4095),
        ((file_len - 4097) as u64, 4097),
        ((file_len - 1) as u64, 1),
        ((file_len - 5000) as u64, 5000),
    ];

    // Plus 200 deterministic random (offset, len) pairs spanning 1 B to 192 KiB.
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for _ in 0..200 {
        let len = 1 + (next() as usize % (192 << 10));
        let off = next() % ((file_len - len + 1) as u64);
        cases.push((off, len));
    }

    for (off, len) in cases {
        let buffered = read_exact_at_vec(&dfile, off, len).expect("buffered read");
        assert_eq!(&buffered[..], &expected[off as usize..off as usize + len]);

        let via_direct = match read_direct(&dfile, off, len, &mut abuf) {
            Some(head) => {
                saw_direct += 1;
                abuf.as_slice()[head..head + len].to_vec()
            }
            None => {
                saw_fallback += 1;
                note_fallback(len);
                read_exact_at_vec(&dfile, off, len).expect("fallback read")
            }
        };
        assert_eq!(via_direct, buffered, "mismatch at off={off} len={len}");
    }

    // Past EOF must fall back so the buffered path returns UnexpectedEof.
    let past = read_direct(&dfile, (file_len - 10) as u64, 64, &mut abuf);
    assert!(past.is_none());
    let eof_err = read_exact_at_vec(&dfile, (file_len - 10) as u64, 64);
    assert!(eof_err.is_err());

    let (d_reads1, d_bytes1, f_reads1, f_bytes1) = totals();
    assert!(saw_fallback > 0, "unaligned tail must fall back");
    assert!(f_reads1 > f_reads0 && f_bytes1 > f_bytes0);

    // On filesystems supporting O_DIRECT (btrfs here), interior aligned/unaligned reads use direct.
    if dfile.direct.is_some() {
        assert!(saw_direct > 0, "expected interior reads to use O_DIRECT");
        assert!(d_reads1 > d_reads0 && d_bytes1 > d_bytes0);
    }

    // Per-file fallback: once disabled, reads bypass O_DIRECT and still match byte-for-byte.
    if let Some(ref df) = dfile.direct {
        df.force_fallback();
        assert_eq!(df.state(), FALLBACK);
    }
    let before = totals();
    assert!(read_direct(&dfile, 4096, 8192, &mut abuf).is_none());
    let buf = SpanBuf::Vec(read_exact_at_vec(&dfile, 4096, 8192).expect("buffered"));
    assert_eq!(buf.as_slice(), &expected[4096..12288]);
    assert_eq!(totals().0, before.0, "no direct reads after per-file fallback");
}
