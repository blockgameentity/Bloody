use super::*;

#[test]
fn mixed_views_include_both_seam_directions_and_interior_islands() {
    let p = GRANULE;
    let map = TileMap::build([(p, true), (2 * p, false), (4 * p, true)].into_iter(), 0, 0, 8 * p);
    assert!(!mixed(&map, 0, p));
    assert!(!mixed(&map, p, 2 * p));
    assert!(!mixed(&map, p + 77, 2 * p - 77));
    assert!(mixed(&map, p - 1, 2));
    assert!(mixed(&map, 3 * p - 1, 2));
    assert!(mixed(&map, 0, 4 * p));
    assert!(mixed(&map, p, 4 * p));
    assert!(!mixed(&map, 0, 0));
}

#[test]
fn host_range_memo_distinguishes_a_straddling_table_or_mip() {
    let page = 15 * GRANULE;
    assert_eq!(host_pages(page, 8192), host_pages(page + GRANULE - 8192, 8192));
    assert_eq!(host_pages(page + GRANULE - 8192 + 32, 8192), (15, 16));
    assert_eq!(host_pages(page + 256, GRANULE * 2), (15, 17));
    assert_eq!(host_pages(page, GRANULE * 2), (15, 16));
}

#[test]
fn subtract_spans_leaves_only_uncovered_host_gaps() {
    let spans = vec![(0x2000_0000, 0x2010_0000), (0x2030_0000, 0x2050_0000)];
    let gaps = subtract_spans(0x1ff0_0000, 0x2060_0000, &spans);
    assert_eq!(
        gaps,
        vec![
            (0x1ff0_0000, 0x2000_0000),
            (0x2010_0000, 0x2030_0000),
            (0x2050_0000, 0x2060_0000),
        ]
    );
    assert!(subtract_spans(0x2000_0000, 0x2010_0000, &spans).is_empty());
}

#[cfg(unix)]
#[test]
fn memfd_punch_and_repopulate_preserves_nonzero_readback() {
    // SAFETY: creating a temporary anonymous memfd owned exclusively by this test.
    let fd = unsafe { libc::memfd_create(c"vram-tiles-punch-test".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    assert_eq!(unsafe { libc::ftruncate(fd, (2 * GRANULE) as i64) }, 0);
    let pattern = [0xA5u8; GRANULE as usize];
    assert_eq!(
        unsafe { libc::pwrite(fd, pattern.as_ptr().cast(), pattern.len(), 0) },
        pattern.len() as isize
    );
    assert!(!super::super::vram_host::is_hole(fd, 0, GRANULE));

    assert!(super::super::os::punch(fd, 0, GRANULE));
    assert!(super::super::vram_host::is_hole(fd, 0, GRANULE));

    let mut verify = [0xFFu8; 4096];
    assert_eq!(
        unsafe { libc::pread(fd, verify.as_mut_ptr().cast(), verify.len(), 0) },
        verify.len() as isize
    );
    assert!(verify.iter().all(|&b| b == 0), "punched tile reads zero");

    // Simulate demotion readback restoring GPU bytes into punched hole.
    let restored = [0x5Au8; 4096];
    assert_eq!(
        unsafe { libc::pwrite(fd, restored.as_ptr().cast(), restored.len(), 4096) },
        restored.len() as isize
    );
    assert!(!super::super::vram_host::is_hole(fd, 0, GRANULE));
    unsafe { libc::close(fd) };
}
