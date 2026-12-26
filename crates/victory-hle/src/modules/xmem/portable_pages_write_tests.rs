use super::*;

fn slice(index: usize, backing: &Arc<Backing>) -> PageSlice {
    PageSlice { backing: Arc::clone(backing), index }
}

/// A DirectStorage read into a protected VRAM pool view goes through the backing: the bytes land
/// at the pages' backing offsets (across a run boundary), the title address is never touched (it
/// is a made-up one here), and the pool is told one range per run of consecutive pages.
#[test]
fn a_write_by_title_address_lands_in_the_backing_pages() {
    let backing = test_backing();
    let at = 0x7f3c_5a00_0000usize;
    super::super::alias::record(at, &slice(3, &backing), 2);
    super::super::alias::record(at + 2 * PAGE, &slice(9, &backing), 1);
    let data: Vec<u8> = (0..2 * PAGE).map(|i| (i % 251) as u8).collect();
    assert!(write_virtual(at + 8, &data));
    let read = |off: usize, n: usize| {
        let mut out = vec![0u8; n];
        // SAFETY: a read of our own memfd into `out`.
        let got = unsafe { libc::pread(backing.id(), out.as_mut_ptr().cast(), n, off as libc::off_t) };
        assert_eq!(got, n as isize);
        out
    };
    assert_eq!(read(3 * PAGE + 8, 2 * PAGE - 8), data[..2 * PAGE - 8]);
    assert_eq!(read(9 * PAGE, 8), data[2 * PAGE - 8..]);
    assert_eq!(read(9 * PAGE + 8, 4), [0; 4], "nothing past the write");
    let slices = super::super::alias::slices_for(at + 8, data.len()).unwrap();
    let id = Arc::as_ptr(&backing) as u64;
    let ranges = backing_ranges(&slices, 8, data.len());
    assert_eq!(ranges, vec![(id, (3 * PAGE + 8) as u64, (2 * PAGE - 8) as u64), (id, 9 * PAGE as u64, 8)]);
    assert!(!write_virtual(at + 3 * PAGE, &[1]), "not a physical page");
    super::super::alias::forget(at, 3 * PAGE);
}
