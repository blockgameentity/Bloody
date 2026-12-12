//! `portable`'s tests, in their own file: the allocator's rules are most of
//! what `portable.rs` has to prove, and they do not need to be read to follow
//! the API.

use super::*;

#[cfg(test)]
mod tests {
    use super::*;

    /// The alignment encoding is the console's: a shift in the low bits, the
    /// page bits above, and 16 as the floor. A title that asks for more and
    /// gets less builds a wrong descriptor, so this is exact.
    #[test]
    fn the_alignment_encoding_is_the_consoles() {
        assert_eq!(alignment_of(0), 16, "the floor");
        assert_eq!(alignment_of(1), 32);
        assert_eq!(alignment_of(4), 256);
        assert_eq!(alignment_of(0x10), 64 << 10, "a 64 KiB page");
        assert_eq!(alignment_of(0x20), 2 << 20, "a 2 MiB page");
        assert_eq!(alignment_of(0x3F), 2 << 20, "capped at the largest page");
    }

    /// An allocation is zeroed (a title relies on it), honours its alignment,
    /// and refuses an impossible size.
    #[test]
    fn an_allocation_is_zeroed_and_aligned() {
        let block = XMemAlloc(1024, 4); // 256-byte alignment
        assert!(!block.is_null());
        assert_eq!(block as usize % 256, 0);
        // SAFETY: 1024 bytes were just allocated.
        unsafe {
            for i in 0..1024 {
                assert_eq!(block.cast::<u8>().add(i).read(), 0, "byte {i}");
            }
        }
        assert!(XMemAlloc(0, 0).is_null());
        assert!(XMemAlloc(MOST + 1, 0).is_null());
    }

    /// A mapping is queryable at every address inside it, and not past its
    /// end: a title that reserves a range and asks about it must get this
    /// module's own answer.
    #[test]
    fn a_mapping_is_queryable_where_it_is() {
        // SAFETY: a fresh reservation.
        let base = unsafe {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                8192,
                MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let mut information: MemoryBasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: room for the structure.
        let written = unsafe {
            XMemVirtualQuery(
                base,
                &mut information,
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        assert_eq!(written, std::mem::size_of::<MemoryBasicInformation>());
        assert_eq!(information.base_address, base);
        assert_eq!(information.region_size, 8192);
        assert_eq!(information.state, MEM_COMMIT);
        // SAFETY: inside the mapping.
        let inside = unsafe { (base as *mut u8).add(4096) };
        // SAFETY: room for the structure.
        unsafe {
            XMemVirtualQuery(
                inside.cast(),
                &mut information,
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        assert_eq!(information.base_address, base);
        assert_eq!(information.region_size, 4096, "the rest of the region");
        // SAFETY: releasing what this module mapped.
        assert_eq!(unsafe { XMemVirtualFree(base, 0, MEM_RELEASE) }, 1);
        // SAFETY: room for the structure.
        unsafe {
            XMemVirtualQuery(
                base,
                &mut information,
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        assert!(information.base_address.is_null(), "released");
    }

    /// A reservation with no address asked for starts on a 64 KiB boundary,
    /// as Windows' allocation granularity promises: the title's pool
    /// allocator finds a page's header at `address & !0xffff`.
    #[test]
    fn a_virtual_alloc_is_on_the_64k_granularity() {
        for size in [4096usize, 8192, 3 << 16, (1 << 20) + 4096] {
            // SAFETY: a fresh reservation, released below.
            let base = unsafe {
                XMemVirtualAlloc(
                    std::ptr::null_mut(),
                    size,
                    MEM_RESERVE | MEM_COMMIT,
                    0,
                    PAGE_READWRITE,
                )
            };
            assert!(!base.is_null());
            assert_eq!(base as usize % (64 << 10), 0, "size {size}");
            // SAFETY: the whole of what was asked is mapped.
            unsafe { (base as *mut u8).add(size - 1).write(1) };
            // SAFETY: releasing what this module mapped.
            assert_eq!(unsafe { XMemVirtualFree(base, 0, MEM_RELEASE) }, 1);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mem_decommit_zeroes_subrange_and_keeps_reservation_alive() {
        const MEM_DECOMMIT: u32 = 0x4000;
        let size = 3 * 4096;
        // SAFETY: fresh 3-page reservation, released below.
        let base = unsafe {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let ptr = base as *mut u8;
        // SAFETY: all 3 pages are mapped read-write.
        unsafe {
            std::ptr::write_bytes(ptr, 0xAA, size);
            // Decommit only the middle page.
            assert_eq!(XMemVirtualFree(ptr.add(4096).cast(), 4096, MEM_DECOMMIT), 1);
            assert_eq!(ptr.read(), 0xAA, "first page untouched");
            assert_eq!(ptr.add(4096).read(), 0x00, "middle page reads zero once decommitted");
            assert_eq!(ptr.add(8192).read(), 0xAA, "third page untouched");
            assert_eq!(XMemVirtualFree(base, 0, MEM_RELEASE), 1);
        }
    }

    /// Physical pages allocate sparse memfd-backed 64 KiB pages with 16-aligned frame numbers.
    #[test]
    fn physical_pages_allocate_and_free() {
        let mut count: usize = 4;
        let mut pages = [0usize; 4];
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
            1
        );
        assert_eq!(count, 4);
        for &p in &pages {
            assert!(p != 0 && p % 16 == 0, "unexpected page number {p:#x}");
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A DirectStorage page-destination write lands in the pages themselves:
    /// a mapping made afterwards sees it, across a page boundary, and a page
    /// number nobody handed out is refused.
    #[cfg(target_os = "linux")]
    #[test]
    fn physical_writes_reach_a_later_mapping() {
        const PAGE: usize = 64 * 1024;
        let mut count: usize = 2;
        let mut pages = [0usize; 2];
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
            1
        );
        let data: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
        let offset = PAGE - 400;
        assert!(super::write_physical(&pages, offset, &data));
        assert!(
            !super::write_physical(&[0x7fff_fff0], 0, &data),
            "a page never handed out"
        );
        // SAFETY: a fresh anonymous reservation, replaced by the mapping.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * PAGE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED);
        // SAFETY: the reservation above, two pages long.
        let at = unsafe { XMemMapPhysicalPages(base, 2, pages.as_ptr()) };
        // SAFETY: both pages are mapped read-write at `at`.
        let seen = unsafe { std::slice::from_raw_parts(at.cast::<u8>().add(offset), data.len()) };
        assert_eq!(seen, &data[..]);
        // SAFETY: our own mapping.
        unsafe { libc::munmap(base, 2 * PAGE) };
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// Freeing returns the block and tolerates null.
    ///
    /// The header word is what makes this exact: `XMemFree` recovers the
    /// layout from the block itself, so the memory does not have to be kept
    /// for the life of the process.
    #[test]
    fn freeing_returns_the_block_and_tolerates_null() {
        let block = XMemAlloc(64, 0);
        assert!(!block.is_null());
        // SAFETY: what `XMemAlloc` returned.
        unsafe { XMemFree(block, 0) };
        // SAFETY: null is what the function checks.
        unsafe { XMemFree(std::ptr::null_mut(), 0) };
    }

    /// Every accepted alignment round-trips through the real allocator: the
    /// payload satisfies the alignment the title asked for, a fresh block is
    /// zeroed, and `XMemFree` recovers the block and the layout. This is the
    /// integration the header exists for, and it is what caught the two bugs
    /// in its first version ("free(): invalid pointer" and "free(): invalid
    /// size").
    #[test]
    fn an_allocation_round_trips_at_every_alignment() {
        for attributes in [0u64, 1, 2, 3, 4, 6, 0x10, 0x20] {
            let wanted = alignment_of(attributes);
            let size = 100usize;
            // SAFETY: the module's allocator.
            let block = unsafe { XMemAlloc(size, attributes) };
            assert!(!block.is_null(), "attributes {attributes:#x}");
            assert_eq!(
                block as usize % wanted,
                0,
                "a {wanted}-aligned allocation for attributes {attributes:#x}"
            );
            // SAFETY: `block` is a live allocation of `size` bytes the title
            // owns, and `alloc_zeroed` promised zeros.
            let bytes = unsafe { std::slice::from_raw_parts(block.cast::<u8>(), size) };
            assert!(bytes.iter().all(|b| *b == 0), "a fresh block is zeroed");
            // A payload write must not land on the header, or the free below
            // would read a corrupted record.
            // SAFETY: within the block.
            unsafe { block.cast::<u8>().write(0xA5) };
            // SAFETY: the pointer came from `XMemAlloc`.
            unsafe { XMemFree(block, attributes) };
        }
    }

    /// Scattering `0` over a previously mapped page replaces the physical page
    /// with a zeroed private page and drops the alias from `Books`.
    #[cfg(target_os = "linux")]
    #[test]
    fn scatter_zero_page_unmaps_and_forgets_previous_mapping() {
        const PAGE: usize = 64 * 1024;
        let mut count: usize = 2;
        let mut pages = [0usize; 2];
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
            1
        );
        let data = vec![0x5Au8; 64];
        assert!(super::write_physical(&pages, 0, &data));
        assert!(super::write_physical(&pages, PAGE, &data));

        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * PAGE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED);
        let addrs = [base, unsafe { base.cast::<u8>().add(PAGE).cast() }];
        unsafe {
            assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, pages.as_ptr()), 1);
            assert_eq!(*addrs[0].cast::<u8>(), 0x5A);
            assert_eq!(*addrs[1].cast::<u8>(), 0x5A);

            let unmap_first = [0usize, pages[1]];
            assert_eq!(
                XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, unmap_first.as_ptr()),
                1
            );
            assert_eq!(*addrs[0].cast::<u8>(), 0, "unmapped slot is zeroed");
            assert_eq!(*addrs[1].cast::<u8>(), 0x5A, "mapped slot stays");
            assert!(
                !alias::map_alias(addrs[0] as u64, addrs[0] as u64, PAGE as u64),
                "unmapped slot has no physical slice in Books"
            );
            libc::munmap(base, 2 * PAGE);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }
}
