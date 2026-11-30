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
            XMemVirtualAlloc(std::ptr::null_mut(), 8192, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE)
        };
        assert!(!base.is_null());
        let mut information: MemoryBasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: room for the structure.
        let written = unsafe {
            XMemVirtualQuery(base, &mut information, std::mem::size_of::<MemoryBasicInformation>())
        };
        assert_eq!(written, std::mem::size_of::<MemoryBasicInformation>());
        assert_eq!(information.base_address, base);
        assert_eq!(information.region_size, 8192);
        assert_eq!(information.state, MEM_COMMIT);
        // SAFETY: inside the mapping.
        let inside = unsafe { (base as *mut u8).add(4096) };
        // SAFETY: room for the structure.
        unsafe {
            XMemVirtualQuery(inside.cast(), &mut information, std::mem::size_of::<MemoryBasicInformation>())
        };
        assert_eq!(information.base_address, base);
        assert_eq!(information.region_size, 4096, "the rest of the region");
        // SAFETY: releasing what this module mapped.
        assert_eq!(unsafe { XMemVirtualFree(base, 0, MEM_RELEASE) }, 1);
        // SAFETY: room for the structure.
        unsafe {
            XMemVirtualQuery(base, &mut information, std::mem::size_of::<MemoryBasicInformation>())
        };
        assert!(information.base_address.is_null(), "released");
    }

    /// Physical pages are refused with the code every caller handles, and
    /// answer a null, rather than being faked with ordinary memory.
    #[test]
    fn physical_pages_are_refused_honestly() {
        let mut slot: usize = 1;
        let out = (&raw mut slot).cast::<*mut c_void>();
        assert_eq!(XMemAllocatePhysicalPages(4096, 0, out), 0);
        // SAFETY: `out` is a live local.
        assert!(unsafe { *out }.is_null(), "nothing was granted");
        assert_eq!(XMemFreePhysicalPages(std::ptr::null_mut(), 0), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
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

}
