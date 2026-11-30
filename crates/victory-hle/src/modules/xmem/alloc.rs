//! The header word in front of every `XMemAlloc` block, and the layout it
//! makes recoverable from a bare pointer.
//!
//! `XMemFree` takes a pointer and nothing else. Without a header the layout a
//! block was allocated with cannot be recovered, and the only safe answer is
//! to keep the memory for the life of the process -- which is what this module
//! existed to stop doing: a title that allocates and frees in a loop then
//! grows without bound, where the console's own heap would have reused it.
//!
//! # The circularity, and why `padding` is stored
//!
//! The header sits `padding` bytes before the payload, and `padding` depends
//! on the alignment. Reading the header at a fixed offset to learn that
//! alignment is circular, and the first version of this code did exactly
//! that: it worked for alignment 16, where `padding` happens to equal the
//! header's size, and aborted the allocator with "free(): invalid size" or
//! "free(): invalid pointer" at every other alignment.
//!
//! Storing `padding` in the header breaks the circle. The header is always the
//! last `size_of::<Header>()` bytes before the payload, whatever the
//! alignment, so it can be read from a fixed offset, and what it holds says
//! where the block begins and how big it was.

/// The words in front of every block the console's allocator hands out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// The size the title asked for.
    pub size: usize,
    /// The alignment the title asked for.
    pub alignment: usize,
    /// How far the payload sits past the block's start.
    pub padding: usize,
}

impl Header {
    /// The alignment `Layout` is actually asked for.
    pub fn align_to(alignment: usize) -> usize {
        alignment.max(std::mem::align_of::<Header>())
    }

    /// How far the payload sits past the block's start, for `alignment`.
    ///
    /// The header occupies the bytes immediately before the payload, so the
    /// payload begins at the first multiple of the alignment that leaves room
    /// for a header behind it.
    pub fn padding(alignment: usize) -> usize {
        let align = Self::align_to(alignment);
        let needed = std::mem::size_of::<Header>();
        (needed + align - 1) / align * align
    }

    /// The layout `size` bytes at `alignment` is allocated and freed with.
    ///
    /// The only place a layout is built: `alloc` and `dealloc` must be handed
    /// identical values, so both call it with what the header stores.
    pub fn layout(size: usize, alignment: usize) -> Option<std::alloc::Layout> {
        let align = Self::align_to(alignment);
        let total = size.checked_add(Self::padding(alignment))?;
        std::alloc::Layout::from_size_align(total, align).ok()
    }

    /// A header for `size` bytes at `alignment`.
    pub fn new(size: usize, alignment: usize) -> Header {
        Header {
            size,
            alignment,
            padding: Self::padding(alignment),
        }
    }

    /// The pointer a title sees for the block at `base`.
    ///
    /// # Safety
    ///
    /// `base` must be a live block from the allocator, and `padding` must be
    /// the one its header records.
    pub unsafe fn payload(base: *mut u8, padding: usize) -> *mut u8 {
        // SAFETY: the block was allocated with room for `padding` bytes.
        unsafe { base.add(padding) }
    }

    /// Writes this header at the last `size_of::<Header>()` bytes before
    /// `payload`, which is where [`Header::from_payload`] reads it.
    ///
    /// # Safety
    ///
    /// `payload` must be inside a live block with room for a header before it.
    pub unsafe fn write_before(&self, payload: *mut u8) {
        // SAFETY: the caller guarantees the room.
        unsafe {
            payload
                .sub(std::mem::size_of::<Header>())
                .cast::<Header>()
                .write_unaligned(*self)
        };
    }

    /// The block a title's `pointer` came from, and the header it holds.
    ///
    /// # Safety
    ///
    /// `pointer` must have come from the allocator and not been freed since.
    pub unsafe fn from_payload(pointer: *mut u8) -> (*mut u8, Header) {
        // A fixed offset, for every alignment: `padding` is at least the
        // header's size, so the header is the last thing before the payload.
        // SAFETY: the caller guarantees the pointer came from the allocator.
        let header = unsafe { pointer.sub(std::mem::size_of::<Header>()) }.cast::<Header>();
        // SAFETY: it was written by `write_before` before the block was
        // handed out, and is unaligned-safe.
        let read = unsafe { header.read_unaligned() };
        // SAFETY: as above; `read.padding` is what the allocation added.
        (unsafe { pointer.sub(read.padding) }, read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `padding` never leaves the header overlapping the title's data, and is
    /// always a multiple of the alignment the payload is entitled to.
    #[test]
    fn padding_leaves_room_and_keeps_the_alignment() {
        for alignment in [1usize, 8, 16, 64, 4096, 64 << 10, 2 << 20] {
            let padding = Header::padding(alignment);
            assert!(
                padding >= std::mem::size_of::<Header>(),
                "a header fits before the payload at alignment {alignment}"
            );
            let align = Header::align_to(alignment);
            assert_eq!(padding % align, 0, "the payload stays {align}-aligned");
        }
    }

    /// `layout` is a pure function of what the header stores, which is the
    /// invariant whose violation aborts the allocator.
    #[test]
    fn a_layout_is_recovered_exactly_from_the_header() {
        for alignment in [1usize, 8, 16, 64, 4096, 64 << 10, 2 << 20] {
            for size in [1usize, 8, 100, 4096, 1 << 20] {
                let at_alloc = Header::layout(size, alignment).expect("a layout");
                let header = Header::new(size, alignment);
                let at_free = Header::layout(header.size, header.alignment).expect("the same");
                assert_eq!(
                    at_alloc, at_free,
                    "size {size} alignment {alignment} must round-trip"
                );
            }
        }
    }

    /// An absurd size is refused rather than wrapping.
    #[test]
    fn an_impossible_layout_is_refused() {
        assert!(Header::layout(usize::MAX, 16).is_none());
        assert!(Header::layout(usize::MAX - 8, 1).is_none());
    }
}
