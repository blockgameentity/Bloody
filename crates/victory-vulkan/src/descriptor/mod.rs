//! Descriptor heaps, and the buffer a shader reads them through.
//!
//! [`table`] is the heap's *layout*: what an entry means, how wide it is and
//! where it sits relative to the heap's address. It is plain data, so it is
//! tested with no driver. [`buffer`] owns the `VkBuffer` and the device
//! address that layout describes.

pub mod bound;
pub mod buffer;
pub mod plan;
mod table;

pub use buffer::{Buffer, GpuHeap, Sizes, Target, descriptor_type, loader, sizes, supported};
pub use table::{Entry, Heap, Kind, STRIDE, address_of, binding, format_word, index_of};

#[cfg(test)]
mod tests {
    use super::{Entry, STRIDE};

    #[test]
    fn entry_words_byte_slice_matches_native_endian_layout_and_stride() {
        let entry = Entry([
            0x0102_0304,
            0x0506_0708,
            0x090a_0b0c,
            0x0d0e_0f10,
            0x1112_1314,
            0x1516_1718,
            0x191a_1b1c,
            0x1d1e_1f20,
        ]);
        let fast: &[u8] = bytemuck::bytes_of(&entry.0);
        let reference: Vec<u8> = entry.0.iter().flat_map(|w| w.to_ne_bytes()).collect();
        assert_eq!(fast.len(), STRIDE as usize);
        assert_eq!(fast, reference.as_slice());
    }
}
