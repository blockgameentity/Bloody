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

/// Fast non-cryptographic hasher for internal lookup tables (handles, slot ids, S# words).
pub(crate) mod fx {
    use std::collections::{HashMap, HashSet};
    use std::hash::{BuildHasherDefault, Hasher};

    const K: u64 = 0x517cc1b727220a95;

    #[derive(Default)]
    pub(crate) struct FxHasher {
        hash: u64,
    }

    impl FxHasher {
        #[inline]
        fn add_to_hash(&mut self, i: u64) {
            self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(K);
        }
    }

    impl Hasher for FxHasher {
        #[inline]
        fn write(&mut self, mut bytes: &[u8]) {
            while bytes.len() >= 8 {
                self.add_to_hash(u64::from_ne_bytes(bytes[..8].try_into().unwrap()));
                bytes = &bytes[8..];
            }
            if bytes.len() >= 4 {
                self.add_to_hash(u64::from(u32::from_ne_bytes(bytes[..4].try_into().unwrap())));
                bytes = &bytes[4..];
            }
            if bytes.len() >= 2 {
                self.add_to_hash(u64::from(u16::from_ne_bytes(bytes[..2].try_into().unwrap())));
                bytes = &bytes[2..];
            }
            if let Some(&b) = bytes.first() {
                self.add_to_hash(u64::from(b));
            }
        }
        #[inline]
        fn write_u8(&mut self, i: u8) {
            self.add_to_hash(u64::from(i));
        }
        #[inline]
        fn write_u16(&mut self, i: u16) {
            self.add_to_hash(u64::from(i));
        }
        #[inline]
        fn write_u32(&mut self, i: u32) {
            self.add_to_hash(u64::from(i));
        }
        #[inline]
        fn write_u64(&mut self, i: u64) {
            self.add_to_hash(i);
        }
        #[inline]
        fn write_usize(&mut self, i: usize) {
            self.add_to_hash(i as u64);
        }
        #[inline]
        fn finish(&self) -> u64 {
            // Mix top bits back down so aligned Vulkan handles spread across low bucket bits.
            self.hash ^ (self.hash >> 32)
        }
    }

    pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
    pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
    pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;
}

pub use buffer::{Buffer, GpuHeap, Sizes, Target, descriptor_type, loader, sizes, supported};
pub use table::{Entry, Heap, Kind, STRIDE, address_of, binding, format_word, index_of};

#[cfg(test)]
mod tests {
    use super::fx::FxHashMap;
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

    #[test]
    fn fx_hasher_mixes_aligned_handles_and_round_trips() {
        use super::fx::FxHasher;
        use std::hash::Hasher as _;

        let mut map: FxHashMap<u64, u32> = FxHashMap::default();
        let mut low_buckets = 0u16;
        for i in 0..64u64 {
            let handle = 0x7fff_0000_0000 + i * 16;
            map.insert(handle, i as u32);
            let mut h = FxHasher::default();
            h.write_u64(handle);
            low_buckets |= 1u16 << (h.finish() & 15);
        }
        assert!(low_buckets.count_ones() >= 12, "aligned handles spread across low bits: {low_buckets:#x}");
        for i in 0..64u64 {
            assert_eq!(map.get(&(0x7fff_0000_0000 + i * 16)), Some(&(i as u32)));
        }

        // Byte-slice write handles all tail lengths (1..=15 bytes).
        let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        for len in 0..=bytes.len() {
            let mut a = FxHasher::default();
            let mut b = FxHasher::default();
            a.write(&bytes[..len]);
            b.write(&bytes[..len]);
            assert_eq!(a.finish(), b.finish());
        }
    }
}
