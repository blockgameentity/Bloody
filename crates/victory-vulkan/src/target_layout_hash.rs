//! The hash of the tables `target_layout` keys by raw image handle.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Hashes a raw image handle: one folded multiply. The keys are the driver's handles, and every
/// pass, clear and copy of a frame looks some up, twice (the plan and the recording).
#[derive(Clone, Copy, Default)]
pub(crate) struct HandleHasher(u64);

impl Hasher for HandleHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        // Handles are often aligned pointers: the fold brings the high half down to the bucket bits.
        let m = u128::from(self.0 ^ v) * u128::from(0x9e37_79b9_7f4a_7c15_u64);
        self.0 = m as u64 ^ (m >> 64) as u64;
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(u64::from(b)));
    }
}

/// A table keyed by raw image handle.
pub(crate) type HandleMap<V> = HashMap<u64, V, BuildHasherDefault<HandleHasher>>;
