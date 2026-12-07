//! P7 / P11.2 DirectStorage destination provenance tracking.
//!
//! Records `(file_id, file_offset, dst_size, bc_fmt) -> dest_addr` whenever
//! DirectStorage lands a file read (plain, zlib, or BCPack) into title memory,
//! enabling P5 staleness checks and P11.2 native driver-tiled texture caching.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

/// Provenance of a DirectStorage-written memory range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Provenance {
    /// Identifier for the source file (file object pointer or path hash).
    pub file_id: u64,
    /// Byte offset in the source file.
    pub file_offset: u64,
    /// Uncompressed destination byte length.
    pub dst_size: u32,
    /// Console BCPack format code (`0` = non-BCPack).
    pub bc_fmt: u8,
}

const MAX_RECORDS: usize = 16_384;
static RECORDS: Mutex<Option<HashMap<u64, Provenance>>> = Mutex::new(None);
static COUNT: AtomicU64 = AtomicU64::new(0);

/// Records that `dest_addr` received `dst_size` bytes from `(file_id, file_offset, bc_fmt)`.
pub fn record(dest_addr: u64, file_id: u64, file_offset: u64, dst_size: u32, bc_fmt: u8) {
    if dest_addr == 0 || dst_size == 0 {
        return;
    }
    let entry = Provenance {
        file_id,
        file_offset,
        dst_size,
        bc_fmt,
    };
    let mut guard = RECORDS.lock();
    let map = guard.get_or_insert_with(HashMap::new);
    if map.len() >= MAX_RECORDS && !map.contains_key(&dest_addr) {
        map.clear();
        map.shrink_to(MAX_RECORDS / 4);
    }
    map.insert(dest_addr, entry);
    COUNT.fetch_add(1, Ordering::Relaxed);
}

/// Looks up the provenance of `dest_addr`, if DirectStorage wrote it.
pub fn lookup(dest_addr: u64) -> Option<Provenance> {
    RECORDS.lock().as_ref()?.get(&dest_addr).copied()
}

/// Total number of provenance records captured in this process.
pub fn recorded_count() -> u64 {
    COUNT.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_and_looks_up_bcpack_provenance() {
        let addr = 0x7000_1234_0000;
        record(addr, 0xCAFE, 4096, 65536, 7);
        assert_eq!(
            lookup(addr),
            Some(Provenance {
                file_id: 0xCAFE,
                file_offset: 4096,
                dst_size: 65536,
                bc_fmt: 7,
            })
        );
        assert!(recorded_count() >= 1);
    }

    #[test]
    fn bounds_retained_records_at_max_records() {
        for i in 0..(MAX_RECORDS as u64 + 128) {
            record(0x8000_0000_0000 + i * 16, 1, i * 16, 64, 0);
        }
        let map_len = RECORDS.lock().as_ref().map_or(0, HashMap::len);
        assert!(map_len <= MAX_RECORDS, "map_len={map_len}");
        assert!(lookup(0x8000_0000_0000 + (MAX_RECORDS as u64 + 127) * 16).is_some());
    }
}
