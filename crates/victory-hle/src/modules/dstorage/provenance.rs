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
    RECORDS
        .lock()
        .get_or_insert_with(HashMap::new)
        .insert(dest_addr, entry);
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
}
