//! P7 / P11.2 DirectStorage destination provenance tracking.
//!
//! Records `(file_id, file_offset, dst_size, bc_fmt) -> dest_addr` whenever
//! DirectStorage lands a file read (plain, zlib, or BCPack) into title memory,
//! enabling P5 staleness checks and P11.2 native driver-tiled texture caching.

use std::sync::atomic::{AtomicU64, Ordering};

use ahash::AHashMap;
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
const SHARDS: usize = 16;
const MAX_PER_SHARD: usize = MAX_RECORDS / SHARDS;

#[repr(align(64))]
struct Shard(Mutex<Option<AHashMap<u64, Provenance>>>);

impl Shard {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }
}

static RECORDS: [Shard; SHARDS] = [const { Shard::new() }; SHARDS];
static COUNT: AtomicU64 = AtomicU64::new(0);

#[inline]
fn shard_for(dest_addr: u64) -> &'static Shard {
    // Page-aligned addresses differ starting at bit 12; mix upper bits so
    // sequential 64 KiB buffers spread evenly across all 16 worker shards.
    let h = (dest_addr >> 12) ^ (dest_addr >> 20);
    &RECORDS[(h as usize) & (SHARDS - 1)]
}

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
    let mut guard = shard_for(dest_addr).0.lock();
    let map = guard.get_or_insert_with(AHashMap::new);
    if map.len() >= MAX_PER_SHARD && !map.contains_key(&dest_addr) {
        map.clear();
        map.shrink_to(MAX_PER_SHARD / 4);
    }
    map.insert(dest_addr, entry);
    drop(guard);
    COUNT.fetch_add(1, Ordering::Relaxed);
}

/// Looks up the provenance of `dest_addr`, if DirectStorage wrote it.
pub fn lookup(dest_addr: u64) -> Option<Provenance> {
    shard_for(dest_addr).0.lock().as_ref()?.get(&dest_addr).copied()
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
        let map_len: usize = RECORDS
            .iter()
            .map(|s| s.0.lock().as_ref().map_or(0, |m| m.len()))
            .sum();
        assert!(map_len <= MAX_RECORDS, "map_len={map_len}");
        assert!(lookup(0x8000_0000_0000 + (MAX_RECORDS as u64 + 127) * 16).is_some());
    }

    #[test]
    fn concurrent_sharded_record_and_lookup_is_consistent() {
        std::thread::scope(|s| {
            for t in 0..8u64 {
                s.spawn(move || {
                    for i in 0..128u64 {
                        let addr = 0x9000_0000_0000 + (t << 24) + (i << 12);
                        record(addr, t + 1, i * 4096, 4096, (t % 7) as u8);
                        let got = lookup(addr).expect("recorded");
                        assert_eq!(got.file_id, t + 1);
                        assert_eq!(got.file_offset, i * 4096);
                        assert_eq!(got.dst_size, 4096);
                        assert_eq!(got.bc_fmt, (t % 7) as u8);
                    }
                });
            }
        });
    }
}
