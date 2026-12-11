//! Per-command-list cache for `stamp_table_slots` and global invalidation.
//!
//! A 3D frame binds the same static root descriptor tables thousands of times
//! across draws and dispatches. Without caching, every `Set*RootDescriptorTable`
//! call scans up to 256 slots (12-byte reads + `readable_end` + `dump_table`
//! mutex + per-slot stamping). Caching settled table addresses per command list
//! keyed by a global descriptor-write generation skips redundant scans while
//! immediately invalidating whenever descriptors are created, copied, retired,
//! or potentially overwritten by a copy/barrier on the list.

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;

use super::stamp::Stamp;

/// Monotonic generation bumped on every descriptor creation, copy, or heap
/// retirement. A single atomic increment (~3 ns) invalidates all per-list
/// table-stamp caches without taking any lock.
static TABLE_STAMP_GEN: AtomicU64 = AtomicU64::new(1);

/// Current global descriptor-table generation.
#[inline]
pub(crate) fn generation() -> u64 {
    TABLE_STAMP_GEN.load(Ordering::Acquire)
}

/// Invalidates all per-list stamped-table caches (called when descriptors are
/// created, copied, or a descriptor heap is retired).
#[inline]
pub(crate) fn bump_generation() {
    TABLE_STAMP_GEN.fetch_add(1, Ordering::Release);
}

/// Per-command-list set of root descriptor table addresses already stamped at
/// [`epoch`](Self::epoch).
#[derive(Default)]
pub(crate) struct TableStampCache {
    epoch: u64,
    tables: FxHashSet<u64>,
}

impl TableStampCache {
    /// Returns `true` if `table_host` was already settled at `cur_gen`.
    /// Clears stale entries automatically when `cur_gen` advances.
    #[inline]
    pub(crate) fn contains(&mut self, table_host: u64, cur_gen: u64) -> bool {
        if self.epoch != cur_gen {
            self.tables.clear();
            self.epoch = cur_gen;
            return false;
        }
        self.tables.contains(&table_host)
    }

    /// Records `table_host` as settled at `cur_gen`.
    #[inline]
    pub(crate) fn insert(&mut self, table_host: u64, cur_gen: u64) {
        if self.epoch != cur_gen {
            self.tables.clear();
            self.epoch = cur_gen;
        }
        self.tables.insert(table_host);
    }

    /// Drops cached entries for this list (e.g. after a barrier, sync, or copy
    /// that could have modified descriptors in GPU memory).
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.tables.clear();
    }
}

/// Stamps the resolved 64-bit Vulkan device address of each buffer/CBV view
/// into bytes `+16..+24` of every 32-byte descriptor slot in the table
/// starting at `table_host`, so shaders with `Source::Loaded` descriptors can
/// dereference the underlying buffer directly on the GPU.
///
/// Returns `true` when every stamped slot settled (none returned
/// [`Stamp::Retry`]), meaning `table_host` is safe to cache until descriptors
/// change.
pub(crate) fn stamp_table_slots(table_host: u64) -> bool {
    if table_host < 0x10000 {
        return false;
    }
    let Some(end) = crate::resource::readable_end(table_host) else {
        return false;
    };
    let max_slots = ((end.saturating_sub(table_host)) / 32).min(256);
    if max_slots == 0 {
        return false;
    }
    // Check if slot 0..3 looks like a descriptor table before scanning.
    let is_table = (0..max_slots.min(4))
        .any(|i| crate::descriptor::view(table_host + i * 32).is_some());
    dump_table(table_host, end);
    if !is_table {
        return true;
    }
    let mut settled = true;
    for i in 0..max_slots {
        let slot_addr = table_host + i * 32;
        // SAFETY: `slot_addr..slot_addr + 32 <= end`, checked above.
        let words = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
        if words[0] != 0x4549_5676 {
            if words == [0; 3] {
                continue;
            }
            // Stop at the first non-zero non-descriptor slot so a small table
            // never walks into adjacent floats or guest objects.
            break;
        }
        if super::stamp::stamp_slot_with(slot_addr, Some(words)) == Stamp::Retry {
            settled = false;
        }
    }
    settled
}

/// One line per distinct table (the first 24): its first four slots, which
/// are view records, and what each constant-buffer view holds -- the values
/// a blit pass multiplies by, read when the root argument is set.
fn dump_table(table_host: u64, readable_end: u64) {
    if table_host.saturating_add(128) > readable_end {
        return;
    }
    // How often each table has been published, not just whether it has: a CBV
    // that reads as zeros the first frame may be filled on the next, and one
    // dump per address cannot tell a buffer that is late from one that is
    // never written. The first three publishes of a table and every sixtieth
    // after that are worth a line; the rest are the same fact again.
    static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    let times = {
        let mut seen = SEEN.lock();
        if seen.len() >= 24 && !seen.iter().any(|(at, _)| *at == table_host) {
            return;
        }
        match seen.iter_mut().find(|(at, _)| *at == table_host) {
            Some((_, n)) => {
                *n += 1;
                *n
            }
            None => {
                seen.push((table_host, 1));
                1
            }
        }
    };
    if times > 3 && !times.is_multiple_of(60) {
        return;
    }
    let mut bytes = [0u8; 128];
    // SAFETY: `table_host + 128 <= readable_end` was checked above.
    unsafe { std::ptr::copy_nonoverlapping(table_host as *const u8, bytes.as_mut_ptr(), 128) };
    let words: Vec<String> = bytes
        .chunks_exact(4)
        .map(|w| format!("{:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
        .collect();
    let views: Vec<bool> = (0..4u64)
        .map(|i| crate::descriptor::view(table_host + i * 32).is_some())
        .collect();
    // What each constant-buffer view points at: the values a shader's
    // `s_buffer_load` reads, which is the colour a blit pass writes.
    let constants: Vec<(u64, u64, u64, Vec<String>)> = (0..4u64)
        .filter_map(|i| match crate::descriptor::view(table_host + i * 32) {
            Some(crate::descriptor::View::Constant(buf, size))
                if buf >= 0x10000
                    && crate::resource::readable_end(buf)
                        .is_some_and(|end| buf.saturating_add(64) <= end) =>
            {
                let mut cb = [0u8; 64];
                // SAFETY: `buf + 64 <= readable_end` was checked above.
                unsafe { std::ptr::copy_nonoverlapping(buf as *const u8, cb.as_mut_ptr(), 64) };
                let floats = cb
                    .chunks_exact(4)
                    .map(|w| format!("{}", f32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                    .collect();
                // The address matters as much as the values: a CBV that reads
                // as zeros is either a buffer the title has not filled yet or
                // one whose bytes are not where the shader looks, and only the
                // address tells those apart.
                Some((i, buf, u64::from(size), floats))
            }
            _ => None,
        })
        .collect();
    // What a *vertex* program does with this table, when it is not a table at
    // all: the emitted module reads dword 0 as a buffer descriptor and derives
    // `stride = (dword0 >> 3) & 60` and `count = (dword0 >> 7) & 0x1ffffffc`,
    // then indexes rows at `base + stride * vertexIndex`. Printing those two
    // numbers beside the bytes is what lets a reader compare them with the
    // vertex view this backend bound -- a stride of 28 and a stride of 24 are
    // two different vertex streams, and a frame that draws nothing is what
    // reading the wrong one looks like.
    let first = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let stride = (first >> 3) & 60;
    let count = (first >> 7) & 0x1ff_ffffc;
    tracing::info!(
        table = format_args!("{table_host:#x}"),
        times,
        views = ?views,
        constants = ?constants,
        as_buffer = %format_args!("stride={stride} count={count}"),
        words = ?words,
        "a root table's first four slots"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_stamp_cache_hits_same_gen_and_invalidates_on_bump_or_clear() {
        let _serial = crate::test_serial::lock();
        let mut cache = TableStampCache::default();
        let g0 = generation();
        assert!(!cache.contains(0x5000_0000, g0));
        cache.insert(0x5000_0000, g0);
        assert!(cache.contains(0x5000_0000, g0));
        assert!(!cache.contains(0x5000_0020, g0));

        // Bumping the global generation invalidates the cached table.
        bump_generation();
        let g1 = generation();
        assert!(g1 > g0);
        assert!(!cache.contains(0x5000_0000, g1));
        cache.insert(0x5000_0000, g1);
        assert!(cache.contains(0x5000_0000, g1));

        // Explicit per-list invalidation (barrier/copy) clears it immediately.
        cache.invalidate();
        assert!(!cache.contains(0x5000_0000, g1));
    }

    #[test]
    fn stamp_table_slots_stops_at_non_descriptor_data() {
        let _serial = crate::test_serial::lock();
        // Slot 0: inline constant view; Slot 1: non-descriptor float data;
        // Slot 2: stale VIEW_TAG bytes behind the float data (must not be stamped).
        let mut buf = [[0x55u32; 8]; 4];
        buf[0][0] = 0x4549_5676;
        buf[0][1] = 0x0010_0000;
        buf[0][2] = 0x4001_0000;
        buf[0][7] = super::super::seal_of(buf[0][1], buf[0][2]);
        buf[1][0] = 0xbf80_0000; // -1.0f
        buf[2][0] = 0x4549_5676;
        buf[2][1] = 0x0020_0000;
        buf[2][2] = 0x4001_0000;
        buf[2][7] = super::super::seal_of(buf[2][1], buf[2][2]);
        let sentinel = buf[2][4];
        assert!(stamp_table_slots(buf.as_ptr() as u64));
        assert_eq!(buf[0][4], 0x0010_0000, "slot 0 stamped");
        assert_eq!(buf[2][4], sentinel, "slot 2 past float data untouched");
    }
}
