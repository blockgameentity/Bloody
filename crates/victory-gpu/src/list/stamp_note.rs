//! What a stamp tells the indexes: `stamp_index` for heap slots, the coarse `UNINDEXED` note for root-table slots
//! (and transient table slots in the heap, `heap_transient`), and the `VICTORY_STAMP_VERIFY=1` read-back check.

use parking_lot::Mutex;

use super::owned;

/// Checks once per `(slot, addr)` pair that the stamped tag and address
/// survived (`VICTORY_STAMP_VERIFY=1`).
#[inline]
fn verify_stamps() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_verify_stamps(&ON),
    }
}

#[cold]
fn init_verify_stamps(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_VERIFY").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

pub(in crate::list) fn note_stamped(slot_addr: u64, dev_addr: u64, byte_size: u32, target_host: Option<u64>, since: u64) {
    // Heap slots are indexed by title address so `stamp_index` reopens them on
    // retire; root-table slots are never scanned by `heap_roots`, so they only
    // mark `UNINDEXED` and reopen their table directly on a concurrent retire.
    let target = target_host.filter(|&t| t >= 0x10000).unwrap_or(0);
    if crate::list::heap_transient::indexed(slot_addr) {
        crate::list::stamp_index::note_dev(slot_addr, target, dev_addr, byte_size, since);
    } else if target != 0 {
        crate::list::stamp_index::note_unindexed_dev(slot_addr, target, dev_addr, byte_size, since);
    }
    if dev_addr == 0 || !verify_stamps() {
        return;
    }
    use rustc_hash::FxHashSet as HashSet;
    const SHARDS: usize = 64;
    static SAID: [Mutex<Option<HashSet<(u64, u64)>>>; SHARDS] =
        [const { Mutex::new(None) }; SHARDS];
    // Bounded: one entry per (slot, address) ever stamped grew without end (39M
    // stamps a run); a shard that fills starts over, so a pair is looked at again.
    const PER_SHARD: usize = 1 << 14;
    let shard = &SAID[((slot_addr >> 5) as usize) & (SHARDS - 1)];
    static SAID_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("said");
    {
        let mut guard = SAID_LOCK.lock(shard);
        let set = guard.get_or_insert_with(HashSet::default);
        if set.contains(&(slot_addr, dev_addr)) {
            return;
        }
        if set.len() >= PER_SHARD {
            set.clear();
        }
        set.insert((slot_addr, dev_addr));
    }
    // SAFETY: the slot is the 32-byte descriptor slot just written, in title
    // memory.
    let (tag, read) = unsafe {
        ((slot_addr as *const u32).read_unaligned(), ((slot_addr + 16) as *const u64).read_unaligned())
    };
    let tagged = tag == 0x4549_5676;
    // A slot without our seal is the title's (its page allocator reuses freed
    // descriptor pages; a stale record keeps the tag at `+0`): `+16` is its
    // data, not a lost stamp.
    let lost = read != dev_addr && !crate::resource::title_stamp::stands_for(read, dev_addr);
    if (!tagged || lost) && owned(slot_addr) {
        tracing::warn!(
            slot = format_args!("{slot_addr:#x}"),
            tag = format_args!("{tag:#x}"),
            stamped = format_args!("{dev_addr:#x}"),
            read_back = format_args!("{read:#x}"),
            tagged,
            "a descriptor slot's stamped address did not survive"
        );
    }
}
