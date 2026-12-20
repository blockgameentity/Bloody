//! VICTORY_TRACE_TABLE_BYTES=N samples buffer descriptors of exactly N bytes
//! on compute root flushes for VICTORY_PLACEMENT_KERNELS. This observes the
//! source table at record time, before any subsequent writes or GPU execution.
use super::{Root, which, with_list};
use std::sync::OnceLock;

fn config() -> Option<&'static (u64, Vec<String>)> {
    static FILTER: OnceLock<Option<(u64, Vec<String>)>> = OnceLock::new();
    FILTER
        .get_or_init(|| {
            let bytes = std::env::var("VICTORY_TRACE_TABLE_BYTES")
                .ok()?
                .parse()
                .ok()?;
            let kernels: Vec<_> = std::env::var("VICTORY_PLACEMENT_KERNELS")
                .ok()?
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase)
                .collect();
            (bytes > 0 && !kernels.is_empty()).then_some((bytes, kernels))
        })
        .as_ref()
}

pub(super) fn after_flush(id: usize, published: bool) {
    let Some((bytes, kernels)) = config() else {
        return;
    };
    let Some((hash, _, compiled)) = crate::indirect_audit::current_compute_shader(id) else {
        return;
    };
    if !kernels.iter().any(|k| hash.starts_with(k)) {
        return;
    }
    let w = which(true);
    let Some((roots, mask, offset)) = with_list(id, |lists| {
        lists
            .get(&id)
            .map(|e| (e.roots[w], e.table_mask[w], e.offsets[w]))
    }) else {
        return;
    };
    for (root, value) in roots.iter().enumerate() {
        let Root::Address(base) = *value else {
            continue;
        };
        if mask & (1u64 << root) == 0 || base < 0x10000 {
            continue;
        }
        let Some(max) = crate::list::table_cache::max_slots_at(base) else {
            continue;
        };
        let count = crate::list::count_at(base);
        for slot in 0..max.min(count.unwrap_or(128)).min(256) {
            let at = base + slot * 32;
            // SAFETY: max_slots_at limits the scan to complete readable slots.
            let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
            let view = crate::descriptor::view_of_record([words[0], words[1], words[2]]);
            let (Some(host), Some(len)) = crate::frame_dump::host_and_full(view) else {
                continue;
            };
            if len != *bytes || host < 0x10000 {
                continue;
            }
            let stamped = u64::from(words[4]) | (u64::from(words[5]) << 32);
            let current = crate::resource::device_address_for(host, len);
            let shadow = crate::phys::vram_shadow::serves(host, len);
            if let Some(offset) = offset {
                remember(
                    super::carry::slice_at(offset),
                    Sample {
                        at,
                        host,
                        len,
                        stamped,
                        record: [words[0], words[1], words[2]],
                    },
                );
            }
            tracing::info!(
                "table-stamp|{hash}|frame={}|list={id:#x}|offset={offset:?}|published={published}|compiled={compiled}|root={root}|slot={slot}|count={count:?}|at={at:#x}|host={host:#x}+{len}|size={}|stamp={stamped:#x}|current={current:#x}|shadow={shadow}|match={}",
                crate::frame::current(),
                words[3],
                stamped == current
            );
        }
    }
}

type Slice = (u32, u64);
#[derive(Clone, Copy)]
struct Sample {
    at: u64,
    host: u64,
    len: u64,
    stamped: u64,
    record: [u32; 3],
}

type Samples = rustc_hash::FxHashMap<Slice, Vec<Sample>>;
static PENDING: std::sync::LazyLock<parking_lot::Mutex<Samples>> =
    std::sync::LazyLock::new(Default::default);

fn remember(key: Slice, sample: Sample) {
    let mut pending = PENDING.lock();
    // Discarded lists need never reach issue. Keep diagnostics bounded.
    if pending.len() >= 8192 {
        pending.clear();
    }
    let slots = pending.entry(key).or_default();
    if slots.len() < 64 && !slots.iter().any(|s| s.at == sample.at) {
        slots.push(sample);
    }
}

fn take(pending: &mut Samples, slices: &[Slice]) -> Vec<Sample> {
    slices
        .iter()
        .filter_map(|s| pending.remove(s))
        .flatten()
        .collect()
}

// Before taking the submit lock, after the lane's slot wait. A title table can
// have disappeared or changed identity while its list was waiting to issue.
pub(crate) fn before_submit(slices: &[Slice]) {
    if config().is_none() {
        return;
    }
    let samples = take(&mut PENDING.lock(), slices);
    for s in samples {
        let mut bytes = [0; 24];
        let stamp = crate::host_os::read_own_memory(s.at, &mut bytes)
            .then(|| decode(&bytes, s.record))
            .flatten();
        let current = crate::resource::device_address_for(s.host, s.len);
        let shadow = crate::phys::vram_shadow::serves(s.host, s.len);
        let repaired =
            shadow && stamp == Some(s.stamped) && current != s.stamped && repair(s, current);
        tracing::info!(
            "table-issue|at={:#x}|host={:#x}+{}|recorded={:#x}|stamp={stamp:x?}|repaired={repaired}|current={current:#x}|shadow={shadow}|match={}",
            s.at,
            s.host,
            s.len,
            s.stamped,
            stamp == Some(current)
        );
    }
}

fn decode(bytes: &[u8; 24], record: [u32; 3]) -> Option<u64> {
    for (chunk, expected) in bytes[..12].chunks_exact(4).zip(record) {
        if chunk != expected.to_ne_bytes() {
            return None;
        }
    }
    Some(u64::from_ne_bytes(bytes[16..].try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_reused_slot_and_keeps_high_address_bits() {
        let mut bytes = [0; 24];
        bytes[16..].copy_from_slice(&0x1234_5678_9abc_def0u64.to_ne_bytes());
        assert_eq!(decode(&bytes, [0; 3]), Some(0x1234_5678_9abc_def0));
        assert_eq!(decode(&bytes, [0, 0, 1]), None);
    }

    #[test]
    fn issue_matches_lap_and_consumes_only_once() {
        let mut pending = Samples::default();
        pending.insert(
            (7, 3),
            vec![Sample {
                at: 1,
                host: 2,
                len: 4,
                stamped: 3,
                record: [0; 3],
            }],
        );
        assert!(take(&mut pending, &[(7, 4)]).is_empty());
        assert_eq!(take(&mut pending, &[(7, 3), (7, 3)]).len(), 1);
    }
}

/// Experimental. A promotion between recording and issue can leave a complete
/// list pointing at the old import. Never patch a demotion or a partial view.
fn repair(s: Sample, current: u64) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_REPAIR_SMALL_STAMP").is_some_and(|v| v == "1"))
        || s.stamped == 0
        || current == 0
        || current == s.host
        || !s.at.is_multiple_of(8)
        || crate::list::table_mirror::active()
        || crate::phys::vram_shadow::small_device(s.host, s.len) != Some(current)
    {
        return false;
    }
    let Some(_pin) = crate::resource::device_address_pinned(s.at, 32) else {
        return false;
    };
    // SAFETY: the issued table must remain mapped through execution. The
    // slot is aligned, covered by the import, and was reread at issue.
    let slot = unsafe { &*(s.at as *const [std::sync::atomic::AtomicU64; 4]) };
    replace(slot, s, current)
}

fn replace(slot: &[std::sync::atomic::AtomicU64; 4], s: Sample, current: u64) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let [tag, index, generation] = s.record;
    let pair = |lo, hi| u64::from(lo) | (u64::from(hi) << 32);
    let Ok(size) = u32::try_from(s.len) else {
        return false;
    };
    if slot[0].load(Acquire) != pair(tag, index)
        || slot[1].load(Acquire) != pair(generation, size)
        || (slot[3].load(Acquire) >> 32) as u32 != crate::list::stamp::seal_of(index, generation)
    {
        return false;
    }
    slot[2]
        .compare_exchange(s.stamped, current, AcqRel, Acquire)
        .is_ok()
}

#[test]
fn repair_requires_the_original_record_full_size_seal_and_address() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let s = Sample {
        at: 0,
        host: 0,
        len: 480,
        stamped: 123,
        record: [1, 2, 3],
    };
    let slot = [
        1 | (2 << 32),
        3 | (480 << 32),
        123,
        u64::from(crate::list::stamp::seal_of(2, 3)) << 32,
    ]
    .map(AtomicU64::new);
    for (i, bit) in [(0, 1), (1, 1), (1, 1 << 32), (2, 1), (3, 1 << 32)] {
        slot[i].fetch_xor(bit, Relaxed);
        assert!(!replace(&slot, s, 456));
        slot[i].fetch_xor(bit, Relaxed);
    }
    assert!(replace(&slot, s, 456));
    assert_eq!(slot[2].load(Relaxed), 456);
    assert!(!replace(&slot, s, 789));
}
