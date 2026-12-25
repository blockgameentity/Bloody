//! VICTORY_TRACE_TABLE_BYTES=N samples buffer descriptors of exactly N bytes
//! on compute root flushes for VICTORY_PLACEMENT_KERNELS. This observes the
//! source table at record time, before any subsequent writes or GPU execution.
use super::{Root, which, with_list};
use std::sync::OnceLock;

struct Filter {
    bytes: u64,
    kernels: Vec<String>,
    trace: bool,
    repair: bool,
    /// `VICTORY_REPAIR_SMALL_BYTES=watched`: any size, any program, only ranges `counters::watches` names, only while armed.
    watched: bool,
}

fn parse(get: impl Fn(&str) -> Option<String>) -> Option<Filter> {
    let repair = get("VICTORY_REPAIR_SMALL_STAMP").as_deref() == Some("1");
    let trace_bytes = get("VICTORY_TRACE_TABLE_BYTES");
    let trace = trace_bytes.is_some();
    let (size, names) = if trace {
        (trace_bytes?, get("VICTORY_PLACEMENT_KERNELS")?)
    } else if repair {
        (
            get("VICTORY_REPAIR_SMALL_BYTES")?,
            get("VICTORY_REPAIR_SMALL_KERNELS")?,
        )
    } else {
        return None;
    };
    let watched = !trace && size == "watched";
    let bytes = if watched { 1024 } else { u64::from(size.parse::<u32>().ok()?) };
    let kernels: Vec<_> = names
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    (bytes != 0 && !kernels.is_empty()).then_some(Filter {
        bytes,
        kernels,
        trace,
        repair,
        watched,
    })
}

#[cfg(test)]
pub(crate) fn parse_for_test(get: impl Fn(&str) -> Option<String>) -> Option<(u64, Vec<String>, bool, bool)> {
    parse(get).map(|f| (f.bytes, f.kernels, f.repair, f.trace))
}

fn config() -> Option<&'static Filter> {
    static FILTER: OnceLock<Option<Filter>> = OnceLock::new();
    FILTER
        .get_or_init(|| parse(|key| crate::phys::vram_shadow::raybin::var(key)))
        .as_ref()
}

pub(crate) fn enabled() -> bool {
    config().is_some()
}

pub(super) fn after_flush(id: usize, published: bool) {
    let Some(filter) = config() else { return };
    let (hash, compiled) = if filter.watched {
        if !crate::phys::vram_shadow::counters::armed() {
            return;
        }
        (String::new(), true)
    } else {
        let Some(found) = crate::indirect_audit::matching_compute(id, &filter.kernels, filter.trace) else { return };
        found
    };
    let w = which(true);
    let Some((roots, mask, offset)) = with_list(id, |lists| {
        lists
            .get(&id)
            .map(|e| (e.roots[w], e.table_mask[w], e.meta.offset(w)))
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
            // A partial stamp cannot pass the size check in replace().
            let size = u64::from(words[3]);
            if !filter.trace && if filter.watched { size == 0 || size > filter.bytes } else { size != filter.bytes } {
                continue;
            }
            let view = crate::descriptor::view_of_record([words[0], words[1], words[2]]);
            let (Some(host), Some(len)) = crate::frame_dump::host_and_full(view) else {
                continue;
            };
            let wanted = if filter.watched { len == size && crate::phys::vram_shadow::counters::watches(host, len) } else { len == filter.bytes };
            if !wanted || host < 0x10000 {
                continue;
            }
            let stamped = u64::from(words[4]) | (u64::from(words[5]) << 32);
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
            if !filter.trace {
                continue;
            }
            let current = crate::resource::device_address_for(host, len);
            let shadow = crate::phys::vram_shadow::serves(host, len);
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
    let Some(filter) = config() else { return };
    let samples = take(&mut PENDING.lock(), slices);
    for s in samples {
        // Avoid the cross-process read syscall on every steady-state bind.
        // A live small shadow must actually have moved since recording.
        if !filter.trace
            && !needs_check(
                s.stamped,
                crate::phys::vram_shadow::small_device(s.host, s.len),
            )
        {
            continue;
        }
        let mut bytes = [0; 24];
        let stamp = crate::host_os::read_own_memory(s.at, &mut bytes)
            .then(|| decode(&bytes, s.record))
            .flatten();
        let current = crate::resource::device_address_for(s.host, s.len);
        let shadow = crate::phys::vram_shadow::serves(s.host, s.len);
        let repaired = filter.repair
            && shadow
            && stamp == Some(s.stamped)
            && current != s.stamped
            && repair(s, current);
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if filter.watched && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 256 {
            continue;
        }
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

fn needs_check(stamp: u64, device: Option<u64>) -> bool {
    device.is_some_and(|address| address != stamp)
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
    fn quiet_repair_requires_explicit_filters_and_an_address_change() {
        let vars = [
            ("VICTORY_REPAIR_SMALL_STAMP", "1"),
            ("VICTORY_REPAIR_SMALL_BYTES", "480"),
            ("VICTORY_REPAIR_SMALL_KERNELS", "ABcd, 1234"),
        ];
        let decode = |mask: usize| {
            parse(|key| {
                vars.iter()
                    .enumerate()
                    .find(|(i, (k, _))| *k == key && (mask & (1 << i)) != 0)
                    .map(|(_, (_, v))| v.to_string())
            })
        };
        for mask in 0..7 {
            assert!(decode(mask).is_none());
        }
        let f = decode(7).unwrap();
        assert!(f.repair && !f.trace);
        assert_eq!(f.bytes, 480);
        assert_eq!(f.kernels, ["abcd", "1234"]);
        assert!(!needs_check(42, None));
        assert!(!needs_check(42, Some(42)));
        assert!(needs_check(42, Some(45)));
    }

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
    if s.stamped == 0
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
