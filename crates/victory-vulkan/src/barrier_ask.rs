//! What the title's own barrier calls ask for, counted (`barrier_ask_*` in `gpu-stats-*.json`),
//! to set beside what [`crate::barrier_census`] says the recorder emits. Pure counters.
//!
//! The words are `D3D12_BARRIER_SYNC` / `D3D12_BARRIER_ACCESS` bits, as the title passes them.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

const SYNC_ALL: u32 = 0x1;
const SYNC_COMPUTE: u32 = 0x80;
const SYNC_INDIRECT: u32 = 0x800;
const SYNC_SPLIT: u32 = 0x8000_0000;
const ACCESS_UAV: u32 = 0x10;
/// Accesses that write: render target, UAV, depth write, stream output, copy and resolve
/// destination, acceleration structure write. `0` (common) is taken as a possible write.
const ACCESS_WRITES: u32 = 0x8 | ACCESS_UAV | 0x20 | 0x100 | 0x400 | 0x1000 | 0x10000;
const NO_ACCESS: u32 = 0x8000_0000;

/// The shape of one enhanced barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// `SyncAfter == SPLIT`: the first half of a split barrier.
    pub split_begin: bool,
    /// `SyncBefore == SPLIT`: the second half.
    pub split_end: bool,
    /// Either side is `SYNC_ALL`.
    pub sync_all: bool,
    /// Both sides only compute shading and indirect fetch.
    pub compute_only: bool,
    /// Unordered access on both sides (a UAV barrier).
    pub uav_to_uav: bool,
    /// Neither side writes: only an execution dependency.
    pub read_to_read: bool,
}

/// Classifies `[sync before, sync after, access before, access after]`.
pub fn shape([sync_before, sync_after, before, after]: [u32; 4]) -> Shape {
    let compute = |s: u32| s != 0 && s & !(SYNC_COMPUTE | SYNC_INDIRECT) == 0;
    let reads = |a: u32| a == NO_ACCESS || (a != 0 && a & ACCESS_WRITES == 0);
    Shape {
        split_begin: sync_after == SYNC_SPLIT,
        split_end: sync_before == SYNC_SPLIT,
        sync_all: (sync_before | sync_after) & SYNC_ALL != 0,
        compute_only: compute(sync_before) && compute(sync_after),
        uav_to_uav: before == ACCESS_UAV && after == ACCESS_UAV,
        read_to_read: reads(before) && reads(after),
    }
}

/// `D3D12_BARRIER_GROUP` kinds: global, texture, buffer.
static KINDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SPLIT_BEGIN: AtomicU64 = AtomicU64::new(0);
static SPLIT_END: AtomicU64 = AtomicU64::new(0);
static SYNC_ALL_N: AtomicU64 = AtomicU64::new(0);
static COMPUTE_ONLY: AtomicU64 = AtomicU64::new(0);
static UAV_UAV: AtomicU64 = AtomicU64::new(0);
static READ_READ: AtomicU64 = AtomicU64::new(0);
static LEGACY: AtomicU64 = AtomicU64::new(0);
static LEGACY_BEGIN_ONLY: AtomicU64 = AtomicU64::new(0);
/// Pipeline syncs by `(flags, control)`, with the count.
static SYNCS: Mutex<Vec<((u32, u32), u64)>> = Mutex::new(Vec::new());
const MAX_SYNC_KINDS: usize = 32;
/// Enhanced-barrier `(sync before, sync after)` words of which a side translates to
/// `ALL_COMMANDS` (`SYNC_ALL`, ray-tracing, split or unknown bits), with the count: the words
/// behind the recorder's title-made full drains.
static FULL: Mutex<Vec<((u32, u32), u64)>> = Mutex::new(Vec::new());

/// Whether the recorder translates either side of these words to `ALL_COMMANDS`.
fn drains(sync_before: u32, sync_after: u32) -> bool {
    [sync_before, sync_after]
        .into_iter()
        .any(|s| crate::command::d3d12_sync_to_stage(s).contains(ash::vk::PipelineStageFlags2::ALL_COMMANDS))
}

fn count(table: &Mutex<Vec<((u32, u32), u64)>>, key: (u32, u32)) {
    let mut kinds = table.lock();
    if let Some(k) = kinds.iter_mut().find(|k| k.0 == key) {
        k.1 += 1;
    } else if kinds.len() < MAX_SYNC_KINDS {
        kinds.push((key, 1));
    }
}

/// One enhanced barrier of group kind `kind`.
pub fn enhanced(kind: u32, words: [u32; 4]) {
    if let Some(k) = KINDS.get(kind as usize) {
        k.fetch_add(1, Relaxed);
    }
    if drains(words[0], words[1]) {
        count(&FULL, (words[0], words[1]));
    }
    let s = shape(words);
    for (yes, counter) in [
        (s.split_begin, &SPLIT_BEGIN),
        (s.split_end, &SPLIT_END),
        (s.sync_all, &SYNC_ALL_N),
        (s.compute_only, &COMPUTE_ONLY),
        (s.uav_to_uav, &UAV_UAV),
        (s.read_to_read, &READ_READ),
    ] {
        if yes {
            counter.fetch_add(1, Relaxed);
        }
    }
}

/// One legacy resource barrier with its flags.
pub fn legacy(flags: u32) {
    const BEGIN_ONLY: u32 = 1;
    LEGACY.fetch_add(1, Relaxed);
    if flags & BEGIN_ONLY != 0 {
        LEGACY_BEGIN_ONLY.fetch_add(1, Relaxed);
    }
}

/// One console pipeline sync (`flags`, `control`).
pub fn sync(flags: u32, control: u32) {
    count(&SYNCS, (flags, control));
}

/// The counters as fields of the stats file.
pub fn fields() -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = [
        ("global", &KINDS[0]),
        ("texture", &KINDS[1]),
        ("buffer", &KINDS[2]),
        ("split_begin", &SPLIT_BEGIN),
        ("split_end", &SPLIT_END),
        ("sync_all", &SYNC_ALL_N),
        ("compute_only", &COMPUTE_ONLY),
        ("uav_to_uav", &UAV_UAV),
        ("read_to_read", &READ_READ),
        ("legacy", &LEGACY),
        ("legacy_begin_only", &LEGACY_BEGIN_ONLY),
    ]
    .into_iter()
    .map(|(n, c)| (format!("barrier_ask_{n}"), c.load(Relaxed)))
    .collect();
    out.extend(SYNCS.lock().iter().map(|((f, c), n)| (format!("barrier_ask_sync_flags{f:x}_control{c:x}"), *n)));
    out.extend(FULL.lock().iter().map(|((b, a), n)| (format!("barrier_ask_full_before{b:x}_after{a:x}"), *n)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_uav_barrier_a_split_half_and_a_read_transition_are_told_apart() {
        let uav = shape([0x80, 0x80, 0x10, 0x10]);
        assert!(uav.uav_to_uav && uav.compute_only && !uav.read_to_read && !uav.sync_all);
        assert!(shape([0x80, SYNC_SPLIT, 0x10, 0x80]).split_begin);
        assert!(shape([SYNC_SPLIT, 0x10, 0x10, 0x80]).split_end);
        let reads = shape([0x80, 0x800, 0x80, 0x200]);
        assert!(reads.read_to_read && reads.compute_only && !reads.uav_to_uav);
        assert!(!shape([0x80, 0x80, 0, 0x80]).read_to_read, "common may have been written");
        let all = shape([SYNC_ALL, SYNC_ALL, 0x10, 0x10]);
        assert!(all.sync_all && !all.compute_only);
    }

    #[test]
    fn only_words_translated_to_all_commands_are_kept_as_full_drains() {
        for (before, after) in [(SYNC_ALL, 0x80), (0x80, SYNC_ALL), (0x200, 0x80_0000), (SYNC_SPLIT, 0x80), (0x10_0000, 0x80)] {
            assert!(drains(before, after), "{before:x} {after:x}");
        }
        for (before, after) in [(0, 0), (0x80, 0x800), (0x1000, 0x20), (0x200, 0x8000)] {
            assert!(!drains(before, after), "{before:x} {after:x}");
        }
        enhanced(1, [0x200, 0x80_0000, 0x400, 0x10]);
        let n = fields().into_iter().find(|f| f.0 == "barrier_ask_full_before200_after800000").map(|f| f.1);
        assert_eq!(n, Some(1));
    }

    #[test]
    fn syncs_are_counted_by_their_words() {
        sync(0xab, 0xcd);
        sync(0xab, 0xcd);
        let n = fields().into_iter().find(|f| f.0 == "barrier_ask_sync_flagsab_controlcd").map(|f| f.1);
        assert_eq!(n, Some(2));
    }
}
