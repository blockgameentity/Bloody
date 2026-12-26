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

const SHARDS: usize = 16;

#[repr(align(64))]
struct Line(AtomicU64);

struct Sharded([Line; SHARDS]);

static NEXT_SHARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static MY_SHARD: usize = NEXT_SHARD.fetch_add(1, Relaxed) % SHARDS;
}

impl Sharded {
    const fn new() -> Self {
        Self([const { Line(AtomicU64::new(0)) }; SHARDS])
    }

    #[inline]
    fn idx() -> usize {
        MY_SHARD.try_with(|m| *m).unwrap_or(0)
    }

    #[inline]
    fn add_at(&self, at: usize, n: u64) {
        self.0[at].0.fetch_add(n, Relaxed);
    }

    #[inline]
    fn add(&self, n: u64) {
        self.add_at(Self::idx(), n);
    }

    fn load(&self) -> u64 {
        self.0.iter().map(|l| l.0.load(Relaxed)).sum()
    }
}

/// `D3D12_BARRIER_GROUP` kinds: global, texture, buffer.
static KINDS: [Sharded; 3] = [const { Sharded::new() }; 3];
static SPLIT_BEGIN: Sharded = Sharded::new();
static SPLIT_END: Sharded = Sharded::new();
static SYNC_ALL_N: Sharded = Sharded::new();
static COMPUTE_ONLY: Sharded = Sharded::new();
static UAV_UAV: Sharded = Sharded::new();
static READ_READ: Sharded = Sharded::new();
static LEGACY: Sharded = Sharded::new();
static LEGACY_BEGIN_ONLY: Sharded = Sharded::new();
static EMITTED_ALL_TO_ALL_MEM: AtomicU64 = AtomicU64::new(0);
static EMITTED_ALL_TO_ALL_SCOPED: AtomicU64 = AtomicU64::new(0);
static EMITTED_ALL_TO_ALL_FOLDED: AtomicU64 = AtomicU64::new(0);
static EMITTED_ALL_TO_ALL_EMPTY_ACCESS: AtomicU64 = AtomicU64::new(0);
static EMITTED_XFER_TO_ALL_ALL_TRANSFER: AtomicU64 = AtomicU64::new(0);
static EMITTED_XFER_TO_ALL_COPY: AtomicU64 = AtomicU64::new(0);
static EMITTED_XFER_TO_ALL_HOST: AtomicU64 = AtomicU64::new(0);
static EMITTED_IMG_ALL_SRC: AtomicU64 = AtomicU64::new(0);
static EMITTED_IMG_ALL_DST: AtomicU64 = AtomicU64::new(0);
static SANITIZE_ALL_SRC: AtomicU64 = AtomicU64::new(0);
static SANITIZE_ALL_DST: AtomicU64 = AtomicU64::new(0);
static GROUP_FAIL_NULL_GROUPS: AtomicU64 = AtomicU64::new(0);
static GROUP_FAIL_UNKNOWN_KIND: AtomicU64 = AtomicU64::new(0);
static GROUP_FAIL_NULL_BARRIERS: AtomicU64 = AtomicU64::new(0);
static R2R_DROPPED_IN_BATCH: AtomicU64 = AtomicU64::new(0);
static R2R_KEPT_ZERO_SYNC: AtomicU64 = AtomicU64::new(0);
static SYNC_NONE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static SYNC_NONE_NARROWED: AtomicU64 = AtomicU64::new(0);
static R2R_KEPT_ALL_STAGE: AtomicU64 = AtomicU64::new(0);
static R2R_KEPT_NO_ACCESS: AtomicU64 = AtomicU64::new(0);
static R2R_KEPT_DS_READ: AtomicU64 = AtomicU64::new(0);
static R2R_KEPT_CROSS_STAGE: AtomicU64 = AtomicU64::new(0);
static INDIRECT_WIDENED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_WIDENED_FOLLOWED_INDIRECT: AtomicU64 = AtomicU64::new(0);
static INDIRECT_WIDENED_FOLLOWED_CLAMP: AtomicU64 = AtomicU64::new(0);
static INDIRECT_WIDENED_FOLLOWED_EITHER: AtomicU64 = AtomicU64::new(0);
static INDIRECT_EXACT_OMITTED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_EXACT_INJECTED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_EXACT_INJECTED_EOS: AtomicU64 = AtomicU64::new(0);

/// Why `group_barriers` fell back to a full memory barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupFail {
    NullGroups,
    UnknownKind,
    NullBarriers,
}

/// Why an enhanced barrier entry classified as read-to-read was not dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum R2rSkip {
    ZeroSync,
    AllStage,
    NoAccess,
    DsRead,
    CrossStage,
}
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
    let at = Sharded::idx();
    if let Some(k) = KINDS.get(kind as usize) {
        k.add_at(at, 1);
    }
    if drains(words[0], words[1]) {
        count(&FULL, (words[0], words[1]));
    }
    let s = shape(words);
    if s.split_begin {
        SPLIT_BEGIN.add_at(at, 1);
    }
    if s.split_end {
        SPLIT_END.add_at(at, 1);
    }
    if s.sync_all {
        SYNC_ALL_N.add_at(at, 1);
    }
    if s.compute_only {
        COMPUTE_ONLY.add_at(at, 1);
    }
    if s.uav_to_uav {
        UAV_UAV.add_at(at, 1);
    }
    if s.read_to_read {
        READ_READ.add_at(at, 1);
    }
}

/// One legacy resource barrier with its flags.
pub fn legacy(flags: u32) {
    const BEGIN_ONLY: u32 = 1;
    let at = Sharded::idx();
    LEGACY.add_at(at, 1);
    if flags & BEGIN_ONLY != 0 {
        LEGACY_BEGIN_ONLY.add_at(at, 1);
    }
}

/// One console pipeline sync (`flags`, `control`).
pub fn sync(flags: u32, control: u32) {
    count(&SYNCS, (flags, control));
}

/// Counts one `sanitize_stage_and_access` fallback to `ALL_COMMANDS` on a compute queue.
pub fn note_sanitize_all(is_src: bool) {
    if is_src {
        SANITIZE_ALL_SRC.fetch_add(1, Relaxed);
    } else {
        SANITIZE_ALL_DST.fetch_add(1, Relaxed);
    }
}

/// Counts one `group_barriers` failure falling back to a full memory barrier.
pub fn note_group_fail(reason: GroupFail) {
    let counter = match reason {
        GroupFail::NullGroups => &GROUP_FAIL_NULL_GROUPS,
        GroupFail::UnknownKind => &GROUP_FAIL_UNKNOWN_KIND,
        GroupFail::NullBarriers => &GROUP_FAIL_NULL_BARRIERS,
    };
    counter.fetch_add(1, Relaxed);
}

/// Counts one droppable read-to-read entry skipped individually in an enhanced barrier batch.
pub fn note_r2r_dropped_in_batch() {
    R2R_DROPPED_IN_BATCH.fetch_add(1, Relaxed);
}

/// Counts `entries` half-open read-to-read entries left out of one batch (`VICTORY_BARRIER_SYNC_NONE`),
/// and the batch when its stage masks got `narrower` by it.
pub fn note_sync_none(entries: u64, narrower: bool) {
    SYNC_NONE_SKIPPED.fetch_add(entries, Relaxed);
    SYNC_NONE_NARROWED.fetch_add(u64::from(narrower), Relaxed);
}

/// Counts one write barrier lacking `INDIRECT_ARGUMENT` (`0x200`) that was widened with `DRAW_INDIRECT`.
pub fn note_indirect_widened() {
    INDIRECT_WIDENED.fetch_add(1, Relaxed);
}

/// Adds follow-up counts for widened barriers seen before the next barrier of the same command buffer.
pub fn note_indirect_widened_followups(indirect: u64, clamp: u64, either: u64) {
    if indirect != 0 {
        INDIRECT_WIDENED_FOLLOWED_INDIRECT.fetch_add(indirect, Relaxed);
    }
    if clamp != 0 {
        INDIRECT_WIDENED_FOLLOWED_CLAMP.fetch_add(clamp, Relaxed);
    }
    if either != 0 {
        INDIRECT_WIDENED_FOLLOWED_EITHER.fetch_add(either, Relaxed);
    }
}

/// Counts one write barrier where `VICTORY_INDIRECT_READ_EXACT=1` left `DRAW_INDIRECT` out.
pub fn note_indirect_exact_omitted() {
    INDIRECT_EXACT_OMITTED.fetch_add(1, Relaxed);
}

/// Counts one consumer `DRAW_INDIRECT` barrier injected by `VICTORY_INDIRECT_READ_EXACT=1`.
pub fn note_indirect_exact_injected(end_of_stream: bool) {
    INDIRECT_EXACT_INJECTED.fetch_add(1, Relaxed);
    if end_of_stream {
        INDIRECT_EXACT_INJECTED_EOS.fetch_add(1, Relaxed);
    }
}

/// Counts why an ask-classified read-to-read entry was kept.
pub fn note_r2r_skip(reason: R2rSkip) {
    let counter = match reason {
        R2rSkip::ZeroSync => &R2R_KEPT_ZERO_SYNC,
        R2rSkip::AllStage => &R2R_KEPT_ALL_STAGE,
        R2rSkip::NoAccess => &R2R_KEPT_NO_ACCESS,
        R2rSkip::DsRead => &R2R_KEPT_DS_READ,
        R2rSkip::CrossStage => &R2R_KEPT_CROSS_STAGE,
    };
    counter.fetch_add(1, Relaxed);
}

/// Records fine-grained provenance for emitted `ALL_COMMANDS` memory/image drains
/// right alongside [`crate::barrier_census::call`].
pub fn note_emitted(
    memory: &[ash::vk::MemoryBarrier2<'_>],
    images: &[ash::vk::ImageMemoryBarrier2<'_>],
    saw_mem: bool,
    saw_scoped_all: bool,
    folded_all: bool,
) {
    use crate::barrier_census::{Class, class};
    use ash::vk::PipelineStageFlags2 as S;

    for m in memory {
        let src_cls = class(m.src_stage_mask);
        let dst_cls = class(m.dst_stage_mask);
        if src_cls == Class::All && dst_cls == Class::All {
            if saw_mem {
                EMITTED_ALL_TO_ALL_MEM.fetch_add(1, Relaxed);
            }
            if saw_scoped_all {
                EMITTED_ALL_TO_ALL_SCOPED.fetch_add(1, Relaxed);
            }
            if folded_all {
                EMITTED_ALL_TO_ALL_FOLDED.fetch_add(1, Relaxed);
            }
            if m.src_access_mask.is_empty() && m.dst_access_mask.is_empty() {
                EMITTED_ALL_TO_ALL_EMPTY_ACCESS.fetch_add(1, Relaxed);
            }
        } else if src_cls == Class::Transfer && dst_cls == Class::All {
            if m.src_stage_mask.contains(S::ALL_TRANSFER) {
                EMITTED_XFER_TO_ALL_ALL_TRANSFER.fetch_add(1, Relaxed);
            } else if m.src_stage_mask.contains(S::COPY) {
                EMITTED_XFER_TO_ALL_COPY.fetch_add(1, Relaxed);
            }
            if m.dst_stage_mask.contains(S::HOST) {
                EMITTED_XFER_TO_ALL_HOST.fetch_add(1, Relaxed);
            }
        }
    }
    for img in images {
        if img.src_stage_mask.contains(S::ALL_COMMANDS) {
            EMITTED_IMG_ALL_SRC.fetch_add(1, Relaxed);
        }
        if img.dst_stage_mask.contains(S::ALL_COMMANDS) {
            EMITTED_IMG_ALL_DST.fetch_add(1, Relaxed);
        }
    }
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
    .map(|(n, c)| (format!("barrier_ask_{n}"), c.load()))
    .collect();
    out.extend([
        ("emitted_all_to_all_mem", &EMITTED_ALL_TO_ALL_MEM),
        ("emitted_all_to_all_scoped", &EMITTED_ALL_TO_ALL_SCOPED),
        ("emitted_all_to_all_folded", &EMITTED_ALL_TO_ALL_FOLDED),
        ("emitted_all_to_all_empty_access", &EMITTED_ALL_TO_ALL_EMPTY_ACCESS),
        ("emitted_xfer_to_all_all_transfer", &EMITTED_XFER_TO_ALL_ALL_TRANSFER),
        ("emitted_xfer_to_all_copy", &EMITTED_XFER_TO_ALL_COPY),
        ("emitted_xfer_to_all_host", &EMITTED_XFER_TO_ALL_HOST),
        ("emitted_img_all_src", &EMITTED_IMG_ALL_SRC),
        ("emitted_img_all_dst", &EMITTED_IMG_ALL_DST),
        ("sanitize_all_src", &SANITIZE_ALL_SRC),
        ("sanitize_all_dst", &SANITIZE_ALL_DST),
        ("group_fail_null_groups", &GROUP_FAIL_NULL_GROUPS),
        ("group_fail_unknown_kind", &GROUP_FAIL_UNKNOWN_KIND),
        ("group_fail_null_barriers", &GROUP_FAIL_NULL_BARRIERS),
        ("r2r_dropped_in_batch", &R2R_DROPPED_IN_BATCH),
        ("sync_none_skipped", &SYNC_NONE_SKIPPED),
        ("sync_none_narrowed", &SYNC_NONE_NARROWED),
        ("r2r_kept_zero_sync", &R2R_KEPT_ZERO_SYNC),
        ("r2r_kept_all_stage", &R2R_KEPT_ALL_STAGE),
        ("r2r_kept_no_access", &R2R_KEPT_NO_ACCESS),
        ("r2r_kept_ds_read", &R2R_KEPT_DS_READ),
        ("r2r_kept_cross_stage", &R2R_KEPT_CROSS_STAGE),
        ("indirect_widened", &INDIRECT_WIDENED),
        ("indirect_widened_followed_indirect", &INDIRECT_WIDENED_FOLLOWED_INDIRECT),
        ("indirect_widened_followed_clamp", &INDIRECT_WIDENED_FOLLOWED_CLAMP),
        ("indirect_widened_followed_either", &INDIRECT_WIDENED_FOLLOWED_EITHER),
        ("indirect_exact_omitted", &INDIRECT_EXACT_OMITTED),
        ("indirect_exact_injected", &INDIRECT_EXACT_INJECTED),
        ("indirect_exact_injected_eos", &INDIRECT_EXACT_INJECTED_EOS),
    ].into_iter().map(|(n, c)| (format!("barrier_ask_{n}"), c.load(Relaxed))));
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

    #[test]
    fn emitted_drains_and_sanitize_fallbacks_are_counted_by_provenance() {
        use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let get = |name: &str| fields().into_iter().find(|f| f.0 == name).map(|f| f.1).unwrap_or(0);
        let base_mem = get("barrier_ask_emitted_all_to_all_mem");
        let base_scoped = get("barrier_ask_emitted_all_to_all_scoped");
        let base_folded = get("barrier_ask_emitted_all_to_all_folded");
        let base_empty = get("barrier_ask_emitted_all_to_all_empty_access");
        let base_xfer_all = get("barrier_ask_emitted_xfer_to_all_all_transfer");
        let base_xfer_copy = get("barrier_ask_emitted_xfer_to_all_copy");
        let base_xfer_host = get("barrier_ask_emitted_xfer_to_all_host");
        let base_img_src = get("barrier_ask_emitted_img_all_src");
        let base_img_dst = get("barrier_ask_emitted_img_all_dst");
        let base_san_src = get("barrier_ask_sanitize_all_src");
        let base_san_dst = get("barrier_ask_sanitize_all_dst");

        let mem = [
            ash::vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .dst_stage_mask(S::ALL_COMMANDS),
            ash::vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER)
                .dst_stage_mask(S::ALL_COMMANDS | S::HOST)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_access_mask(A::MEMORY_READ | A::HOST_READ),
            ash::vk::MemoryBarrier2::default()
                .src_stage_mask(S::COPY)
                .dst_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_access_mask(A::MEMORY_READ),
        ];
        let imgs = [ash::vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .dst_stage_mask(S::ALL_COMMANDS)];
        note_emitted(&mem, &imgs, true, false, true);
        note_sanitize_all(true);
        note_sanitize_all(false);

        assert!(get("barrier_ask_emitted_all_to_all_mem") >= base_mem + 1);
        assert!(get("barrier_ask_emitted_all_to_all_scoped") >= base_scoped);
        assert!(get("barrier_ask_emitted_all_to_all_folded") >= base_folded + 1);
        assert!(get("barrier_ask_emitted_all_to_all_empty_access") >= base_empty + 1);
        assert!(get("barrier_ask_emitted_xfer_to_all_all_transfer") >= base_xfer_all + 1);
        assert!(get("barrier_ask_emitted_xfer_to_all_copy") >= base_xfer_copy + 1);
        assert!(get("barrier_ask_emitted_xfer_to_all_host") >= base_xfer_host + 1);
        assert!(get("barrier_ask_emitted_img_all_src") >= base_img_src + 1);
        assert!(get("barrier_ask_emitted_img_all_dst") >= base_img_dst + 1);
        assert!(get("barrier_ask_sanitize_all_src") >= base_san_src + 1);
        assert!(get("barrier_ask_sanitize_all_dst") >= base_san_dst + 1);
    }
}
