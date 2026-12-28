//! `VICTORY_BARRIER_DISJOINT_V3=1` fast, higher-coverage dispatch access resolver.
//!
//! Improvements over V2 (runtime switch, default OFF, enables V2 + V3, no warm needed):
//! 1. **Higher exact coverage** via `prove::prove_program_v3`:
//!    - Pure register/ALU ops (`v_writelane_b32`, `v_swap_b32`, etc.) are no longer misclassified
//!      as `Fail::RawWrite` (unlocked 783 / 825 unknown GTA VI compute shaders).
//!    - `Role::Sampler` descriptors (immediate `Source::Constant` samplers) no longer taint reads
//!      (unlocked 899 `IMG_CONST` GTA VI compute shaders).
//!    - `s_load_*` from `CODE` (`s_getpc_b64` immutable constant table) no longer taints reads
//!      (unlocked 145 `SMEM_NONBUF_CODE` GTA VI compute shaders).
//!    - `RootType::Descriptor` root CBV/SRV reads are tracked explicitly in `root_reads`
//!      (unlocked 46+ GTA VI compute shaders).
//! 2. **Lower CPU overhead** on repeat dispatches:
//!    - Per-call `TableMemo` caches `(root, addr, readable_end, count_at)` so each root table
//!      pays `readable_end` + `count_at` **once** per dispatch instead of once per slot.
//!    - Direct-mapped thread-local `SlotMemo` caches live `RecordKind::Entry` descriptor ranges
//!      (including precomputed `texture_layout_size`) keyed by `(idx, gen, entry_frees(idx))`,
//!      bypassing `VIEWS.read()`, `resource()`, and `layout_cache` locks on hits.
//!    - Zero-clone `descriptor::live::slot_res_of_record` skips `View::clone()` and avoids
//!      `texture_memory()` on buffer views; `RecordKind::Constant` takes zero locks.
//!    - Static `EMPTY` `Arc<[Range]>` and a 4-slot thread-local `Arc<[Range]>` reuse ring avoid
//!      heap allocations on repeated dispatches with identical normalized range sets.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock};

use smallvec::SmallVec;
use victory_vulkan::barrier_ranges::Access;
use victory_vulkan::indirect_clamp::precise::Range;

use super::prove::{self, Proven};
use super::v2::tex_range;
use super::{Bail, Prog, SCAN_VIEWS};
use crate::descriptor::live::{SlotRes, slot_res_of_record};
use crate::descriptor::{RecordKind, entry_frees, record_at, record_kind};

static EMPTY: LazyLock<Arc<[Range]>> = LazyLock::new(|| Arc::from(&[][..]));

const SLOT_MEMO_LEN: usize = 256;
const ARC_RING_LEN: usize = 4;

static RESOLVED_V3: crate::sharded::Sharded = crate::sharded::Sharded::new();
static RESOLVED_EXACT_V3: crate::sharded::Sharded = crate::sharded::Sharded::new();
static RESOLVED_READS_UNKNOWN_RW_V3: crate::sharded::Sharded = crate::sharded::Sharded::new();
static RESOLVED_TEX_UAV_V3: crate::sharded::Sharded = crate::sharded::Sharded::new();
static ROOT_READS_RESOLVED: crate::sharded::Sharded = crate::sharded::Sharded::new();
static SLOT_MEMO_HIT: crate::sharded::Sharded = crate::sharded::Sharded::new();
static SLOT_MEMO_MISS: crate::sharded::Sharded = crate::sharded::Sharded::new();
static ARC_REUSED: crate::sharded::Sharded = crate::sharded::Sharded::new();
static ARC_ALLOC: crate::sharded::Sharded = crate::sharded::Sharded::new();
static BAIL_TEX_UNSIZED_V3: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    if !victory_vulkan::barrier_ranges::disjoint_v3_enabled() {
        return;
    }
    out.push(("dispatch_access.v3.resolved".to_owned(), RESOLVED_V3.get()));
    out.push(("dispatch_access.v3.resolved_exact".to_owned(), RESOLVED_EXACT_V3.get()));
    out.push((
        "dispatch_access.v3.resolved_reads_unknown_rw".to_owned(),
        RESOLVED_READS_UNKNOWN_RW_V3.get(),
    ));
    out.push(("dispatch_access.v3.resolved_texture_uav".to_owned(), RESOLVED_TEX_UAV_V3.get()));
    out.push(("dispatch_access.v3.root_reads_resolved".to_owned(), ROOT_READS_RESOLVED.get()));
    out.push(("dispatch_access.v3.slot_memo_hit".to_owned(), SLOT_MEMO_HIT.get()));
    out.push(("dispatch_access.v3.slot_memo_miss".to_owned(), SLOT_MEMO_MISS.get()));
    out.push(("dispatch_access.v3.arc_reused".to_owned(), ARC_REUSED.get()));
    out.push(("dispatch_access.v3.arc_alloc".to_owned(), ARC_ALLOC.get()));
    out.push(("dispatch_access.v3.bail_texture_unsized".to_owned(), BAIL_TEX_UNSIZED_V3.load(Relaxed)));
}

#[derive(Clone, Copy, Default)]
struct CachedEntry {
    valid: bool,
    idx: u32,
    generation: u32,
    frees: u32,
    n: u8,
    ranges: [Range; 2],
    tex_uav: bool,
}

#[derive(Clone, Copy)]
struct TableEntry {
    root: u32,
    addr: u64,
    end: u64,
    /// `u64::MAX` when `count_at(addr)` is `None`.
    known: u64,
}

struct ArcRing {
    slots: [Arc<[Range]>; ARC_RING_LEN],
    cursor: usize,
}

impl ArcRing {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| Arc::clone(&EMPTY)),
            cursor: 0,
        }
    }

    #[inline]
    fn intern(&mut self, slice: &[Range]) -> Arc<[Range]> {
        if slice.is_empty() {
            return Arc::clone(&EMPTY);
        }
        for s in &self.slots {
            if &**s == slice {
                ARC_REUSED.add(1);
                return Arc::clone(s);
            }
        }
        ARC_ALLOC.add(1);
        let arc: Arc<[Range]> = Arc::from(slice);
        self.cursor = (self.cursor + 1) & (ARC_RING_LEN - 1);
        self.slots[self.cursor] = Arc::clone(&arc);
        arc
    }
}

thread_local! {
    static SLOT_MEMO: RefCell<Box<[CachedEntry; SLOT_MEMO_LEN]>> =
        RefCell::new(Box::new([CachedEntry::default(); SLOT_MEMO_LEN]));
    static READS_RING: RefCell<ArcRing> = RefCell::new(ArcRing::new());
    static WRITES_RING: RefCell<ArcRing> = RefCell::new(ArcRing::new());
}

#[inline]
fn intern_reads(v: &mut SmallVec<[Range; 16]>) -> Arc<[Range]> {
    let n = normalize_in_place(v);
    if n == 0 {
        return Arc::clone(&EMPTY);
    }
    READS_RING.with(|r| r.borrow_mut().intern(&v[..n]))
}

#[inline]
fn intern_writes(v: &mut SmallVec<[Range; 16]>) -> Arc<[Range]> {
    let n = normalize_in_place(v);
    if n == 0 {
        return Arc::clone(&EMPTY);
    }
    WRITES_RING.with(|r| r.borrow_mut().intern(&v[..n]))
}

fn normalize_in_place(v: &mut SmallVec<[Range; 16]>) -> usize {
    v.retain(|r| r.1 != 0);
    if v.is_empty() {
        return 0;
    }
    if v.len() == 1 {
        let (s, l) = v[0];
        v[0] = (s, s.saturating_add(l) - s);
        return 1;
    }
    v.sort_unstable();
    let mut write = 0usize;
    for read in 0..v.len() {
        let (s, l) = v[read];
        let e = s.saturating_add(l);
        if write > 0 {
            let last = &mut v[write - 1];
            let last_end = last.0.saturating_add(last.1);
            if s <= last_end {
                last.1 = e.max(last_end) - last.0;
                continue;
            }
        }
        v[write] = (s, e - s);
        write += 1;
    }
    write
}

#[inline]
fn resolve_slot_res_pair(
    pair: [SlotRes; 2],
    out: &mut SmallVec<[Range; 16]>,
    is_write_slot: bool,
) -> Result<(bool, bool, bool, u8, [Range; 2]), Bail> {
    let mut tex_uav = false;
    let mut upg = false;
    let mut cacheable = true;
    let mut n = 0usize;
    let mut cached = [(0u64, 0u64); 2];
    for entry in pair {
        match entry {
            SlotRes::None => {}
            SlotRes::Range { range, tex_uav: tu } => {
                tex_uav |= tu;
                out.push(range);
                cached[n] = range;
                n += 1;
            }
            SlotRes::Texture { addr, desc, tex_uav: tu } => {
                if let Some(range) = tex_range(addr, &desc) {
                    tex_uav |= tu;
                    out.push(range);
                    cached[n] = range;
                    n += 1;
                } else if tu || is_write_slot {
                    BAIL_TEX_UNSIZED_V3.fetch_add(1, Relaxed);
                    return Err(Bail::TextureUav);
                } else {
                    upg = true;
                    cacheable = false;
                }
            }
            SlotRes::Unknown { is_uav } => {
                if is_uav || is_write_slot {
                    return Err(Bail::PlacedBase);
                }
                upg = true;
                cacheable = false;
            }
        }
    }
    Ok((tex_uav, upg, cacheable, n as u8, cached))
}

/// Resolves one descriptor slot at `at` using zero-clone `slot_res_of_record` and TLS `SlotMemo`.
/// Returns `Ok((saw_texture_uav, upgrade_reads_unknown))`.
#[inline]
fn push_view_range_v3(
    at: u64,
    out: &mut SmallVec<[Range; 16]>,
    is_write_slot: bool,
) -> Result<(bool, bool), Bail> {
    let Some(words) = record_at(at) else {
        return Ok((false, false));
    };
    let Some(kind) = record_kind(words) else {
        return Err(Bail::DeadView);
    };
    match kind {
        RecordKind::Constant => {
            let Some(pair) = slot_res_of_record(words) else {
                return Err(Bail::DeadView);
            };
            let (tex_uav, upg, _, _, _) = resolve_slot_res_pair(pair, out, is_write_slot)?;
            Ok((tex_uav, upg))
        }
        RecordKind::Entry => {
            let idx = words[1];
            let generation = words[2];
            let frees = entry_frees(idx);
            let slot_idx = ((idx ^ generation.rotate_left(7)) as usize) & (SLOT_MEMO_LEN - 1);
            let hit = SLOT_MEMO.with(|m| {
                let e = m.borrow()[slot_idx];
                (e.valid && e.idx == idx && e.generation == generation && e.frees == frees).then_some(e)
            });
            if let Some(e) = hit {
                SLOT_MEMO_HIT.add(1);
                for r in &e.ranges[..e.n as usize] {
                    out.push(*r);
                }
                return Ok((e.tex_uav, false));
            }
            SLOT_MEMO_MISS.add(1);
            let Some(pair) = slot_res_of_record(words) else {
                return Err(Bail::DeadView);
            };
            let (tex_uav, upg, cacheable, n, cached) = resolve_slot_res_pair(pair, out, is_write_slot)?;
            if cacheable {
                SLOT_MEMO.with(|m| {
                    m.borrow_mut()[slot_idx] = CachedEntry {
                        valid: true,
                        idx,
                        generation,
                        frees,
                        n,
                        ranges: cached,
                        tex_uav,
                    };
                });
            }
            Ok((tex_uav, upg))
        }
        RecordKind::Placed => {
            let Some(pair) = slot_res_of_record(words) else {
                return Err(Bail::DeadView);
            };
            let (tex_uav, upg, _, _, _) = resolve_slot_res_pair(pair, out, is_write_slot)?;
            Ok((tex_uav, upg))
        }
    }
}

#[inline]
fn lookup_table(
    params: &[(u32, u64)],
    memo: &mut SmallVec<[TableEntry; 8]>,
    root: u32,
) -> Result<Option<TableEntry>, Bail> {
    if let Some(e) = memo.iter().find(|e| e.root == root) {
        return Ok((e.addr >= 0x10000 && e.end != 0).then_some(*e));
    }
    let Some(&(_, addr)) = params.iter().find(|&&(r, _)| r == root) else {
        return Err(Bail::DeadView);
    };
    if addr < 0x10000 {
        memo.push(TableEntry { root, addr, end: 0, known: 0 });
        return Ok(None);
    }
    let end = crate::resource::readable_end(addr).unwrap_or(0);
    let known = if end != 0 {
        crate::list::count_at(addr).unwrap_or(u64::MAX)
    } else {
        0
    };
    let e = TableEntry { root, addr, end, known };
    memo.push(e);
    Ok((end != 0).then_some(e))
}

#[inline]
fn resolve_slot_v3(
    params: &[(u32, u64)],
    memo: &mut SmallVec<[TableEntry; 8]>,
    root: u32,
    slot: u32,
    out: &mut SmallVec<[Range; 16]>,
    is_write: bool,
) -> Result<(bool, bool), Bail> {
    let Some(t) = lookup_table(params, memo, root)? else {
        return Ok((false, false));
    };
    if t.known != u64::MAX && u64::from(slot) >= t.known {
        return Err(Bail::WideTable);
    }
    let Some(at) = u64::from(slot).checked_mul(32).and_then(|o| t.addr.checked_add(o)) else {
        return Err(Bail::WideTable);
    };
    if at.saturating_add(32) > t.end {
        return Ok((false, false));
    }
    push_view_range_v3(at, out, is_write)
}

#[inline]
fn resolve_root_read(params: &[(u32, u64)], root: u32, reads: &mut SmallVec<[Range; 16]>) -> bool {
    let Some(&(_, addr)) = params.iter().find(|&&(r, _)| r == root) else {
        return false;
    };
    if addr < 0x10000 {
        return true;
    }
    let Some((_, _, room)) = crate::resource::device_span(addr) else {
        return false;
    };
    if room == 0 {
        return false;
    }
    reads.push((addr, room));
    ROOT_READS_RESOLVED.add(1);
    true
}

pub(super) fn resolve_proven_v3(
    params: &[(u32, u64)],
    proven: &Proven,
    args: Option<u64>,
) -> Result<Access, Bail> {
    let mut reads: SmallVec<[Range; 16]> = SmallVec::new();
    let mut writes: SmallVec<[Range; 16]> = SmallVec::new();
    let mut memo: SmallVec<[TableEntry; 8]> = SmallVec::new();
    let mut reads_unknown = false;
    let mut saw_tex_uav = false;

    match proven {
        Proven::Unknown => return Err(Bail::Program),
        Proven::ReadOnlyHeap => {
            RESOLVED_V3.add(1);
            return Ok(Access {
                reads: Arc::clone(&EMPTY),
                writes: Arc::clone(&EMPTY),
                reads_unknown: true,
            });
        }
        Proven::ReadOnlyExact { reads: r_slots, root_reads } => {
            for &(root, slot) in r_slots {
                match resolve_slot_v3(params, &mut memo, root, slot, &mut reads, false) {
                    Ok((_, upg)) => reads_unknown |= upg,
                    Err(_) => reads_unknown = true,
                }
                if reads_unknown {
                    break;
                }
            }
            if !reads_unknown {
                for &root in root_reads {
                    if !resolve_root_read(params, root, &mut reads) {
                        reads_unknown = true;
                        break;
                    }
                }
            }
        }
        Proven::Exact { reads: r_slots, root_reads, writes: w_slots } => {
            for &(root, slot) in w_slots {
                let (tex_uav, _) = resolve_slot_v3(params, &mut memo, root, slot, &mut writes, true)?;
                saw_tex_uav |= tex_uav;
            }
            for &(root, slot) in r_slots {
                match resolve_slot_v3(params, &mut memo, root, slot, &mut reads, false) {
                    Ok((_, upg)) => reads_unknown |= upg,
                    Err(_) => reads_unknown = true,
                }
                if reads_unknown {
                    break;
                }
            }
            if !reads_unknown {
                for &root in root_reads {
                    if !resolve_root_read(params, root, &mut reads) {
                        reads_unknown = true;
                        break;
                    }
                }
            }
        }
        Proven::ExactWritesHeapReads { writes: w_slots } => {
            reads_unknown = true;
            for &(root, slot) in w_slots {
                let (tex_uav, _) = resolve_slot_v3(params, &mut memo, root, slot, &mut writes, true)?;
                saw_tex_uav |= tex_uav;
            }
        }
    }

    if !reads_unknown && let Some(a) = args {
        reads.push((a, 12));
    }

    RESOLVED_V3.add(1);
    if saw_tex_uav {
        RESOLVED_TEX_UAV_V3.add(1);
    }
    if reads_unknown {
        if !writes.is_empty() {
            RESOLVED_READS_UNKNOWN_RW_V3.add(1);
        }
        return Ok(Access {
            reads: Arc::clone(&EMPTY),
            writes: intern_writes(&mut writes),
            reads_unknown: true,
        });
    }
    RESOLVED_EXACT_V3.add(1);
    if reads.is_empty() && writes.is_empty() {
        return Ok(Access {
            reads: Arc::clone(&EMPTY),
            writes: Arc::clone(&EMPTY),
            reads_unknown: false,
        });
    }
    Ok(Access {
        reads: intern_reads(&mut reads),
        writes: intern_writes(&mut writes),
        reads_unknown: false,
    })
}

/// Fast V3 table scan for `prog.ok` programs whose background proof has not settled yet.
fn resolve_v1_ok_v3(params: &[(u32, u64)], prog: Prog, args: Option<u64>) -> Result<Access, Bail> {
    if !prog.read_only {
        return super::v2::resolve_v1_ok_with_textures(params, prog, args);
    }
    let mut reads: SmallVec<[Range; 16]> = SmallVec::new();
    let mut reads_unknown = false;
    let mut saw_tex_uav = false;

    for &(_, addr) in params {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let known = crate::list::count_at(addr);
        if known.is_some_and(|n| n > SCAN_VIEWS) {
            return Err(Bail::WideTable);
        }
        let slots = (end.saturating_sub(addr) / 32)
            .min(known.unwrap_or(SCAN_VIEWS))
            .min(SCAN_VIEWS);
        let mut any_view = false;
        for i in 0..slots {
            let at = addr + i * 32;
            let Some(words) = record_at(at) else { continue };
            any_view = true;
            if record_kind(words).is_none() {
                return Err(Bail::DeadView);
            }
            let (tex_uav, upg) = push_view_range_v3(at, &mut reads, false)?;
            saw_tex_uav |= tex_uav;
            reads_unknown |= upg;
        }
        if !any_view && let Some((_, _, room)) = crate::resource::device_span(addr) {
            reads.push((addr, room));
        }
    }

    if !reads_unknown && let Some(a) = args {
        reads.push((a, 12));
    }
    if saw_tex_uav {
        RESOLVED_TEX_UAV_V3.add(1);
    }
    if reads_unknown {
        return Ok(Access {
            reads: Arc::clone(&EMPTY),
            writes: Arc::clone(&EMPTY),
            reads_unknown: true,
        });
    }
    Ok(Access {
        reads: intern_reads(&mut reads),
        writes: Arc::clone(&EMPTY),
        reads_unknown: false,
    })
}

/// Top-level V3 entry point for one dispatch.
pub(super) fn resolve(params: &[(u32, u64)], prog: Prog, args: Option<u64>) -> Result<Access, Bail> {
    if let Some(proof_ref) = prog.proof {
        if let Some(proven) = proof_ref.get() {
            return resolve_proven_v3(params, proven, args);
        }
        if prog.ok {
            return resolve_v1_ok_v3(params, prog, args);
        }
        prove::note_pending();
        return Err(Bail::Program);
    }
    if prog.ok {
        return resolve_v1_ok_v3(params, prog, args);
    }
    Err(Bail::Program)
}

#[cfg(test)]
pub(super) fn clear_memo_for_test() {
    SLOT_MEMO.with(|m| m.borrow_mut().fill(CachedEntry::default()));
}
