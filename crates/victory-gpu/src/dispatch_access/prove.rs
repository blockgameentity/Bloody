//! IR-proven memory-access contracts for `VICTORY_BARRIER_DISJOINT_V2=1`.
//!
//! Empirical census of all 2,685 real GTA VI compute shaders in `shaders.rpf.containers`:
//! * Xbox FSSM/XDAT `NativeProgram::used` **never** lists `RootType::ResourceHeap` (0 / 2,685).
//! * 6 / 10 `ro_heap` shaders (claiming zero UAVs in `p.used`) actually execute
//!   `buffer_store_format_xyzw` or `image_store` through `ResourceHeap`!
//! * 100% of `no_heap_wide` (322 / 322) and ~91% of `rw_heap` (365 / 400 sampled) have zero
//!   heap/raw/dynamic writes and write exclusively through fixed constant `Table` slots
//!   (including slots >= 16, up to 255).
//!
//! Therefore V2 **never** trusts `p.used` for heap safety or wide tables. Each program is proven
//! once on a background worker thread (`OnceLock<Proven>`) using `victory_shader::spill::build`
//! + `structure` + `resource::track`, matching the pattern of `dispatch_hint::deep`. Until the
//! worker settles a program's slot, dispatches stay unresolved (conservative barriers kept).

use std::collections::{BTreeSet, VecDeque};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use parking_lot::{Condvar, Mutex};

use victory_shader::gfx10::Fields;
use victory_shader::ir::Exit;
use victory_shader::native::{NativeProgram, RootType};
use victory_shader::resource::{Address, CODE, Role, Site, Source};

/// Descriptor slot stride in bytes (D3D12 / Xbox table slots are 8 dwords = 32 bytes).
const SLOT_BYTES: u32 = 32;

/// Proven memory-access contract for one compute shader program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Proven {
    /// Zero memory writes; every read comes from one of `reads` (`(root_slot, table_slot)`)
    /// or `root_reads` (root CBV/SRV `RootType::Descriptor` slots).
    ReadOnlyExact { reads: Vec<(u32, u32)>, root_reads: Vec<u32> },
    /// Zero memory writes; reads may touch `ResourceHeap`, flat/global loads, or dynamic slots.
    ReadOnlyHeap,
    /// Every write is a fixed `(root_slot, table_slot)` in `writes`; every read is in `reads`
    /// or `root_reads`.
    Exact { reads: Vec<(u32, u32)>, root_reads: Vec<u32>, writes: Vec<(u32, u32)> },
    /// Every write is a fixed `(root_slot, table_slot)` in `writes`; reads may be unknown/heap.
    ExactWritesHeapReads { writes: Vec<(u32, u32)> },
    /// Cannot prove complete write bounds (heap write, raw/flat/GDS write, dynamic write, etc.).
    Unknown,
}

/// One-shot cell holding a program's asynchronous proof result.
#[derive(Debug, Default)]
pub(super) struct ProofSlot(OnceLock<Proven>);

impl ProofSlot {
    #[inline]
    pub(super) fn get(&self) -> Option<&Proven> {
        self.0.get()
    }

    pub(super) fn settle(&self, p: &NativeProgram, v3: bool) {
        let proven = if v3 { prove_program_v3(p) } else { prove_program(p) };
        note_proven(&proven);
        let _ = self.0.set(proven);
    }

    #[cfg(test)]
    pub(super) fn from_proven(proven: Proven) -> Self {
        Self(OnceLock::from(proven))
    }
}

/// Cheap `Copy + Eq` handle to a leaked per-hash [`ProofSlot`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProofRef(pub(super) &'static ProofSlot);

impl ProofRef {
    #[inline]
    pub(super) fn get(self) -> Option<&'static Proven> {
        self.0.get()
    }
}

impl PartialEq for ProofRef {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for ProofRef {}

/// Reason a program proof returned [`Proven::Unknown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fail {
    HeapWrite,
    RawWrite,
    DynamicWrite,
    UntracedWrite,
    OtherLayout,
    Decode,
}

impl Fail {
    const NAMES: [&'static str; 6] = [
        "heap_write",
        "raw_write",
        "dyn_write",
        "untraced_write",
        "other_layout",
        "decode",
    ];
}

static PROVED_RO_EXACT: AtomicU64 = AtomicU64::new(0);
static PROVED_RO_HEAP: AtomicU64 = AtomicU64::new(0);
static PROVED_EXACT: AtomicU64 = AtomicU64::new(0);
static PROVED_EXACT_W_HEAP_R: AtomicU64 = AtomicU64::new(0);
static PROVED_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static PENDING: AtomicU64 = AtomicU64::new(0);
static FAILS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn note_proven(p: &Proven) {
    match p {
        Proven::ReadOnlyExact { .. } => PROVED_RO_EXACT.fetch_add(1, Relaxed),
        Proven::ReadOnlyHeap => PROVED_RO_HEAP.fetch_add(1, Relaxed),
        Proven::Exact { .. } => PROVED_EXACT.fetch_add(1, Relaxed),
        Proven::ExactWritesHeapReads { .. } => PROVED_EXACT_W_HEAP_R.fetch_add(1, Relaxed),
        Proven::Unknown => PROVED_UNKNOWN.fetch_add(1, Relaxed),
    };
}

#[inline]
pub(super) fn note_pending() {
    PENDING.fetch_add(1, Relaxed);
}

fn note_fail(why: Fail) {
    FAILS[why as usize].fetch_add(1, Relaxed);
}

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    if !victory_vulkan::barrier_ranges::disjoint_v2_enabled() {
        return;
    }
    out.push(("dispatch_access.v2.programs_proved_ro_exact".to_owned(), PROVED_RO_EXACT.load(Relaxed)));
    out.push(("dispatch_access.v2.programs_proved_ro_heap".to_owned(), PROVED_RO_HEAP.load(Relaxed)));
    out.push(("dispatch_access.v2.programs_proved_exact".to_owned(), PROVED_EXACT.load(Relaxed)));
    out.push((
        "dispatch_access.v2.programs_proved_exact_writes_heap_reads".to_owned(),
        PROVED_EXACT_W_HEAP_R.load(Relaxed),
    ));
    out.push(("dispatch_access.v2.programs_unknown".to_owned(), PROVED_UNKNOWN.load(Relaxed)));
    out.push(("dispatch_access.v2.programs_pending".to_owned(), PENDING.load(Relaxed)));
    for (name, c) in Fail::NAMES.iter().zip(&FAILS) {
        out.push((format!("dispatch_access.v2.program_fail.{name}"), c.load(Relaxed)));
    }
}

/// Allocates a permanent proof slot for `p` and queues it on the background proof worker.
pub(super) fn enqueue(p: NativeProgram) -> ProofRef {
    let v3 = victory_vulkan::barrier_ranges::disjoint_v3_enabled();
    let slot: &'static ProofSlot = Box::leak(Box::default());
    worker::ask(p, slot, v3);
    ProofRef(slot)
}

/// Proves `p`'s complete memory-access contract from its decoded IR (V2 rules).
pub(super) fn prove_program(p: &NativeProgram) -> Proven {
    match prove_inner(p, false) {
        Ok(proven) => proven,
        Err(why) => {
            note_fail(why);
            Proven::Unknown
        }
    }
}

/// Proves `p`'s complete memory-access contract from its decoded IR (V3 rules):
/// - Pure register/ALU ops (`Valu`/`Sop`/`Sopp`/`Vintrp`, e.g. `v_writelane_b32`, `v_swap_b32`)
///   are never mistaken for memory writes.
/// - `Role::Sampler` descriptors (immediate `Source::Constant` samplers) do not taint reads.
/// - Scalar loads from `CODE` (`s_getpc_b64` immutable constant table) do not taint reads.
/// - `RootType::Descriptor` root CBV/SRV reads are tracked explicitly in `root_reads`.
pub(super) fn prove_program_v3(p: &NativeProgram) -> Proven {
    match prove_inner(p, true) {
        Ok(proven) => proven,
        Err(why) => {
            note_fail(why);
            Proven::Unknown
        }
    }
}

fn is_write_name(name: &str) -> bool {
    name.contains("store")
        || name.contains("atomic")
        || name.contains("cmpswap")
        || name.contains("swap")
        || name.contains("write")
}

fn is_read_name(name: &str) -> bool {
    ["_load", "_sample", "_gather", "_get_", "_bvh"]
        .iter()
        .any(|k| name.contains(k))
        && !name.contains("get_resinfo")
        && !name.contains("get_lod")
}

fn fixed_table_slot(
    source: &Source,
    scalar: &[(Site, Address)],
    p: &NativeProgram,
) -> Result<(u32, u32), RootType> {
    let &Source::Loaded { load, first } = source else {
        return Err(RootType::Other(u32::MAX));
    };
    let Some((_, at)) = scalar.iter().find(|s| s.0 == load) else {
        return Err(RootType::Other(u32::MAX));
    };
    let Some(param) = p.layout.get(at.param) else {
        return Err(RootType::Other(u32::MAX));
    };
    if param.root != RootType::Table {
        return Err(param.root);
    }
    if at.dynamic.is_some() || at.register.is_some() {
        return Err(RootType::Other(u32::MAX - 1));
    }
    let Some(offset) = at.offset.checked_add(u32::from(first) * 4) else {
        return Err(RootType::Other(u32::MAX));
    };
    if !offset.is_multiple_of(SLOT_BYTES) {
        return Err(RootType::Other(u32::MAX - 2));
    }
    Ok((u32::from(param.slot), offset / SLOT_BYTES))
}

fn prove_inner(p: &NativeProgram, v3: bool) -> Result<Proven, Fail> {
    if p.layout.iter().any(|l| {
        !matches!(
            l.root,
            RootType::Constants
                | RootType::Descriptor
                | RootType::Table
                | RootType::ImmediateSampler
                | RootType::SamplerHeap
                | RootType::ResourceHeap
        )
    }) {
        return Err(Fail::OtherLayout);
    }
    let ir = victory_shader::spill::build(p).map_err(|_| Fail::Decode)?;
    if ir.blocks.iter().any(|b| b.exit == Exit::Indirect) {
        return Err(Fail::Decode);
    }
    let lanes = victory_shader::structure::structure(&ir).ok();
    let found = victory_shader::resource::track(&ir, &p.layout, p.stage, lanes.as_ref())
        .map_err(|_| Fail::Decode)?;

    let mut reads = BTreeSet::new();
    let mut root_reads = BTreeSet::new();
    let mut writes = BTreeSet::new();
    let mut reads_unknown = false;

    let record_read_leaf = |leaf: &Source,
                            reads: &mut BTreeSet<(u32, u32)>,
                            root_reads: &mut BTreeSet<u32>,
                            reads_unknown: &mut bool| {
        match fixed_table_slot(leaf, &found.scalar, p) {
            Ok(slot) => {
                reads.insert(slot);
            }
            Err(RootType::ImmediateSampler | RootType::SamplerHeap) => {}
            Err(RootType::Descriptor) if v3 => match leaf {
                Source::Loaded { load, .. } => {
                    if let Some((_, at)) = found.scalar.iter().find(|s| s.0 == *load)
                        && let Some(param) = p.layout.get(at.param)
                        && param.root == RootType::Descriptor
                    {
                        root_reads.insert(u32::from(param.slot));
                    } else {
                        *reads_unknown = true;
                    }
                }
                _ => *reads_unknown = true,
            },
            Err(_) if v3 => {
                if let Source::Built { address, .. } = leaf
                    && address.register.is_none()
                    && let Some(param) = p.layout.get(address.param)
                    && param.root == RootType::Descriptor
                {
                    root_reads.insert(u32::from(param.slot));
                } else {
                    *reads_unknown = true;
                }
            }
            Err(_) => *reads_unknown = true,
        }
    };

    for (b, block) in ir.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let is_w = is_write_name(name);
            let is_r = is_read_name(name);
            match &inst.fields {
                Fields::Ds { gds: false, .. } => {}
                Fields::Ds { gds: true, .. } => return Err(Fail::RawWrite),
                // Pure register/ALU/branch ops never write memory (e.g. `v_writelane_b32`, `v_swap_b32`).
                Fields::Valu(_) | Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Vintrp { .. }
                    if v3 => {}
                Fields::Buffer { .. } | Fields::Image { .. } if is_w => {
                    let mut srcs = found
                        .descriptors
                        .iter()
                        .filter(|d| d.site == (b, i) && (!v3 || d.role == Role::Resource))
                        .map(|d| &d.source)
                        .peekable();
                    if srcs.peek().is_none() {
                        return Err(Fail::UntracedWrite);
                    }
                    for leaf in srcs.flat_map(Source::leaves) {
                        match fixed_table_slot(leaf, &found.scalar, p) {
                            Ok(slot) => {
                                writes.insert(slot);
                            }
                            Err(RootType::ResourceHeap) => return Err(Fail::HeapWrite),
                            Err(RootType::Other(x)) if x == u32::MAX - 1 => {
                                return Err(Fail::DynamicWrite);
                            }
                            Err(_) => return Err(Fail::UntracedWrite),
                        }
                    }
                }
                Fields::Buffer { .. } | Fields::Image { .. } if is_r => {
                    if reads_unknown {
                        continue;
                    }
                    let mut srcs = found
                        .descriptors
                        .iter()
                        .filter(|d| d.site == (b, i) && (!v3 || d.role == Role::Resource))
                        .map(|d| &d.source)
                        .peekable();
                    if srcs.peek().is_none() {
                        reads_unknown = true;
                        continue;
                    }
                    for leaf in srcs.flat_map(Source::leaves) {
                        record_read_leaf(leaf, &mut reads, &mut root_reads, &mut reads_unknown);
                    }
                }
                Fields::Smem { .. } if is_w => return Err(Fail::RawWrite),
                Fields::Smem { .. } if !reads_unknown => {
                    if name.contains("buffer_load") {
                        let mut srcs = found
                            .descriptors
                            .iter()
                            .filter(|d| d.site == (b, i) && (!v3 || d.role == Role::Resource))
                            .map(|d| &d.source)
                            .peekable();
                        if srcs.peek().is_none() {
                            reads_unknown = true;
                        } else {
                            for leaf in srcs.flat_map(Source::leaves) {
                                record_read_leaf(leaf, &mut reads, &mut root_reads, &mut reads_unknown);
                            }
                        }
                    } else if let Some((_, at)) = found.scalar.iter().find(|s| s.0 == (b, i)) {
                        if v3 && at.param == CODE {
                            // Shader's own immutable constant table after `.text` (`s_getpc_b64`).
                        } else {
                            let param = p.layout.get(at.param);
                            let root = param.map(|l| l.root);
                            if v3 && root == Some(RootType::Descriptor) {
                                root_reads.insert(u32::from(param.unwrap().slot));
                            } else if !matches!(
                                root,
                                Some(
                                    RootType::Table
                                        | RootType::Constants
                                        | RootType::ResourceHeap
                                        | RootType::SamplerHeap
                                )
                            ) {
                                reads_unknown = true;
                            }
                        }
                    } else {
                        reads_unknown = true;
                    }
                }
                Fields::Flat { .. } if name.starts_with("scratch_") => {}
                Fields::Flat { .. } if is_w => return Err(Fail::RawWrite),
                Fields::Flat { .. } => reads_unknown = true,
                Fields::Buffer { .. } | Fields::Image { .. } => {}
                _ if is_w => return Err(Fail::RawWrite),
                _ => {}
            }
        }
    }

    let writes: Vec<(u32, u32)> = writes.into_iter().collect();
    let reads: Vec<(u32, u32)> = if reads_unknown { Vec::new() } else { reads.into_iter().collect() };
    let root_reads: Vec<u32> = if reads_unknown { Vec::new() } else { root_reads.into_iter().collect() };
    Ok(match (writes.is_empty(), reads_unknown) {
        (true, false) => Proven::ReadOnlyExact { reads, root_reads },
        (true, true) => Proven::ReadOnlyHeap,
        (false, false) => Proven::Exact { reads, root_reads, writes },
        (false, true) => Proven::ExactWritesHeapReads { writes },
    })
}

/// Single background proof worker thread.
mod worker {
    use super::*;

    type Job = (NativeProgram, &'static ProofSlot, bool);

    struct Queue {
        jobs: VecDeque<Job>,
        started: bool,
    }

    static QUEUE: Mutex<Queue> = Mutex::new(Queue { jobs: VecDeque::new(), started: false });
    static WAKE: Condvar = Condvar::new();
    static STOPPING: AtomicBool = AtomicBool::new(false);

    pub(super) fn ask(p: NativeProgram, slot: &'static ProofSlot, v3: bool) {
        let mut q = QUEUE.lock();
        q.jobs.push_back((p, slot, v3));
        if !q.started && !STOPPING.load(Relaxed) {
            q.started = true;
            let _ = std::thread::Builder::new()
                .name("disjoint-prove".to_owned())
                .spawn(run);
        }
        WAKE.notify_one();
    }

    fn run() {
        loop {
            let job = {
                let mut q = QUEUE.lock();
                while q.jobs.is_empty() {
                    WAKE.wait(&mut q);
                }
                q.jobs.pop_front()
            };
            if let Some((p, slot, v3)) = job {
                slot.settle(&p, v3);
            }
        }
    }
}
