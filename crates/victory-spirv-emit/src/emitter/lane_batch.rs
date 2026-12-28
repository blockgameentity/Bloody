//! Wave64 exact barrier batching (`VICTORY_LANE_BATCH`, default on, `=0` off; keyed).
//!
//! Eliminates and merges redundant workgroup barriers inside basic blocks that use the banked
//! exact exchange array (`lane_exact.rs`, `OpControlBarrier %2 %2 %264`):
//!
//! 1. **Duplicate ballot CSE**: two exchanges in the same basic block publishing
//!    `OpCompositeExtract (OpGroupNonUniformBallot %v4uint %3 %cond) 0` for the same SSA `%cond`
//!    and reading `LocalInvocationIndex ^ 32` share the first exchange's barrier and loaded word.
//! 2. **Reduction broadcast folding**: an exchange publishing a subgroup-uniform value `sub` and
//!    reading `base + 32` (`high_sub`), immediately followed in the same block by an exchange
//!    publishing `combined(high_sub, sub)` and reading `base` (lane 0), reads `low_sub` from
//!    `base` during the first barrier and recomputes `combined(high_sub, low_sub)` in every lane.
//!    Bit-for-bit identical in every lane (including `-0.0`, `NaN`, and non-commutative ops).
//! 3. **Independent exchange batching**: up to 32 independent exchanges in the same basic block
//!    (partner-half subgroup-uniform, dual-half subgroup-uniform from rule 2, or wave-uniform-lane
//!    `v_readlane` reads) share one packed `publish_exact` store and one `OpControlBarrier`.
//!
//! After any elimination/merge in a block, the block's `xphase` bank-parity chain is re-threaded so
//! every surviving barrier advances `xphase` by exactly 1.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

const OP_CAPABILITY: u32 = 17;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_BITCAST: u32 = 124;
const OP_IADD: u32 = 128;
const OP_ISUB: u32 = 130;
const OP_IMUL: u32 = 132;
const OP_SELECT: u32 = 169;
const OP_IEQUAL: u32 = 170;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_EXT_INST: u32 = 12;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_MEMORY_BARRIER: u32 = 225;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_GROUP_BALLOT: u32 = 339;
const OP_GROUP_SHUFFLE: u32 = 345;
const OP_GROUP_SHUFFLE_XOR: u32 = 346;
const OP_GROUP_IADD: u32 = 349;
const OP_GROUP_FADD: u32 = 350;
const OP_GROUP_SMIN: u32 = 353;
const OP_GROUP_UMIN: u32 = 354;
const OP_GROUP_FMIN: u32 = 355;
const OP_GROUP_SMAX: u32 = 356;
const OP_GROUP_UMAX: u32 = 357;
const OP_GROUP_FMAX: u32 = 358;
const OP_GROUP_AND: u32 = 359;
const OP_GROUP_OR: u32 = 360;
const OP_GROUP_XOR: u32 = 361;
const OP_DECORATE: u32 = 71;
const OP_BUILTIN: u32 = 11;
const OP_COPY_OBJECT: u32 = 83;
const OP_IMAGE_WRITE: u32 = 99;
const OP_ATOMIC_EXCHANGE: u32 = 229;
const OP_ATOMIC_END: u32 = 242;

const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const BARRIER_SEM_ACQREL_WG: u32 = 0x108;

/// Summary counts from [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) barriers_before: usize,
    pub(crate) barriers_after: usize,
    pub(crate) dup_ballots: usize,
    pub(crate) folded_bcasts: usize,
    pub(crate) batched_merges: usize,
}

/// Whether `VICTORY_LANE_BATCH` is on (the default; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_LANE_BATCH")
}

/// Applies `lane_batch` in place to `spirv` unless `VICTORY_LANE_BATCH=0`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some((out, stats)) = run(spirv) {
        tracing::debug!(
            barriers_before = stats.barriers_before,
            barriers_after = stats.barriers_after,
            dup_ballots = stats.dup_ballots,
            folded_bcasts = stats.folded_bcasts,
            batched_merges = stats.batched_merges,
            "lane_batch finished"
        );
        *spirv = out;
    }
}

#[derive(Clone, Debug)]
struct Inst {
    op: u32,
    ops: Vec<u32>,
}

impl Inst {
    fn def(&self) -> Option<u32> {
        match defined_id_index(self.op as u16) {
            Some(Some(di)) => self.ops.get(di).copied(),
            _ => None,
        }
    }

    fn push_words(&self, out: &mut Vec<u32>) {
        let wc = (self.ops.len() + 1) as u32;
        out.push((wc << 16) | self.op);
        out.extend_from_slice(&self.ops);
    }
}

fn parse_module(bytes: &[u8]) -> Option<([u32; 5], Vec<Inst>)> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words[0] != victory_spirv::MAGIC {
        return None;
    }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if wc == 0 || at + wc > words.len() {
            return None;
        }
        insts.push(Inst { op, ops: words[at + 1..at + wc].to_vec() });
        at += wc;
    }
    Some((header, insts))
}

fn encode_module(mut header: [u32; 5], insts: &[Inst], bound: u32) -> Vec<u8> {
    header[3] = bound;
    let mut words = Vec::with_capacity(insts.len() * 4 + 5);
    words.extend_from_slice(&header);
    for inst in insts {
        inst.push_words(&mut words);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

struct ModuleCtx {
    bound: u32,
    u32_ty: u32,
    bool_ty: u32,
    ptr_wg_u32: u32,
    u32_consts: HashMap<u32, u32>,
    new_consts: Vec<Inst>,
    const_val: HashMap<u32, u32>,
    local_idx_var: u32,
    sub_local_id_var: u32,
    glsl_ext_id: u32,
    wg_array: u32,
    wave_bank_size: u32,
    has_shuffle_cap: bool,
    need_shuffle_cap: bool,
    fn_vars: HashSet<u32>,
    input_vars: HashSet<u32>,
    all_consts: HashSet<u32>,
}

impl ModuleCtx {
    fn next_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.next_id();
        self.new_consts.push(Inst { op: OP_CONSTANT, ops: vec![self.u32_ty, id, val] });
        self.u32_consts.insert(val, id);
        self.const_val.insert(id, val);
        id
    }

    fn is_const(&self, id: u32, val: u32) -> bool {
        self.const_val.get(&id) == Some(&val)
    }

    fn emit(&mut self, op: u32, ty: u32, args: &[u32]) -> (u32, Inst) {
        let id = self.next_id();
        let mut ops = Vec::with_capacity(args.len() + 2);
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(args);
        (id, Inst { op, ops })
    }
}

/// Identifies the workgroup exchange array (2-bank `uint[2 * size]`, where `size` is a multiple of 64)
/// and metadata needed for exact transformations. Returns `None` if the module does not use the
/// banked exact exchange pattern.
fn detect_context(header: &[u32; 5], insts: &[Inst]) -> Option<ModuleCtx> {
    let mut u32_ty = 0;
    let mut bool_ty = 0;
    let mut const_val: HashMap<u32, u32> = HashMap::default();
    let mut u32_consts: HashMap<u32, u32> = HashMap::default();
    let mut ptr_ty_info: HashMap<u32, (u32, u32)> = HashMap::default(); // id -> (sc, pointee)
    let mut arr_info: HashMap<u32, (u32, u32)> = HashMap::default(); // id -> (elem_ty, len_id)
    let mut local_idx_var = 0;
    let mut sub_local_id_var = 0;
    let mut glsl_ext_id = 0;
    let mut has_shuffle_cap = false;
    let mut wg_vars: Vec<(u32, u32)> = Vec::new(); // (var_id, ptr_ty)
    let mut fn_vars: HashSet<u32> = HashSet::default();
    let mut input_vars: HashSet<u32> = HashSet::default();
    let mut all_consts: HashSet<u32> = HashSet::default();

    for i in insts {
        match i.op {
            11 if i.ops.len() >= 2
                && victory_spirv::parse::read_string(&i.ops[1..]).as_deref() == Some("GLSL.std.450") =>
            {
                glsl_ext_id = i.ops[0];
            }
            OP_CAPABILITY if i.ops.first() == Some(&CAP_GROUP_NON_UNIFORM_SHUFFLE) => {
                has_shuffle_cap = true;
            }
            OP_TYPE_BOOL if i.ops.len() == 1 => bool_ty = i.ops[0],
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 && i.ops[2] == 0 => {
                u32_ty = i.ops[0];
            }
            OP_TYPE_ARRAY if i.ops.len() == 3 => {
                arr_info.insert(i.ops[0], (i.ops[1], i.ops[2]));
            }
            OP_TYPE_POINTER if i.ops.len() == 3 => {
                ptr_ty_info.insert(i.ops[0], (i.ops[1], i.ops[2]));
            }
            41 | 42 if i.ops.len() == 2 => {
                all_consts.insert(i.ops[1]);
            }
            OP_CONSTANT if i.ops.len() == 3 => {
                all_consts.insert(i.ops[1]);
                if i.ops[0] == u32_ty {
                    u32_consts.entry(i.ops[2]).or_insert(i.ops[1]);
                    const_val.insert(i.ops[1], i.ops[2]);
                }
            }
            OP_DECORATE if i.ops.len() >= 3 && i.ops[1] == OP_BUILTIN && i.ops[2] == BUILTIN_LOCAL_INVOCATION_INDEX => {
                local_idx_var = i.ops[0];
            }
            OP_DECORATE if i.ops.len() >= 3 && i.ops[1] == OP_BUILTIN && i.ops[2] == 41 => {
                sub_local_id_var = i.ops[0];
            }
            OP_VARIABLE if i.ops.len() >= 3 && i.ops[2] == SC_INPUT => {
                input_vars.insert(i.ops[1]);
            }
            OP_VARIABLE if i.ops.len() >= 3 && i.ops[2] == SC_WORKGROUP => {
                wg_vars.push((i.ops[1], i.ops[0]));
            }
            OP_VARIABLE if i.ops.len() >= 3 && i.ops[2] == SC_FUNCTION => {
                fn_vars.insert(i.ops[1]);
            }
            _ => {}
        }
    }
    if u32_ty == 0 || bool_ty == 0 || local_idx_var == 0 {
        return None;
    }
    // Find a `_ptr_Workgroup_uint` pointer type.
    let ptr_wg_u32 = ptr_ty_info
        .iter()
        .find(|&(_, &(sc, pt))| sc == SC_WORKGROUP && pt == u32_ty)
        .map(|(&id, _)| id)?;

    // Count which workgroup uint arrays are actually touched by the banked barrier pattern.
    let mut defs: HashMap<u32, usize> = HashMap::default();
    for (k, i) in insts.iter().enumerate() {
        if let Some(id) = i.def() {
            defs.insert(id, k);
        }
    }
    let mut candidate: Option<(u32, u32)> = None;
    for &(var_id, ptr_ty) in &wg_vars {
        let Some(&(_, arr_ty)) = ptr_ty_info.get(&ptr_ty) else { continue };
        let Some(&(elem, len_id)) = arr_info.get(&arr_ty) else { continue };
        if elem != u32_ty {
            continue;
        }
        let Some(&words) = const_val.get(&len_id) else { continue };
        if words < 128 || words % 128 != 0 {
            continue;
        }
        let half = words / 2;
        // Verify this array is used right before a workgroup AcqRel barrier with `bank = (n & 1) * half`.
        let matched = insts.iter().enumerate().any(|(k, i)| {
            if i.op != OP_STORE || i.ops.len() < 2 {
                return false;
            }
            let Some(&ac_k) = defs.get(&i.ops[0]) else { return false };
            let ac = &insts[ac_k];
            if ac.op != OP_ACCESS_CHAIN || ac.ops.len() != 4 || ac.ops[2] != var_id {
                return false;
            }
            let Some(&slot_k) = defs.get(&ac.ops[3]) else { return false };
            let slot = &insts[slot_k];
            if slot.op != OP_IADD || slot.ops.len() != 4 {
                return false;
            }
            let Some(&bank_k) = defs.get(&slot.ops[2]) else { return false };
            let bank = &insts[bank_k];
            let is_mul = bank.op == OP_IMUL
                && bank.ops.len() == 4
                && const_val.get(&bank.ops[3]) == Some(&half);
            let is_shl = super::wave_barrier_opt::enabled()
                && bank.op == OP_SHIFT_LEFT_LOGICAL
                && bank.ops.len() == 4
                && half.is_power_of_two()
                && const_val.get(&bank.ops[3]) == Some(&half.trailing_zeros());
            if !is_mul && !is_shl {
                return false;
            }
            insts[k + 1..insts.len().min(k + 8)].iter().any(|b| {
                b.op == OP_CONTROL_BARRIER
                    && b.ops.len() == 3
                    && const_val.get(&b.ops[0]) == Some(&2)
                    && const_val.get(&b.ops[1]) == Some(&2)
                    && const_val.get(&b.ops[2]) == Some(&BARRIER_SEM_ACQREL_WG)
            })
        });
        if matched {
            if candidate.is_some() {
                // Ambiguous: multiple matching arrays.
                return None;
            }
            candidate = Some((var_id, half));
        }
    }
    let (wg_array, wave_bank_size) = candidate?;
    Some(ModuleCtx {
        bound: header[3],
        u32_ty,
        bool_ty,
        ptr_wg_u32,
        u32_consts,
        new_consts: Vec::new(),
        const_val,
        local_idx_var,
        sub_local_id_var,
        glsl_ext_id,
        wg_array,
        wave_bank_size,
        has_shuffle_cap,
        need_shuffle_cap: false,
        fn_vars,
        input_vars,
        all_consts,
    })
}

/// How an exact exchange reads back from `xchg[bank + read_idx]`.
#[derive(Clone, Debug)]
enum ReadKind {
    /// `LocalInvocationIndex ^ 32` (ballot / partner half).
    Partner,
    /// `base + 32` where `base = LocalInvocationIndex & !63` (upper half summary).
    UpperHalf,
    /// `base` directly (lane 0 broadcast).
    Lane0,
    /// `base + lane` where `lane` is a wave-uniform uint value (either constant or dynamic).
    UniformLane { lane: u32, lane_is_masked63: bool },
    /// Something else we do not rewrite.
    Other,
}

#[derive(Clone, Debug)]
struct Exchange {
    /// Indices inside the basic block (relative to `blk_start`).
    phase_store_at: Option<usize>,
    phase_var: Option<u32>,
    phase_in: u32,
    phase_out: u32,
    store_at: usize,
    barrier_at: usize,
    load_at: usize,
    /// Stored value (`payload`) and loaded result (`uint`).
    st_val: u32,
    ld_res: u32,
    /// If `st_val = OpCompositeExtract (OpGroupNonUniformBallot ... cond) 0`, stores `cond`.
    ballot_cond: Option<u32>,
    /// True if `st_val` is provably subgroup-uniform (ballot extract or subgroup reduction).
    subgroup_uniform: bool,
    read_idx: u32,
    read_kind: ReadKind,
    /// All instruction indices (relative to block start) belonging strictly to this exchange's
    /// address/phase/store/barrier/load plumbing.
    plumbing: Vec<usize>,
    /// When rule 2 folds a broadcast into this exchange, we also read `base + 0`.
    dual_half: bool,
}

/// Checks if `id` is defined by `OpLoad %uint %LocalInvocationIndex`.
fn is_local_idx_load(id: u32, defs: &HashMap<u32, &Inst>, local_idx_var: u32) -> bool {
    defs.get(&id).is_some_and(|i| i.op == OP_LOAD && i.ops.len() >= 3 && i.ops[2] == local_idx_var)
}

/// Checks if `id` is defined by `LocalInvocationIndex & !63`.
fn is_wave_base(id: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> bool {
    let Some(i) = defs.get(&id) else { return false };
    i.op == OP_BITWISE_AND
        && i.ops.len() == 4
        && is_local_idx_load(i.ops[2], defs, ctx.local_idx_var)
        && ctx.is_const(i.ops[3], !63u32)
}

fn classify_read_idx(
    read_idx: u32,
    defs: &HashMap<u32, &Inst>,
    ctx: &ModuleCtx,
    uniform_ids: &HashSet<u32>,
) -> ReadKind {
    if is_wave_base(read_idx, defs, ctx) {
        return ReadKind::Lane0;
    }
    let Some(i) = defs.get(&read_idx) else { return ReadKind::Other };
    if i.op == OP_BITWISE_XOR
        && i.ops.len() == 4
        && is_local_idx_load(i.ops[2], defs, ctx.local_idx_var)
        && ctx.is_const(i.ops[3], 32)
    {
        return ReadKind::Partner;
    }
    if i.op == OP_IADD && i.ops.len() == 4 && is_wave_base(i.ops[2], defs, ctx) {
        let off = i.ops[3];
        if ctx.is_const(off, 32) {
            return ReadKind::UpperHalf;
        }
        if ctx.is_const(off, 0) {
            return ReadKind::Lane0;
        }
        if ctx.const_val.get(&off).is_some_and(|&v| v < 64) {
            return ReadKind::UniformLane { lane: off, lane_is_masked63: true };
        }
        if let Some(oi) = defs.get(&off)
            && oi.op == OP_BITWISE_AND
            && oi.ops.len() == 4
            && ctx.is_const(oi.ops[3], 63)
            && uniform_ids.contains(&oi.ops[2])
        {
            return ReadKind::UniformLane { lane: oi.ops[2], lane_is_masked63: false };
        }
    }
    ReadKind::Other
}

fn ballot_cond_of(val: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> Option<u32> {
    let ext = defs.get(&val)?;
    if ext.op != OP_COMPOSITE_EXTRACT || ext.ops.len() != 4 || ext.ops[3] != 0 {
        return None;
    }
    let bal = defs.get(&ext.ops[2])?;
    if bal.op == OP_GROUP_BALLOT && bal.ops.len() == 4 && ctx.is_const(bal.ops[2], 3) {
        Some(bal.ops[3])
    } else {
        None
    }
}

/// Checks if `val` is a subgroup-uniform reduction result (only varies between the two host
/// subgroups, identical across all 32 lanes of a subgroup).
fn is_subgroup_uniform(val: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    if ballot_cond_of(val, defs, ctx).is_some() || ctx.const_val.contains_key(&val) {
        return true;
    }
    let Some(i) = defs.get(&val) else { return false };
    match i.op {
        OP_GROUP_IADD | OP_GROUP_FADD | OP_GROUP_SMIN | OP_GROUP_UMIN | OP_GROUP_FMIN
        | OP_GROUP_SMAX | OP_GROUP_UMAX | OP_GROUP_FMAX | OP_GROUP_OR | OP_GROUP_AND
        | OP_GROUP_XOR => {
            // Only GroupOperation Reduce. Scans and clustered reductions vary by lane.
            i.ops.len() == 5 && ctx.is_const(i.ops[2], 3) && i.ops[3] == 0
        }
        OP_BITCAST | OP_COPY_OBJECT if i.ops.len() == 3 => {
            is_subgroup_uniform(i.ops[2], defs, ctx, depth - 1)
        }
        // A complete disjoint 32-lane shuffle/permlane tree reduction proves subgroup uniformity
        // when VICTORY_LANE_UNIFORM=1 (`lane_uniform.rs`).
        _ => super::lane_uniform::is_shuffle_tree_uniform(
            val,
            |id| defs.get(&id).map(|i| (i.op, i.ops.as_slice())),
            |id| ctx.const_val.get(&id).copied(),
            ctx.sub_local_id_var,
            ctx.glsl_ext_id,
        ),
    }
}

/// Pure, side-effect-free instruction allowed inside a reduction combine chain (rule 2) or hoisted
/// before a merged barrier (rule 3).
fn is_pure_val_op(op: u32) -> bool {
    matches!(
        op,
        OP_BITCAST
            | OP_COPY_OBJECT
            | OP_EXT_INST
            | OP_SELECT
            | OP_COMPOSITE_EXTRACT
            | OP_GROUP_BALLOT
            | OP_GROUP_SHUFFLE
            | OP_GROUP_SHUFFLE_XOR
            | OP_GROUP_IADD..=OP_GROUP_XOR
            | 109..=205
    )
}

fn operand_ids(inst: &Inst) -> &[u32] {
    match inst.op {
        OP_STORE => &inst.ops[..],
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH => {
            &inst.ops[..]
        }
        _ => match defined_id_index(inst.op as u16) {
            Some(Some(1)) if inst.ops.len() >= 2 => &inst.ops[2..],
            _ => &inst.ops[..],
        },
    }
}

/// For a pure instruction `inst`, returns its non-type, non-result operand IDs.
fn pure_args(inst: &Inst) -> &[u32] {
    if inst.op == OP_COMPOSITE_EXTRACT {
        &inst.ops[2..3]
    } else if inst.op == OP_EXT_INST {
        &inst.ops[4..]
    } else {
        operand_ids(inst)
    }
}

/// Optimizes `spirv` when any barrier is removed or merged, returning `(bytes, stats)`.
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (header, mut insts) = parse_module(spirv)?;
    let mut ctx = detect_context(&header, &insts)?;
    let mut stats = Stats::default();
    for i in &insts {
        if i.op == OP_CONTROL_BARRIER {
            stats.barriers_before += 1;
        }
    }
    if stats.barriers_before < 2 {
        return None;
    }

    // Collect function bodies.
    let mut funcs: Vec<(usize, usize)> = Vec::new();
    let mut open = None;
    for (k, i) in insts.iter().enumerate() {
        if i.op == OP_FUNCTION {
            open = Some(k);
        } else if i.op == OP_FUNCTION_END
            && let Some(s) = open.take()
        {
            funcs.push((s, k));
        }
    }

    let mut global_changed = false;
    let mut replacements: HashMap<u32, u32> = HashMap::default();
    // Apply per function from back to front so instruction indices in earlier functions remain valid.
    for &(fs, fe) in funcs.iter().rev() {
        // Skip any function that accesses `ctx.wg_array` outside matched exchanges or is complex.
        let (new_body, fn_changed, fn_reps) =
            optimize_function(&insts[fs + 1..fe], &mut ctx, &mut stats);
        if fn_changed {
            global_changed = true;
            replacements.extend(fn_reps);
            insts.splice(fs + 1..fe, new_body);
        }
    }

    if !global_changed {
        return None;
    }

    // Resolve transitive replacement map and rewrite all uses across the module.
    let resolve_rep = |mut id: u32, map: &HashMap<u32, u32>| -> u32 {
        while let Some(&next) = map.get(&id) {
            if next == id {
                break;
            }
            id = next;
        }
        id
    };
    if !replacements.is_empty() {
        let mut live_defs: HashSet<u32> = HashSet::default();
        for i in &insts {
            if let Some(d) = i.def() {
                live_defs.insert(d);
            }
        }
        insts.retain(|i| {
            !(super::guard_spv::is_id_annotation(i.op)
                && i.ops
                    .first()
                    .is_some_and(|id| replacements.contains_key(id) && !live_defs.contains(id)))
        });
        let start = insts.iter().position(|i| i.op == OP_FUNCTION)?;
        for i in &mut insts[start..] {
            if !super::guard_spv::rewrite_values(i.op, &mut i.ops, |id| resolve_rep(id, &replacements)) {
                return None;
            }
        }
    }

    // Insert any newly created OpConstants right before the first OpFunction.
    if !ctx.new_consts.is_empty() {
        let pos = insts
            .iter()
            .position(|i| i.op == OP_FUNCTION)
            .unwrap_or(insts.len());
        let extra = std::mem::take(&mut ctx.new_consts);
        insts.splice(pos..pos, extra);
    }
    if ctx.need_shuffle_cap && !ctx.has_shuffle_cap {
        let pos = insts
            .iter()
            .position(|i| i.op == OP_CAPABILITY)
            .unwrap_or(0);
        insts.insert(pos, Inst { op: OP_CAPABILITY, ops: vec![CAP_GROUP_NON_UNIFORM_SHUFFLE] });
    }

    for i in &insts {
        if i.op == OP_CONTROL_BARRIER {
            stats.barriers_after += 1;
        }
    }
    if stats.barriers_after >= stats.barriers_before {
        return None;
    }
    Some((encode_module(header, &insts, ctx.bound), stats))
}

fn optimize_function(
    body: &[Inst],
    ctx: &mut ModuleCtx,
    stats: &mut Stats,
) -> (Vec<Inst>, bool, HashMap<u32, u32>) {
    // Only optimize if every OpAccessChain/OpLoad/OpStore on ctx.wg_array is a clean exchange.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    for (k, i) in body.iter().enumerate() {
        if i.op == OP_LABEL {
            if let Some(last) = blocks.last_mut() {
                last.1 = k;
            }
            blocks.push((k + 1, body.len()));
        }
    }
    if blocks.is_empty() {
        return (Vec::new(), false, HashMap::default());
    }

    // Precompute SSA def map, use counts, and wave-uniform IDs for this function.
    let mut fn_defs: HashMap<u32, &Inst> = HashMap::default();
    let mut fn_uses: HashMap<u32, usize> = HashMap::default();
    for i in body {
        if let Some(id) = i.def() {
            fn_defs.insert(id, i);
        }
        for &op_id in operand_ids(i) {
            *fn_uses.entry(op_id).or_default() += 1;
        }
    }
    let uniform_ids = compute_uniform_ids(body, ctx);

    let mut out: Vec<Inst> = Vec::new();
    let mut changed = false;
    let mut replacements: HashMap<u32, u32> = HashMap::default();
    let mut cursor = 0;

    for &(bs, be) in &blocks {
        // Copy label and anything before `bs`.
        out.extend_from_slice(&body[cursor..bs]);
        let blk = &body[bs..be];
        let xchgs = find_exchanges(blk, &fn_defs, ctx, &uniform_ids);
        if xchgs.len() >= 2 {
            // Check no unmatched barrier or unmatched wg_array access exists in this block.
            let total_barriers = blk.iter().filter(|i| i.op == OP_CONTROL_BARRIER).count();
            let wg_ops = blk
                .iter()
                .filter(|i| i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&ctx.wg_array))
                .count();
            if total_barriers == xchgs.len() && wg_ops == xchgs.len() * 2
                && let Some((new_blk, blk_reps)) =
                    optimize_block(blk, xchgs, &fn_defs, &fn_uses, ctx, stats)
                {
                    out.extend(new_blk);
                    replacements.extend(blk_reps);
                    changed = true;
                    cursor = be;
                    continue;
                }
        }
        out.extend_from_slice(blk);
        cursor = be;
    }
    out.extend_from_slice(&body[cursor..]);
    (out, changed, replacements)
}

/// Identifies SSA IDs whose value is guaranteed wave-uniform (same across all 64 lanes of a console
/// wave), such as constants, `FindILsb`/`BitCount` of exchanged ballots, or results derived purely
/// from wave-uniform inputs.
fn compute_uniform_ids(body: &[Inst], ctx: &ModuleCtx) -> HashSet<u32> {
    let mut u: HashSet<u32> = ctx.all_consts.clone();
    // A partner-slot load alone does not establish that the other half
    // published the same ballot. Only propagate from proven uniform operands.
    for _ in 0..16 {
        let before = u.len();
        for i in body {
            let Some(def) = i.def() else { continue };
            if u.contains(&def) {
                continue;
            }
            if i.op == OP_SELECT && i.ops.len() == 5 {
                let (cond, a, b) = (i.ops[2], i.ops[3], i.ops[4]);
                if u.contains(&cond) && u.contains(&a) && u.contains(&b) {
                    u.insert(def);
                }
            } else if i.op == OP_EXT_INST && i.ops.len() >= 5 {
                // FindILsb / etc. on uniform args
                if i.ops[4..].iter().all(|a| u.contains(a)) {
                    u.insert(def);
                }
            } else if matches!(
                i.op,
                OP_BITCAST
                    | OP_COPY_OBJECT
                    | OP_IADD
                    | OP_ISUB
                    | OP_BITWISE_AND
                    | OP_BITWISE_OR
                    | OP_BITWISE_XOR
                    | 166..=168 // LogicalOr, LogicalAnd, LogicalNot
                    | OP_IEQUAL
                    | 171 // INotEqual
                    | 194..=196 // Shift*
                    | 201..=205 // BitField*, BitReverse, BitCount
            ) && pure_args(i).iter().all(|a| u.contains(a))
                && !pure_args(i).is_empty()
            {
                u.insert(def);
            }
        }
        if u.len() == before {
            break;
        }
    }
    u
}

fn find_exchanges(
    blk: &[Inst],
    fn_defs: &HashMap<u32, &Inst>,
    ctx: &ModuleCtx,
    uniform_ids: &HashSet<u32>,
) -> Vec<Exchange> {
    let mut local_pos: HashMap<u32, usize> = HashMap::default();
    for (k, i) in blk.iter().enumerate() {
        if let Some(id) = i.def() {
            local_pos.insert(id, k);
        }
    }
    let mut out = Vec::new();
    for (b_at, i) in blk.iter().enumerate() {
        if i.op != OP_CONTROL_BARRIER
            || i.ops.len() != 3
            || !ctx.is_const(i.ops[0], 2)
            || !ctx.is_const(i.ops[1], 2)
            || !ctx.is_const(i.ops[2], BARRIER_SEM_ACQREL_WG)
        {
            continue;
        }
        // Find the OpStore into ctx.wg_array right before this barrier.
        let Some((st_at, st_ptr, st_val)) = (0..b_at).rev().take(8).find_map(|k| {
            let si = &blk[k];
            if si.op == OP_STORE && si.ops.len() >= 2 {
                let ac = fn_defs.get(&si.ops[0])?;
                if ac.op == OP_ACCESS_CHAIN && ac.ops.len() == 4 && ac.ops[2] == ctx.wg_array {
                    return Some((k, si.ops[0], si.ops[1]));
                }
            }
            None
        }) else {
            continue;
        };
        let Some(&st_ac_at) = local_pos.get(&st_ptr) else { continue };
        let st_slot_id = blk[st_ac_at].ops[3];
        let Some(&st_slot_at) = local_pos.get(&st_slot_id) else { continue };
        let st_slot = &blk[st_slot_at];
        if st_slot.op != OP_IADD || st_slot.ops.len() != 4 {
            continue;
        }
        let bank_id = st_slot.ops[2];
        let idx_id = st_slot.ops[3];
        if !is_local_idx_load(idx_id, fn_defs, ctx.local_idx_var) {
            continue;
        }
        let Some(&idx_at) = local_pos.get(&idx_id) else { continue };
        let Some(&bank_at) = local_pos.get(&bank_id) else { continue };
        let bank_i = &blk[bank_at];
        let is_bank_mul = bank_i.op == OP_IMUL
            && bank_i.ops.len() == 4
            && ctx.is_const(bank_i.ops[3], ctx.wave_bank_size);
        let is_bank_shl = super::wave_barrier_opt::enabled()
            && bank_i.op == OP_SHIFT_LEFT_LOGICAL
            && bank_i.ops.len() == 4
            && ctx.wave_bank_size.is_power_of_two()
            && ctx.is_const(bank_i.ops[3], ctx.wave_bank_size.trailing_zeros());
        if !is_bank_mul && !is_bank_shl {
            continue;
        }
        let parity_id = bank_i.ops[2];
        let Some(&parity_at) = local_pos.get(&parity_id) else { continue };
        let parity_i = &blk[parity_at];
        if parity_i.op != OP_BITWISE_AND || parity_i.ops.len() != 4 || !ctx.is_const(parity_i.ops[3], 1) {
            continue;
        }
        let phase_in = parity_i.ops[2];
        // Find matching phase_add = OpIAdd %uint phase_in %uint_1 (if emitted in this block).
        let phase_add_at = blk[..st_at].iter().enumerate().rev().take(12).find_map(|(k, pi)| {
            (pi.op == OP_IADD
                && pi.ops.len() == 4
                && pi.ops[2] == phase_in
                && ctx.is_const(pi.ops[3], 1))
            .then_some(k)
        });
        let phase_out = phase_add_at.map(|k| blk[k].ops[1]).unwrap_or(0);
        let (phase_store_at, phase_var) = if let Some(pa) = phase_add_at {
            let found = blk[pa..b_at].iter().enumerate().find_map(|(off, si)| {
                (si.op == OP_STORE
                    && si.ops.len() >= 2
                    && si.ops[1] == phase_out
                    && ctx.fn_vars.contains(&si.ops[0]))
                .then_some((pa + off, si.ops[0]))
            });
            match found {
                Some((sa, pv)) => (Some(sa), Some(pv)),
                None => (None, None),
            }
        } else {
            (None, None)
        };

        // Find the OpLoad from ctx.wg_array right after this barrier.
        let Some((ld_at, ld_ptr, ld_res)) = (b_at + 1..blk.len().min(b_at + 6)).find_map(|k| {
            let li = &blk[k];
            if li.op == OP_LOAD && li.ops.len() >= 3 {
                let ac = fn_defs.get(&li.ops[2])?;
                if ac.op == OP_ACCESS_CHAIN && ac.ops.len() == 4 && ac.ops[2] == ctx.wg_array {
                    return Some((k, li.ops[2], li.ops[1]));
                }
            }
            None
        }) else {
            continue;
        };
        let Some(&ld_ac_at) = local_pos.get(&ld_ptr) else { continue };
        let ld_slot_id = blk[ld_ac_at].ops[3];
        let Some(&ld_slot_at) = local_pos.get(&ld_slot_id) else { continue };
        let ld_slot = &blk[ld_slot_at];
        if ld_slot.op != OP_IADD || ld_slot.ops.len() != 4 || ld_slot.ops[2] != bank_id {
            continue;
        }
        let read_idx = ld_slot.ops[3];
        let read_kind = classify_read_idx(read_idx, fn_defs, ctx, uniform_ids);
        let ballot_cond = ballot_cond_of(st_val, fn_defs, ctx);
        let subgroup_uniform =
            ballot_cond.is_some() || is_subgroup_uniform(st_val, fn_defs, ctx, 4);

        let mut plumbing = vec![
            idx_at, parity_at, bank_at, st_slot_at, st_ac_at, st_at, b_at, ld_slot_at, ld_ac_at,
            ld_at,
        ];
        if let Some(pa) = phase_add_at {
            plumbing.push(pa);
        }
        if let Some(ps) = phase_store_at {
            plumbing.push(ps);
        }
        plumbing.sort_unstable();
        plumbing.dedup();

        out.push(Exchange {
            phase_store_at,
            phase_var,
            phase_in,
            phase_out,
            store_at: st_at,
            barrier_at: b_at,
            load_at: ld_at,
            st_val,
            ld_res,
            ballot_cond,
            subgroup_uniform,
            read_idx,
            read_kind,
            plumbing,
            dual_half: false,
        });
    }
    out
}

/// Collects a tiny pure chain (up to 6 instructions) computing `val` from `high_id` and `sub_id`,
/// checking that nothing outside the pure chain escapes or depends on anything else.
fn match_reduce_combine(
    blk: &[Inst],
    e1: &Exchange,
    e2: &Exchange,
    ctx: &ModuleCtx,
) -> Option<(u32, u32, Vec<Inst>, u32)> {
    if !matches!(e1.read_kind, ReadKind::UpperHalf) || !matches!(e2.read_kind, ReadKind::Lane0) {
        return None;
    }
    if !e1.subgroup_uniform && !super::wave_barrier_opt::enabled() {
        return None;
    }
    let mut local_def: HashMap<u32, usize> = HashMap::default();
    for (k, i) in blk.iter().enumerate() {
        if let Some(id) = i.def() {
            local_def.insert(id, k);
        }
    }
    // Check there are no stores or barriers between e1.load_at and e2.store_at except e2's plumbing.
    let e2_plumb: HashSet<usize> = e2.plumbing.iter().copied().collect();
    #[allow(clippy::needless_range_loop)] for k in e1.load_at + 1..e2.store_at {
        if e2_plumb.contains(&k) {
            continue;
        }
        if matches!(
            blk[k].op,
            OP_STORE
                | OP_LOAD
                | OP_CONTROL_BARRIER
                | OP_MEMORY_BARRIER
                | OP_FUNCTION_CALL
                | OP_IMAGE_WRITE
                | OP_ATOMIC_EXCHANGE..=OP_ATOMIC_END
        ) {
            // Allow LocalInvocationIndex loads used for e2's base computation.
            if blk[k].op == OP_LOAD && blk[k].ops.get(2) == Some(&ctx.local_idx_var) {
                continue;
            }
            return None;
        }
    }
    // Walk backward from e2.st_val to find the pure slice inside (e1.load_at .. e2.store_at).
    let mut need: Vec<u32> = vec![e2.st_val];
    let mut seen: HashSet<u32> = HashSet::default();
    let mut slice: Vec<usize> = Vec::new();
    let mut saw_high = false;
    let mut saw_sub = false;
    while let Some(id) = need.pop() {
        if id == e1.ld_res {
            saw_high = true;
            continue;
        }
        if id == e1.st_val {
            saw_sub = true;
            continue;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(&at) = local_def.get(&id) else {
            // External SSA value (e.g., constant or pre-e1 sub bitcast): check if it's a bitcast of e1.st_val.
            continue;
        };
        if at <= e1.load_at {
            // Defined before or at e1: check if it's the pre-bitcast float value whose bitcast is e1.st_val!
            if let Some(&st_at) = local_def.get(&e1.st_val) {
                let st_i = &blk[st_at];
                if st_i.op == OP_BITCAST && st_i.ops.len() == 3 && st_i.ops[2] == id {
                    saw_sub = true;
                    continue;
                }
            }
            if ctx.const_val.contains_key(&id) {
                continue;
            }
            return None;
        }
        if !is_pure_val_op(blk[at].op) || blk[at].op == OP_GROUP_BALLOT {
            return None;
        }
        slice.push(at);
        if slice.len() > 8 {
            return None;
        }
        for &arg in pure_args(&blk[at]) {
            need.push(arg);
        }
    }
    if !saw_high || !saw_sub || slice.is_empty() {
        return None;
    }
    slice.sort_unstable();
    // Build the template instruction list (referencing placeholders: e1.ld_res for high, e1.st_val for low).
    let mut tmpl = Vec::with_capacity(slice.len() + 1);
    let mut sub_float_id = None;
    if let Some(&st_at) = local_def.get(&e1.st_val) {
        let st_i = &blk[st_at];
        if st_i.op == OP_BITCAST && st_i.ops.len() == 3 {
            sub_float_id = Some(st_i.ops[2]);
        }
    }
    let mut need_low_cast = None;
    for &at in &slice {
        let inst = &blk[at];
        if let Some(sf) = sub_float_id
            && pure_args(inst).contains(&sf)
        {
            let sf_at = *local_def.get(&sf)?;
            need_low_cast = Some((blk[sf_at].ops[0], sf));
        }
        tmpl.push(inst.clone());
    }
    if let Some((float_ty, sf)) = need_low_cast {
        // Template starts with a placeholder bitcast `%sf_new = OpBitcast %float_ty %e1_st_val`.
        // When instantiated, `%e1_st_val` is replaced with the loaded `low_sub` uint id.
        let mut full = Vec::with_capacity(tmpl.len() + 1);
        full.push(Inst { op: OP_BITCAST, ops: vec![float_ty, sf, e1.st_val] });
        full.extend(tmpl);
        return Some((e1.st_val, e1.ld_res, full, e2.st_val));
    }
    Some((e1.st_val, e1.ld_res, tmpl, e2.st_val))
}

fn instantiate_template(
    ctx: &mut ModuleCtx,
    low_placeholder: u32,
    high_placeholder: u32,
    tmpl: &[Inst],
    tmpl_out: u32,
    low_id: u32,
    high_id: u32,
) -> (Vec<Inst>, u32) {
    let mut map: HashMap<u32, u32> = HashMap::default();
    map.insert(low_placeholder, low_id);
    map.insert(high_placeholder, high_id);
    let mut out = Vec::with_capacity(tmpl.len());
    for ti in tmpl {
        let mut ni = ti.clone();
        if let Some(old_def) = ti.def() {
            let new_def = ctx.next_id();
            map.insert(old_def, new_def);
            ni.ops[1] = new_def;
        }
        // Rewrite source operands.
        let start = if ni.op == OP_EXT_INST { 4 } else { 2 };
        let end = if ni.op == OP_COMPOSITE_EXTRACT {
            3
        } else {
            ni.ops.len()
        };
        for w in &mut ni.ops[start..end] {
            if let Some(&mapped) = map.get(w) {
                *w = mapped;
            }
        }
        out.push(ni);
    }
    let final_id = map.get(&tmpl_out).copied().unwrap_or(tmpl_out);
    (out, final_id)
}

/// Template for a folded reduction combine+broadcast (Rule 2).
#[derive(Clone, Debug)]
struct DualTemplate {
    low_placeholder: u32,
    high_placeholder: u32,
    insts: Vec<Inst>,
    out_id: u32,
    /// The removed broadcast exchange's loaded result ID to be replaced.
    target_res: u32,
}

/// Checks if an instruction's operands transitively hit `forbidden` within `blk`.
fn deps_on(id: u32, forbidden: &HashSet<u32>, local_def: &HashMap<u32, usize>, blk: &[Inst]) -> bool {
    let mut stack = vec![id];
    let mut seen: HashSet<u32> = HashSet::default();
    while let Some(x) = stack.pop() {
        if forbidden.contains(&x) {
            return true;
        }
        if !seen.insert(x) {
            continue;
        }
        if let Some(&at) = local_def.get(&x) {
            let i = &blk[at];
            if is_pure_val_op(i.op) {
                for &a in pure_args(i) {
                    stack.push(a);
                }
            } else if i.op == OP_LOAD {
                for &a in &i.ops[2..] {
                    stack.push(a);
                }
            }
        }
    }
    false
}

/// Returns whether a range of instructions inside `blk` (ignoring `ignored` indices) is safe to
/// cross when batching `e_j` with an earlier exchange `e_i` (no control flow, barriers, global/wg
/// memory accesses, or calls).
fn range_is_pure_or_local(
    blk: &[Inst],
    from: usize,
    to: usize,
    ignored: &HashSet<usize>,
    fn_vars: &HashSet<u32>,
    input_vars: &HashSet<u32>,
) -> (bool, HashSet<u32>) {
    let mut stored_fn_vars: HashSet<u32> = HashSet::default();
    #[allow(clippy::needless_range_loop)] for k in from..to {
        if ignored.contains(&k) {
            continue;
        }
        let i = &blk[k];
        match i.op {
            OP_STORE if i.ops.len() >= 2 && fn_vars.contains(&i.ops[0]) => {
                stored_fn_vars.insert(i.ops[0]);
            }
            OP_LOAD if i.ops.len() >= 3 && (fn_vars.contains(&i.ops[2]) || input_vars.contains(&i.ops[2])) => {}
            op if is_pure_val_op(op) => {}
            _ => return (false, stored_fn_vars),
        }
    }
    (true, stored_fn_vars)
}

/// Emits `idx = OpLoad %uint %LocalInvocationIndex` and returns `(id, inst)`.
fn emit_load_idx(ctx: &mut ModuleCtx) -> (u32, Inst) {
    let id = ctx.next_id();
    (id, Inst { op: OP_LOAD, ops: vec![ctx.u32_ty, id, ctx.local_idx_var] })
}

/// Emits the banked publish sequence: `next = cur_n + 1`, `par = cur_n & 1`, `bank = par * size`,
/// `slot = bank + idx`, `ptr = &wg[slot]`, `OpStore ptr payload`, `OpControlBarrier`.
/// Returns `(bank_id, next_n_id, insts)`.
fn emit_publish(
    ctx: &mut ModuleCtx,
    cur_n: u32,
    payload: u32,
    store_phase_var: Option<u32>,
) -> (u32, u32, Vec<Inst>) {
    let u = ctx.u32_ty;
    let c1 = ctx.const_u32(1);
    let c2 = ctx.const_u32(2);
    let c_size = ctx.const_u32(ctx.wave_bank_size);
    let c_sem = ctx.const_u32(BARRIER_SEM_ACQREL_WG);
    let (idx, i_idx) = emit_load_idx(ctx);
    let (next_n, i_add) = ctx.emit(OP_IADD, u, &[cur_n, c1]);
    let (par, i_par) = ctx.emit(OP_BITWISE_AND, u, &[cur_n, c1]);
    let (bank, i_bank) = ctx.emit(OP_IMUL, u, &[par, c_size]);
    let (slot, i_slot) = ctx.emit(OP_IADD, u, &[bank, idx]);
    let (ptr, i_ptr) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[ctx.wg_array, slot]);
    let mut out = vec![i_idx, i_add];
    if let Some(pv) = store_phase_var {
        out.push(Inst { op: OP_STORE, ops: vec![pv, next_n] });
    }
    out.push(i_par);
    out.push(i_bank);
    out.push(i_slot);
    out.push(i_ptr);
    out.push(Inst { op: OP_STORE, ops: vec![ptr, payload] });
    out.push(Inst { op: OP_CONTROL_BARRIER, ops: vec![c2, c2, c_sem] });
    (bank, next_n, out)
}

/// Emits `res = OpLoad %uint &wg[bank + off]`.
fn emit_read_slot(ctx: &mut ModuleCtx, bank: u32, off: u32) -> (u32, Vec<Inst>) {
    let u = ctx.u32_ty;
    let (slot, i_slot) = ctx.emit(OP_IADD, u, &[bank, off]);
    let (ptr, i_ptr) = ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[ctx.wg_array, slot]);
    let (res, i_ld) = ctx.emit(OP_LOAD, u, &[ptr]);
    (res, vec![i_slot, i_ptr, i_ld])
}

/// Checks if an exchange item can participate in a Rule 3 multi-item batch.
fn is_batchable(e: &Exchange) -> bool {
    match e.read_kind {
        ReadKind::Partner => e.subgroup_uniform,
        ReadKind::UpperHalf => e.dual_half && e.subgroup_uniform,
        ReadKind::UniformLane { .. } => true,
        ReadKind::Lane0 => e.subgroup_uniform,
        ReadKind::Other => false,
    }
}

/// Checks if `val` is defined inside `blk` and safe to compute/load before the batch barrier
/// without referencing any `forbidden` IDs or any `Function` variable stored in `stored_vars`.
#[allow(clippy::too_many_arguments)] fn collect_hoist_slice(
    blk: &[Inst],
    roots: &[u32],
    from: usize,
    to: usize,
    skip: &HashSet<usize>,
    forbidden: &HashSet<u32>,
    stored_vars: &HashSet<u32>,
    local_def: &HashMap<u32, usize>,
    ctx: &ModuleCtx,
) -> Option<Vec<usize>> {
    let mut stack: Vec<u32> = roots.to_vec();
    let mut seen: HashSet<u32> = HashSet::default();
    let mut need: Vec<usize> = Vec::new();
    while let Some(id) = stack.pop() {
        if forbidden.contains(&id) {
            return None;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(&at) = local_def.get(&id) else { continue };
        if at < from {
            continue;
        }
        if at >= to || skip.contains(&at) {
            return None;
        }
        let i = &blk[at];
        match i.op {
            OP_LOAD if i.ops.len() >= 3 => {
                let ptr = i.ops[2];
                if !ctx.input_vars.contains(&ptr) && ptr != ctx.local_idx_var && (!ctx.fn_vars.contains(&ptr) || stored_vars.contains(&ptr)) {
                    return None;
                }
            }
            op if is_pure_val_op(op) => {
                for &a in pure_args(i) {
                    stack.push(a);
                }
            }
            _ => return None,
        }
        need.push(at);
    }
    need.sort_unstable();
    need.dedup();
    Some(need)
}

/// Optimizes a single basic block's exact exchanges (Rules 1, 2, and 3) and re-threads `xphase`.
#[allow(clippy::too_many_arguments)] fn optimize_block(
    blk: &[Inst],
    mut xchgs: Vec<Exchange>,
    _fn_defs: &HashMap<u32, &Inst>,
    fn_uses: &HashMap<u32, usize>,
    ctx: &mut ModuleCtx,
    stats: &mut Stats,
) -> Option<(Vec<Inst>, HashMap<u32, u32>)> {
    let mut local_def: HashMap<u32, usize> = HashMap::default();
    for (k, i) in blk.iter().enumerate() {
        if let Some(id) = i.def() {
            local_def.insert(id, k);
        }
    }
    let last_phase_out: Option<u32> = xchgs.iter().rev().find(|e| e.phase_out != 0).map(|e| e.phase_out);
    // Ensure no non-last exchange's `phase_out` escapes this block's exchange plumbing.
    let mut all_plumb_uses: HashMap<u32, usize> = HashMap::default();
    for e in &xchgs {
        for &pk in &e.plumbing {
            for &op_id in operand_ids(&blk[pk]) {
                *all_plumb_uses.entry(op_id).or_default() += 1;
            }
        }
    }
    for e in &xchgs {
        if e.phase_out != 0 && Some(e.phase_out) != last_phase_out {
            let total = fn_uses.get(&e.phase_out).copied().unwrap_or(0);
            let inside = all_plumb_uses.get(&e.phase_out).copied().unwrap_or(0);
            if total > inside {
                return None;
            }
        }
    }
    let mut replacements: HashMap<u32, u32> = HashMap::default();
    let mut removed_plumb: HashSet<usize> = HashSet::default();
    let mut local_changed = false;
    let phase_var: Option<u32> = xchgs.iter().rev().find_map(|e| e.phase_var);
    let initial_phase_in = xchgs[0].phase_in;
    let had_phase_store = xchgs.iter().any(|e| e.phase_store_at.is_some());

    // Rule 1: duplicate ballot exchanges within this basic block.
    let mut seen_ballot: HashMap<u32, u32> = HashMap::default();
    let mut alive: Vec<bool> = vec![true; xchgs.len()];
    for (idx, e) in xchgs.iter().enumerate() {
        if matches!(e.read_kind, ReadKind::Partner)
            && let Some(cond) = e.ballot_cond
        {
            if let Some(&prev_res) = seen_ballot.get(&cond) {
                replacements.insert(e.ld_res, prev_res);
                removed_plumb.extend(e.plumbing.iter().copied());
                alive[idx] = false;
                stats.dup_ballots += 1;
                local_changed = true;
            } else {
                seen_ballot.insert(cond, e.ld_res);
            }
        }
    }

    let active: Vec<Exchange> = xchgs
        .drain(..)
        .enumerate()
        .filter(|(i, _)| alive[*i])
        .map(|(_, e)| e)
        .collect();

    // Rule 2: reduction combine + broadcast folding (`B49/B50`, `B66/B67`, ...).
    let mut duals: Vec<Option<DualTemplate>> = vec![None; active.len()];
    let mut kept_active: Vec<(Exchange, Option<DualTemplate>)> = Vec::with_capacity(active.len());
    let mut i = 0;
    while i < active.len() {
        if i + 1 < active.len()
            && let Some((lp, hp, insts, out_id)) = match_reduce_combine(blk, &active[i], &active[i + 1], ctx)
        {
            let target_res = active[i + 1].ld_res;
            removed_plumb.extend(active[i + 1].plumbing.iter().copied());
            let mut ex = active[i].clone();
            ex.dual_half = true;
            let tmpl = DualTemplate { low_placeholder: lp, high_placeholder: hp, insts, out_id, target_res };
            kept_active.push((ex, Some(tmpl)));
            stats.folded_bcasts += 1;
            local_changed = true;
            i += 2;
            continue;
        }
        kept_active.push((active[i].clone(), duals[i].take()));
        i += 1;
    }

    // Rule 3: group consecutive independent batchable exchanges into runs of up to 32.
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut cur_run: Vec<usize> = Vec::new();
    let mut cur_forbidden: HashSet<u32> = HashSet::default();
    let mut cur_hoists: HashMap<usize, Vec<usize>> = HashMap::default();
    let mut cur_stored: HashSet<u32> = HashSet::default();

    for idx in 0..kept_active.len() {
        let (ex, dt) = &kept_active[idx];
        let can_add = if cur_run.is_empty() {
            is_batchable(ex)
        } else if cur_run.len() >= 32 || !is_batchable(ex) {
            false
        } else {
            let prev_idx = *cur_run.last().unwrap();
            let prev_ex = &kept_active[prev_idx].0;
            let first_ex = &kept_active[cur_run[0]].0;
            let mut ignored = removed_plumb.clone();
            for &ri in &cur_run {
                ignored.extend(kept_active[ri].0.plumbing.iter().copied());
            }
            ignored.extend(ex.plumbing.iter().copied());
            let (pure_gap, gap_stored) = range_is_pure_or_local(
                blk,
                prev_ex.load_at + 1,
                ex.store_at,
                &ignored,
                &ctx.fn_vars,
                &ctx.input_vars,
            );
            if !pure_gap {
                false
            } else {
                let mut stored_all = cur_stored.clone();
                stored_all.extend(gap_stored);
                let mut roots = vec![ex.st_val];
                if let ReadKind::UniformLane { lane, .. } = ex.read_kind {
                    roots.push(lane);
                }
                if deps_on(ex.st_val, &cur_forbidden, &local_def, blk)
                    || matches!(ex.read_kind, ReadKind::UniformLane { lane, .. } if deps_on(lane, &cur_forbidden, &local_def, blk))
                {
                    false
                } else if let Some(h) = collect_hoist_slice(
                    blk,
                    &roots,
                    first_ex.load_at + 1,
                    ex.store_at,
                    &ignored,
                    &cur_forbidden,
                    &stored_all,
                    &local_def,
                    ctx,
                ) {
                    cur_stored = stored_all;
                    cur_hoists.insert(idx, h);
                    true
                } else {
                    false
                }
            }
        };
        if can_add {
            if cur_run.is_empty() {
                cur_forbidden.clear();
                cur_stored.clear();
            }
            cur_forbidden.insert(ex.ld_res);
            if let Some(d) = dt {
                cur_forbidden.insert(d.target_res);
            }
            cur_run.push(idx);
        } else {
            if !cur_run.is_empty() {
                runs.push(std::mem::take(&mut cur_run));
            }
            cur_forbidden.clear();
            cur_stored.clear();
            if is_batchable(ex) {
                cur_forbidden.insert(ex.ld_res);
                if let Some(d) = dt {
                    cur_forbidden.insert(d.target_res);
                }
                cur_run.push(idx);
            } else {
                runs.push(vec![idx]);
            }
        }
    }
    if !cur_run.is_empty() {
        runs.push(cur_run);
    }

    let any_batch = runs.iter().any(|r| r.len() >= 2);
    if !local_changed && !any_batch {
        return None;
    }

    // Track which instructions to emit/skip/hoist.
    let mut skip: HashSet<usize> = removed_plumb;
    let mut hoisted: HashSet<usize> = HashSet::default();
    let mut emit_before: HashMap<usize, Vec<Inst>> = HashMap::default();
    let mut emit_after: HashMap<usize, Vec<Inst>> = HashMap::default();
    let mut cur_phase = initial_phase_in;
    let total_runs = runs.len();

    for (ri, run) in runs.iter().enumerate() {
        let is_last = ri + 1 == total_runs;
        let store_pv = if is_last && had_phase_store { phase_var } else { None };
        if run.len() == 1 {
            let ex_idx = run[0];
            let (ex, dt) = &kept_active[ex_idx];
            // Single surviving exchange: only rewrite if dual_half OR phase re-threading changed.
            for &p in &ex.plumbing {
                skip.insert(p);
            }
            let u = ctx.u32_ty;
            let (bank, next_n, mut seq) = emit_publish(ctx, cur_phase, ex.st_val, store_pv);
            cur_phase = next_n;
            // Recompute the single read offset.
            if matches!(ex.read_kind, ReadKind::Other) {
                emit_before.entry(ex.barrier_at).or_default().extend(seq);
                let (got, ld_insts) = emit_read_slot(ctx, bank, ex.read_idx);
                replacements.insert(ex.ld_res, got);
                emit_before.entry(ex.load_at).or_default().extend(ld_insts);
            } else {
                let (off_id, mut off_insts) = build_read_offset(ctx, &ex.read_kind);
                seq.append(&mut off_insts);
                let (got, mut ld_insts) = emit_read_slot(ctx, bank, off_id);
                seq.append(&mut ld_insts);
                replacements.insert(ex.ld_res, got);
                if let Some(d) = dt {
                    let (idx_l, i_idx) = emit_load_idx(ctx);
                    let c_not63 = ctx.const_u32(!63u32);
                    let (base, i_base) = ctx.emit(OP_BITWISE_AND, u, &[idx_l, c_not63]);
                    seq.push(i_idx);
                    seq.push(i_base);
                    let (low_got, mut low_insts) = emit_read_slot(ctx, bank, base);
                    seq.append(&mut low_insts);
                    let (mut comb, final_id) = instantiate_template(
                        ctx,
                        d.low_placeholder,
                        d.high_placeholder,
                        &d.insts,
                        d.out_id,
                        low_got,
                        got,
                    );
                    seq.append(&mut comb);
                    replacements.insert(d.target_res, final_id);
                }
                emit_before.entry(ex.barrier_at).or_default().extend(seq);
            }
        } else {
            // Merged batch of `run.len()` (2..=32) independent exchanges!
            stats.batched_merges += 1;
            let anchor = kept_active[run[0]].0.barrier_at;
            let mut all_plumb: HashSet<usize> = HashSet::default();
            for &ex_idx in run {
                all_plumb.extend(kept_active[ex_idx].0.plumbing.iter().copied());
            }
            skip.extend(all_plumb.iter().copied());

            let u = ctx.u32_ty;
            let b_ty = ctx.bool_ty;
            let c0 = ctx.const_u32(0);
            let c31 = ctx.const_u32(31);
            let c32 = ctx.const_u32(32);
            let c_not63 = ctx.const_u32(!63u32);

            let mut pre: Vec<Inst> = Vec::new();
            // Hoist any needed pre-barrier computations/loads from later items in the run.
            for &ex_idx in run.iter().skip(1) {
                if let Some(h) = cur_hoists.get(&ex_idx) {
                    for &at in h {
                        if hoisted.insert(at) {
                            pre.push(blk[at].clone());
                            skip.insert(at);
                        }
                    }
                }
            }

            let (idx_p, i_idx_p) = emit_load_idx(ctx);
            let (sub_lane, i_sub) = ctx.emit(OP_BITWISE_AND, u, &[idx_p, c31]);
            pre.push(i_idx_p);
            pre.push(i_sub);

            let mut payload = c0;
            let mut slot_meta: Vec<(usize, Option<u32>)> = Vec::with_capacity(run.len());
            for (slot, &ex_idx) in run.iter().enumerate() {
                let (ex, _) = &kept_active[ex_idx];
                let picked = match ex.read_kind {
                    ReadKind::UniformLane { lane, .. } => {
                        ctx.need_shuffle_cap = true;
                        let (target, i_t) = ctx.emit(OP_BITWISE_AND, u, &[lane, c31]);
                        let c3 = ctx.const_u32(3);
                        let (shuf, i_s) = ctx.emit(OP_GROUP_SHUFFLE, u, &[c3, ex.st_val, target]);
                        pre.push(i_t);
                        pre.push(i_s);
                        let (half_bit, i_hb) = ctx.emit(OP_BITWISE_AND, u, &[lane, c32]);
                        pre.push(i_hb);
                        slot_meta.push((slot, Some(half_bit)));
                        shuf
                    }
                    ReadKind::UpperHalf | ReadKind::Lane0 if slot != 0 => {
                        ctx.need_shuffle_cap = true;
                        let c3 = ctx.const_u32(3);
                        let (shuf, i_s) = ctx.emit(OP_GROUP_SHUFFLE, u, &[c3, ex.st_val, c0]);
                        pre.push(i_s);
                        slot_meta.push((slot, None));
                        shuf
                    }
                    _ => {
                        slot_meta.push((slot, None));
                        ex.st_val
                    }
                };
                let c_slot = ctx.const_u32(slot as u32);
                let (mine, i_eq) = ctx.emit(OP_IEQUAL, b_ty, &[sub_lane, c_slot]);
                let (next_pay, i_sel) = ctx.emit(OP_SELECT, u, &[mine, picked, payload]);
                pre.push(i_eq);
                pre.push(i_sel);
                payload = next_pay;
            }

            let (bank, next_n, mut pub_seq) = emit_publish(ctx, cur_phase, payload, store_pv);
            cur_phase = next_n;
            pre.append(&mut pub_seq);

            // Load every item's result(s) right after the single barrier!
            let (idx_r, i_idx_r) = emit_load_idx(ctx);
            let (base, i_base) = ctx.emit(OP_BITWISE_AND, u, &[idx_r, c_not63]);
            let (own_half, i_own) = ctx.emit(OP_BITWISE_AND, u, &[idx_r, c32]);
            let (partner_half, i_part) = ctx.emit(OP_BITWISE_XOR, u, &[own_half, c32]);
            let (base_partner, i_bp) = ctx.emit(OP_IADD, u, &[base, partner_half]);
            let (base_upper, i_bu) = ctx.emit(OP_IADD, u, &[base, c32]);
            pre.extend([i_idx_r, i_base, i_own, i_part, i_bp, i_bu]);

            for (pos, &ex_idx) in run.iter().enumerate() {
                let (ex, dt) = &kept_active[ex_idx];
                let (slot, lane_half) = slot_meta[pos];
                let c_slot = ctx.const_u32(slot as u32);
                match (&ex.read_kind, dt) {
                    (ReadKind::UpperHalf, Some(d)) => {
                        let (lo_off, i_lo) = ctx.emit(OP_IADD, u, &[base, c_slot]);
                        let (hi_off, i_hi) = ctx.emit(OP_IADD, u, &[base_upper, c_slot]);
                        pre.push(i_lo);
                        pre.push(i_hi);
                        let (lo_got, mut lo_ld) = emit_read_slot(ctx, bank, lo_off);
                        let (hi_got, mut hi_ld) = emit_read_slot(ctx, bank, hi_off);
                        pre.append(&mut lo_ld);
                        pre.append(&mut hi_ld);
                        replacements.insert(ex.ld_res, hi_got);
                        let (mut comb, final_id) = instantiate_template(
                            ctx,
                            d.low_placeholder,
                            d.high_placeholder,
                            &d.insts,
                            d.out_id,
                            lo_got,
                            hi_got,
                        );
                        // Emit `comb` right after the batch so all uses of `d.target_res` are dominated.
                        emit_after.entry(anchor).or_default().append(&mut comb);
                        replacements.insert(d.target_res, final_id);
                    }
                    (ReadKind::Partner, _) => {
                        let (off, i_o) = ctx.emit(OP_IADD, u, &[base_partner, c_slot]);
                        pre.push(i_o);
                        let (got, mut ld) = emit_read_slot(ctx, bank, off);
                        pre.append(&mut ld);
                        replacements.insert(ex.ld_res, got);
                    }
                    (ReadKind::Lane0, _) => {
                        let (off, i_o) = ctx.emit(OP_IADD, u, &[base, c_slot]);
                        pre.push(i_o);
                        let (got, mut ld) = emit_read_slot(ctx, bank, off);
                        pre.append(&mut ld);
                        replacements.insert(ex.ld_res, got);
                    }
                    (ReadKind::UniformLane { .. }, _) => {
                        let hb = lane_half.unwrap();
                        let (bh, i_bh) = ctx.emit(OP_IADD, u, &[base, hb]);
                        let (off, i_o) = ctx.emit(OP_IADD, u, &[bh, c_slot]);
                        pre.push(i_bh);
                        pre.push(i_o);
                        let (got, mut ld) = emit_read_slot(ctx, bank, off);
                        pre.append(&mut ld);
                        replacements.insert(ex.ld_res, got);
                    }
                    _ => unreachable!(),
                }
            }
            emit_before.entry(anchor).or_default().extend(pre);
        }
    }

    if let Some(lp) = last_phase_out {
        replacements.insert(lp, cur_phase);
    }
    // Keep any skipped pure/LocalInvocationIndex-load plumbing instruction if still used outside `skip`.
    let mut skip_uses: HashMap<u32, usize> = HashMap::default();
    for &k in &skip {
        if hoisted.contains(&k) {
            continue;
        }
        for &op_id in operand_ids(&blk[k]) {
            *skip_uses.entry(op_id).or_default() += 1;
        }
    }
    loop {
        let mut restore = Vec::new();
        for &k in &skip {
            if hoisted.contains(&k) {
                continue;
            }
            let inst = &blk[k];
            if matches!(inst.op, OP_CONTROL_BARRIER | OP_STORE)
                || (inst.op == OP_LOAD && inst.ops.get(2) != Some(&ctx.local_idx_var))
                || (inst.op == OP_ACCESS_CHAIN && inst.ops.get(2) == Some(&ctx.wg_array))
            {
                continue;
            }
            let Some(def) = inst.def() else { continue };
            if replacements.contains_key(&def) {
                continue;
            }
            let total = fn_uses.get(&def).copied().unwrap_or(0);
            let removed = skip_uses.get(&def).copied().unwrap_or(0);
            if total > removed {
                restore.push(k);
            }
        }
        if restore.is_empty() {
            break;
        }
        for k in restore {
            skip.remove(&k);
            for &op_id in operand_ids(&blk[k]) {
                if let Some(c) = skip_uses.get_mut(&op_id) {
                    *c = c.saturating_sub(1);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(blk.len() + 64);
    for (k, inst) in blk.iter().enumerate() {
        if let Some(extra) = emit_before.remove(&k) {
            out.extend(extra);
        }
        if !skip.contains(&k) {
            out.push(inst.clone());
        }
        if let Some(extra) = emit_after.remove(&k) {
            out.extend(extra);
        }
    }
    Some((out, replacements))
}

fn build_read_offset(ctx: &mut ModuleCtx, kind: &ReadKind) -> (u32, Vec<Inst>) {
    let u = ctx.u32_ty;
    let c32 = ctx.const_u32(32);
    let c63 = ctx.const_u32(63);
    let c_not63 = ctx.const_u32(!63u32);
    let (idx, i_idx) = emit_load_idx(ctx);
    match *kind {
        ReadKind::Partner => {
            let (off, i_x) = ctx.emit(OP_BITWISE_XOR, u, &[idx, c32]);
            (off, vec![i_idx, i_x])
        }
        ReadKind::UpperHalf => {
            let (base, i_b) = ctx.emit(OP_BITWISE_AND, u, &[idx, c_not63]);
            let (off, i_a) = ctx.emit(OP_IADD, u, &[base, c32]);
            (off, vec![i_idx, i_b, i_a])
        }
        ReadKind::Lane0 => {
            let (base, i_b) = ctx.emit(OP_BITWISE_AND, u, &[idx, c_not63]);
            (base, vec![i_idx, i_b])
        }
        ReadKind::UniformLane { lane, lane_is_masked63 } => {
            let (base, i_b) = ctx.emit(OP_BITWISE_AND, u, &[idx, c_not63]);
            if lane_is_masked63 {
                let (off, i_a) = ctx.emit(OP_IADD, u, &[base, lane]);
                (off, vec![i_idx, i_b, i_a])
            } else {
                let (m, i_m) = ctx.emit(OP_BITWISE_AND, u, &[lane, c63]);
                let (off, i_a) = ctx.emit(OP_IADD, u, &[base, m]);
                (off, vec![i_idx, i_b, i_m, i_a])
            }
        }
        ReadKind::Other => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn i(op: u32, ops: Vec<u32>) -> Inst {
        Inst { op, ops }
    }

    fn base_header_and_types() -> Vec<Inst> {
        // IDs:
        // 1=void, 2=bool, 3=uint, 4=int, 5=v4uint, 6=fn_ty,
        // 7=arr[128]u32, 8=ptr_wg_arr, 9=ptr_wg_u32, 10=ptr_in_u32, 11=ptr_fn_u32
        // 20=c0, 21=c1, 22=c2, 23=c3, 24=c32, 25=c63, 26=c64, 27=c_not63, 28=c_sem(264), 29=c128
        // 30=gl_LocalInvocationIndex, 31=wg_xchg
        // 40=main, 41=entry, 42=xphase_var
        vec![
            i(OP_CAPABILITY, vec![1]),
            i(OP_CAPABILITY, vec![61]), // GroupNonUniform
            i(OP_CAPABILITY, vec![64]), // GroupNonUniformBallot
            i(71, vec![30, OP_BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX]),
            i(19, vec![1]),
            i(OP_TYPE_BOOL, vec![2]),
            i(OP_TYPE_INT, vec![3, 32, 0]),
            i(OP_TYPE_INT, vec![4, 32, 1]),
            i(23, vec![5, 3, 4]), // v4uint
            i(33, vec![6, 1]),
            i(OP_CONSTANT, vec![3, 20, 0]),
            i(OP_CONSTANT, vec![3, 21, 1]),
            i(OP_CONSTANT, vec![3, 22, 2]),
            i(OP_CONSTANT, vec![3, 23, 3]),
            i(OP_CONSTANT, vec![3, 24, 32]),
            i(OP_CONSTANT, vec![3, 25, 63]),
            i(OP_CONSTANT, vec![3, 26, 64]),
            i(OP_CONSTANT, vec![3, 27, !63u32]),
            i(OP_CONSTANT, vec![3, 28, BARRIER_SEM_ACQREL_WG]),
            i(OP_CONSTANT, vec![3, 29, 128]),
            i(OP_TYPE_ARRAY, vec![7, 3, 29]),
            i(OP_TYPE_POINTER, vec![8, SC_WORKGROUP, 7]),
            i(OP_TYPE_POINTER, vec![9, SC_WORKGROUP, 3]),
            i(OP_TYPE_POINTER, vec![10, 1, 3]), // Input
            i(OP_TYPE_POINTER, vec![11, SC_FUNCTION, 3]),
            i(OP_VARIABLE, vec![8, 31, SC_WORKGROUP]),
            i(OP_VARIABLE, vec![10, 30, 1]),
        ]
    }

    fn push_exchange(out: &mut Vec<Inst>, id: &mut u32, phase_in: u32, st_val: u32, read_idx: u32, store_phase: bool) -> (u32, u32) {
        let mut next = || {
            let v = *id;
            *id += 1;
            v
        };
        let idx = next();
        let next_p = next();
        let par = next();
        let bank = next();
        let slot = next();
        let ac = next();
        let lslot = next();
        let lac = next();
        let res = next();
        out.push(i(OP_LOAD, vec![3, idx, 30]));
        out.push(i(OP_IADD, vec![3, next_p, phase_in, 21]));
        if store_phase {
            out.push(i(OP_STORE, vec![42, next_p]));
        }
        out.push(i(OP_BITWISE_AND, vec![3, par, phase_in, 21]));
        out.push(i(OP_IMUL, vec![3, bank, par, 26]));
        out.push(i(OP_IADD, vec![3, slot, bank, idx]));
        out.push(i(OP_ACCESS_CHAIN, vec![9, ac, 31, slot]));
        out.push(i(OP_STORE, vec![ac, st_val]));
        out.push(i(OP_CONTROL_BARRIER, vec![22, 22, 28]));
        out.push(i(OP_IADD, vec![3, lslot, bank, read_idx]));
        out.push(i(OP_ACCESS_CHAIN, vec![9, lac, 31, lslot]));
        out.push(i(OP_LOAD, vec![3, res, lac]));
        (next_p, res)
    }

    #[test]
    fn dedups_ballot_and_batches_independent_exchanges() {
        let mut insts = base_header_and_types();
        insts.push(i(OP_FUNCTION, vec![1, 40, 0, 6]));
        insts.push(i(OP_LABEL, vec![41]));
        insts.push(i(OP_VARIABLE, vec![11, 42, SC_FUNCTION]));
        insts.push(i(OP_STORE, vec![42, 20]));
        insts.push(i(OP_LOAD, vec![3, 43, 42])); // phase_in
        // Cond %50 = (idx == 0)
        insts.push(i(OP_LOAD, vec![3, 49, 30]));
        insts.push(i(OP_IEQUAL, vec![2, 50, 49, 20]));
        // Ballot 1 of %50
        insts.push(i(OP_GROUP_BALLOT, vec![5, 51, 23, 50]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, 52, 51, 0]));
        insts.push(i(OP_LOAD, vec![3, 53, 30]));
        insts.push(i(OP_BITWISE_XOR, vec![3, 54, 53, 24]));
        let mut id = 100;
        let (p1, _r1) = push_exchange(&mut insts, &mut id, 43, 52, 54, false);
        // Ballot 2 of SAME %50 (dup -> removed by Rule 1)
        insts.push(i(OP_GROUP_BALLOT, vec![5, 55, 23, 50]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, 56, 55, 0]));
        insts.push(i(OP_LOAD, vec![3, 57, 30]));
        insts.push(i(OP_BITWISE_XOR, vec![3, 58, 57, 24]));
        let (p2, _r2) = push_exchange(&mut insts, &mut id, p1, 56, 58, false);
        // Ballot 3 of DIFFERENT cond %60 = (idx == 1) (batched with Ballot 1 by Rule 3)
        insts.push(i(OP_IEQUAL, vec![2, 60, 49, 21]));
        insts.push(i(OP_GROUP_BALLOT, vec![5, 61, 23, 60]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, 62, 61, 0]));
        insts.push(i(OP_LOAD, vec![3, 63, 30]));
        insts.push(i(OP_BITWISE_XOR, vec![3, 64, 63, 24]));
        let (_p3, _r3) = push_exchange(&mut insts, &mut id, p2, 62, 64, true);
        insts.push(i(253, vec![])); // OpReturn
        insts.push(i(OP_FUNCTION_END, vec![]));
        let spv = encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, id, 0], &insts, id);
        let (_out, stats) = run(&spv).expect("should optimize 3 barriers -> 1");
        assert_eq!(stats.barriers_before, 3);
        assert_eq!(stats.barriers_after, 1);
        assert_eq!(stats.dup_ballots, 1);
        assert_eq!(stats.batched_merges, 1);
    }

    #[test]
    fn only_full_reductions_prove_subgroup_uniformity() {
        let header = [victory_spirv::MAGIC, victory_spirv::VERSION, 0, 100, 0];
        let mut insts = base_header_and_types();
        let mut id = 70;
        push_exchange(&mut insts, &mut id, 20, 21, 20, false);
        let ctx = detect_context(&header, &insts).unwrap();
        let body = [
            i(OP_GROUP_IADD, vec![3, 50, 23, 0, 21]),
            i(OP_GROUP_IADD, vec![3, 51, 23, 1, 21]),
            i(OP_GROUP_IADD, vec![3, 52, 23, 2, 21]),
            i(OP_GROUP_IADD, vec![3, 53, 23, 3, 21, 22]),
            i(OP_GROUP_SHUFFLE_XOR, vec![3, 54, 23, 51, 21]),
            i(OP_IADD, vec![3, 55, 54, 51]),
        ];
        let defs = body.iter().map(|ins| (ins.ops[1], ins)).collect();
        assert!(is_subgroup_uniform(50, &defs, &ctx, 4));
        for id in 51..=55 {
            assert!(!is_subgroup_uniform(id, &defs, &ctx, 4));
        }
    }

    #[test]
    fn folds_reduction_combine_broadcast_pair() {
        let mut insts = base_header_and_types();
        insts.push(i(OP_TYPE_INT, vec![3, 32, 0])); // ignore dup below
        insts.pop();
        insts.push(i(OP_FUNCTION, vec![1, 40, 0, 6]));
        insts.push(i(OP_LABEL, vec![41]));
        insts.push(i(OP_VARIABLE, vec![11, 42, SC_FUNCTION]));
        insts.push(i(OP_STORE, vec![42, 20]));
        insts.push(i(OP_LOAD, vec![3, 43, 42]));
        // subgroup reduction result (OpGroupNonUniformIAdd)
        insts.push(i(OP_GROUP_IADD, vec![3, 50, 23, 0, 21]));
        insts.push(i(OP_LOAD, vec![3, 51, 30]));
        insts.push(i(OP_BITWISE_AND, vec![3, 52, 51, 27])); // base
        insts.push(i(OP_IADD, vec![3, 53, 52, 24])); // base + 32
        let mut id = 100;
        let (p1, high_res) = push_exchange(&mut insts, &mut id, 43, 50, 53, false);
        // combine(high_res, sub)
        insts.push(i(OP_IADD, vec![3, 60, high_res, 50]));
        insts.push(i(OP_LOAD, vec![3, 61, 30]));
        insts.push(i(OP_BITWISE_AND, vec![3, 62, 61, 27])); // base (lane 0)
        let (_p2, _bcast_res) = push_exchange(&mut insts, &mut id, p1, 60, 62, true);
        insts.push(i(253, vec![]));
        insts.push(i(OP_FUNCTION_END, vec![]));
        let spv = encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, id, 0], &insts, id);
        let (_out, stats) = run(&spv).expect("should fold 2 barriers -> 1");
        assert_eq!(stats.barriers_before, 2);
        assert_eq!(stats.barriers_after, 1);
        assert_eq!(stats.folded_bcasts, 1);
    }

    #[test]
    fn accepts_shift_left_bank_under_wave_barrier_opt() {
        let mut insts = base_header_and_types();
        insts.push(i(OP_CONSTANT, vec![3, 32, 6])); // shift amount for bank size 64
        insts.push(i(OP_FUNCTION, vec![1, 40, 0, 6]));
        insts.push(i(OP_LABEL, vec![41]));
        insts.push(i(OP_VARIABLE, vec![11, 42, SC_FUNCTION]));
        insts.push(i(OP_STORE, vec![42, 20]));
        insts.push(i(OP_LOAD, vec![3, 43, 42]));
        insts.push(i(OP_GROUP_IADD, vec![3, 50, 23, 0, 21]));
        insts.push(i(OP_LOAD, vec![3, 51, 30]));
        insts.push(i(OP_BITWISE_AND, vec![3, 52, 51, 27])); // base
        insts.push(i(OP_IADD, vec![3, 53, 52, 24])); // base + 32
        // Exchange 1 with OpShiftLeftLogical instead of OpIMul.
        insts.push(i(OP_LOAD, vec![3, 100, 30]));
        insts.push(i(OP_IADD, vec![3, 101, 43, 21]));
        insts.push(i(OP_BITWISE_AND, vec![3, 102, 43, 21]));
        insts.push(i(OP_SHIFT_LEFT_LOGICAL, vec![3, 103, 102, 32]));
        insts.push(i(OP_IADD, vec![3, 104, 103, 100]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, 105, 31, 104]));
        insts.push(i(OP_STORE, vec![105, 50]));
        insts.push(i(OP_CONTROL_BARRIER, vec![22, 22, 28]));
        insts.push(i(OP_IADD, vec![3, 106, 103, 53]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, 107, 31, 106]));
        insts.push(i(OP_LOAD, vec![3, 108, 107]));
        // Combine + Exchange 2 (broadcast lane 0) with OpShiftLeftLogical.
        insts.push(i(OP_IADD, vec![3, 60, 108, 50]));
        insts.push(i(OP_LOAD, vec![3, 61, 30]));
        insts.push(i(OP_BITWISE_AND, vec![3, 62, 61, 27])); // base (lane 0)
        insts.push(i(OP_LOAD, vec![3, 110, 30]));
        insts.push(i(OP_IADD, vec![3, 111, 101, 21]));
        insts.push(i(OP_STORE, vec![42, 111]));
        insts.push(i(OP_BITWISE_AND, vec![3, 112, 101, 21]));
        insts.push(i(OP_SHIFT_LEFT_LOGICAL, vec![3, 113, 112, 32]));
        insts.push(i(OP_IADD, vec![3, 114, 113, 110]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, 115, 31, 114]));
        insts.push(i(OP_STORE, vec![115, 60]));
        insts.push(i(OP_CONTROL_BARRIER, vec![22, 22, 28]));
        insts.push(i(OP_IADD, vec![3, 116, 113, 62]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, 117, 31, 116]));
        insts.push(i(OP_LOAD, vec![3, 118, 117]));
        insts.push(i(253, vec![]));
        insts.push(i(OP_FUNCTION_END, vec![]));
        let spv = encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, 120, 0], &insts, 120);
        assert!(super::super::wave_barrier_opt::with_test_mode(false, || run(&spv)).is_none());
        let (_out, stats) = super::super::wave_barrier_opt::with_test_mode(true, || run(&spv))
            .expect("shift-left banks should fold under wave_barrier_opt");
        assert_eq!(stats.barriers_before, 2);
        assert_eq!(stats.barriers_after, 1);
        assert_eq!(stats.folded_bcasts, 1);
    }

    #[test]
    fn folds_non_uniform_reduce_broadcast_under_wave_barrier_opt() {
        let mut insts = base_header_and_types();
        insts.push(i(OP_FUNCTION, vec![1, 40, 0, 6]));
        insts.push(i(OP_LABEL, vec![41]));
        insts.push(i(OP_VARIABLE, vec![11, 42, SC_FUNCTION]));
        insts.push(i(OP_STORE, vec![42, 20]));
        insts.push(i(OP_LOAD, vec![3, 43, 42]));
        // Non-uniform value (loaded LocalInvocationIndex, not a subgroup reduction).
        insts.push(i(OP_LOAD, vec![3, 50, 30]));
        insts.push(i(OP_BITWISE_AND, vec![3, 52, 50, 27])); // base
        insts.push(i(OP_IADD, vec![3, 53, 52, 24])); // base + 32
        let mut id = 100;
        let (p1, high_res) = push_exchange(&mut insts, &mut id, 43, 50, 53, false);
        insts.push(i(OP_IADD, vec![3, 60, high_res, 50]));
        insts.push(i(OP_LOAD, vec![3, 61, 30]));
        insts.push(i(OP_BITWISE_AND, vec![3, 62, 61, 27])); // base (lane 0)
        let (_p2, _bcast_res) = push_exchange(&mut insts, &mut id, p1, 60, 62, true);
        insts.push(i(253, vec![]));
        insts.push(i(OP_FUNCTION_END, vec![]));
        let spv = encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, id, 0], &insts, id);
        assert!(super::super::wave_barrier_opt::with_test_mode(false, || run(&spv)).is_none());
        let (_out, stats) = super::super::wave_barrier_opt::with_test_mode(true, || run(&spv))
            .expect("Rule 2 should fold even non-uniform dual-half broadcast");
        assert_eq!(stats.barriers_before, 2);
        assert_eq!(stats.barriers_after, 1);
        assert_eq!(stats.folded_bcasts, 1);
    }

    #[test]
    #[ignore]
    fn sample_0c9f3d9e_dump() {
        let spv = std::fs::read("/tmp/0c9f3d9ebbfdbfb6.spv").expect("missing /tmp/0c9f3d9ebbfdbfb6.spv");
        let (out, stats) = run(&spv).expect("lane_batch made no change on 0c9f3d9e");
        println!("0c9f3d9e lane_batch: {stats:?}");
        std::fs::write("/tmp/0c9f3d9ebbfdbfb6.batched.spv", &out).unwrap();
    }
}

