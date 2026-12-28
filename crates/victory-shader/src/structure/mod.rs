//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives.

use victory_spirv::det::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// this value is a dword of.
    Opaque(Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
    /// No lane of the console wave is in EXEC at the end of block `n`: the
    /// wave-wide test of its `s_cbranch_execz` ([`whole_wave`]), the same in
    /// every lane of the wave.
    WaveNone(u32),
    /// Some lane of the quad is live at the kill that makes this live mask ([`quad_live`]).
    QuadLive(Value),
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    unique: Map<(u32, Bool, Bool), Bool>,
    memo: Map<(Bool, Bool, Bool), Bool>,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

/// The tables below have small integer keys; SipHash dominated run time.
type Map<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
pub(crate) struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: HashMap<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: HashMap<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data.
    pub active: HashSet<Value>,
    /// Blocks whose branch is the wave's ([`whole_wave`]), with the mask it tests
    /// (EXEC at an `s_cbranch_execz`): [`Atom::WaveNone`] of the block is "no lane of
    /// the whole console wave is in it".
    pub wave_skips: HashMap<usize, Bool>,
    /// Kills a dead pixel runs on from, for its quad (`VICTORY_QUAD_KILL`; empty without).
    pub quad: quad_live::Plan,
}

impl Structured {
    /// The lane's bit of the mask in these dwords (`high`: wave64), as it was used.
    pub fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }
}

/// Whether block `b` ends in a forward branch that only skips work for a wave
/// with no lane in a mask (`s_cbranch_execz`: with no lane in EXEC every instruction of the region is a no-op) over a region
/// that never ends the program. A wave64 that is a whole host workgroup runs
/// its two host subgroups through such a region together (`structure_with`
/// with `skip_free`), so a cross-half exchange inside it is reached by every
/// invocation; each instruction in it keeps its own lane guard.
pub fn mask_skip(p: &Program, b: usize) -> bool {
    let Exit::Branch { taken, .. } = p.blocks[b].exit else {
        return false;
    };
    let Some(last) = p.blocks[b].insts.last() else {
        return false;
    };
    if !matches!(last.name(), "s_cbranch_execz") {
        return false;
    }
    let (from, to) = (p.blocks[b].offset, p.blocks[taken].offset);
    to > from
        && !p
            .blocks
            .iter()
            .any(|k| k.offset > from && k.offset < to && matches!(k.exit, Exit::End | Exit::Indirect))
}

/// `VICTORY_LANE_EXACT_FAR` (keyed; default on since 2026-12-26, `=0` off): [`far_skip`] regions are
/// entered by every lane of the exact plan, as [`mask_skip`] ones are.
fn far_skips() -> bool {
    std::env::var_os("VICTORY_LANE_EXACT_FAR").is_none_or(|v| v != "0")
}

/// [`mask_skip`] where the skip's target is out of a branch's reach (over 128 KiB): the compiler
/// turns `s_cbranch_execz end` into `s_cbranch_execnz body; s_getpc_b64; s_add_u32; s_addc_u32;
/// s_setpc_b64 end`, with the body behind the jump. The region is the *taken* side, so entering it
/// with every lane makes the branch always taken. Taken per lane instead, it left the exact plan no
/// uniform point after it: `CS_ShadowRenderTiledCascades{,Alpha}CBPPPC` (761c7957, 02765e48) kept
/// half-wave counts where the other tiled shadow writers are exact.
pub fn far_skip(p: &Program, b: usize) -> bool {
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
        return false;
    };
    if p.blocks[b].insts.last().is_none_or(|i| i.name() != "s_cbranch_execnz") || !far_skips() {
        return false;
    }
    let hop = &p.blocks[not_taken];
    let Exit::Jump(end) = hop.exit else {
        return false;
    };
    let (from, body, to) = (p.blocks[b].offset, p.blocks[taken].offset, p.blocks[end].offset);
    // Nothing but the jump on the way round the body, reached from this branch only.
    hop.preds == [b]
        && hop.insts.last().is_some_and(|i| i.name() == "s_setpc_b64")
        && hop.insts.iter().all(|i| {
            matches!(i.name(), "s_getpc_b64" | "s_add_u32" | "s_sub_u32" | "s_addc_u32" | "s_subb_u32" | "s_setpc_b64")
        })
        && from < hop.offset
        && hop.offset < body
        && body < to
        && !p
            .blocks
            .iter()
            .any(|k| k.offset > from && k.offset < to && matches!(k.exit, Exit::End | Exit::Indirect))
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_with(program, false)
}

/// [`structure`], optionally with every [`mask_skip`] branch never taken: the
/// region it jumps over is entered by all lanes and guarded per instruction
/// (a [`far_skip`] branch always taken, for the same).
pub fn structure_with(program: &Program, skip_free: bool) -> Result<Structured, ShaderError> {
    structure_keeping(program, if skip_free { vec![true; program.blocks.len()] } else { Vec::new() })
}

/// [`structure`] with the [`mask_skip`] branch of block `b` never taken where
/// `no_skip[b]` (a block past the end of `no_skip` keeps its branch): only the
/// regions that hold a cross-half exchange need every invocation inside.
pub fn structure_keeping(program: &Program, no_skip: Vec<bool>) -> Result<Structured, ShaderError> {
    structure_plan(program, no_skip, Vec::new())
}

/// [`structure_keeping`], and the branch of every block `b` with `wave_skip[b]` (and not a
/// [`mask_skip`] under `no_skip[b]`) that tests a lane mask taken by the whole console wave or
/// by none of it, as the console does ([`whole_wave::tests_mask`]).
pub fn structure_plan(program: &Program, no_skip: Vec<bool>, wave_skip: Vec<bool>) -> Result<Structured, ShaderError> {
    structure_kills(program, no_skip, wave_skip, quad_live::Plan::default())
}

/// [`structure_plan`] with the lanes of a quad going on past the kills of `quad` ([`quad_live`]).
pub fn structure_kills(
    program: &Program,
    no_skip: Vec<bool>,
    wave_skip: Vec<bool>,
    quad: quad_live::Plan,
) -> Result<Structured, ShaderError> {
    let mut l = Lanes::new(program)?;
    l.skip_free = no_skip;
    l.wave_skip = wave_skip;
    l.quad = quad;
    loop {
        let execs = l.masks_in_order();
        let cond = l.paths()?;
        let wrong = l.wrong_joins(&cond);
        if wrong.is_empty() {
            return l.finish(&execs, &cond);
        }
        l.unresolved.extend(wrong);
        l.reset();
    }
}
mod bools;
mod conds;
pub mod quad_live;
pub mod stale;
pub mod wave;
pub mod whole_wave;
mod masks;
mod same;
mod seeds;

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Masks that are another value ([`same::same_masks`]); filled for [`wave`] only.
    same: Map<Value, Value>,
    /// For [`wave`] only: note in `apart` a wave64 mask whose dwords were not made together.
    strict: bool,
    apart: bool,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// The same SCC as the wave's test: the mask, and whether SCC says "some lane" of it
    /// (a mask operation, `s_cmp_lg`) or "no lane" (`s_cmp_eq`, of the lanes that differ).
    scc_wave: Map<Value, (Bool, whole_wave::Taken)>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: HashSet<Value>,
    /// Branches of [`mask_skip`] are never taken.
    skip_free: Vec<bool>,
    /// Mask branches taken by the whole wave or by none ([`whole_wave`]).
    wave_skip: Vec<bool>,
    /// The mask each such block's branch tests.
    wave_execs: Vec<Option<Bool>>,
    /// The kills lanes run on from.
    quad: quad_live::Plan,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
