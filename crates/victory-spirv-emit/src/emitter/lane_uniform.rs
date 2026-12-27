//! Exact 32-lane shuffle-tree reduction uniformity proof (`VICTORY_LANE_UNIFORM`, keyed, default off; `auto` = `lane_auto.rs`).
//!
//! `lane_batch::is_subgroup_uniform` only accepts native `OpGroupNonUniform*` `Reduce` instructions.
//! On RDNA2, compilers lower subgroup reductions (`v_min_f32`/`v_max_f32` over a tile in
//! `CS_GenerateShadowMasks_HairOnly`, `0c9f3d9e`) to 5-step `ds_swizzle` / `v_permlane16` /
//! `v_permlanex16` trees (`ShuffleXor 1`, `Shuffle` with packed 3-bit lane tables, `ShuffleXor 15`,
//! `Shuffle (lane ^ 16) & ~15`). Because `lane_batch` could not prove the 32-lane result uniform,
//! each scalar reduction paid two `OpControlBarrier`s instead of folding and batching (12 barriers
//! for 6 min/max bounds in `0c9f3d9e` lines 31581..31802).
//!
//! This module proves mathematically that a chain of identical associative-commutative binary ops
//! combining `val` with `shuffle(val, partner(lane))` covers every lane `0..32` **exactly once**
//! (disjoint 32-bit coverage mask `u32::MAX` at every lane `0..31`).

use victory_spirv::det::HashSet;

const OP_EXT_INST: u32 = 12;
const OP_BITCAST: u32 = 124;
const OP_COPY_OBJECT: u32 = 83;
const OP_LOAD: u32 = 61;
const OP_IADD: u32 = 128;
const OP_ISUB: u32 = 130;
const OP_IMUL: u32 = 132;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_BITFIELD_UEXTRACT: u32 = 203;
const OP_GROUP_SHUFFLE: u32 = 345;
const OP_GROUP_SHUFFLE_XOR: u32 = 346;

const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

const MAX_STEPS: usize = 12;
const MAX_EXPR_DEPTH: u32 = 16;

/// `VICTORY_LANE_UNIFORM=1` enables shuffle-tree uniformity proofs in `lane_batch` (`=0` / unset = off,
/// `=auto` = only in programs of the shape in `lane_auto.rs`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_LANE_UNIFORM").is_some_and(|v| v == "1")
        || super::lane_auto::on("VICTORY_LANE_UNIFORM")
        || super::wave_barrier_opt::enabled()
}

/// Associative-commutative binary operation accepted in a 32-lane reduction tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AcOp {
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    IAdd,
    FMin,
    FMax,
    SMin,
    SMax,
    UMin,
    UMax,
    NMin,
    NMax,
}

impl AcOp {
    fn from_inst(op: u32, ops: &[u32], glsl_ext_id: u32) -> Option<(Self, u32, u32)> {
        match op {
            OP_BITWISE_AND if ops.len() == 4 => Some((Self::BitwiseAnd, ops[2], ops[3])),
            OP_BITWISE_OR if ops.len() == 4 => Some((Self::BitwiseOr, ops[2], ops[3])),
            OP_BITWISE_XOR if ops.len() == 4 => Some((Self::BitwiseXor, ops[2], ops[3])),
            OP_IADD if ops.len() == 4 => Some((Self::IAdd, ops[2], ops[3])),
            OP_EXT_INST if ops.len() == 6 && glsl_ext_id != 0 && ops[2] == glsl_ext_id => {
                let kind = match ops[3] {
                    GLSL_FMIN => Self::FMin,
                    GLSL_FMAX => Self::FMax,
                    GLSL_SMIN => Self::SMin,
                    GLSL_SMAX => Self::SMax,
                    GLSL_UMIN => Self::UMin,
                    GLSL_UMAX => Self::UMax,
                    GLSL_NMIN => Self::NMin,
                    GLSL_NMAX => Self::NMax,
                    _ => return None,
                };
                Some((kind, ops[4], ops[5]))
            }
            _ => None,
        }
    }
}

/// Strips `OpBitcast` and `OpCopyObject` wrappers around `id`.
fn unwrap_transparent<'a>(
    mut id: u32,
    get_def: &impl Fn(u32) -> Option<(u32, &'a [u32])>,
) -> u32 {
    for _ in 0..8 {
        match get_def(id) {
            Some((OP_BITCAST | OP_COPY_OBJECT, ops)) if ops.len() == 3 => id = ops[2],
            _ => break,
        }
    }
    id
}

/// Evaluates a pure `u32` lane-index expression for subgroup lane `lane` (`0..32`).
fn eval_lane_expr<'a>(
    id: u32,
    lane: u32,
    depth: u32,
    get_def: &impl Fn(u32) -> Option<(u32, &'a [u32])>,
    const_val: &impl Fn(u32) -> Option<u32>,
    sub_local_id_var: u32,
) -> Option<u32> {
    if depth == 0 {
        return None;
    }
    if let Some(c) = const_val(id) {
        return Some(c);
    }
    let (op, ops) = get_def(id)?;
    let d = depth - 1;
    let eval = |x| eval_lane_expr(x, lane, d, get_def, const_val, sub_local_id_var);
    match op {
        OP_LOAD if ops.len() >= 3 && ops[2] == sub_local_id_var => Some(lane),
        OP_BITCAST | OP_COPY_OBJECT if ops.len() == 3 => eval(ops[2]),
        OP_IADD if ops.len() == 4 => Some(eval(ops[2])?.wrapping_add(eval(ops[3])?)),
        OP_ISUB if ops.len() == 4 => Some(eval(ops[2])?.wrapping_sub(eval(ops[3])?)),
        OP_IMUL if ops.len() == 4 => Some(eval(ops[2])?.wrapping_mul(eval(ops[3])?)),
        OP_BITWISE_OR if ops.len() == 4 => Some(eval(ops[2])? | eval(ops[3])?),
        OP_BITWISE_XOR if ops.len() == 4 => Some(eval(ops[2])? ^ eval(ops[3])?),
        OP_BITWISE_AND if ops.len() == 4 => Some(eval(ops[2])? & eval(ops[3])?),
        OP_SHIFT_RIGHT_LOGICAL if ops.len() == 4 => {
            let (a, b) = (eval(ops[2])?, eval(ops[3])?);
            Some(if b < 32 { a >> b } else { 0 })
        }
        OP_SHIFT_LEFT_LOGICAL if ops.len() == 4 => {
            let (a, b) = (eval(ops[2])?, eval(ops[3])?);
            Some(if b < 32 { a << b } else { 0 })
        }
        OP_BITFIELD_UEXTRACT if ops.len() == 5 => {
            let (base, off, cnt) = (eval(ops[2])?, eval(ops[3])?, eval(ops[4])?);
            if cnt == 0 {
                Some(0)
            } else if off >= 32 {
                Some(0)
            } else if off + cnt >= 32 {
                Some(base >> off)
            } else {
                Some((base >> off) & ((1u32 << cnt) - 1))
            }
        }
        _ => None,
    }
}

/// If `id` (after stripping bitcasts/copies) is a subgroup-scope `Shuffle` or `ShuffleXor`,
/// returns `(unwrapped_source_id, partner_map_for_lanes_0_to_31)`.
fn match_shuffle<'a>(
    id: u32,
    get_def: &impl Fn(u32) -> Option<(u32, &'a [u32])>,
    const_val: &impl Fn(u32) -> Option<u32>,
    sub_local_id_var: u32,
) -> Option<(u32, [u8; 32])> {
    let inner = unwrap_transparent(id, get_def);
    let (op, ops) = get_def(inner)?;
    if ops.len() != 5 || const_val(ops[2]) != Some(3) {
        return None;
    }
    let src = unwrap_transparent(ops[3], get_def);
    let mut map = [0u8; 32];
    match op {
        OP_GROUP_SHUFFLE_XOR => {
            let mask = const_val(ops[4])?;
            for lane in 0u32..32 {
                let p = lane ^ mask;
                if p >= 32 {
                    return None;
                }
                map[lane as usize] = p as u8;
            }
        }
        OP_GROUP_SHUFFLE => {
            for lane in 0u32..32 {
                let p = eval_lane_expr(ops[4], lane, MAX_EXPR_DEPTH, get_def, const_val, sub_local_id_var)?;
                if p >= 32 {
                    return None;
                }
                map[lane as usize] = p as u8;
            }
        }
        _ => return None,
    }
    Some((src, map))
}

/// Returns `true` iff `root` is proven to be a complete, disjoint 32-lane reduction tree over
/// lanes `0..32` using a single associative-commutative binary op (so all 32 lanes agree).
pub(super) fn is_shuffle_tree_uniform<'a>(
    root: u32,
    get_def: impl Fn(u32) -> Option<(u32, &'a [u32])>,
    const_val: impl Fn(u32) -> Option<u32>,
    sub_local_id_var: u32,
    glsl_ext_id: u32,
) -> bool {
    if !enabled() || sub_local_id_var == 0 {
        return false;
    }
    let mut cur = unwrap_transparent(root, &get_def);
    let mut op_kind: Option<AcOp> = None;
    let mut steps: Vec<[u8; 32]> = Vec::new();
    let mut seen: HashSet<u32> = HashSet::default();

    for _ in 0..MAX_STEPS {
        if !seen.insert(cur) {
            break;
        }
        let Some((op, ops)) = get_def(cur) else { break };
        let Some((kind, a, b)) = AcOp::from_inst(op, ops, glsl_ext_id) else { break };
        if let Some(prev) = op_kind
            && prev != kind
        {
            break;
        }
        let ua = unwrap_transparent(a, &get_def);
        let ub = unwrap_transparent(b, &get_def);
        let step = if let Some((src, map)) = match_shuffle(ua, &get_def, &const_val, sub_local_id_var)
            && src == ub
        {
            Some((src, map))
        } else if let Some((src, map)) = match_shuffle(ub, &get_def, &const_val, sub_local_id_var)
            && src == ua
        {
            Some((src, map))
        } else {
            None
        };
        let Some((next, map)) = step else { break };
        op_kind = Some(kind);
        steps.push(map);
        cur = next;
    }

    if steps.is_empty() {
        return false;
    }
    let mut cov: [u32; 32] = core::array::from_fn(|l| 1u32 << l);
    let mut dup = false;
    for map in steps.iter().rev() {
        let mut next = [0u32; 32];
        for l in 0..32 {
            let p = map[l] as usize;
            if (cov[l] & cov[p]) != 0 {
                dup = true;
            }
            next[l] = cov[l] | cov[p];
        }
        cov = next;
    }
    !dup && cov.iter().all(|&m| m == u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_spirv::det::HashMap;

    const SUB_ID_VAR: u32 = 900;
    const GLSL: u32 = 1;
    const SCOPE_SUB: u32 = 3;

    fn with_enabled(f: impl FnOnce()) {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_LANE_UNIFORM", "1") };
        f();
    }

    fn eval_tree(
        root: u32,
        defs: &HashMap<u32, (u32, Vec<u32>)>,
        consts: &HashMap<u32, u32>,
    ) -> bool {
        is_shuffle_tree_uniform(
            root,
            |id| defs.get(&id).map(|(op, ops)| (*op, ops.as_slice())),
            |id| consts.get(&id).copied(),
            SUB_ID_VAR,
            GLSL,
        )
    }

    #[test]
    fn proves_haironly_five_step_permlane_nmin_tree() {
        with_enabled(|| {
            let mut defs: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
            let mut consts: HashMap<u32, u32> = HashMap::default();
            let mut c = |id: u32, val: u32| {
                consts.insert(id, val);
                id
            };
            let (c_scope, c1, c3, c7, c15, c16, c_m8, c_m16, c_t1, c_t2) = (
                c(10, SCOPE_SUB),
                c(11, 1),
                c(12, 3),
                c(13, 7),
                c(14, 15),
                c(15, 16),
                c(16, 4294967288),
                c(17, 4294967280),
                c(18, 9658386),
                c(19, 2340),
            );
            // Step 1: ShuffleXor 1 + NMin
            defs.insert(101, (OP_BITCAST, vec![2, 101, 100]));
            defs.insert(102, (OP_GROUP_SHUFFLE_XOR, vec![2, 102, c_scope, 101, c1]));
            defs.insert(103, (OP_BITCAST, vec![3, 103, 102]));
            defs.insert(104, (OP_EXT_INST, vec![3, 104, GLSL, GLSL_NMIN, 103, 100]));
            defs.insert(105, (OP_BITCAST, vec![2, 105, 104]));
            // Lane expressions from 0c9f3d9e lines 31545..31569
            defs.insert(200, (OP_LOAD, vec![2, 200, SUB_ID_VAR]));
            defs.insert(201, (OP_BITWISE_AND, vec![2, 201, 200, c7]));
            defs.insert(202, (OP_IMUL, vec![2, 202, 201, c3]));
            defs.insert(203, (OP_SHIFT_RIGHT_LOGICAL, vec![2, 203, c_t1, 202]));
            defs.insert(204, (OP_BITWISE_AND, vec![2, 204, 203, c7]));
            defs.insert(205, (OP_BITWISE_AND, vec![2, 205, 200, c_m8]));
            defs.insert(206, (OP_BITWISE_OR, vec![2, 206, 205, 204]));
            // Step 2
            defs.insert(106, (OP_GROUP_SHUFFLE, vec![2, 106, c_scope, 105, 206]));
            defs.insert(107, (OP_BITCAST, vec![3, 107, 106]));
            defs.insert(108, (OP_EXT_INST, vec![3, 108, GLSL, GLSL_NMIN, 107, 104]));
            defs.insert(109, (OP_BITCAST, vec![2, 109, 108]));
            // Step 3
            defs.insert(207, (OP_SHIFT_RIGHT_LOGICAL, vec![2, 207, c_t2, 202]));
            defs.insert(208, (OP_BITWISE_AND, vec![2, 208, 207, c7]));
            defs.insert(209, (OP_BITWISE_OR, vec![2, 209, 205, 208]));
            defs.insert(110, (OP_GROUP_SHUFFLE, vec![2, 110, c_scope, 109, 209]));
            defs.insert(111, (OP_BITCAST, vec![3, 111, 110]));
            defs.insert(112, (OP_EXT_INST, vec![3, 112, GLSL, GLSL_NMIN, 111, 108]));
            defs.insert(113, (OP_BITCAST, vec![2, 113, 112]));
            // Step 4: ShuffleXor 15
            defs.insert(114, (OP_GROUP_SHUFFLE_XOR, vec![2, 114, c_scope, 113, c15]));
            defs.insert(115, (OP_BITCAST, vec![3, 115, 114]));
            defs.insert(116, (OP_EXT_INST, vec![3, 116, GLSL, GLSL_NMIN, 115, 112]));
            defs.insert(117, (OP_BITCAST, vec![2, 117, 116]));
            // Step 5: Shuffle (lane ^ 16) & ~15
            defs.insert(210, (OP_BITWISE_XOR, vec![2, 210, 200, c16]));
            defs.insert(211, (OP_BITWISE_AND, vec![2, 211, 210, c_m16]));
            defs.insert(118, (OP_GROUP_SHUFFLE, vec![2, 118, c_scope, 117, 211]));
            defs.insert(119, (OP_BITCAST, vec![3, 119, 118]));
            defs.insert(120, (OP_EXT_INST, vec![3, 120, GLSL, GLSL_NMIN, 119, 116]));
            defs.insert(121, (OP_BITCAST, vec![2, 121, 120]));

            assert!(eval_tree(121, &defs, &consts));
            // Earlier partial steps must NOT pass.
            for partial in [105, 109, 113, 117] {
                assert!(!eval_tree(partial, &defs, &consts), "step {partial} must not be uniform");
            }
            // Mixed op at the final step must NOT pass.
            defs.insert(120, (OP_EXT_INST, vec![3, 120, GLSL, GLSL_NMAX, 119, 116]));
            assert!(!eval_tree(121, &defs, &consts));
        });
    }

    #[test]
    fn proves_butterfly_and_rejects_duplicate_lanes() {
        with_enabled(|| {
            let mut defs: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
            let mut consts: HashMap<u32, u32> = HashMap::default();
            consts.insert(10, SCOPE_SUB);
            let mut cur = 100u32;
            let mut next = 200u32;
            for (k, mask) in [1u32, 2, 4, 8, 16].into_iter().enumerate() {
                let cm = 20 + k as u32;
                consts.insert(cm, mask);
                let sh = next;
                next += 1;
                defs.insert(sh, (OP_GROUP_SHUFFLE_XOR, vec![2, sh, 10, cur, cm]));
                let red = next;
                next += 1;
                defs.insert(red, (OP_BITWISE_OR, vec![2, red, cur, sh]));
                cur = red;
            }
            assert!(eval_tree(cur, &defs, &consts));

            // Replace mask 16 with mask 1 (duplicates lanes, misses 16..31).
            consts.insert(24, 1);
            assert!(!eval_tree(cur, &defs, &consts));
        });
    }

    #[test]
    fn disabled_when_switch_is_off() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_LANE_UNIFORM", "0") };
        assert!(!enabled());
    }
}
