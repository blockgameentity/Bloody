//! Wave64-on-Wave32 barrier and cross-lane optimization switch (`VICTORY_WAVE_BARRIER_OPT`,
//! keyed, default off; `=1` / `on` / `true` = on, `=0` / unset = off).
//!
//! When enabled, this switch coordinates:
//! 1. Pre-`mem2reg`/`gvn` `lane_batch` with `VICTORY_LANE_UNIFORM` shuffle-tree uniformity proofs
//!    (e.g. `NMin`/`NMax` reductions in `CS_GenerateShadowMasks_HairOnly`, `0c9f3d9e`).
//! 2. `VICTORY_LANE_FF1_REUSE` cross-block wave64 ballot / `s_ff1_i32_b64` reuse.
//! 3. `lane_batch` shift-based bank detection (`OpShiftLeftLogical` after `compute_opt_fold`) and
//!    exact dual-half broadcast folding (Rule 2) even without subgroup uniformity (e.g. `OpFAdd`
//!    reductions in `0c9f3d9e`).
//! 4. Same-block `OpGroupNonUniformBallot` CSE on compute modules (sound on both wave32 and wave64
//!    since active invocations cannot change inside a basic block without demote/terminate).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

use crate::module::Stage;

const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_KILL: u32 = 252;
const OP_RETURN: u32 = 253;
const OP_RETURN_VALUE: u32 = 254;
const OP_UNREACHABLE: u32 = 255;
const OP_GROUP_BALLOT: u32 = 339;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_DEMOTE_TO_HELPER: u32 = 5380;

/// Summary counts from [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) dup_ballots: usize,
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_mode<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_FORCE.with(|c| c.set(self.0));
        }
    }
    let _r = Restore(TEST_FORCE.with(|c| c.replace(Some(on))));
    f()
}

/// Whether `VICTORY_WAVE_BARRIER_OPT` is enabled (default off; `1`, `on`, `true` = on).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_FORCE.with(|c| c.get()) {
        return forced;
    }
    std::env::var_os("VICTORY_WAVE_BARRIER_OPT")
        .and_then(|v| v.into_string().ok())
        .is_some_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
        })
}

/// Applies same-block ballot CSE on compute modules when [`enabled`].
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if !enabled() || stage != Stage::Compute {
        return;
    }
    if let Some((out, stats)) = run(spirv) {
        tracing::debug!(dup_ballots = stats.dup_ballots, "wave_barrier_opt finished");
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
            Some(Some(idx)) => self.ops.get(idx).copied(),
            _ => None,
        }
    }

    fn push_words(&self, out: &mut Vec<u32>) {
        let wc = (self.ops.len() + 1) as u32;
        out.push((wc << 16) | (self.op & 0xffff));
        out.extend_from_slice(&self.ops);
    }
}

fn parse_module(bytes: &[u8]) -> Option<([u32; 5], Vec<Inst>)> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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

fn encode_module(header: [u32; 5], insts: &[Inst]) -> Vec<u8> {
    let mut words = Vec::with_capacity(insts.len() * 4 + 5);
    words.extend_from_slice(&header);
    for inst in insts {
        inst.push_words(&mut words);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn is_terminator(op: u32) -> bool {
    matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_TERMINATE_INVOCATION
    )
}

fn resolve_rep(mut id: u32, map: &HashMap<u32, u32>) -> u32 {
    while let Some(&next) = map.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

/// Deduplicates identical `OpGroupNonUniformBallot` instructions inside each basic block.
///
/// Returns `None` if no ballot was eliminated or if the module uses helper demotion.
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (header, mut insts) = parse_module(spirv)?;
    if insts
        .iter()
        .any(|i| matches!(i.op, OP_DEMOTE_TO_HELPER | OP_KILL | OP_TERMINATE_INVOCATION))
    {
        return None;
    }
    let fn_start = insts.iter().position(|i| i.op == OP_FUNCTION)?;

    let mut replacements: HashMap<u32, u32> = HashMap::default();
    let mut remove: HashSet<usize> = HashSet::default();
    let mut stats = Stats::default();

    let mut in_fn = false;
    let mut in_block = false;
    let mut seen: HashMap<(u32, u32, u32), u32> = HashMap::default();

    for (idx, inst) in insts.iter().enumerate().skip(fn_start) {
        match inst.op {
            OP_FUNCTION => {
                in_fn = true;
                in_block = false;
                seen.clear();
            }
            OP_FUNCTION_END => {
                in_fn = false;
                in_block = false;
                seen.clear();
            }
            OP_LABEL if in_fn => {
                in_block = true;
                seen.clear();
            }
            OP_GROUP_BALLOT if in_fn && in_block && inst.ops.len() == 4 => {
                let key = (inst.ops[0], inst.ops[2], inst.ops[3]);
                if let Some(&first_id) = seen.get(&key) {
                    replacements.insert(inst.ops[1], first_id);
                    remove.insert(idx);
                    stats.dup_ballots += 1;
                } else {
                    seen.insert(key, inst.ops[1]);
                }
            }
            op if in_fn && is_terminator(op) => {
                in_block = false;
                seen.clear();
            }
            _ => {}
        }
    }

    if stats.dup_ballots == 0 {
        return None;
    }

    let mut kept = Vec::with_capacity(insts.len() - remove.len());
    for (idx, inst) in insts.into_iter().enumerate() {
        if !remove.contains(&idx) {
            kept.push(inst);
        }
    }
    insts = kept;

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

    Some((encode_module(header, &insts), stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_BITWISE_AND: u32 = 199;
    const OP_NAME: u32 = 5;

    fn i(op: u32, ops: Vec<u32>) -> Inst {
        Inst { op, ops }
    }

    fn base_module(body: Vec<Inst>) -> Vec<u8> {
        let mut insts = vec![
            i(OP_TYPE_VOID, vec![1]),
            i(OP_TYPE_BOOL, vec![2]),
            i(OP_TYPE_INT, vec![3, 32, 0]),
            i(OP_TYPE_VECTOR, vec![4, 3, 4]),
            i(OP_TYPE_FUNCTION, vec![5, 1]),
            i(OP_CONSTANT, vec![3, 6, 3]), // Subgroup scope
            i(OP_CONSTANT, vec![3, 7, 2]), // Workgroup scope
            i(OP_CONSTANT_TRUE, vec![2, 8]),
        ];
        insts.extend(body);
        encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, 100, 0], &insts)
    }

    #[test]
    fn dedups_same_block_ballots_and_rewrites_uses() {
        let spv = base_module(vec![
            i(OP_FUNCTION, vec![1, 10, 0, 5]),
            i(OP_LABEL, vec![11]),
            i(OP_GROUP_BALLOT, vec![4, 20, 6, 8]),
            i(OP_COMPOSITE_EXTRACT, vec![3, 21, 20, 0]),
            i(OP_GROUP_BALLOT, vec![4, 22, 6, 8]), // dup of 20
            i(OP_COMPOSITE_EXTRACT, vec![3, 23, 22, 0]),
            i(OP_GROUP_BALLOT, vec![4, 24, 6, 8]), // second dup of 20
            i(OP_COMPOSITE_EXTRACT, vec![3, 25, 24, 0]),
            i(OP_BITWISE_AND, vec![3, 26, 21, 23]),
            i(OP_BITWISE_AND, vec![3, 27, 26, 25]),
            i(OP_RETURN, vec![]),
            i(OP_FUNCTION_END, vec![]),
        ]);
        let (out, stats) = run(&spv).expect("expected dedup");
        assert_eq!(stats.dup_ballots, 2);
        let (_, insts) = parse_module(&out).unwrap();
        let ballots: Vec<_> = insts.iter().filter(|ins| ins.op == OP_GROUP_BALLOT).collect();
        assert_eq!(ballots.len(), 1);
        assert_eq!(ballots[0].ops[1], 20);
        for ins in insts.iter().filter(|ins| ins.op == OP_COMPOSITE_EXTRACT) {
            assert_eq!(ins.ops[2], 20);
        }
    }

    #[test]
    fn keeps_ballots_across_blocks_scopes_and_preds() {
        let spv = base_module(vec![
            i(OP_FUNCTION, vec![1, 10, 0, 5]),
            i(OP_LABEL, vec![11]),
            i(OP_GROUP_BALLOT, vec![4, 20, 6, 8]),
            i(OP_GROUP_BALLOT, vec![4, 21, 7, 8]), // different scope
            i(OP_BRANCH, vec![12]),
            i(OP_LABEL, vec![12]),
            i(OP_GROUP_BALLOT, vec![4, 22, 6, 8]), // different block
            i(OP_RETURN, vec![]),
            i(OP_FUNCTION_END, vec![]),
        ]);
        assert!(run(&spv).is_none());
    }

    #[test]
    fn bails_when_demote_to_helper_present() {
        let spv = base_module(vec![
            i(OP_FUNCTION, vec![1, 10, 0, 5]),
            i(OP_LABEL, vec![11]),
            i(OP_GROUP_BALLOT, vec![4, 20, 6, 8]),
            i(OP_DEMOTE_TO_HELPER, vec![]),
            i(OP_GROUP_BALLOT, vec![4, 21, 6, 8]),
            i(OP_RETURN, vec![]),
            i(OP_FUNCTION_END, vec![]),
        ]);
        assert!(run(&spv).is_none());
    }

    #[test]
    fn drops_dead_annotations_for_removed_ballot() {
        let mut insts = vec![
            i(OP_NAME, vec![22, 0x62]),
            i(OP_TYPE_VOID, vec![1]),
            i(OP_TYPE_BOOL, vec![2]),
            i(OP_TYPE_INT, vec![3, 32, 0]),
            i(OP_TYPE_VECTOR, vec![4, 3, 4]),
            i(OP_TYPE_FUNCTION, vec![5, 1]),
            i(OP_CONSTANT, vec![3, 6, 3]),
            i(OP_CONSTANT_TRUE, vec![2, 8]),
            i(OP_FUNCTION, vec![1, 10, 0, 5]),
            i(OP_LABEL, vec![11]),
            i(OP_GROUP_BALLOT, vec![4, 20, 6, 8]),
            i(OP_GROUP_BALLOT, vec![4, 22, 6, 8]),
            i(OP_COMPOSITE_EXTRACT, vec![3, 23, 22, 0]),
            i(OP_RETURN, vec![]),
            i(OP_FUNCTION_END, vec![]),
        ];
        let spv = encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, 100, 0], &insts);
        let (out, stats) = run(&spv).expect("expected dedup");
        assert_eq!(stats.dup_ballots, 1);
        insts = parse_module(&out).unwrap().1;
        assert!(insts.iter().all(|ins| ins.op != OP_NAME));
    }

    #[test]
    fn switch_defaults_off_and_honors_values() {
        unsafe { std::env::remove_var("VICTORY_WAVE_BARRIER_OPT") };
        assert!(!enabled());
        unsafe { std::env::set_var("VICTORY_WAVE_BARRIER_OPT", "0") };
        assert!(!enabled());
        unsafe { std::env::set_var("VICTORY_WAVE_BARRIER_OPT", "1") };
        assert!(enabled());
        unsafe { std::env::remove_var("VICTORY_WAVE_BARRIER_OPT") };
    }
}
