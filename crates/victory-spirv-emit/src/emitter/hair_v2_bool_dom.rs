//! Dominator-tree boolean edge-fact propagation for [`super::bool_opt`].

use victory_spirv::det::HashMap;

use super::ir::{
    Cfg, FuncIr, OP_BRANCH_COND, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_PHI, OP_SELECT,
    after_phis, def_id, inst_op,
};

pub(super) fn propagate_dom_facts(
    f: &mut FuncIr,
    cfg: &Cfg,
    true_id: u32,
    false_id: u32,
) -> usize {
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(d) = def_id(inst)
                && matches!(
                    inst_op(inst),
                    OP_LOGICAL_NOT | OP_LOGICAL_AND | OP_LOGICAL_OR | OP_SELECT
                )
            {
                defs.insert(d, inst.clone());
            }
        }
    }

    let mut facts: HashMap<u32, bool> = HashMap::default();
    let mut count = 0usize;
    if !f.blocks.is_empty() {
        visit(0, f, cfg, &defs, &mut facts, true_id, false_id, &mut count);
    }
    count
}

#[allow(clippy::too_many_arguments)]
fn assert_fact(
    id: u32,
    val: bool,
    defs: &HashMap<u32, Vec<u32>>,
    facts: &mut HashMap<u32, bool>,
    pushed: &mut Vec<u32>,
    true_id: u32,
    false_id: u32,
    depth: u32,
) {
    if depth > 6 || id == true_id || id == false_id || facts.contains_key(&id) {
        return;
    }
    facts.insert(id, val);
    pushed.push(id);
    let Some(inst) = defs.get(&id) else {
        return;
    };
    match inst_op(inst) {
        OP_LOGICAL_NOT if inst.len() == 4 => {
            assert_fact(inst[3], !val, defs, facts, pushed, true_id, false_id, depth + 1);
        }
        OP_LOGICAL_AND if inst.len() == 5 && val => {
            assert_fact(inst[3], true, defs, facts, pushed, true_id, false_id, depth + 1);
            assert_fact(inst[4], true, defs, facts, pushed, true_id, false_id, depth + 1);
        }
        OP_LOGICAL_OR if inst.len() == 5 && !val => {
            assert_fact(inst[3], false, defs, facts, pushed, true_id, false_id, depth + 1);
            assert_fact(inst[4], false, defs, facts, pushed, true_id, false_id, depth + 1);
        }
        OP_SELECT if inst.len() == 6 => {
            let (p, t, e) = (inst[3], inst[4], inst[5]);
            if let Some(&pv) = facts.get(&p) {
                let chosen = if pv { t } else { e };
                assert_fact(chosen, val, defs, facts, pushed, true_id, false_id, depth + 1);
            } else if t == false_id && val {
                assert_fact(p, false, defs, facts, pushed, true_id, false_id, depth + 1);
                assert_fact(e, true, defs, facts, pushed, true_id, false_id, depth + 1);
            } else if e == false_id && val {
                assert_fact(p, true, defs, facts, pushed, true_id, false_id, depth + 1);
                assert_fact(t, true, defs, facts, pushed, true_id, false_id, depth + 1);
            } else if t == true_id && !val {
                assert_fact(p, false, defs, facts, pushed, true_id, false_id, depth + 1);
                assert_fact(e, false, defs, facts, pushed, true_id, false_id, depth + 1);
            } else if e == true_id && !val {
                assert_fact(p, true, defs, facts, pushed, true_id, false_id, depth + 1);
                assert_fact(t, false, defs, facts, pushed, true_id, false_id, depth + 1);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn visit(
    bi: usize,
    f: &mut FuncIr,
    cfg: &Cfg,
    defs: &HashMap<u32, Vec<u32>>,
    facts: &mut HashMap<u32, bool>,
    true_id: u32,
    false_id: u32,
    count: &mut usize,
) {
    let mut pushed = Vec::new();
    if cfg.preds[bi].len() == 1 {
        let p = cfg.preds[bi][0];
        if let Some(term) = f.blocks[p].insts.last()
            && inst_op(term) == OP_BRANCH_COND
            && term.len() >= 4
            && term[2] != term[3]
        {
            let lbl = f.blocks[bi].label;
            if lbl == term[2] {
                assert_fact(term[1], true, defs, facts, &mut pushed, true_id, false_id, 0);
            } else if lbl == term[3] {
                assert_fact(term[1], false, defs, facts, &mut pushed, true_id, false_id, 0);
            }
        }
    }
    let phi_end = after_phis(&f.blocks[bi]);
    for inst in &mut f.blocks[bi].insts[phi_end..] {
        let op = inst_op(inst);
        if op == OP_PHI || inst.len() <= 1 {
            continue;
        }
        let start = match def_id(inst) {
            Some(_) => 3,
            None => 1,
        };
        if start >= inst.len() {
            continue;
        }
        if matches!(op, OP_LOGICAL_OR | OP_LOGICAL_AND | OP_LOGICAL_NOT | OP_SELECT) {
            for w in &mut inst[start..] {
                if let Some(&val) = facts.get(w) {
                    let cid = if val { true_id } else { false_id };
                    if *w != cid {
                        *w = cid;
                        *count += 1;
                    }
                }
            }
        } else if op == OP_BRANCH_COND
            && let Some(&val) = facts.get(&inst[1])
        {
            let cid = if val { true_id } else { false_id };
            if inst[1] != cid {
                inst[1] = cid;
                *count += 1;
            }
        }
    }
    let children = cfg.dom_children[bi].clone();
    for c in children {
        visit(c, f, cfg, defs, facts, true_id, false_id, count);
    }
    for k in pushed {
        facts.remove(&k);
    }
}
