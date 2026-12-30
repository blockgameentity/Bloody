//! Common-dominator (LCA) sibling hoisting of repeated pure instructions for
//! [`super::screenprobes_slim`].
//!
//! Inline typed-buffer loads (`19f092b5` has 213, `f2a28c4c` has 7, `5f4a8014` has 5,
//! `151fe94a` has 4) guard their format-decoding and base-alignment arithmetic inside
//! sibling `if (fmt != 0)` arms, hiding thousands of identical pure ops from ordinary
//! dominator-tree GVN (e.g. >4,000 repeated ops on `%424199`/`%424202` in `19f092b5`).
//!
//! This sub-pass groups strictly pure, non-trapping instructions across the function
//! by canonical `(op, ty, nc, args)`, computes the nearest common dominator (`home`)
//! of each group with `>= MIN_SITES` occurrences, verifies `home` is not inside a
//! deeper loop than the occurrences and that every operand dominates `home`, checks
//! [`super::hoist_gate::Gate::admit`] (`<= +0` peak live dwords), and hoists one
//! shared computation to the end of `home` (or reuses an existing copy in `home`).

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{OP_LOOP_MERGE, OP_SELECTION_MERGE, to_words};
use super::super::hoist_gate::{Gate, Widths};
use super::super::late_gvn::is_literal_tail;
use super::ir::{
    FnBlocks, ModInfo, OP_ACCESS_CHAIN, OP_ASHR, OP_BAND, OP_BITCAST, OP_BOR, OP_BXOR,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_UTOPTR, OP_EXT_COS, OP_EXT_EXP2,
    OP_EXT_FABS, OP_EXT_FIND_ILSB, OP_EXT_FLOOR, OP_EXT_FMA, OP_EXT_FMAX, OP_EXT_FMIN,
    OP_EXT_FRACT, OP_EXT_INST, OP_EXT_INVERSE_SQRT, OP_EXT_LOG2, OP_EXT_NMAX, OP_EXT_NMIN,
    OP_EXT_PACK_HALF, OP_EXT_ROUND_EVEN, OP_EXT_SIN, OP_EXT_SMAX, OP_EXT_SMIN, OP_EXT_SQRT,
    OP_EXT_TRUNC, OP_EXT_UMAX, OP_EXT_UMIN, OP_EXT_UNPACK_HALF, OP_FADD, OP_FMUL, OP_FNEGATE,
    OP_FSUB, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOTEQUAL, OP_IN_BOUNDS_AC, OP_ISUB, OP_LOGICAL_AND,
    OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_LSHR, OP_NOT, OP_PHI, OP_SELECT, OP_SHL, OP_UMUL_EXTENDED,
    collect_fn_vars, inst_def, inst_op, remap_value_ids,
};

const MIN_SITES: usize = 2;
const MAX_PASSES: usize = 40;
const MAX_HOISTS_PER_PASS: usize = 128;

#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey {
    op: u32,
    ty: u32,
    nc: bool,
    args: Vec<u32>,
}

fn is_sibling_hoistable(op: u32, iw: &[u32], info: &ModInfo, fn_vars: &HashSet<u32>) -> bool {
    if op == OP_EXT_INST {
        return info.glsl_ext.is_some()
            && iw.len() >= 5
            && iw[3] == info.glsl_ext.unwrap()
            && matches!(
                iw[4],
                OP_EXT_FABS
                    | OP_EXT_FMIN
                    | OP_EXT_FMAX
                    | OP_EXT_NMIN
                    | OP_EXT_NMAX
                    | OP_EXT_SMIN
                    | OP_EXT_SMAX
                    | OP_EXT_UMIN
                    | OP_EXT_UMAX
                    | OP_EXT_FMA
                    | OP_EXT_PACK_HALF
                    | OP_EXT_UNPACK_HALF
                    | OP_EXT_FIND_ILSB
                    | OP_EXT_SQRT
                    | OP_EXT_INVERSE_SQRT
                    | OP_EXT_FLOOR
                    | OP_EXT_TRUNC
                    | OP_EXT_ROUND_EVEN
                    | OP_EXT_FRACT
                    | OP_EXT_EXP2
                    | OP_EXT_LOG2
                    | OP_EXT_SIN
                    | OP_EXT_COS
            );
    }
    if op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC {
        return iw.len() >= 4 && !fn_vars.contains(&iw[3]);
    }
    op == OP_IADD
        || op == OP_ISUB
        || op == OP_IMUL
        || op == OP_UMUL_EXTENDED
        || op == OP_BAND
        || op == OP_BOR
        || op == OP_BXOR
        || op == OP_NOT
        || op == OP_LOGICAL_NOT
        || op == OP_LOGICAL_AND
        || op == OP_LOGICAL_OR
        || op == OP_SHL
        || op == OP_LSHR
        || op == OP_ASHR
        || op == OP_IEQUAL
        || op == OP_INOTEQUAL
        || op == OP_BITCAST
        || op == OP_SELECT
        || op == OP_FNEGATE
        || op == OP_FADD
        || op == OP_FSUB
        || op == OP_FMUL
        || op == Op::FDiv as u32
        || op == OP_COMPOSITE_CONSTRUCT
        || op == OP_COMPOSITE_EXTRACT
        || op == OP_CONVERT_UTOPTR
        || op == Op::UConvert as u32
        || op == Op::SConvert as u32
        || op == Op::ConvertUToF as u32
        || op == Op::ConvertSToF as u32
        || op == Op::ConvertFToU as u32
        || op == Op::ConvertFToS as u32
        || op == Op::BitFieldUExtract as u32
        || op == Op::BitFieldSExtract as u32
        || op == Op::ULessThan as u32
        || op == Op::ULessThanEqual as u32
        || op == Op::UGreaterThan as u32
        || op == Op::UGreaterThanEqual as u32
        || op == Op::SLessThan as u32
        || op == Op::SLessThanEqual as u32
        || op == Op::SGreaterThan as u32
        || op == Op::SGreaterThanEqual as u32
        || op == Op::FOrdEqual as u32
        || op == Op::FOrdNotEqual as u32
        || op == Op::FOrdLessThan as u32
        || op == Op::FOrdLessThanEqual as u32
        || op == Op::FOrdGreaterThan as u32
        || op == Op::FOrdGreaterThanEqual as u32
        || op == Op::FUnordEqual as u32
        || op == Op::FUnordNotEqual as u32
        || op == Op::FUnordLessThan as u32
        || op == Op::FUnordLessThanEqual as u32
        || op == Op::FUnordGreaterThan as u32
        || op == Op::FUnordGreaterThanEqual as u32
}

fn is_comm(op: u32, iw: &[u32], info: &ModInfo) -> bool {
    match op {
        OP_IADD | OP_IMUL | OP_BAND | OP_BOR | OP_BXOR | OP_LOGICAL_AND | OP_LOGICAL_OR
        | OP_IEQUAL | OP_INOTEQUAL | OP_FADD | OP_FMUL => true,
        OP_EXT_INST if info.glsl_ext.is_some() && iw.len() >= 5 && iw[3] == info.glsl_ext.unwrap() => {
            matches!(
                iw[4],
                OP_EXT_FMIN | OP_EXT_FMAX | OP_EXT_NMIN | OP_EXT_NMAX | OP_EXT_SMIN | OP_EXT_SMAX
                    | OP_EXT_UMIN | OP_EXT_UMAX
            )
        }
        _ => {
            op == Op::FOrdEqual as u32
                || op == Op::FOrdNotEqual as u32
                || op == Op::FUnordEqual as u32
                || op == Op::FUnordNotEqual as u32
        }
    }
}

fn common_dom(idom: &[usize], depth: &[usize], mut a: usize, mut b: usize) -> Option<usize> {
    if idom[a] == usize::MAX || idom[b] == usize::MAX {
        return None;
    }
    while depth[a] > depth[b] {
        a = idom[a];
    }
    while depth[b] > depth[a] {
        b = idom[b];
    }
    while a != b {
        let (na, nb) = (idom[a], idom[b]);
        if na == a && nb == b {
            return None;
        }
        a = na;
        b = nb;
    }
    Some(a)
}

fn dom_depths(idom: &[usize]) -> Vec<usize> {
    let n = idom.len();
    let mut depth = vec![0usize; n];
    for i in 0..n {
        if idom[i] == usize::MAX {
            continue;
        }
        let mut d = 0usize;
        let mut cur = i;
        while cur != 0 && idom[cur] != cur && idom[cur] != usize::MAX {
            d += 1;
            cur = idom[cur];
            if d > n {
                break;
            }
        }
        depth[i] = d;
    }
    depth
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let widths = Widths::of(&w, &insts);
    let (mut info, ranges) = ModInfo::parse(bytes)?;
    let mut fn_words = Vec::with_capacity(ranges.len());
    let mut total = 0usize;
    for (s, e) in ranges {
        let mut fb = FnBlocks::split(&info.words[s..e])?;
        if fb.blocks.len() >= 4 {
            for _ in 0..MAX_PASSES {
                let n = hoist_pass(&mut fb, &mut info, &widths);
                total += n;
                if n == 0 {
                    break;
                }
            }
        }
        fn_words.push(fb.into_words());
    }
    (total > 0).then(|| (info.finish(fn_words), total))
}

fn hoist_pass(fb: &mut FnBlocks, info: &mut ModInfo, widths: &Widths) -> usize {
    let lmap = fb.label_map();
    let succs = fb.succs(&lmap);
    let preds = FnBlocks::preds(&succs);
    let (idom, _) = fb.idom(&succs);
    let depth = dom_depths(&idom);
    let fn_vars = collect_fn_vars(fb);

    // Map each defined ID -> defining block index.
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for iw in body {
            if let Some(d) = inst_def(iw) {
                def_blk.insert(d, bi);
            }
        }
    }

    // Group eligible pure instructions by canonical key across reachable blocks.
    struct Site {
        bi: usize,
        ii: usize,
        def: u32,
        iw: Vec<u32>,
        args: Vec<u32>,
    }
    let mut groups: HashMap<ExprKey, Vec<Site>> = HashMap::default();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for (ii, iw) in body.iter().enumerate() {
            let op = inst_op(iw);
            if op == OP_PHI || !is_sibling_hoistable(op, iw, info, &fn_vars) {
                continue;
            }
            let Some(def) = inst_def(iw) else { continue };
            if iw.len() < 4 {
                continue;
            }
            let mut args = Vec::with_capacity(iw.len() - 3);
            let mut val_args = Vec::with_capacity(iw.len() - 3);
            if op == OP_EXT_INST {
                args.push(iw[3]);
                args.push(iw[4]);
                for &id in &iw[5..] {
                    args.push(id);
                    val_args.push(id);
                }
            } else if op == OP_COMPOSITE_EXTRACT {
                args.extend_from_slice(&iw[3..]);
                val_args.push(iw[3]);
            } else {
                for (p, &id) in iw[3..].iter().enumerate() {
                    args.push(id);
                    if !is_literal_tail(op, p) {
                        val_args.push(id);
                    }
                }
            }
            if is_comm(op, iw, info) {
                if op == OP_EXT_INST && args.len() == 4 && args[2] > args[3] {
                    args.swap(2, 3);
                } else if args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
            }
            let key = ExprKey {
                op,
                ty: iw[1],
                nc: info.no_contraction.contains(&def),
                args,
            };
            groups.entry(key).or_default().push(Site {
                bi,
                ii,
                def,
                iw: iw.clone(),
                args: val_args,
            });
        }
    }

    let mut cands: Vec<(usize, Vec<Site>)> = Vec::new();
    for sites in groups.into_values() {
        if sites.len() < MIN_SITES {
            continue;
        }
        // Only require operands to dominate the chosen `home`.
        let ops_dom = |home: usize, s: &Site| {
            s.args.iter().all(|id| {
                def_blk.get(id).is_none_or(|&db| FnBlocks::dominates(&idom, db, home))
            })
        };
        let mut home = sites[0].bi;
        let mut ok = true;
        for s in &sites[1..] {
            match common_dom(&idom, &depth, home, s.bi) {
                Some(h) => home = h,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && ops_dom(home, &sites[0]) {
            cands.push((home, sites));
            continue;
        }
        // Fallback: cluster sites that share a closer valid common dominator (e.g. per-loop
        // or per-switch-arm clusters whose global LCA doesn't dominate an operand or sits
        // above a peak block).
        let mut by_idom: HashMap<usize, Vec<Site>> = HashMap::default();
        for s in sites {
            let p = if s.bi == 0 { 0 } else { idom[s.bi] };
            by_idom.entry(p).or_default().push(s);
        }
        for (_, sub) in by_idom {
            if sub.len() < MIN_SITES {
                continue;
            }
            let mut sh = sub[0].bi;
            let mut sok = true;
            for s in &sub[1..] {
                match common_dom(&idom, &depth, sh, s.bi) {
                    Some(h) => sh = h,
                    None => {
                        sok = false;
                        break;
                    }
                }
            }
            if sok && ops_dom(sh, &sub[0]) {
                cands.push((sh, sub));
            }
        }
    }
    // Largest groups first so we get maximum op reduction within the peak budget.
    cands.sort_by_key(|(_, sites)| std::cmp::Reverse(sites.len()));

    let snap = fb.blocks.clone();
    let block_views: Vec<(u32, _)> = snap
        .iter()
        .map(|(l, b)| (*l, b.iter().map(Vec::as_slice)))
        .collect();
    let mut gate = Gate::new(widths, &block_views, preds, None);

    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut insert_at_end: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
    let mut removed: HashSet<(usize, usize)> = HashSet::default();
    let mut removed_defs: HashSet<u32> = HashSet::default();
    let mut hoisted_refs: HashSet<u32> = HashSet::default();
    let mut hoisted_groups = 0usize;
    let mut eliminated = 0usize;

    let try_hoist = |home: usize,
                     sites: &[Site],
                     info: &mut ModInfo,
                     gate: &mut Gate,
                     alias: &mut HashMap<u32, u32>,
                     insert_at_end: &mut HashMap<usize, Vec<Vec<u32>>>,
                     removed: &mut HashSet<(usize, usize)>,
                     removed_defs: &mut HashSet<u32>,
                     hoisted_refs: &mut HashSet<u32>|
     -> usize {
        if sites.len() < MIN_SITES {
            return 0;
        }
        if sites[0].args.iter().any(|id| removed_defs.contains(id)) {
            return 0;
        }
        if sites.iter().any(|s| hoisted_refs.contains(&s.def) || removed.contains(&(s.bi, s.ii))) {
            return 0;
        }
        let keep_site = sites.iter().find(|s| s.bi == home);
        let list: Vec<(usize, usize, u32)> = sites
            .iter()
            .filter(|s| keep_site.is_none_or(|k| !(k.bi == s.bi && k.ii == s.ii)))
            .map(|s| (s.bi, s.ii, s.def))
            .collect();
        if list.is_empty() {
            return 0;
        }
        let keep_id = keep_site.map(|k| k.def);
        if !gate.admit(home, keep_id, &list, &sites[0].args) {
            return 0;
        }
        let target_id = if let Some(kid) = keep_id {
            kid
        } else {
            let nid = info.fresh_id();
            let mut new_iw = sites[0].iw.clone();
            new_iw[2] = nid;
            info.copy_decos(sites[0].def, nid);
            hoisted_refs.extend(sites[0].args.iter().copied());
            insert_at_end.entry(home).or_default().push(new_iw);
            nid
        };
        let mut el = 0usize;
        for &(bi, ii, def) in &list {
            if def != target_id {
                alias.insert(def, target_id);
                removed.insert((bi, ii));
                removed_defs.insert(def);
                info.drop_decos.insert(def);
                el += 1;
            }
        }
        el
    };

    for (home, sites) in cands {
        if hoisted_groups >= MAX_HOISTS_PER_PASS {
            break;
        }
        let el = try_hoist(
            home,
            &sites,
            info,
            &mut gate,
            &mut alias,
            &mut insert_at_end,
            &mut removed,
            &mut removed_defs,
            &mut hoisted_refs,
        );
        if el > 0 {
            eliminated += el;
            hoisted_groups += 1;
            continue;
        }
        // Global LCA was rejected by the peak gate: try direct dominator-child subtrees
        // (e.g. each unswitched loop independently) with >= MIN_SITES sites.
        if sites.len() < 4 || depth[home] >= idom.len() {
            continue;
        }
        let h_depth = depth[home];
        let mut by_child: HashMap<usize, Vec<&Site>> = HashMap::default();
        for s in &sites {
            if s.bi == home {
                continue;
            }
            let mut cur = s.bi;
            while depth[cur] > h_depth + 1 && idom[cur] != cur && idom[cur] != usize::MAX {
                cur = idom[cur];
            }
            if idom[cur] == home {
                by_child.entry(cur).or_default().push(s);
            }
        }
        for (_, sub_refs) in by_child {
            if hoisted_groups >= MAX_HOISTS_PER_PASS || sub_refs.len() < MIN_SITES {
                continue;
            }
            let mut sh = sub_refs[0].bi;
            let mut sok = true;
            for s in &sub_refs[1..] {
                match common_dom(&idom, &depth, sh, s.bi) {
                    Some(h) => sh = h,
                    None => {
                        sok = false;
                        break;
                    }
                }
            }
            if !sok || sh == home {
                continue;
            }
            let sub: Vec<Site> = sub_refs
                .into_iter()
                .map(|s| Site { bi: s.bi, ii: s.ii, def: s.def, iw: s.iw.clone(), args: s.args.clone() })
                .collect();
            let sub_el = try_hoist(
                sh,
                &sub,
                info,
                &mut gate,
                &mut alias,
                &mut insert_at_end,
                &mut removed,
                &mut removed_defs,
                &mut hoisted_refs,
            );
            if sub_el > 0 {
                eliminated += sub_el;
                hoisted_groups += 1;
            }
        }
    }

    if eliminated == 0 {
        return 0;
    }
    for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
        let mut out = Vec::with_capacity(body.len());
        for (ii, mut iw) in body.drain(..).enumerate() {
            if removed.contains(&(bi, ii)) {
                continue;
            }
            remap_value_ids(&mut iw, &alias);
            out.push(iw);
        }
        if let Some(mut hoisted) = insert_at_end.remove(&bi) {
            for iw in &mut hoisted {
                remap_value_ids(iw, &alias);
            }
            // Insert before trailing terminator (and before `OpSelectionMerge`/`OpLoopMerge`).
            let mut pos = out.len().saturating_sub(1);
            if pos > 0 && matches!(inst_op(&out[pos - 1]), OP_SELECTION_MERGE | OP_LOOP_MERGE) {
                pos -= 1;
            }
            out.splice(pos..pos, hoisted);
        }
        *body = out;
    }
    eliminated
}
