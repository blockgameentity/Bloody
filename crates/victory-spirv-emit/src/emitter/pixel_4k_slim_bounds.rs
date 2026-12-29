//! Interprocedural non-negative `i32`/`u32` range folding, `SMax`/`UMin`
//! collapse, `OpCompositeExtract(OpCompositeConstruct)`, `OpBitcast` identity &
//! roundtrip cleanup, `OpSelect` simplification, `OpBitFieldUExtract` narrowing,
//! and exact integer identity/constant folding for [`super::pixel_4k_slim`].

use victory_spirv::det::{HashMap, HashSet};

use super::super::guard_spv::{encode, find_functions, to_words};
use super::ir::{
    GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, ModMeta, OP_BITCAST, OP_BITFIELD_UEXTRACT, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_BITWISE_XOR, OP_CALL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_COPY_OBJECT, OP_EXT_INST, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_PHI, OP_SELECT, OP_SHIFT_LEFT,
    OP_SHIFT_RIGHT_L, OP_SGREATER_EQUAL, OP_SGREATER_THAN, OP_SLESS_EQUAL, OP_SLESS_THAN,
    OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL, OP_ULESS_THAN, analyze_functions,
    build_cfg, rebuild_module, rewrite_inst, scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Default)]
pub(super) struct BoundsStats {
    pub(super) smax_folded: usize,
    pub(super) umin_folded: usize,
    pub(super) select_folded: usize,
    pub(super) extract_folded: usize,
    pub(super) bitcast_folded: usize,
    pub(super) int_folded: usize,
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, BoundsStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.glsl_id == 0 || meta.first_fn >= insts.len() {
        return None;
    }
    let facts = analyze_functions(&w, &insts, &meta);
    let fns = find_functions(&insts);
    let mut stats = BoundsStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    for &(fstart, fend) in &fns {
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let cfg = build_cfg(&blocks);
        let mut repl: HashMap<u32, u32> = HashMap::default();
        let mut nonneg: HashSet<u32> = HashSet::default();
        let mut field_nonneg: HashMap<u32, u64> = HashMap::default();
        let mut construct_args: HashMap<u32, Vec<u32>> = HashMap::default();
        let mut smax0_src: HashMap<u32, u32> = HashMap::default();
        let mut umin_pair: HashMap<u32, (u32, u32)> = HashMap::default();
        let mut bc_src: HashMap<u32, (u32, u32)> = HashMap::default();
        let mut not_src: HashMap<u32, u32> = HashMap::default();
        let mut max_bits: HashMap<u32, u32> = HashMap::default();
        let mut fn_changed = false;

        // Seed non-negative constants & bit widths.
        for (&id, &v) in meta.const_u32.iter().chain(meta.const_i32_bits.iter()) {
            if (v as i32) >= 0 {
                nonneg.insert(id);
            }
            max_bits.insert(id, 32 - v.leading_zeros());
        }

        // Iterative pass in RPO order to propagate non-negativity cleanly.
        for &bi in &cfg.rpo {
            for ins in &blocks[bi].insts {
                let op = ins[0] & 0xffff;
                match op {
                    OP_CALL if ins.len() >= 4 => {
                        if facts.ret_nonneg.contains(&ins[3]) {
                            nonneg.insert(ins[2]);
                            max_bits.insert(ins[2], 31);
                        }
                        if let Some(&mask) = facts.ret_field_nonneg.get(&ins[3]) {
                            field_nonneg.insert(ins[2], mask);
                        }
                    }
                    OP_COMPOSITE_CONSTRUCT if ins.len() >= 4 => {
                        let mut mask = 0u64;
                        for (fi, &arg) in ins[3..].iter().take(64).enumerate() {
                            if nonneg.contains(&arg) {
                                mask |= 1u64 << fi;
                            }
                        }
                        if mask != 0 {
                            field_nonneg.insert(ins[2], mask);
                        }
                    }
                    OP_COMPOSITE_EXTRACT if ins.len() == 5 && ins[4] < 64 => {
                        if field_nonneg
                            .get(&ins[3])
                            .is_some_and(|&m| (m & (1u64 << ins[4])) != 0)
                        {
                            nonneg.insert(ins[2]);
                            max_bits.insert(ins[2], 31);
                        }
                    }
                    OP_BITWISE_AND if ins.len() == 5 => {
                        let (a, b) = (ins[3], ins[4]);
                        let bw = max_bits
                            .get(&a)
                            .copied()
                            .unwrap_or(32)
                            .min(max_bits.get(&b).copied().unwrap_or(32));
                        if bw < 32 {
                            max_bits.insert(ins[2], bw);
                        }
                        if bw <= 31 || nonneg.contains(&a) || nonneg.contains(&b) {
                            nonneg.insert(ins[2]);
                        }
                    }
                    OP_SHIFT_RIGHT_L if ins.len() == 5 => {
                        if let Some(sh) = meta.const_int(ins[4])
                            && sh < 32
                        {
                            let bw = max_bits.get(&ins[3]).copied().unwrap_or(32).saturating_sub(sh);
                            max_bits.insert(ins[2], bw);
                            if sh >= 1 || nonneg.contains(&ins[3]) {
                                nonneg.insert(ins[2]);
                            }
                        } else if nonneg.contains(&ins[3]) {
                            nonneg.insert(ins[2]);
                        }
                    }
                    OP_BITFIELD_UEXTRACT if ins.len() == 6 => {
                        if let Some(cnt) = meta.const_int(ins[5]) {
                            let bw = cnt.min(32);
                            max_bits.insert(ins[2], bw);
                            if bw <= 31 {
                                nonneg.insert(ins[2]);
                            }
                        }
                    }
                    OP_EXT_INST if ins.len() >= 6 && ins[3] == meta.glsl_id => match ins[4] {
                        GLSL_SMAX if ins.len() == 7 => {
                            if nonneg.contains(&ins[5]) || nonneg.contains(&ins[6]) {
                                nonneg.insert(ins[2]);
                            }
                        }
                        GLSL_UMIN if ins.len() == 7 => {
                            if nonneg.contains(&ins[5]) || nonneg.contains(&ins[6]) {
                                nonneg.insert(ins[2]);
                            }
                            let bw = max_bits
                                .get(&ins[5])
                                .copied()
                                .unwrap_or(32)
                                .min(max_bits.get(&ins[6]).copied().unwrap_or(32));
                            if bw < 32 {
                                max_bits.insert(ins[2], bw);
                            }
                        }
                        _ => {}
                    },
                    OP_SELECT if ins.len() == 6 => {
                        if nonneg.contains(&ins[4]) && nonneg.contains(&ins[5]) {
                            nonneg.insert(ins[2]);
                        }
                    }
                    OP_BITCAST | OP_COPY_OBJECT if ins.len() == 4 => {
                        if nonneg.contains(&ins[3]) {
                            nonneg.insert(ins[2]);
                        }
                        if let Some(&bw) = max_bits.get(&ins[3]) {
                            max_bits.insert(ins[2], bw);
                        }
                    }
                    OP_PHI if ins.len() >= 5 => {
                        let vals: Vec<u32> = ins[3..].iter().step_by(2).copied().collect();
                        if vals.iter().all(|v| nonneg.contains(v)) {
                            nonneg.insert(ins[2]);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Transform pass in RPO order.
        for &bi in &cfg.rpo {
            let mut kept = Vec::with_capacity(blocks[bi].insts.len());
            for mut ins in blocks[bi].insts.drain(..) {
                if !repl.is_empty() {
                    rewrite_inst(&mut ins, &repl);
                }
                let op = ins[0] & 0xffff;
                // Record simple def info.
                match op {
                    OP_COMPOSITE_CONSTRUCT if ins.len() >= 4 => {
                        construct_args.insert(ins[2], ins[3..].to_vec());
                    }
                    OP_LOGICAL_NOT if ins.len() == 4 => {
                        not_src.insert(ins[2], ins[3]);
                    }
                    OP_BITCAST if ins.len() == 4 => {
                        bc_src.insert(ins[2], (ins[1], ins[3]));
                    }
                    OP_EXT_INST if ins.len() == 7 && ins[3] == meta.glsl_id => {
                        if ins[4] == GLSL_SMAX {
                            if meta.is_zero_int(ins[6]) {
                                smax0_src.insert(ins[2], ins[5]);
                            } else if meta.is_zero_int(ins[5]) {
                                smax0_src.insert(ins[2], ins[6]);
                            }
                        } else if ins[4] == GLSL_UMIN {
                            umin_pair.insert(ins[2], (ins[5], ins[6]));
                        }
                    }
                    _ => {}
                }

                // Attempt rewrite / fold.
                let mut folded_to: Option<u32> = None;
                match op {
                    OP_COPY_OBJECT if ins.len() == 4 => {
                        folded_to = Some(ins[3]);
                    }
                    OP_COMPOSITE_EXTRACT if ins.len() == 5 => {
                        if let Some(args) = construct_args.get(&ins[3])
                            && let Some(&elem) = args.get(ins[4] as usize)
                        {
                            folded_to = Some(elem);
                            stats.extract_folded += 1;
                        }
                    }
                    OP_BITCAST if ins.len() == 4 => {
                        let (dest_ty, src) = (ins[1], ins[3]);
                        if meta.type_of.get(&src).copied() == Some(dest_ty) {
                            folded_to = Some(src);
                            stats.bitcast_folded += 1;
                        } else if let Some(&(_mid_ty, orig)) = bc_src.get(&src) {
                            if meta.type_of.get(&orig).copied() == Some(dest_ty) {
                                folded_to = Some(orig);
                                stats.bitcast_folded += 1;
                            } else {
                                ins[3] = orig;
                                stats.bitcast_folded += 1;
                                fn_changed = true;
                            }
                        }
                    }
                    OP_SELECT if ins.len() == 6 => {
                        let (cond, t, f) = (ins[3], ins[4], ins[5]);
                        if t == f || cond == meta.true_id && meta.true_id != 0 {
                            folded_to = Some(t);
                            stats.select_folded += 1;
                        } else if cond == meta.false_id && meta.false_id != 0 {
                            folded_to = Some(f);
                            stats.select_folded += 1;
                        } else if meta.true_id != 0
                            && meta.false_id != 0
                            && t == meta.true_id
                            && f == meta.false_id
                        {
                            folded_to = Some(cond);
                            stats.select_folded += 1;
                        } else if let Some(&orig) = not_src.get(&cond) {
                            ins[3] = orig;
                            ins.swap(4, 5);
                            stats.select_folded += 1;
                            fn_changed = true;
                        }
                    }
                    OP_EXT_INST if ins.len() == 7 && ins[3] == meta.glsl_id => {
                        let (ext, a, b) = (ins[4], ins[5], ins[6]);
                        if ext == GLSL_SMAX {
                            if a == b
                                || (meta.is_zero_int(b) && (nonneg.contains(&a) || smax0_src.contains_key(&a)))
                            {
                                folded_to = Some(a);
                                stats.smax_folded += 1;
                            } else if meta.is_zero_int(a)
                                && (nonneg.contains(&b) || smax0_src.contains_key(&b))
                            {
                                folded_to = Some(b);
                                stats.smax_folded += 1;
                            } else if let (Some(ca), Some(cb)) = (meta.const_int(a), meta.const_int(b))
                            {
                                folded_to = Some(if (ca as i32) >= (cb as i32) { a } else { b });
                                stats.smax_folded += 1;
                            }
                        } else if ext == GLSL_UMIN {
                            if a == b {
                                folded_to = Some(a);
                                stats.umin_folded += 1;
                            } else if let (Some(ca), Some(cb)) = (meta.const_int(a), meta.const_int(b))
                            {
                                folded_to = Some(if ca <= cb { a } else { b });
                                stats.umin_folded += 1;
                            } else if let Some(&(x, y)) = umin_pair.get(&a) {
                                if let (Some(cy), Some(cb)) = (meta.const_int(y), meta.const_int(b))
                                    && cy <= cb
                                {
                                    folded_to = Some(a);
                                    stats.umin_folded += 1;
                                } else if x == b || y == b {
                                    folded_to = Some(a);
                                    stats.umin_folded += 1;
                                }
                            } else if let Some(&(x, y)) = umin_pair.get(&b) {
                                if let (Some(cy), Some(ca)) = (meta.const_int(y), meta.const_int(a))
                                    && cy <= ca
                                {
                                    folded_to = Some(b);
                                    stats.umin_folded += 1;
                                } else if x == a || y == a {
                                    folded_to = Some(b);
                                    stats.umin_folded += 1;
                                }
                            }
                        } else if ext == GLSL_UMAX {
                            if a == b || meta.is_zero_int(b) {
                                folded_to = Some(a);
                                stats.umin_folded += 1;
                            } else if meta.is_zero_int(a) {
                                folded_to = Some(b);
                                stats.umin_folded += 1;
                            }
                        }
                    }
                    OP_BITFIELD_UEXTRACT if ins.len() == 6 => {
                        if let (Some(off), Some(cnt)) = (meta.const_int(ins[4]), meta.const_int(ins[5]))
                            && off == 0
                            && max_bits.get(&ins[3]).is_some_and(|&bw| bw <= cnt)
                        {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        }
                    }
                    OP_IADD if ins.len() == 5 => {
                        if meta.is_zero_int(ins[4]) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.is_zero_int(ins[3]) {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        }
                    }
                    OP_ISUB if ins.len() == 5 => {
                        if meta.is_zero_int(ins[4]) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if ins[3] == ins[4]
                            && let Some(&z) = meta.zero_int_by_ty.get(&ins[1])
                        {
                            folded_to = Some(z);
                            stats.int_folded += 1;
                        }
                    }
                    OP_IMUL if ins.len() == 5 => {
                        if meta.const_int(ins[4]) == Some(1) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.const_int(ins[3]) == Some(1) {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        } else if meta.is_zero_int(ins[3]) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.is_zero_int(ins[4]) {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        }
                    }
                    OP_BITWISE_AND if ins.len() == 5 => {
                        if ins[3] == ins[4] || meta.is_zero_int(ins[3]) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.is_zero_int(ins[4]) {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        } else if meta.const_int(ins[4]) == Some(u32::MAX) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.const_int(ins[3]) == Some(u32::MAX) {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        } else if let Some(mask) = meta.const_int(ins[4])
                            && max_bits
                                .get(&ins[3])
                                .is_some_and(|&bw| bw < 32 && ((1u32 << bw) - 1) & !mask == 0)
                        {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        }
                    }
                    OP_BITWISE_OR if ins.len() == 5 => {
                        if ins[3] == ins[4] || meta.is_zero_int(ins[4]) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.is_zero_int(ins[3]) {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        }
                    }
                    OP_BITWISE_XOR if ins.len() == 5 => {
                        if meta.is_zero_int(ins[4]) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.is_zero_int(ins[3]) {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        } else if ins[3] == ins[4]
                            && let Some(&z) = meta.zero_int_by_ty.get(&ins[1])
                        {
                            folded_to = Some(z);
                            stats.int_folded += 1;
                        }
                    }
                    OP_SHIFT_LEFT | OP_SHIFT_RIGHT_L if ins.len() == 5 => {
                        if meta.is_zero_int(ins[4]) || meta.is_zero_int(ins[3]) {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        }
                    }
                    OP_LOGICAL_AND if ins.len() == 5 => {
                        if ins[3] == ins[4]
                            || (meta.true_id != 0 && ins[4] == meta.true_id)
                        {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.true_id != 0 && ins[3] == meta.true_id {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        } else if meta.false_id != 0
                            && (ins[3] == meta.false_id || ins[4] == meta.false_id)
                        {
                            folded_to = Some(meta.false_id);
                            stats.int_folded += 1;
                        }
                    }
                    OP_LOGICAL_OR if ins.len() == 5 => {
                        if ins[3] == ins[4]
                            || (meta.false_id != 0 && ins[4] == meta.false_id)
                        {
                            folded_to = Some(ins[3]);
                            stats.int_folded += 1;
                        } else if meta.false_id != 0 && ins[3] == meta.false_id {
                            folded_to = Some(ins[4]);
                            stats.int_folded += 1;
                        } else if meta.true_id != 0
                            && (ins[3] == meta.true_id || ins[4] == meta.true_id)
                        {
                            folded_to = Some(meta.true_id);
                            stats.int_folded += 1;
                        }
                    }
                    OP_IEQUAL | OP_INOT_EQUAL | OP_ULESS_THAN | OP_ULESS_EQUAL
                    | OP_UGREATER_THAN | OP_UGREATER_EQUAL | OP_SLESS_THAN | OP_SLESS_EQUAL
                    | OP_SGREATER_THAN | OP_SGREATER_EQUAL
                        if ins.len() == 5 && meta.true_id != 0 && meta.false_id != 0 =>
                    {
                        if let Some(res) = fold_int_cmp(op, ins[3], ins[4], &meta) {
                            folded_to = Some(if res { meta.true_id } else { meta.false_id });
                            stats.int_folded += 1;
                        }
                    }
                    _ => {}
                }

                if let Some(target) = folded_to
                    && meta.type_of.get(&target).copied() == Some(ins[1])
                {
                    repl.insert(ins[2], target);
                    fn_changed = true;
                    continue;
                }
                kept.push(ins);
            }
            blocks[bi].insts = kept;
        }

        if fn_changed {
            for h in &mut header {
                rewrite_inst(h, &repl);
            }
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
                }
            }
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    let _ = encode;
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}

fn fold_int_cmp(op: u32, a: u32, b: u32, meta: &ModMeta) -> Option<bool> {
    if a == b {
        return match op {
            OP_IEQUAL | OP_ULESS_EQUAL | OP_UGREATER_EQUAL | OP_SLESS_EQUAL | OP_SGREATER_EQUAL => {
                Some(true)
            }
            OP_INOT_EQUAL | OP_ULESS_THAN | OP_UGREATER_THAN | OP_SLESS_THAN | OP_SGREATER_THAN => {
                Some(false)
            }
            _ => None,
        };
    }
    let (ca, cb) = (meta.const_int(a)?, meta.const_int(b)?);
    Some(match op {
        OP_IEQUAL => ca == cb,
        OP_INOT_EQUAL => ca != cb,
        OP_ULESS_THAN => ca < cb,
        OP_ULESS_EQUAL => ca <= cb,
        OP_UGREATER_THAN => ca > cb,
        OP_UGREATER_EQUAL => ca >= cb,
        OP_SLESS_THAN => (ca as i32) < (cb as i32),
        OP_SLESS_EQUAL => (ca as i32) <= (cb as i32),
        OP_SGREATER_THAN => (ca as i32) > (cb as i32),
        OP_SGREATER_EQUAL => (ca as i32) >= (cb as i32),
        _ => return None,
    })
}
