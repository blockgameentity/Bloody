//! Exact, `NoContraction`-safe algebraic/canonical folds and non-escaped `Function`-local
//! store-to-load forwarding & dead store elimination for [`super::scattering_slim`].

use std::collections::{HashMap, HashSet};

use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_FUNCTION, find_functions, rewrite_values, to_words,
};
use super::ir::{
    GLSL_FABS, GLSL_FMA, ModMeta, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT, OP_EXT_INST, OP_FNEGATE,
    OP_FORD_LT, OP_IADD, OP_IMUL, OP_ISUB, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR,
    OP_PHI, OP_SELECT, OP_SHL, OP_SHR_A, OP_SHR_L, OP_STORE, OP_VARIABLE, rebuild_module,
    serialize_fn, split_fn,
};
use victory_spirv::ops::Op;

#[derive(Clone, Copy, Default)]
pub(super) struct AlgStats {
    pub(super) alg_folds: usize,
    pub(super) fn_mem_elim: usize,
}

impl AlgStats {
    pub(super) fn any(self) -> bool {
        self.alg_folds + self.fn_mem_elim > 0
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, AlgStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let funcs = find_functions(&insts);
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut total = AlgStats::default();

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        let mut st = AlgStats::default();

        // 1. Collect non-escaped local Function variables (only direct OpLoad/OpStore uses).
        let mut local_vars: HashSet<u32> = HashSet::new();
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_VARIABLE && o.len() >= 3 && meta.fn_ptr_tys.contains(&o[0]) {
                    local_vars.insert(o[1]);
                }
            }
        }
        let mut escaped: HashSet<u32> = HashSet::new();
        let mut loaded_vars: HashSet<u32> = HashSet::new();
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_LOAD && o.len() >= 3 && local_vars.contains(&o[2]) {
                    loaded_vars.insert(o[2]);
                    continue;
                }
                if op == OP_STORE && o.len() >= 2 && local_vars.contains(&o[0]) {
                    if local_vars.contains(&o[1]) {
                        escaped.insert(o[1]);
                    }
                    continue;
                }
                for (p, &arg) in o.iter().enumerate() {
                    if matches!(defined_id_index(op as u16), Some(Some(idx)) if idx == p) {
                        continue;
                    }
                    if op == OP_EXT_INST && (p == 2 || p == 3) {
                        continue;
                    }
                    if local_vars.contains(&arg) {
                        escaped.insert(arg);
                    }
                }
            }
        }
        let trackable: HashSet<u32> = local_vars.difference(&escaped).copied().collect();

        // 2. Intra-block Function store-to-load forwarding, redundant load CSE, and dead stores.
        let mut alias: HashMap<u32, u32> = HashMap::new();
        let mut remove: HashSet<(usize, usize)> = HashSet::new();
        for (bi, b) in fd.blocks.iter().enumerate() {
            let mut cur_val: HashMap<u32, u32> = HashMap::new();
            let mut pending_store: HashMap<u32, usize> = HashMap::new();
            for (ii, iw) in b.insts.iter().enumerate() {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_STORE && o.len() >= 2 && trackable.contains(&o[0]) {
                    let var = o[0];
                    if !loaded_vars.contains(&var) {
                        remove.insert((bi, ii));
                        st.fn_mem_elim += 1;
                        continue;
                    }
                    let val = resolve(&alias, o[1]);
                    if o.len() == 2 && cur_val.get(&var) == Some(&val) {
                        remove.insert((bi, ii));
                        st.fn_mem_elim += 1;
                        continue;
                    }
                    if o.len() == 2
                        && let Some(prev_ii) = pending_store.insert(var, ii)
                    {
                        remove.insert((bi, prev_ii));
                        st.fn_mem_elim += 1;
                    } else if o.len() != 2 {
                        pending_store.remove(&var);
                    }
                    cur_val.insert(var, val);
                } else if op == OP_LOAD && o.len() >= 3 && trackable.contains(&o[2]) {
                    let var = o[2];
                    let res = o[1];
                    let mem_ops = if o.len() >= 4 { o[3] } else { 0 };
                    if (mem_ops & 0x1) == 0 && !meta.other_dec.contains(&res) {
                        if let Some(&val) = cur_val.get(&var) {
                            alias.insert(res, resolve(&alias, val));
                            remove.insert((bi, ii));
                            st.fn_mem_elim += 1;
                            continue;
                        }
                        cur_val.insert(var, res);
                    } else {
                        cur_val.remove(&var);
                    }
                    pending_store.remove(&var);
                }
            }
        }

        // 3. Exact, NoContraction-safe algebraic & canonical folds.
        let mut def_map: HashMap<u32, (u32, u32, Vec<u32>)> = HashMap::new();
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                    def_map.insert(o[1], (op, o[0], o[2..].to_vec()));
                }
            }
        }

        let mut fma_rewrites: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut fabs_rewrites: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut sel_rewrites: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        for (bi, b) in fd.blocks.iter().enumerate() {
            for (ii, iw) in b.insts.iter().enumerate() {
                if remove.contains(&(bi, ii)) {
                    continue;
                }
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if o.len() < 2 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
                    continue;
                }
                let (ty, res) = (o[0], o[1]);
                if meta.other_dec.contains(&res) {
                    continue;
                }
                let args = &o[2..];

                if let Some(repl) =
                    try_fold(op, ty, res, args, &meta, &def_map, &alias, &mut bound, &mut new_consts)
                {
                    if repl != res {
                        alias.insert(res, resolve(&alias, repl));
                        remove.insert((bi, ii));
                        st.alg_folds += 1;
                    }
                    continue;
                }

                // Exact IEEE-754 rewrite: FAbs(FNegate(x)) -> FAbs(x).
                if op == OP_EXT_INST
                    && args.len() == 3
                    && args[0] == meta.glsl_id
                    && args[1] == GLSL_FABS
                {
                    let src = resolve(&alias, args[2]);
                    if let Some(&(OP_FNEGATE, _, ref inner)) = def_map.get(&src)
                        && inner.len() == 1
                    {
                        let mut new_iw = iw.clone();
                        new_iw[5] = resolve(&alias, inner[0]);
                        fabs_rewrites.push((bi, ii, new_iw));
                        st.alg_folds += 1;
                    }
                    continue;
                }

                // Exact IEEE-754 rewrite: Fma(FNegate(a), FNegate(b), c) -> Fma(a, b, c).
                if op == OP_EXT_INST
                    && args.len() == 5
                    && args[0] == meta.glsl_id
                    && args[1] == GLSL_FMA
                {
                    let a = resolve(&alias, args[2]);
                    let b_arg = resolve(&alias, args[3]);
                    let c = resolve(&alias, args[4]);
                    if let (Some(&(OP_FNEGATE, _, ref na)), Some(&(OP_FNEGATE, _, ref nb))) =
                        (def_map.get(&a), def_map.get(&b_arg))
                        && na.len() == 1
                        && nb.len() == 1
                    {
                        let mut new_iw = iw.clone();
                        new_iw[5] = resolve(&alias, na[0]);
                        new_iw[6] = resolve(&alias, nb[0]);
                        new_iw[7] = c;
                        fma_rewrites.push((bi, ii, new_iw));
                        st.alg_folds += 1;
                    }
                    continue;
                }

                // Exact OpSelect(LogicalNot(c), t, f) -> OpSelect(c, f, t).
                if op == OP_SELECT && args.len() == 3 {
                    let c = resolve(&alias, args[0]);
                    let t = resolve(&alias, args[1]);
                    let f = resolve(&alias, args[2]);
                    if let Some(&(OP_LOGICAL_NOT, _, ref nc)) = def_map.get(&c)
                        && nc.len() == 1
                    {
                        let mut new_iw = iw.clone();
                        new_iw[3] = resolve(&alias, nc[0]);
                        new_iw[4] = f;
                        new_iw[5] = t;
                        sel_rewrites.push((bi, ii, new_iw));
                        st.alg_folds += 1;
                        continue;
                    }
                    // OpSelect(c, OpSelect(c, a, _), d) -> OpSelect(c, a, d).
                    if let Some(&(OP_SELECT, _, ref ta)) = def_map.get(&t)
                        && ta.len() == 3
                        && resolve(&alias, ta[0]) == c
                    {
                        let mut new_iw = iw.clone();
                        new_iw[4] = resolve(&alias, ta[1]);
                        sel_rewrites.push((bi, ii, new_iw));
                        st.alg_folds += 1;
                        continue;
                    }
                    // OpSelect(c, a, OpSelect(c, _, d)) -> OpSelect(c, a, d).
                    if let Some(&(OP_SELECT, _, ref fa)) = def_map.get(&f)
                        && fa.len() == 3
                        && resolve(&alias, fa[0]) == c
                    {
                        let mut new_iw = iw.clone();
                        new_iw[5] = resolve(&alias, fa[2]);
                        sel_rewrites.push((bi, ii, new_iw));
                        st.alg_folds += 1;
                    }
                }
            }
        }

        if st.any() {
            for (bi, ii, new_iw) in fma_rewrites {
                fd.blocks[bi].insts[ii] = new_iw;
            }
            for (bi, ii, new_iw) in fabs_rewrites {
                fd.blocks[bi].insts[ii] = new_iw;
            }
            for (bi, ii, new_iw) in sel_rewrites {
                fd.blocks[bi].insts[ii] = new_iw;
            }
            for (bi, b) in fd.blocks.iter_mut().enumerate() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !remove.contains(&(bi, ii));
                    ii += 1;
                    keep
                });
                for iw in &mut b.insts {
                    let op = iw[0] & 0xffff;
                    rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                }
            }
            total.alg_folds += st.alg_folds;
            total.fn_mem_elim += st.fn_mem_elim;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, bound, &new_consts, &fn_out);
    (out != bytes).then_some((out, total))
}

#[allow(clippy::too_many_arguments)]
fn try_fold(
    op: u32,
    ty: u32,
    res: u32,
    args: &[u32],
    meta: &ModMeta,
    def_map: &HashMap<u32, (u32, u32, Vec<u32>)>,
    alias: &HashMap<u32, u32>,
    _bound: &mut u32,
    _new_consts: &mut Vec<Vec<u32>>,
) -> Option<u32> {
    let r = |id: u32| resolve(alias, id);
    match op {
        OP_COPY_OBJECT if args.len() == 1 => Some(r(args[0])),
        OP_BITCAST if args.len() == 1 => {
            let src = r(args[0]);
            if meta.type_of.get(&src) == Some(&ty) {
                return Some(src);
            }
            if let Some(&(OP_BITCAST, _, ref inner)) = def_map.get(&src)
                && inner.len() == 1
            {
                let x = r(inner[0]);
                if meta.type_of.get(&x) == Some(&ty) {
                    return Some(x);
                }
            }
            None
        }
        OP_FNEGATE if args.len() == 1 => {
            let src = r(args[0]);
            if let Some(&(OP_FNEGATE, _, ref inner)) = def_map.get(&src)
                && inner.len() == 1
            {
                return Some(r(inner[0]));
            }
            None
        }
        OP_EXT_INST
            if args.len() == 3 && args[0] == meta.glsl_id && args[1] == GLSL_FABS =>
        {
            let src = r(args[2]);
            if let Some(&(OP_EXT_INST, _, ref inner)) = def_map.get(&src)
                && inner.len() == 3
                && inner[0] == meta.glsl_id
                && inner[1] == GLSL_FABS
            {
                return Some(src);
            }
            None
        }
        OP_COMPOSITE_EXTRACT if args.len() == 2 => {
            let src = r(args[0]);
            let idx = args[1] as usize;
            if let Some(&(OP_COMPOSITE_CONSTRUCT, _, ref elems)) = def_map.get(&src)
                && idx < elems.len()
                && meta.type_of.get(&r(elems[idx])) == Some(&ty)
            {
                return Some(r(elems[idx]));
            }
            None
        }
        OP_PHI if args.len() >= 2 && args.len().is_multiple_of(2) => {
            let mut single: Option<u32> = None;
            for pair in args.as_chunks::<2>().0 {
                let v = r(pair[0]);
                if v == res {
                    continue;
                }
                match single {
                    None => single = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => return None,
                }
            }
            single
        }
        OP_SELECT if args.len() == 3 => {
            let (c, t, f) = (r(args[0]), r(args[1]), r(args[2]));
            if t == f {
                return Some(t);
            }
            if let Some(&b) = meta.const_bool.get(&c) {
                return Some(if b { t } else { f });
            }
            None
        }
        OP_LOGICAL_NOT if args.len() == 1 => {
            let x = r(args[0]);
            if let Some(&(OP_LOGICAL_NOT, _, ref inner)) = def_map.get(&x)
                && inner.len() == 1
            {
                return Some(r(inner[0]));
            }
            None
        }
        OP_LOGICAL_AND if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if a == b {
                return Some(a);
            }
            match (meta.const_bool.get(&a).copied(), meta.const_bool.get(&b).copied()) {
                (Some(true), _) => Some(b),
                (_, Some(true)) => Some(a),
                (Some(false), _) => Some(a),
                (_, Some(false)) => Some(b),
                _ => None,
            }
        }
        OP_LOGICAL_OR if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if a == b {
                return Some(a);
            }
            match (meta.const_bool.get(&a).copied(), meta.const_bool.get(&b).copied()) {
                (Some(false), _) => Some(b),
                (_, Some(false)) => Some(a),
                (Some(true), _) => Some(a),
                (_, Some(true)) => Some(b),
                _ => None,
            }
        }
        OP_IADD if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            let (ca, cb) = (meta.const_int.get(&a), meta.const_int.get(&b));
            if matches!(ca, Some(&(_, 0))) {
                return Some(b);
            }
            if matches!(cb, Some(&(_, 0))) {
                return Some(a);
            }
            None
        }
        OP_ISUB if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if matches!(meta.const_int.get(&b), Some(&(_, 0))) {
                return Some(a);
            }
            if a == b {
                return meta.int_const_by_val.get(&(ty, 0)).copied();
            }
            None
        }
        OP_IMUL if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            match (meta.const_int.get(&a).map(|x| x.1), meta.const_int.get(&b).map(|x| x.1)) {
                (Some(0), _) => Some(a),
                (_, Some(0)) => Some(b),
                (Some(1), _) => Some(b),
                (_, Some(1)) => Some(a),
                _ => None,
            }
        }
        OP_BITWISE_AND if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if a == b {
                return Some(a);
            }
            let bits = meta.int_width.get(&ty).copied()?;
            let all_ones = if bits == 32 { u32::MAX as u64 } else { u64::MAX };
            match (meta.const_int.get(&a).map(|x| x.1), meta.const_int.get(&b).map(|x| x.1)) {
                (Some(0), _) => Some(a),
                (_, Some(0)) => Some(b),
                (Some(v), _) if v == all_ones => Some(b),
                (_, Some(v)) if v == all_ones => Some(a),
                _ => None,
            }
        }
        OP_BITWISE_OR if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if a == b {
                return Some(a);
            }
            let bits = meta.int_width.get(&ty).copied()?;
            let all_ones = if bits == 32 { u32::MAX as u64 } else { u64::MAX };
            match (meta.const_int.get(&a).map(|x| x.1), meta.const_int.get(&b).map(|x| x.1)) {
                (Some(0), _) => Some(b),
                (_, Some(0)) => Some(a),
                (Some(v), _) if v == all_ones => Some(a),
                (_, Some(v)) if v == all_ones => Some(b),
                _ => None,
            }
        }
        OP_BITWISE_XOR if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if matches!(meta.const_int.get(&a), Some(&(_, 0))) {
                return Some(b);
            }
            if matches!(meta.const_int.get(&b), Some(&(_, 0))) {
                return Some(a);
            }
            if a == b {
                return meta.int_const_by_val.get(&(ty, 0)).copied();
            }
            None
        }
        OP_SHL | OP_SHR_L | OP_SHR_A if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if matches!(meta.const_int.get(&b), Some(&(_, 0))) {
                return Some(a);
            }
            None
        }
        OP_FORD_LT if args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            let (ca, cb) = (meta.const_f32.get(&a).copied(), meta.const_f32.get(&b).copied());
            let (ab, bb) = match (ca, cb) {
                (Some(x), Some(y)) => (x, y),
                _ => return None,
            };
            let res = f32::from_bits(ab) < f32::from_bits(bb);
            meta.const_bool.iter().find_map(|(&id, &v)| (v == res).then_some(id))
        }
        x if x == Op::IEqual as u32 && args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if a == b {
                return meta.const_bool.iter().find_map(|(&id, &v)| v.then_some(id));
            }
            None
        }
        x if x == Op::INotEqual as u32 && args.len() == 2 => {
            let (a, b) = (r(args[0]), r(args[1]));
            if a == b {
                return meta.const_bool.iter().find_map(|(&id, &v)| (!v).then_some(id));
            }
            None
        }
        _ => None,
    }
}
